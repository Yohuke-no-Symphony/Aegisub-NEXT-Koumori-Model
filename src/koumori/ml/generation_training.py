"""Controlled incremental generation experiments. Selection never reads the historical regression set."""

from __future__ import annotations

import copy
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .candidate_comparison import MAXIMUM_RECORDING_IOU_DROP, compare_candidate_outputs, generation_snap_report
from .contextual_calibration import _predict_ort
from .contextual_training import predict_contextual_recording
from .end_head_export import _session
from .export import file_hash
from .frontend import save_json
from .generation_inputs import GenerationSources, load_generation_inputs
from .generation_objective import (
    BOUNDARY,
    CONFIDENT_BOUNDARY,
    SENTENCE,
    generation_loss,
    sampling_distribution,
    window_difficulty,
)
from .refinement_calibration import generation_report
from .selection import refinement_is_eligible, refinement_rank, refinement_summary
from .train import atomic_torch_save, emit, set_seed, source_hash

ARMS = {"B1": SENTENCE, "B2": SENTENCE, "C1": BOUNDARY, "C2": CONFIDENT_BOUNDARY}
BATCH_SIZE = 8
LEARNING_RATE = 5e-5
PATIENCE = 6
OVERFIT_STEPS = 100
REPLAY_FRACTION = .10


def _batches(data, indices, device):
    loader = DataLoader(Subset(data, indices), batch_size=BATCH_SIZE)
    for begin, batch in enumerate(loader):
        selected = indices[begin * BATCH_SIZE:(begin + 1) * BATCH_SIZE]
        yield selected, [item.to(device) for item in batch]


@torch.no_grad()
def _mine(parent, training, device):
    parent.eval()
    logits, scores = [], []
    for _, (features, context, targets, mask) in _batches(training, range(len(training)), device):
        predicted = parent(features, context)
        logits.append(predicted.cpu())
        scores.append(window_difficulty(predicted, targets, mask).cpu())
    return torch.cat(logits), torch.cat(scores).numpy()


def _distribution(training, indices, scores):
    groups = [training.recordings[training.windows[i][0]]["source_group_id"] for i in indices]
    weights = sampling_distribution([training.domains[i] for i in indices], groups,
                                    [training.weights[i] for i in indices], scores[indices], REPLAY_FRACTION)
    return weights


def paired_sampling(training, base_ids, scores, *, extended, seed, epochs, budget):
    """Couple draws within each authored domain, preserving the historical schedule and budget."""
    base_ids = set(base_ids)
    domains = np.asarray(training.domains)
    base = np.asarray([training.recordings[i]["id"] in base_ids for i, _ in training.windows])
    base_indices = np.flatnonzero(base)
    original = np.zeros(len(base))
    original[base_indices] = _distribution(training, base_indices, scores)
    rng = np.random.default_rng(seed)
    draws = rng.choice(len(base), size=(epochs, budget), p=original)
    if not extended:
        return original, draws
    desired = original.copy()
    for domain in ("speech", "singing", "mixed"):
        indices = np.flatnonzero(domains == domain)
        if base[indices].all():
            continue
        mass = original[indices].sum()
        if mass == 0:
            raise ValueError(f"A paired experiment needs historical {domain} windows to extend this domain.")
        desired[indices] = mass * _distribution(training, indices, scores)
        deficit = np.maximum(0, desired[indices] - original[indices])
        if deficit.sum() > 0:
            eligible = domains[draws] == domain
            previous = draws[eligible]
            reroll = eligible.copy()
            reroll[eligible] = rng.random(previous.shape) >= desired[previous] / original[previous]
            draws[reroll] = rng.choice(indices, size=reroll.sum(), p=deficit / deficit.sum())
    return desired, draws


def _step(model, batch, teacher, objective, optimizer=None):
    features, context, targets, mask = batch
    loss = generation_loss(model(features, context), targets, mask, objective,
                           .1 if objective == SENTENCE else .05, teacher)
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite generation training loss.")
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return float(loss.detach().cpu())


def _overfit(parent, training, indices, logits, objective, device):
    """Probe the exact arm on checked real windows. Discard its optimized copy."""
    model = copy.deepcopy(parent)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3, weight_decay=1e-4)
    labelled = [i for i in indices if any(s["start"] < (begin + 1024) * .01 and s["end"] > begin * .01
                for index, begin in [training.windows[i]] for s in training.recordings[index]["segments"])]
    if not labelled:
        raise ValueError("No verified windows for an overfit check.")
    chosen = [labelled[i * len(labelled) // min(3, len(labelled))] for i in range(min(3, len(labelled)))]
    _, batch = next(_batches(training, chosen, device))
    teacher = logits[chosen].to(device)
    model.eval()
    with torch.no_grad():
        before = _step(model, batch, teacher, objective)
    model.train()
    for _ in range(OVERFIT_STEPS):
        _step(model, batch, teacher, objective, optimizer)
    model.eval()
    with torch.no_grad():
        after = _step(model, batch, teacher, objective)
    return {"steps": OVERFIT_STEPS, "window_indices": [int(i) for i in chosen], "initial_loss": before,
            "final_loss": after, "passed": after < before * .7}


def _evaluate(model, records, frontend, device):
    return [(record, predict_contextual_recording(model, record, frontend, device)) for record in records]


def _gate(validation, reference):
    summary = refinement_summary(validation)
    if not refinement_is_eligible(summary, refinement_summary(reference)):
        return False
    return all(a["recording_id"] == b["recording_id"] and
               a["metrics"]["mean_iou"] >= b["metrics"]["mean_iou"] - MAXIMUM_RECORDING_IOU_DROP - 1e-8
               for a, b in zip(validation["recordings"], reference["recordings"], strict=True))


def _train_arm(parent, data, dev, decoder, baseline, reference, snap, base_ids, mining, config, output):
    output.mkdir()
    save_json(output / "configuration.json", config)
    config_hash = file_hash(output / "configuration.json")
    device, objective = config["device"], config["objective"]
    teacher, scores = mining
    weights, schedule = paired_sampling(data, base_ids, scores, extended=config["arm"] != "B1",
                                        seed=config["seed"], epochs=config["epochs"], budget=config["epoch_samples"])
    indices = np.flatnonzero(weights)
    np.savez_compressed(output / "sampling.npz", indices=indices, probabilities=weights[indices],
                        difficulty=scores[indices], schedule=schedule)
    set_seed(config["seed"])
    overfit = _overfit(parent, data, indices, teacher, objective, device)
    save_json(output / "overfit.json", overfit)
    if not overfit["passed"]:
        raise ValueError(f"Overfit gate failed for {output.name}: {overfit}")
    set_seed(config["seed"])
    model = copy.deepcopy(parent)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=LEARNING_RATE, weight_decay=1e-4)
    selected, diagnostic = None, None
    raw = {row["recording_id"]: row["raw_snap"] for row in reference["recordings"]}
    stale = 0
    for epoch in range(1, config["epochs"] + 1):
        start = time.monotonic()
        model.train()
        total = 0
        draws = schedule[epoch - 1].tolist()
        for subset, batch in _batches(data, draws, device):
            frozen = teacher[subset].to(device) if objective == CONFIDENT_BOUNDARY else None
            total += _step(model, batch, frozen, objective, optimizer) * len(subset)
        predicted = _evaluate(model, dev, data.frontend, device)
        report = generation_report(predicted, decoder, raw_snap=raw)
        summary = refinement_summary(report)
        eligible = _gate(report, reference) and refinement_rank(summary) > refinement_rank(refinement_summary(reference))
        if eligible:
            paired = compare_candidate_outputs(baseline, predicted, decoder, decoder, baseline_snap_outputs=snap,
                                               candidate_snap_outputs=snap)
            save_json(output / f"comparison-{epoch}.json", paired)
            eligible = paired["eligible"]
        row = {"epoch": epoch, "train_loss": total / len(draws), "summary": summary, "eligible": eligible,
               "seconds": time.monotonic() - start}
        save_json(output / f"validation-{epoch}.json", report)
        emit(output / "epochs.jsonl", row)
        improved = eligible and (selected is None or refinement_rank(summary) > refinement_rank(selected["summary"]))
        if improved or diagnostic is None or refinement_rank(summary) > refinement_rank(diagnostic["summary"]):
            if improved:
                selected = row
            if diagnostic is None or refinement_rank(summary) > refinement_rank(diagnostic["summary"]):
                diagnostic = row
            atomic_torch_save(output / f"epoch-{epoch}.pt",
                              {"configuration_sha256": config_hash, "epoch": epoch, "eligible": eligible,
                               "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}})
        stale = 0 if improved else stale + 1
        if stale >= PATIENCE:
            break
    result = {"selected": selected, "best_diagnostic": diagnostic, "arm": config["arm"], "seed": config["seed"],
              "configuration_sha256": config_hash, "independent_quality_acceptance": False}
    result["diagnostic_sha256"] = file_hash(output / f"epoch-{diagnostic['epoch']}.pt")
    if selected:
        result["checkpoint_sha256"] = file_hash(output / f"epoch-{selected['epoch']}.pt")
    save_json(output / "result.json", result)
    return result


def refine_generation(sources: GenerationSources, output: Path, *, device: str, epochs=12, epoch_samples=2048):
    """Run fixed-budget matched arms, then replicate only the development winner."""
    if not 1 <= epochs <= 12 or epoch_samples < 1:
        raise ValueError("Expected 1–12 epochs and a positive sampling budget.")
    sources.protect(output)
    model, training, dev, decoder, split, audit, parity = load_generation_inputs(sources)
    output.mkdir(parents=True)
    save_json(output / "lineage.json", audit)
    save_json(output / "parity.json", parity)
    lineage_hash = file_hash(output / "lineage.json")
    snapshot = output / "source-snapshot"
    snapshot.mkdir()
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    configuration = {"schema_version": 1, "lineage_sha256": lineage_hash, "source_sha256": source_hash(),
                     "device": device, "torch_version": str(torch.__version__), "learning_rate": LEARNING_RATE,
                     "batch_size": BATCH_SIZE, "epochs": epochs, "epoch_samples": epoch_samples, "patience": PATIENCE,
                     "replay_fraction": REPLAY_FRACTION, "encoder_frozen": True, "local_frozen": True,
                     "snap_frozen": True, "validation": split["validation"], "slots": model.slots}
    save_json(output / "configuration.json", configuration)
    sessions = [_session(sources.deployed / filename, model.slots) for filename in ("model.onnx", "snap-model.onnx")]
    baseline, snap = ([(rec, _predict_ort(session, rec, training.frontend, model.slots)) for rec in dev]
                      for session in sessions)
    reference = generation_snap_report(baseline, snap, decoder)
    save_json(output / "baseline.json", reference)
    emit(output / "events.jsonl", {"event": "A0", "summary": refinement_summary(reference)})
    model.to(device)
    mining = _mine(model, training, device)
    runs = []

    def train(arm, seed):
        recording_ids = split["train_base" if arm == "B1" else "train_extended"]
        config = {**configuration, "arm": arm, "seed": seed, "objective": ARMS[arm], "recordings": recording_ids}
        emit(output / "events.jsonl", {"event": "start", "arm": arm, "seed": seed, "recordings": len(recording_ids)})
        result = _train_arm(model, training, dev, decoder, baseline, reference, snap, split["train_base"],
                            mining, config, output / f"{arm}-{seed}")
        runs.append(result)
        save_json(output / "runs.json", runs)
        return result

    for arm in ARMS:
        train(arm, 17)
    winners = [run for run in runs if run["selected"]]
    winner = max(winners, key=lambda x: refinement_rank(x["selected"]["summary"]), default=None)
    stable = False
    if winner:
        replicas = [train(winner["arm"], seed) for seed in (29, 43)]
        stable = all(row["selected"] for row in replicas)
    result = {"status": "development_passed" if stable else "parent_retained",
              "winner": winner, "replicated": stable, "runs": runs, "independent_quality_acceptance": False}
    save_json(output / "summary.json", result)
    return result
