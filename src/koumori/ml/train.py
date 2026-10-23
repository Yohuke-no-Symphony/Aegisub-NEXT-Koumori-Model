"""Resumable three-seed training; selection uses validation, never frozen test."""

from __future__ import annotations

import hashlib
import json
import random
import time
from itertools import product
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .baseline import evaluate_energy_baseline
from .calibration import select_snap_threshold
from .dataset import TimingDataset
from .decoder import decode, make_decoder
from .domains import evaluation_views, known_intervals, view_protocol
from .evaluate import evaluate_recordings, interval_metrics, predict_recording, snap_metrics
from .export import export_package, file_hash
from .frontend import save_json
from .model import HARD_EXAMPLE_WEIGHT, LOSS_OBJECTIVE, LOSS_OBJECTIVES, TimingModel, pit_loss
from .packages import validate_version
from .quality import assess_quality


def emit(path: Path, value: dict) -> None:
    line = json.dumps(value, ensure_ascii=False)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def source_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def atomic_torch_save(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".partial.pt")
    torch.save(value, temporary)
    temporary.replace(path)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def run_epoch(model, loader, device, optimizer=None, objective: str = LOSS_OBJECTIVE,
              *, teacher=None, hard_weight: float | None = None, teacher_weight: float = 1.0) -> float:
    model.train(optimizer is not None)
    total, count = 0.0, 0
    last_progress = time.monotonic()
    for batch_index, (inputs, targets, mask) in enumerate(loader):
        inputs, targets, mask = inputs.to(device), targets.to(device), mask.to(device)
        with torch.no_grad():
            teacher_logits = teacher(inputs) if teacher is not None else None
        with torch.set_grad_enabled(optimizer is not None):
            if teacher is None and hard_weight is None:
                loss = pit_loss(model(inputs), targets, mask, objective)
            else:
                loss = pit_loss(model(inputs), targets, mask, objective, teacher_logits=teacher_logits,
                                hard_weight=hard_weight if hard_weight is not None else HARD_EXAMPLE_WEIGHT,
                                teacher_weight=teacher_weight)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss.")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += float(loss.detach().cpu()) * len(inputs)
        count += len(inputs)
        if time.monotonic() - last_progress >= 30:
            print(json.dumps({"event": "batch_progress", "mode": "train" if optimizer else "validation",
                              "batch": batch_index + 1, "total_batches": len(loader),
                              "running_loss": total / count}), flush=True)
            last_progress = time.monotonic()
    return total / max(count, 1)


def real_overfit(recordings: list[dict], frontend: dict, slots: int, device: str,
                 output: Path, steps: int = 100, objective: str = LOSS_OBJECTIVE) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    set_seed(1729)
    dataset = TimingDataset(recordings, frontend, slots, "train")
    eligible = [index for index, (recording_index, begin) in enumerate(dataset.windows)
                if any(segment["end"] > begin * 0.01 and segment["start"] < (begin + 1024) * 0.01
                       for segment in dataset.recordings[recording_index]["segments"])]
    if not eligible:
        raise ValueError("Real-data overfit requires labeled training windows.")
    selected = [eligible[len(eligible) * part // min(4, len(eligible))] for part in range(min(4, len(eligible)))]
    items = [dataset[index] for index in selected]
    batch = [torch.from_numpy(np.stack([item[column] for item in items])).to(device) for column in range(3)]
    model = TimingModel(slots).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    initial = float(pit_loss(model(batch[0]), batch[1], batch[2], objective).detach().cpu())
    started = time.monotonic()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = pit_loss(model(batch[0]), batch[1], batch[2], objective)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 10 == 0:
            emit(output / "overfit.jsonl", {"step": step + 1, "loss": float(loss.detach().cpu()),
                                           "seconds": time.monotonic() - started})
    model.eval()
    final = float(pit_loss(model(batch[0]), batch[1], batch[2], objective).detach().cpu())
    result = {"initial_loss": initial, "final_loss": final, "ratio": final / initial,
              "steps": steps, "seconds": time.monotonic() - started, "selected_windows": selected,
              "real_data": True, "loss_objective": objective, "passed": final < initial * 0.7}
    save_json(output / "overfit.json", result)
    if not result["passed"]:
        raise ValueError(f"Real overfit did not clear the 30% loss reduction gate: {result}")
    return result


def calibrate(model, recordings, frontend, device, paired_choices: tuple[bool, ...] = (True,)) -> tuple[dict, dict]:
    validation = [item for item in recordings if item["split"] in ("validation", "val", "dev")]
    outputs = [(item, predict_recording(model, item, frontend, device)) for item in validation]
    training_durations = [segment["end"] - segment["start"] for item in recordings if item["split"] == "train"
                          for segment in item["segments"]]
    continuation_span = min(10000, int(np.ceil(max(training_durations, default=0) * 100 - 1e-9)))
    continuation_choices = (0, 20) if continuation_span > 20 else (0,)
    best_score = {profile: (-1.0, -1.0) for profile in make_decoder()["profiles"]}
    best = make_decoder()
    for coverage in (0.3, 0.5, 0.7):
        for boundary, paired, minimum, gap, continuation in product(
                (0.1, 0.25, 0.5, 0.75), paired_choices, (10, 15), (0, 3, 5), continuation_choices):
            candidate = make_decoder()
            for profile in candidate["profiles"].values():
                profile.update(coverageThreshold=coverage, startThreshold=boundary, endThreshold=boundary,
                               requirePairedInternalBoundary=paired, minDurationFrames=minimum,
                               maxCoverageGapFrames=gap)
                if continuation:
                    profile.update(maxContinuationGapFrames=continuation, maxContinuationSpanFrames=continuation_span,
                                   internalStartThreshold=0.55, internalEndThreshold=0.55)
            if continuation:
                candidate["algorithm"] = "coverage-boundary-slots-v2"
            metrics = []
            for recording, probabilities in outputs:
                predicted = decode(probabilities, candidate, recording["duration_seconds"])
                for domain, (references, predictions) in evaluation_views(recording, predicted).items():
                    if domain in ("speech", "singing") and references:
                        metrics.append((domain, interval_metrics(references, predictions)))
            for profile in best["profiles"]:
                selected = [item_metrics for domain, item_metrics in metrics if profile == "default" or domain == profile]
                if not selected:
                    continue
                if profile == "default":
                    domain_scores = [(np.mean([m["f1_50ms"] for domain, m in metrics if domain == name]),
                                      np.mean([m["mean_iou"] for domain, m in metrics if domain == name]))
                                     for name in ("speech", "singing") if any(domain == name for domain, _ in metrics)]
                    score = tuple(float(value) for value in np.mean(domain_scores, axis=0))
                else:
                    score = (float(np.mean([m["f1_50ms"] for m in selected])),
                             float(np.mean([m["mean_iou"] for m in selected])))
                if score > best_score[profile]:
                    best["profiles"][profile] = candidate["profiles"][profile]
                    best_score[profile] = score
    for profile in ("speech", "singing"):
        if best_score[profile][0] < 0:
            best["profiles"][profile] = dict(best["profiles"]["default"])
    if any(profile.get("maxContinuationGapFrames", 0) for profile in best["profiles"].values()):
        best["algorithm"] = "coverage-boundary-slots-v2"
    snap_calibration = {}
    for profile in best["profiles"]:
        subset = []
        for recording, probabilities in outputs:
            references = known_intervals(recording, recording["segments"]) if profile == "default" else evaluation_views(recording, [])[profile][0]
            if references:
                subset.append((recording, probabilities, references))
        if not subset:
            best["profiles"][profile] = dict(best["profiles"]["default"])
            snap_calibration[profile] = {"source": "default_no_domain_validation_recordings"}
            continue
        for edge in ("start", "end"):
            field = "snap" + edge.title() + "Threshold"
            observations = []
            for threshold in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                best["profiles"][profile][field] = threshold
                total = {"eligible": 0, "accepted": 0, "correct": 0, "worsened": 0,
                         "unique_reference_edges": 0, "accepted_unique_reference_edges": 0}
                groups = set()
                domain_totals = {domain: {"eligible": 0, "accepted": 0, "correct": 0}
                                 for domain in ("speech", "singing")} if profile == "default" else {}
                for recording, probabilities, references in subset:
                    measured = snap_metrics(references, probabilities, best,
                                            recording["known_ranges"], profile)["acceptance"][edge]
                    for key in total:
                        total[key] += measured[key]
                    if measured["unique_reference_edges"]:
                        groups.add(recording["source_group_id"])
                    if profile == "default":
                        for domain, domain_total in domain_totals.items():
                            gold = evaluation_views(recording, [])[domain][0]
                            observation = snap_metrics(gold, probabilities, best, recording["known_ranges"], profile)["acceptance"][edge]
                            for key in domain_total:
                                domain_total[key] += observation[key]
                observations.append({**total, "threshold": threshold, "source_group_count": len(groups),
                                     "domains": domain_totals})
            chosen_result = select_snap_threshold(observations)
            best["profiles"][profile][field] = chosen_result["threshold"]
            snap_calibration[f"{profile}.{edge}"] = chosen_result
    return best, {"macro_f1_50ms": best_score["default"][0], "macro_iou": best_score["default"][1],
                  "profile_scores": best_score, "candidate_count": 72 * len(paired_choices) * len(continuation_choices), "split": "validation",
                  "generation_grid": {"minimum_frames": [10, 15], "maximum_gap_frames": [0, 3, 5],
                                      "paired_internal_boundary": list(paired_choices),
                                      "continuation_gap_frames": list(continuation_choices),
                                      "continuation_span_frames_from_train": continuation_span,
                                      "continuation_internal_threshold": 0.55,
                                      "fragment_continuation_calibrated": False},
                  "snap_calibration": snap_calibration, "domain_protocol": view_protocol(),
                  "default_selection": "macro_of_speech_and_singing_recording_means",
                  "specialized_profiles_deployment": "diagnostic_only_default_is_deployed"}


def train(prepared: Path, output: Path, seeds: list[int], epochs: int, patience: int,
          batch_size: int, device: str, epoch_samples: int = 0, objective: str = LOSS_OBJECTIVE,
          *, version: str | None = None) -> dict:
    if (output / "evaluation-freeze.json").exists():
        raise ValueError("This run already has an immutable final evaluation; use a new run for subsequent experiments.")
    if objective not in LOSS_OBJECTIVES:
        raise ValueError(f"Unsupported training loss objective: {objective}")
    if version is not None:
        validate_version(version)
    output.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((prepared / "corpus.json").read_text())
    recordings = [item for item in corpus["recordings"] if item["split"] in ("train", "validation", "val", "dev")]
    frontend = json.loads((prepared / "frontend.json").read_text())
    slots = max(3, max(item["capacity"] for item in recordings))
    if slots > 6:
        raise ValueError("Capacity greater than six requires revisiting PIT rather than truncating labels.")
    for item in recordings:
        if item["split"] in ("val", "dev"):
            item["split"] = "validation"
    training = TimingDataset(recordings, frontend, slots, "train")
    validation = TimingDataset(recordings, frontend, slots, "validation")
    if not training or not validation:
        raise ValueError("Training and validation partitions both require supervised windows.")
    domain_counts = {}
    window_domains = training.domains
    for domain in window_domains:
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
    if "speech" in domain_counts and "singing" in domain_counts:
        mean_count = (domain_counts["speech"] + domain_counts["singing"]) / 2
        training.weights = [weight * mean_count / domain_counts[domain] if domain in ("speech", "singing") else weight
                            for weight, domain in zip(training.weights, window_domains)]
    corpus_hash = file_hash(prepared / "corpus.json")
    configuration = {"corpus_sha256": corpus_hash, "frontend_sha256": file_hash(prepared / "frontend.json"),
                     "model_version": version, "slots": slots, "seeds": seeds, "max_epochs": epochs,
                     "early_stop_patience": patience, "batch_size": batch_size, "device": device,
                     "epoch_samples": epoch_samples or len(training), "training_windows": len(training),
                     "validation_windows": len(validation), "sampler": "replacement_domain_balanced_overlap_weight_2",
                     "domain_window_counts": domain_counts,
                     "learning_rate": 0.001, "weight_decay": 0.0001,
                     "loss_objective": objective,
                     "source_code_sha256": source_hash(), "torch_version": torch.__version__,
                     "selection": "validation_default_profile_macro_domain_segment_f1_50ms_then_iou",
                     "domain_protocol": view_protocol()}
    configuration_path = output / "configuration.json"
    invocation_log = output / "invocations.jsonl"
    if configuration_path.exists():
        previous_configuration = json.loads(configuration_path.read_text())
        differences = [key for key, value in configuration.items() if previous_configuration.get(key) != value]
        if differences:
            raise ValueError(f"Training run identity changed: {', '.join(differences)}; use a new version/run directory.")
    for seed in seeds:
        checkpoint_path = output / f"seed-{seed}" / "last.pt"
        if not checkpoint_path.exists():
            continue
        if not configuration_path.exists():
            raise ValueError("A checkpoint without its training configuration cannot be resumed.")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("loss_objective", LOSS_OBJECTIVE) != objective:
            raise ValueError("Resume loss objective differs from the checkpoint; use a new training run.")
        for key in ("corpus_sha256", "frontend_sha256", "model_version", "slots", "source_code_sha256"):
            if checkpoint.get(key) != configuration[key]:
                raise ValueError(f"Resume {key} differs from the checkpoint; use a new training run.")
        if "best_model" not in checkpoint or "best_epoch" not in checkpoint:
            raise ValueError("Checkpoint lacks recoverable best weights; use a new training run.")
    if configuration_path.exists() and not invocation_log.exists():
        emit(invocation_log, {"event": "previous_invocation", "configuration": json.loads(configuration_path.read_text())})
    emit(invocation_log, {"event": "training_invocation", "unix_seconds": time.time(), "configuration": configuration})
    save_json(configuration_path, configuration)
    summaries = []
    for seed in seeds:
        seed_dir = output / f"seed-{seed}"
        seed_dir.mkdir(exist_ok=True)
        log = seed_dir / "epochs.jsonl"
        set_seed(seed)
        model = TimingModel(slots).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        best_loss, start_epoch, stale = float("inf"), 0, 0
        best_state, best_epoch = None, -1
        last = seed_dir / "last.pt"
        if last.exists():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            if checkpoint["corpus_sha256"] != corpus_hash:
                raise ValueError("Resume corpus differs from the checkpoint.")
            if checkpoint.get("loss_objective", LOSS_OBJECTIVE) != objective:
                raise ValueError("Resume loss objective differs from the checkpoint; use a new training run.")
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            for state in optimizer.state.values():
                for key, value in state.items():
                    if torch.is_tensor(value) and key != "step":
                        state[key] = value.to(device)
            start_epoch, best_loss, stale = checkpoint["epoch"] + 1, checkpoint["best_loss"], checkpoint["stale"]
            best_state, best_epoch = checkpoint["best_model"], checkpoint["best_epoch"]
            atomic_torch_save(seed_dir / "best.pt", best_state)
            torch.set_rng_state(checkpoint["torch_rng"])
            if device == "mps" and "mps_rng" in checkpoint:
                torch.mps.set_rng_state(checkpoint["mps_rng"])
        sampler = WeightedRandomSampler(training.weights, epoch_samples or len(training), replacement=True)
        training_loader = DataLoader(training, batch_size=batch_size, sampler=sampler, num_workers=0)
        validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
        for epoch in range(start_epoch, epochs):
            if stale >= patience:
                break
            started = time.monotonic()
            training_loss = run_epoch(model, training_loader, device, optimizer, objective)
            validation_loss = run_epoch(model, validation_loader, device, objective=objective)
            improved = validation_loss < best_loss - 1e-5
            stale = 0 if improved else stale + 1
            current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if improved:
                best_loss = validation_loss
                best_state, best_epoch = current_state, epoch
            checkpoint = {"model": current_state, "best_model": best_state, "best_epoch": best_epoch,
                          "optimizer": optimizer.state_dict(), "epoch": epoch, "best_loss": best_loss,
                          "stale": stale, "corpus_sha256": corpus_hash, "loss_objective": objective,
                          "torch_rng": torch.get_rng_state()}
            checkpoint.update({key: configuration[key] for key in
                               ("frontend_sha256", "model_version", "slots", "source_code_sha256")})
            if device == "mps":
                checkpoint["mps_rng"] = torch.mps.get_rng_state()
            atomic_torch_save(last, checkpoint)
            if improved:
                atomic_torch_save(seed_dir / "best.pt", best_state)
            emit(log, {"seed": seed, "epoch": epoch + 1, "train_loss": training_loss,
                       "validation_loss": validation_loss, "best_validation_loss": best_loss,
                       "stale_epochs": stale, "seconds": time.monotonic() - started})
        model.load_state_dict(torch.load(seed_dir / "best.pt", map_location=device, weights_only=True))
        decoder, calibration = calibrate(model, recordings, frontend, device)
        save_json(seed_dir / "decoder.json", decoder)
        save_json(seed_dir / "validation-calibration.json", calibration)
        completed = torch.load(last, map_location="cpu", weights_only=False)
        summary = {"seed": seed, "best_validation_loss": best_loss,
                   "epochs_completed": completed["epoch"] + 1, "early_stopped": stale >= patience,
                   **calibration}
        summaries.append(summary)
        save_json(output / "seed-summary.json", {"seeds": summaries})
    selected = max(summaries, key=lambda item: (item["macro_f1_50ms"], item["macro_iou"]))
    selected_dir = output / f"seed-{selected['seed']}"
    model = TimingModel(slots).to(device)
    model.load_state_dict(torch.load(selected_dir / "best.pt", map_location=device, weights_only=True))
    decoder = json.loads((selected_dir / "decoder.json").read_text())
    save_json(output / "selected.json", {"selection_split": "validation", **selected})
    validation_report = evaluate_recordings(model, [item for item in recordings if item["split"] == "validation"],
                                            frontend, decoder, device)
    save_json(output / "validation.json", validation_report)
    return {"status": "validation_complete", "selected_seed": selected["seed"],
            "run": str(output), "final_evaluation_performed": False}


def finalize(prepared: Path, output: Path, device: str, *, version: str | None = None,
             independent_test: bool = True, evaluation_context: dict | None = None) -> dict:
    freeze_path, test_path = output / "evaluation-freeze.json", output / "frozen-test.json"
    if test_path.exists() and not freeze_path.exists():
        raise ValueError("A final test report without its evaluation freeze cannot be reused.")
    corpus = json.loads((prepared / "corpus.json").read_text())
    recordings = corpus["recordings"]
    corpus_hash = file_hash(prepared / "corpus.json")
    configuration = json.loads((output / "configuration.json").read_text())
    model_version = configuration.get("model_version")
    if version is not None and version != model_version:
        raise ValueError("Finalization model_version differs from the selected training run.")
    if configuration["corpus_sha256"] != corpus_hash:
        raise ValueError("Finalization corpus differs from the selected training run.")
    for key, current in (("frontend_sha256", file_hash(prepared / "frontend.json")),
                         ("source_code_sha256", source_hash())):
        if (model_version is not None or key in configuration) and configuration.get(key) != current:
            raise ValueError(f"Finalization {key} differs from the selected training run.")
    selected = json.loads((output / "selected.json").read_text())
    selected_dir = output / f"seed-{selected['seed']}"
    slots = configuration["slots"]
    model = TimingModel(slots).to(device)
    model.load_state_dict(torch.load(selected_dir / "best.pt", map_location=device, weights_only=True))
    frontend = json.loads((prepared / "frontend.json").read_text())
    decoder = json.loads((selected_dir / "decoder.json").read_text())
    freeze = {"corpusSha256": corpus_hash, "modelVersion": model_version,
              "modelSha256": file_hash(selected_dir / "best.pt"),
              "frontendSha256": file_hash(prepared / "frontend.json"),
              "decoderSha256": file_hash(selected_dir / "decoder.json"),
              "evaluationSourceSha256": source_hash(), "selectionSplit": "validation",
              "independentTestVerified": independent_test, "evaluationContext": evaluation_context}
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError("Frozen-test inputs or evaluation protocol changed; do not reuse this final-test run.")
    save_json(freeze_path, freeze)
    if test_path.exists():
        test = json.loads(test_path.read_text())
    else:
        test = evaluate_recordings(model, [item for item in recordings if item["split"] == "test"],
                                   frontend, decoder, device)
        test["independent_test_verified"] = independent_test
        test["evaluation_context"] = evaluation_context
        save_json(test_path, test)
    quality = assess_quality(test)
    save_json(output / "quality-acceptance.json", quality)
    manifest_path = output / "package" / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        metadata = manifest.get("training", {})
        if (manifest.get("modelVersion") != model_version or metadata.get("corpus_sha256") != corpus_hash
                or metadata.get("selectedSeed") != selected["seed"] or metadata.get("qualityAcceptance") != quality
                or manifest.get("frontendSha256") != file_hash(prepared / "frontend.json")
                or manifest.get("decoderSha256") != file_hash(selected_dir / "decoder.json")):
            raise ValueError("Existing final package identity changed; do not overwrite a model version.")
        for kind, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json")):
            if manifest.get(kind + "File") != filename or file_hash(manifest_path.parent / filename) != manifest[kind + "Sha256"]:
                raise ValueError(f"Existing final package {kind} failed hash validation.")
        return manifest
    if not (output / "energy-baseline-test.json").exists():
        save_json(output / "energy-baseline-test.json", evaluate_energy_baseline(recordings))
    training = TimingDataset(recordings, frontend, slots, "train")
    example, _, _ = training[0]
    identity = model_version or "v1"
    manifest = export_package(model, frontend, decoder, output / "package",
                              f"koumori-tcn-{identity}-{corpus_hash[:8]}-s{selected['seed']}",
                              {"purpose": "trained_candidate", "trained": True, **configuration,
                               "selectedSeed": selected["seed"], "frozenTest": test,
                               "evaluationContext": evaluation_context,
                               "qualityAcceptance": quality}, inputs=example[None], model_version=model_version)
    return manifest


def export_validation_candidate(prepared: Path, output: Path, device: str) -> dict:
    configuration = json.loads((output / "configuration.json").read_text())
    if file_hash(prepared / "corpus.json") != configuration["corpus_sha256"]:
        raise ValueError("Candidate corpus differs from the selected training run.")
    selected = json.loads((output / "selected.json").read_text())
    selected_dir = output / f"seed-{selected['seed']}"
    model = TimingModel(configuration["slots"]).to(device)
    model.load_state_dict(torch.load(selected_dir / "best.pt", map_location=device, weights_only=True))
    frontend = json.loads((prepared / "frontend.json").read_text())
    decoder = json.loads((selected_dir / "decoder.json").read_text())
    report = json.loads((output / "validation.json").read_text())
    validation_quality = assess_quality(report)
    save_json(output / "validation-quality.json", validation_quality)
    quality = {**validation_quality, "status": "not_met", "evaluatedSplit": "validation",
               "validationTargetsMet": validation_quality["status"] == "passed",
               "reason": "validation_only_requires_new_independent_acceptance_for_release"}
    save_json(output / "quality-acceptance.json", quality)
    corpus = json.loads((prepared / "corpus.json").read_text())
    training = TimingDataset(corpus["recordings"], frontend, configuration["slots"], "train")
    example, _, _ = training[0]
    model_version = configuration.get("model_version")
    identity = model_version or "v2"
    return export_package(model, frontend, decoder, output / "package",
                          f"koumori-tcn-{identity}-{configuration['corpus_sha256'][:8]}-s{selected['seed']}",
                          {"purpose": "validation_only_candidate", "trained": True, **configuration,
                           "selectedSeed": selected["seed"], "selectionSplit": "validation",
                           "parentCheckpointSha256": file_hash(selected_dir / "best.pt"),
                           "snapCalibration": selected["snap_calibration"],
                           "validationQuality": validation_quality, "qualityAcceptance": quality}, inputs=example[None],
                          model_version=model_version)
