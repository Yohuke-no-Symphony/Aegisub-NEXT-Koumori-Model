"""Resumable refinement with reviewed training replay and guarded validation selection."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import TimingDataset
from .evaluate import evaluate_recordings
from .export import export_package, file_hash
from .frontend import save_json
from .initialization import load_initial_weights
from .model import (
    CONFIDENT_TEACHER_SENTENCE_OBJECTIVE,
    HARD_EXAMPLE_FRACTION,
    REFINEMENT_LOSS_OBJECTIVES,
    SENTENCE_EDGE_OBJECTIVE,
    TEACHER_LOSS_OBJECTIVES,
    TEACHER_NEGATIVE_MAXIMUM,
    ExportModel,
    TimingModel,
)
from .packages import validate_version
from .refinement_calibration import GENERATION_GRID, calibrate_generation
from .replay import replay_sampling
from .selection import REFINEMENT_GUARDS, refinement_is_eligible, refinement_rank, refinement_summary
from .train import atomic_torch_save, emit, run_epoch, set_seed, source_hash


def verify_parent_inference(model: TimingModel, package: Path, identity: dict, real_window: np.ndarray) -> dict:
    payload = (package / identity["modelFile"]).read_bytes()
    if hashlib.sha256(payload).hexdigest() != identity["modelSha256"]:
        raise ValueError("Parent model changed before inference verification.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1729)
    windows = {"zero": np.zeros((1, 82, 2048), dtype=np.float32),
               "random": rng.normal(0, 1, (1, 82, 2048)).astype(np.float32),
               "real_training": real_window[None].astype(np.float32)}
    wrapper = ExportModel(model.cpu().eval())
    errors = {}
    with torch.inference_mode():
        for name, window in windows.items():
            reference = session.run(None, {session.get_inputs()[0].name: window})[0]
            restored = wrapper(torch.from_numpy(window)).numpy()
            if reference.shape != restored.shape or not np.isfinite(reference).all() or not np.allclose(
                    reference, restored, atol=1e-5, rtol=1e-4):
                raise ValueError(f"Restored model does not match the parent ONNX graph on {name} input.")
            errors[name] = float(np.max(np.abs(reference - restored)))
    return {"absolute_tolerance": 1e-5, "relative_tolerance": 1e-4, "maximum_absolute_errors": errors}


def refine(prepared: Path, initial_package: Path, output: Path, *, version: str, epochs: int = 8,
           patience: int = 4, batch_size: int = 8, epoch_samples: int = 2048,
           learning_rate: float = 1e-4, seed: int = 17, device: str = "mps",
           objective: str = CONFIDENT_TEACHER_SENTENCE_OBJECTIVE, hard_weight: float = 1.0,
           teacher_weight: float = 1.0, replay_manifest: Path | None = None, replay_fraction: float = 0.0,
           calibrate_decoder: bool = False) -> dict:
    validate_version(version)
    if (epochs < 1 or patience < 1 or batch_size < 1 or epoch_samples < 0
            or not math.isfinite(learning_rate) or learning_rate <= 0 or objective not in REFINEMENT_LOSS_OBJECTIVES
            or not math.isfinite(hard_weight) or hard_weight < 0
            or not math.isfinite(teacher_weight) or teacher_weight < 0):
        raise ValueError("Invalid refinement training parameters.")
    prepared, initial_package, output = prepared.resolve(), initial_package.resolve(), output.resolve()
    if (output == initial_package or output.is_relative_to(initial_package) or initial_package.is_relative_to(output)
            or output == prepared or output.is_relative_to(prepared) or prepared.is_relative_to(output)):
        raise ValueError("Refinement output must be separate from the parent package and prepared corpus.")
    if (output / "evaluation-freeze.json").exists() or (output / "frozen-test.json").exists():
        raise ValueError("A frozen training run cannot be refined in place.")
    corpus = json.loads((prepared / "corpus.json").read_text())
    recordings = [record for record in corpus["recordings"] if record["split"] in ("train", "validation")]
    validation_records = [record for record in recordings if record["split"] == "validation"]
    frontend = json.loads((prepared / "frontend.json").read_text())
    slots = max(3, max((record["capacity"] for record in recordings), default=0))
    set_seed(seed)
    model = TimingModel(slots)
    initial_state, identity = load_initial_weights(initial_package, model,
                                                   file_hash(prepared / "corpus.json"), file_hash(prepared / "frontend.json"))
    model.load_state_dict(initial_state, strict=True)
    training = TimingDataset(recordings, frontend, slots, "train")
    validation = TimingDataset(recordings, frontend, slots, "validation")
    if not training or not validation:
        raise ValueError("Refinement requires training and validation windows.")
    parity = verify_parent_inference(model, initial_package, identity, training[0][0])
    decoder = identity["decoder"]
    domains = Counter(training.domains)
    if "speech" in domains and "singing" in domains:
        mean_count = (domains["speech"] + domains["singing"]) / 2
        training.weights = [weight * mean_count / domains[domain] if domain in ("speech", "singing") else weight
                            for weight, domain in zip(training.weights, training.domains)]
    training.weights, replay_identity = replay_sampling(training, corpus["recordings"], replay_manifest,
                                                       file_hash(prepared / "corpus.json"), replay_fraction)
    configuration = {"schema_version": 2, "model_version": version, "mode": "guarded_model_refinement",
                     "initialization": identity, "corpus_sha256": file_hash(prepared / "corpus.json"),
                     "frontend_sha256": file_hash(prepared / "frontend.json"), "source_code_sha256": source_hash(),
                     "torch_version": torch.__version__, "loss_objective": objective,
                     "hard_example_fraction": HARD_EXAMPLE_FRACTION,
                     "hard_example_weight": 1.0 if objective == SENTENCE_EDGE_OBJECTIVE else hard_weight,
                     "teacher_weight": teacher_weight if objective in TEACHER_LOSS_OBJECTIVES else 0.0,
                     "teacher_negative_maximum": TEACHER_NEGATIVE_MAXIMUM
                     if objective == CONFIDENT_TEACHER_SENTENCE_OBJECTIVE else None,
                     "teacher_trust_policy": {"positive_target_minimum": 0.5, "positive_probability_minimum": 0.5,
                                              "negative_target_exact": 0.0, "soft_shoulders_anchored": False}
                     if objective == CONFIDENT_TEACHER_SENTENCE_OBJECTIVE else None,
                     "decoder_policy": "validation_generation_grid_fixed_snap" if calibrate_decoder else "inherit_unchanged",
                     "generation_grid": GENERATION_GRID if calibrate_decoder else None,
                     "replay": replay_identity,
                     "validation_guards": list(REFINEMENT_GUARDS), "seed": seed, "slots": slots, "device": device,
                     "epochs": epochs, "patience": patience, "batch_size": batch_size,
                     "epoch_samples": epoch_samples or len(training), "learning_rate": learning_rate,
                     "weight_decay": 1e-4, "training_windows": len(training), "validation_windows": len(validation),
                     "sampler": "reviewed_replay_mixture_with_domain_and_overlap_weights" if replay_identity else
                     "replacement_domain_balanced_overlap_weight_2", "domain_window_counts": dict(domains)}
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / "configuration.json"
    if configuration_path.exists() and json.loads(configuration_path.read_text()) != configuration:
        raise ValueError("Refinement run identity changed; use a new version/run directory.")
    save_json(configuration_path, configuration)
    save_json(output / "initialization-parity.json", parity)
    model.to(device)
    teacher = None
    if objective in TEACHER_LOSS_OBJECTIVES:
        teacher = copy.deepcopy(model)
        teacher.eval().requires_grad_(False)
    loss_options = {"teacher": teacher, "hard_weight": hard_weight, "teacher_weight": teacher_weight}
    sampler = WeightedRandomSampler(training.weights, configuration["epoch_samples"], replacement=True)
    training_loader = DataLoader(training, batch_size=batch_size, sampler=sampler, num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    checkpoint_path = output / "last.pt"
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["configuration_sha256"] != file_hash(configuration_path):
            raise ValueError("Refinement checkpoint identity differs from its configuration.")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.to(device)
        baseline = checkpoint["baseline"]
        best = checkpoint["best_summary"]
        best_state = checkpoint["best_model"]
        best_epoch = checkpoint["best_epoch"]
        best_loss = checkpoint["best_loss"]
        best_decoder = checkpoint["best_decoder"]
        start_epoch, stale = checkpoint["epoch"] + 1, checkpoint["stale"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device == "mps":
            torch.mps.set_rng_state(checkpoint["mps_rng"])
        atomic_torch_save(output / "best.pt", best_state)
        save_json(output / "selected-decoder.json", best_decoder)
    else:
        baseline_report = evaluate_recordings(model, validation_records, frontend, decoder, device)
        save_json(output / "parent-validation.json", baseline_report)
        baseline = best = refinement_summary(baseline_report)
        best_state = {key: value.clone() for key, value in initial_state.items()}
        best_decoder = copy.deepcopy(decoder)
        best_epoch, start_epoch, stale = 0, 0, 0
        best_loss = run_epoch(model, validation_loader, device, objective=objective, **loss_options)
        atomic_torch_save(output / "best.pt", best_state)
        save_json(output / "selected-validation.json", baseline_report)
        save_json(output / "selected-decoder.json", best_decoder)
        emit(output / "epochs.jsonl", {"event": "parent_baseline", "summary": baseline, "loss": best_loss})
    for epoch in range(start_epoch, epochs):
        if stale >= patience:
            break
        started = time.monotonic()
        training_loss = run_epoch(model, training_loader, device, optimizer, objective, **loss_options)
        validation_loss = run_epoch(model, validation_loader, device, objective=objective, **loss_options)
        if calibrate_decoder:
            candidate_decoder, report, audit = calibrate_generation(model, validation_records, frontend,
                                                                    decoder, device, baseline)
            save_json(output / "calibration" / f"epoch-{epoch + 1}.json", audit)
        else:
            candidate_decoder = decoder
            report = evaluate_recordings(model, validation_records, frontend, decoder, device)
        summary = refinement_summary(report)
        eligible = refinement_is_eligible(summary, baseline)
        improved = eligible and refinement_rank(summary) > refinement_rank(best)
        current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if improved:
            best_state, best_epoch, best, best_loss = current_state, epoch + 1, summary, validation_loss
            best_decoder = copy.deepcopy(candidate_decoder)
            atomic_torch_save(output / "best.pt", best_state)
            save_json(output / "selected-validation.json", report)
            save_json(output / "selected-decoder.json", best_decoder)
        stale = 0 if improved else stale + 1
        checkpoint = {"configuration_sha256": file_hash(configuration_path), "model": current_state,
                      "best_model": best_state, "best_epoch": best_epoch, "best_summary": best, "best_loss": best_loss,
                      "best_decoder": best_decoder,
                      "optimizer": optimizer.state_dict(), "epoch": epoch, "stale": stale,
                      "baseline": baseline, "torch_rng": torch.get_rng_state()}
        if device == "mps":
            checkpoint["mps_rng"] = torch.mps.get_rng_state()
        atomic_torch_save(checkpoint_path, checkpoint)
        emit(output / "epochs.jsonl", {"event": "refinement_epoch", "epoch": epoch + 1,
                                       "train_loss": training_loss, "validation_loss": validation_loss,
                                       "eligible": eligible, "selected": improved, "summary": summary,
                                       "best_epoch": best_epoch, "stale": stale, "seconds": time.monotonic() - started})
    result = {"status": "validation_improved" if best_epoch else "parent_retained", "model_version": version,
              "selected_epoch": best_epoch, "baseline": baseline, "selected": best,
              "decoder_recalibrated": any(best_decoder["profiles"]["default"][key] != decoder["profiles"]["default"][key]
                                           for key in GENERATION_GRID) if best_epoch and calibrate_decoder else False,
              "independent_quality_acceptance": False}
    if best_epoch:
        model.load_state_dict(best_state, strict=True)
        training_identity = {**configuration, "purpose": "validation_only_model_refinement", "trained": True,
                             "selectedEpoch": best_epoch, "weightsRetrained": True,
                             "qualityAcceptance": {"status": "not_met", "reason": "validation_only_refinement"}}
        export_package(model, frontend, best_decoder, output / "package", f"koumori-tcn-{version}-s{seed}-sentence-refined",
                       training_identity, model_version=version)
        result["package"] = str(output / "package")
    save_json(output / "refinement-summary.json", result)
    return result
