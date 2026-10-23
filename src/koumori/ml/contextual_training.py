"""Auditable frozen-encoder fusion training, guarded selection and resumable exports."""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .context_features import CONTEXT_CONTRACT, cache_identity
from .contextual_dataset import ContextualTimingDataset
from .contextual_export import export_contextual_package
from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ARCHITECTURE, ContextualExportModel, ContextualTimingModel
from .contextual_snap import SNAP_GRID, calibrate_snap_outputs
from .export import file_hash
from .feedback import feedback_report, load_feedback_spec
from .frontend import context_window, normalize, save_json
from .initialization import load_initial_weights
from .model import LOSS_OBJECTIVES, REGULARIZED_SENTENCE_OBJECTIVE, pit_loss
from .packages import validate_version
from .refine import verify_parent_inference
from .refinement_calibration import GENERATION_GRID, calibrate_generation_outputs, generation_report
from .replay import replay_sampling
from .selection import REFINEMENT_GUARDS, refinement_is_eligible, refinement_rank, refinement_summary
from .train import atomic_torch_save, emit, set_seed, source_hash


def verify_contextual_parent_inference(model: ContextualTimingModel, package: Path, identity: dict,
                                       features: np.ndarray, context: np.ndarray) -> dict:
    if file_hash(package / identity["modelFile"]) != identity["modelSha256"]:
        raise ValueError("Contextual parent changed before initialization parity verification.")
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    options.add_session_config_entry("optimization.enable_gelu_approximation", "0")
    options.add_session_config_entry("mlas.enable_gemm_fastmath_arm64_bfloat16", "0")
    session = ort.InferenceSession(str(package / identity["modelFile"]), options, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(1729)
    probes = {"zero": (np.zeros_like(features), np.zeros_like(context)),
              "random": (rng.normal(size=features.shape).astype(np.float32),
                         rng.normal(size=context.shape).astype(np.float32)),
              "real_training": (features, context)}
    wrapper = ContextualExportModel(model.cpu().eval())
    errors = {}
    with torch.inference_mode():
        for name, (local, hidden) in probes.items():
            actual = wrapper(torch.from_numpy(local[None]), torch.from_numpy(hidden[None])).numpy()
            expected = session.run(["probabilities"], {"features": local[None], "context": hidden[None]})[0]
            if (expected.shape != actual.shape or not np.isfinite(expected).all()
                    or not np.allclose(actual, expected, atol=1e-5, rtol=1e-4)):
                raise ValueError(f"Restored contextual model differs from the parent ONNX graph on {name} input.")
            errors[name] = float(np.max(np.abs(actual - expected)))
    return {"absolute_tolerance": 1e-5, "relative_tolerance": 1e-4, "maximum_absolute_errors": errors}


def load_contextual_corpus(prepared: Path, context_root: Path) -> tuple[dict, list[dict], dict, dict]:
    corpus = json.loads((prepared / "corpus.json").read_text())
    cached = json.loads((context_root / "corpus.json").read_text())
    frontend = json.loads((prepared / "frontend.json").read_text())
    if cached.get("complete") is not True or cached.get("context_contract") != CONTEXT_CONTRACT:
        raise ValueError("Context corpus must be complete and use the declared canonical context contract.")
    encoder = context_root / "encoder-package"
    expected = {"prepared_corpus_sha256": file_hash(prepared / "corpus.json"),
                "frontend_sha256": file_hash(prepared / "frontend.json"),
                "encoder_sha256": file_hash(encoder / "encoder.onnx"),
                "encoder_frontend_sha256": file_hash(encoder / "encoder-frontend.json")}
    if any(cached.get(key) != value for key, value in expected.items()):
        raise ValueError("Context corpus does not match its prepared corpus, frontend or encoder payloads.")
    originals = {record["id"]: record for record in corpus["recordings"] if record["split"] in ("train", "validation")}
    records = cached.get("recordings")
    if (not isinstance(records, list) or any(not isinstance(record, dict) or record.get("split") not in ("train", "validation")
                                            for record in records)
            or len({record["id"] for record in records}) != len(records)
            or {record["id"] for record in records} != originals.keys()):
        raise ValueError("Context corpus must cover exactly the prepared training and validation recordings.")
    for record in records:
        original = originals[record["id"]]
        if (any(record.get(key) != value for key, value in original.items())
                or any(key not in original and not key.startswith("context_") for key in record)):
            raise ValueError("Context preparation must not alter original recording metadata or labels.")
        key, identity = cache_identity(original, expected["encoder_sha256"], expected["encoder_frontend_sha256"])
        if record.get("context_cache_key") != key or record.get("context_identity") != identity:
            raise ValueError("Recording context identity does not match its audio, encoder or canonical grid.")
    groups = {}
    for record in corpus["recordings"]:
        groups.setdefault(record["source_group_id"], set()).add(record["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Source groups must remain exclusive to one split.")
    identity = {**expected, "context_corpus_sha256": file_hash(context_root / "corpus.json"),
                "context_root": str(context_root), "encoder_package": str(encoder)}
    return corpus, records, frontend, identity


def predict_contextual_recording(model: ContextualTimingModel, recording: dict, frontend: dict,
                                 device: str, batch_size: int = 8) -> np.ndarray:
    if recording["split"] not in ("train", "validation"):
        raise ValueError("Fusion training prediction requires train or validation metadata.")
    raw = np.load(recording["features_path"], mmap_mode="r", allow_pickle=False)
    contexts = np.load(recording["context_features_path"], mmap_mode="r", allow_pickle=False)
    if (raw.shape != (recording["frame_count"], 82) or raw.dtype != np.float32
            or contexts.shape != ((len(raw) + 1023) // 1024, 768, 512) or contexts.dtype != np.float32):
        raise ValueError("Incompatible local or contextual prediction cache.")
    output = np.empty((len(raw), model.slots, 3), dtype=np.float32)
    starts = list(range(0, len(raw), 1024))
    model.eval()
    with torch.inference_mode():
        for batch_start in range(0, len(starts), batch_size):
            current = starts[batch_start:batch_start + batch_size]
            windows = []
            for begin in current:
                left = max(0, begin - 512)
                right = min(len(raw), begin + 1536)
                windows.append(context_window(normalize(raw[left:right], frontend), begin - left, frontend))
            features = torch.from_numpy(np.stack(windows)).to(device)
            context = torch.from_numpy(np.stack([contexts[begin // 1024] for begin in current]).astype(np.float32)).to(device)
            probabilities = model(features, context).sigmoid().permute(0, 3, 1, 2).cpu().numpy()
            if not np.isfinite(probabilities).all():
                raise ValueError("Fusion model produced nonfinite probabilities.")
            for begin, prediction in zip(current, probabilities):
                count = min(1024, len(raw) - begin)
                output[begin:begin + count] = prediction[:count]
    return output


def run_contextual_epoch(model, loader, device, optimizer=None, *, objective=REGULARIZED_SENTENCE_OBJECTIVE,
                         hard_weight: float = 0.1) -> float:
    model.train(optimizer is not None)
    total, count = 0.0, 0
    last_progress = time.monotonic()
    for batch_index, (features, context, targets, mask) in enumerate(loader):
        features, context = features.to(device), context.to(device)
        targets, mask = targets.to(device), mask.to(device)
        with torch.set_grad_enabled(optimizer is not None):
            loss = pit_loss(model(features, context), targets, mask, objective, hard_weight=hard_weight)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite contextual training loss.")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        total += float(loss.detach().cpu()) * len(features)
        count += len(features)
        if time.monotonic() - last_progress >= 30:
            print(json.dumps({"event": "contextual_batch_progress", "mode": "train" if optimizer else "validation",
                              "batch": batch_index + 1, "total_batches": len(loader),
                              "running_loss": total / count}), flush=True)
            last_progress = time.monotonic()
    return total / max(count, 1)


def contextual_overfit(model: ContextualTimingModel, dataset: ContextualTimingDataset, device: str,
                       output: Path, *, steps: int = 100, objective: str = REGULARIZED_SENTENCE_OBJECTIVE,
                       hard_weight: float = 0.1, replay_identity: dict | None = None) -> dict:
    requested = {(item["recording_id"], item["begin_frame"]) for item in (replay_identity or {}).get("selected_windows", [])}
    selected = [index for index, (recording_index, begin) in enumerate(dataset.windows)
                if (dataset.recordings[recording_index]["id"], begin) in requested][:6]
    general = [index for index, (recording_index, begin) in enumerate(dataset.windows)
               if index not in selected and any(segment["end"] > begin * 0.01
                                                and segment["start"] < (begin + 1024) * 0.01
                                                for segment in dataset.recordings[recording_index]["segments"])]
    for part in range(min(3, len(general))):
        selected.append(general[len(general) * part // min(3, len(general))])
    selected = list(dict.fromkeys(selected))
    if not selected:
        raise ValueError("Contextual overfit requires real labeled training windows.")
    examples = [dataset[index] for index in selected]
    batch = [torch.from_numpy(np.stack([item[column] for item in examples])).to(device) for column in range(4)]
    probe = copy.deepcopy(model).to(device)
    probe.set_local_trainable(False)
    probe.eval()
    with torch.inference_mode():
        initial = float(pit_loss(probe(batch[0], batch[1]), batch[2], batch[3], objective,
                                 hard_weight=hard_weight).cpu())
    optimizer = torch.optim.AdamW([parameter for parameter in probe.parameters() if parameter.requires_grad],
                                  lr=1e-3, weight_decay=1e-4)
    started = time.monotonic()
    probe.train()
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = pit_loss(probe(batch[0], batch[1]), batch[2], batch[3], objective, hard_weight=hard_weight)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite contextual overfit loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 20 == 0:
            emit(output / "overfit.jsonl", {"step": step + 1, "loss": float(loss.detach().cpu()),
                                           "seconds": time.monotonic() - started})
    probe.eval()
    with torch.inference_mode():
        final = float(pit_loss(probe(batch[0], batch[1]), batch[2], batch[3], objective,
                               hard_weight=hard_weight).cpu())
    report = {"initial_loss": initial, "final_loss": final, "ratio": final / initial if initial else None,
              "steps": steps, "selected_windows": [{"recording_id": dataset.recordings[dataset.windows[index][0]]["id"],
                                                     "begin_frame": dataset.windows[index][1]} for index in selected],
              "real_training_data": True, "parent_acoustics_frozen": True, "encoder_frozen": True,
              "seconds": time.monotonic() - started, "passed": math.isfinite(final) and final < initial * 0.7}
    save_json(output / "overfit.json", report)
    if not report["passed"]:
        raise ValueError("Contextual real-data overfit did not clear the 30% loss-reduction gate.")
    return report


def train_contextual(prepared: Path, context_root: Path, initial_package: Path, output: Path, *, version: str,
                      epochs: int = 12, patience: int = 8, batch_size: int = 8, epoch_samples: int = 0,
                      learning_rate: float = 1e-3, local_learning_rate: float = 0.0, seed: int = 17,
                      device: str = "mps", objective: str = REGULARIZED_SENTENCE_OBJECTIVE,
                      hard_weight: float = 0.1, replay_manifest: Path | None = None, replay_fraction: float = 0.0,
                      acceptance_manifest: Path | None = None, calibrate_decoder: bool = True,
                      overfit_steps: int = 100, context_width: int = 64,
                      initial_context_package: Path | None = None, calibrate_snap: bool = False,
                      guard_actual_quality: bool = False) -> dict:
    validate_version(version)
    if (epochs < 1 or patience < 1 or batch_size < 1 or epoch_samples < 0 or overfit_steps < 1 or context_width < 1
            or objective not in LOSS_OBJECTIVES or not math.isfinite(hard_weight) or hard_weight < 0
            or not math.isfinite(learning_rate) or learning_rate <= 0
            or not math.isfinite(local_learning_rate) or local_learning_rate < 0):
        raise ValueError("Invalid contextual training parameters.")
    if guard_actual_quality and initial_context_package is None:
        raise ValueError("Actual-quality guards require an explicit contextual parent baseline.")
    prepared, context_root, initial_package, output = (path.resolve() for path in
                                                      (prepared, context_root, initial_package, output))
    for protected in (prepared, context_root, initial_package):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Contextual run output must be separate from prepared, context and parent resources.")
    if initial_context_package is not None:
        initial_context_package = initial_context_package.resolve()
        if (output == initial_context_package or output.is_relative_to(initial_context_package)
                or initial_context_package.is_relative_to(output)):
            raise ValueError("Contextual run output must be separate from its contextual parent.")
    if (output / "evaluation-freeze.json").exists() or (output / "frozen-test.json").exists():
        raise ValueError("Frozen runs cannot be reused for contextual training.")
    corpus, records, frontend, context_identity = load_contextual_corpus(prepared, context_root)
    slots = max(3, max((record["capacity"] for record in records), default=0))
    set_seed(seed)
    model = ContextualTimingModel(slots, context_width=context_width)
    initial_state, initialization = load_initial_weights(initial_package, model.local,
                                                        file_hash(prepared / "corpus.json"), file_hash(prepared / "frontend.json"))
    model.initialize_local(initial_state)
    training = ContextualTimingDataset(records, frontend, slots, "train")
    validation = ContextualTimingDataset(records, frontend, slots, "validation")
    if not training or not validation:
        raise ValueError("Contextual training requires train and validation windows.")
    local_example, context_example, _, _ = training[0]
    parity = verify_parent_inference(model.local, initial_package, initialization, local_example)
    with torch.inference_mode():
        model.eval()
        local_tensor, context_tensor = torch.from_numpy(local_example[None]), torch.from_numpy(context_example[None])
        parent_logits = model.local(local_tensor)
        fusion_logits = model(local_tensor, context_tensor)
        if not torch.allclose(parent_logits, fusion_logits, atol=1e-6, rtol=1e-5):
            raise ValueError("Zero-residual fusion initialization does not reproduce the parent.")
        parity["zero_residual_maximum_absolute_error"] = float((parent_logits - fusion_logits).abs().max())
    decoder = initialization["decoder"]
    context_initialization = None
    if initial_context_package is not None:
        context_state, context_initialization = load_contextual_initial_weights(
            initial_context_package, model, file_hash(prepared / "corpus.json"), file_hash(prepared / "frontend.json"),
            context_identity["encoder_sha256"], context_identity["encoder_frontend_sha256"])
        if any(not torch.equal(context_state["local." + key], value) for key, value in initial_state.items()):
            raise ValueError("Contextual parent acoustic weights differ from the declared acoustic ancestor.")
        model.load_state_dict(context_state, strict=True)
        parity["contextual_parent"] = verify_contextual_parent_inference(
            model, initial_context_package, context_initialization, local_example, context_example)
        decoder = context_initialization["decoder"]
    domains = Counter(training.domains)
    if "speech" in domains and "singing" in domains:
        mean_count = (domains["speech"] + domains["singing"]) / 2
        training.weights = [weight * mean_count / domains[domain] if domain in ("speech", "singing") else weight
                            for weight, domain in zip(training.weights, training.domains)]
    training.weights, replay_identity = replay_sampling(training, corpus["recordings"], replay_manifest,
                                                       file_hash(prepared / "corpus.json"), replay_fraction)
    feedback_spec, feedback_identity = (load_feedback_spec(acceptance_manifest, corpus, file_hash(prepared / "corpus.json"))
                                        if acceptance_manifest is not None else (None, None))
    feedback_ids = {entry["recording_id"] for entries in (feedback_spec or {}).get("acceptance", {}).values()
                    for entry in entries}
    feedback_records = [record for record in records if record["id"] in feedback_ids]
    configuration = {"schema_version": 2, "architecture": ARCHITECTURE, "model_version": version,
                     "purpose": "validation_only_contextual_training", "initialization": initialization,
                     "context_initialization": context_initialization,
                     "context_identity": context_identity, "source_code_sha256": source_hash(),
                     "torch_version": torch.__version__, "seed": seed, "slots": slots, "context_width": context_width,
                     "device": device, "loss_objective": objective, "hard_weight": hard_weight,
                     "epochs": epochs, "patience": patience, "batch_size": batch_size,
                     "epoch_samples": epoch_samples or len(training), "learning_rate": learning_rate,
                     "local_learning_rate": local_learning_rate, "parent_acoustics_frozen": local_learning_rate == 0,
                     "encoder_frozen": True, "weight_decay": 1e-4, "training_windows": len(training),
                     "validation_windows": len(validation), "domain_window_counts": dict(domains),
                     "sampler": "domain_overlap_weighted_replacement_with_optional_reviewed_replay",
                     "replay": replay_identity, "feedback_acceptance": feedback_identity,
                     "decoder_policy": ("validation_joint_snap_generation_grid" if calibrate_snap else
                                        "validation_generation_grid_fixed_snap" if calibrate_decoder else "inherit_unchanged"),
                     "generation_grid": GENERATION_GRID if calibrate_decoder else None,
                     "snap_grid": SNAP_GRID if calibrate_snap else None,
                     "guard_actual_quality": guard_actual_quality,
                     "validation_guards": list(REFINEMENT_GUARDS), "overfit_steps": overfit_steps}
    output.mkdir(parents=True, exist_ok=True)
    configuration_path = output / "configuration.json"
    if configuration_path.exists() and json.loads(configuration_path.read_text()) != configuration:
        raise ValueError("Contextual run identity changed; use a new run/version directory.")
    save_json(configuration_path, configuration)
    save_json(output / "initialization-parity.json", parity)
    snapshot = output / "source-snapshot"
    if not snapshot.exists():
        snapshot.mkdir()
        for source in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(source, snapshot / source.name)
    model.to(device)
    model.set_local_trainable(local_learning_rate > 0)
    sampler = WeightedRandomSampler(training.weights, configuration["epoch_samples"], replacement=True)
    training_loader = DataLoader(training, batch_size=batch_size, sampler=sampler, num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
    correction_parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith("local.")]
    groups = [{"params": correction_parameters, "lr": learning_rate}]
    if local_learning_rate:
        groups.append({"params": list(model.local.parameters()), "lr": local_learning_rate})
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    checkpoint_path = output / "last.pt"
    options = {"objective": objective, "hard_weight": hard_weight}
    validation_records = [record for record in records if record["split"] == "validation"]
    baseline_outputs, baseline_feedback_outputs = [], []
    if guard_actual_quality:
        parent = copy.deepcopy(model).cpu().eval()
        baseline_outputs = [(record, predict_contextual_recording(parent, record, frontend, "cpu"))
                            for record in validation_records]
        baseline_feedback_outputs = [(record, predict_contextual_recording(parent, record, frontend, "cpu"))
                                     for record in feedback_records]
        del parent
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["configuration_sha256"] != file_hash(configuration_path):
            raise ValueError("Contextual checkpoint configuration identity differs from the run.")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value) and key != "step":
                    state[key] = value.to(device)
        baseline, best = checkpoint["baseline"], checkpoint["best_summary"]
        best_state, best_decoder = checkpoint["best_model"], checkpoint["best_decoder"]
        best_epoch, best_loss = checkpoint["best_epoch"], checkpoint["best_loss"]
        start_epoch, stale = checkpoint["epoch"] + 1, checkpoint["stale"]
        torch.set_rng_state(checkpoint["torch_rng"])
        if device == "mps":
            torch.mps.set_rng_state(checkpoint["mps_rng"])
        elif device.startswith("cuda"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
    else:
        contextual_overfit(model, training, device, output, steps=overfit_steps,
                           replay_identity=replay_identity, **options)
        outputs = baseline_outputs or [(record, predict_contextual_recording(model, record, frontend, device))
                                       for record in validation_records]
        baseline_report = generation_report(outputs, decoder)
        baseline = best = refinement_summary(baseline_report)
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        best_decoder = copy.deepcopy(decoder)
        best_epoch, start_epoch, stale = 0, 0, 0
        best_loss = run_contextual_epoch(model, validation_loader, device, **options)
        save_json(output / "parent-validation.json", baseline_report)
        save_json(output / "selected-validation.json", baseline_report)
        emit(output / "epochs.jsonl", {"event": "parent_baseline", "summary": baseline, "loss": best_loss})
    atomic_torch_save(output / "best.pt", best_state)
    save_json(output / "selected-decoder.json", best_decoder)
    (output / "epochs").mkdir(exist_ok=True)
    for epoch in range(start_epoch, epochs):
        if stale >= patience:
            break
        started = time.monotonic()
        training_loss = run_contextual_epoch(model, training_loader, device, optimizer, **options)
        validation_loss = run_contextual_epoch(model, validation_loader, device, **options)
        outputs = [(record, predict_contextual_recording(model, record, frontend, device)) for record in validation_records]
        feedback_outputs = [(record, predict_contextual_recording(model, record, frontend, device)) for record in feedback_records]
        gate = (lambda candidate, captured=feedback_outputs: feedback_report(captured, candidate, feedback_spec)) if feedback_spec else None
        snap_decoder, snap_audit = (calibrate_snap_outputs(outputs, feedback_outputs, decoder, baseline, feedback_spec)
                                    if calibrate_snap else (decoder, None))
        if snap_audit is not None:
            save_json(output / "snap-calibration" / f"epoch-{epoch + 1}.json", snap_audit)
        if snap_decoder is None:
            candidate_decoder, report = decoder, generation_report(outputs, decoder)
            eligible = False
        elif calibrate_decoder:
            candidate_decoder, report, audit = calibrate_generation_outputs(outputs, snap_decoder, baseline, candidate_gate=gate)
            save_json(output / "calibration" / f"epoch-{epoch + 1}.json", audit)
            eligible = audit["selected_eligible"]
        else:
            candidate_decoder, report = snap_decoder, generation_report(outputs, snap_decoder)
            eligible = refinement_is_eligible(refinement_summary(report), baseline) and (
                gate is None or gate(snap_decoder)["passed"])
        summary = refinement_summary(report)
        feedback = gate(candidate_decoder) if gate else None
        if feedback is not None:
            save_json(output / "feedback" / f"epoch-{epoch + 1}.json", feedback)
        comparison = None
        if guard_actual_quality and eligible:
            from .candidate_comparison import compare_candidate_outputs

            comparison = compare_candidate_outputs(baseline_outputs, outputs, decoder, candidate_decoder,
                                                    feedback_spec=feedback_spec,
                                                    baseline_feedback_outputs=baseline_feedback_outputs if feedback_spec else None,
                                                    candidate_feedback_outputs=feedback_outputs if feedback_spec else None)
            save_json(output / "comparisons" / f"epoch-{epoch + 1}.json", comparison)
            eligible = comparison["eligible"]
        improved = eligible and refinement_rank(summary) > refinement_rank(best)
        current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        atomic_torch_save(output / "epochs" / f"epoch-{epoch + 1}.pt",
                          {"configuration_sha256": file_hash(configuration_path), "epoch": epoch + 1,
                           "model": current_state, "decoder": candidate_decoder, "summary": summary,
                           "feedback": feedback, "eligible": eligible, "comparison": comparison})
        if improved:
            best_state, best_decoder = current_state, copy.deepcopy(candidate_decoder)
            best_epoch, best, best_loss = epoch + 1, summary, validation_loss
            atomic_torch_save(output / "best.pt", best_state)
            save_json(output / "selected-decoder.json", best_decoder)
            save_json(output / "selected-validation.json", report)
            if feedback is not None:
                save_json(output / "selected-feedback.json", feedback)
        stale = 0 if improved else stale + 1
        checkpoint = {"configuration_sha256": file_hash(configuration_path), "model": current_state,
                      "best_model": best_state, "best_decoder": best_decoder, "best_epoch": best_epoch,
                      "best_summary": best, "best_loss": best_loss, "baseline": baseline,
                      "optimizer": optimizer.state_dict(), "epoch": epoch, "stale": stale,
                      "torch_rng": torch.get_rng_state()}
        if device == "mps":
            checkpoint["mps_rng"] = torch.mps.get_rng_state()
        elif device.startswith("cuda"):
            checkpoint["cuda_rng"] = torch.cuda.get_rng_state_all()
        atomic_torch_save(checkpoint_path, checkpoint)
        emit(output / "epochs.jsonl", {"event": "contextual_epoch", "epoch": epoch + 1,
                                       "train_loss": training_loss, "validation_loss": validation_loss,
                                       "summary": summary, "feedback_passed": feedback["passed"] if feedback else None,
                                       "eligible": eligible, "selected": improved, "best_epoch": best_epoch,
                                       "stale": stale, "seconds": time.monotonic() - started})
    result = {"status": "validation_improved" if best_epoch else "parent_retained", "model_version": version,
              "selected_epoch": best_epoch, "baseline": baseline, "selected": best,
              "feedback_guard_required": feedback_spec is not None, "independent_quality_acceptance": False}
    if best_epoch:
        model.load_state_dict(best_state, strict=True)
        training_identity = {**configuration, "trained": True, "selectedEpoch": best_epoch,
                             "corpus_sha256": file_hash(prepared / "corpus.json"),
                             "frontend_sha256": file_hash(prepared / "frontend.json"),
                             "qualityAcceptance": {"status": "not_met", "reason": "validation_only_contextual_training"}}
        export_contextual_package(model, frontend, best_decoder, context_root / "encoder-package", output / "package",
                                  f"koumori-context-{version}-s{seed}", training_identity, model_version=version,
                                  example_features=local_example[None], example_context=context_example[None])
        result["package"] = str(output / "package")
    save_json(output / "contextual-summary.json", result)
    return result
