"""Independent, lineage-verified validation calibration of completed fusion checkpoints."""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidGraph,
    NoSuchFile,
    RuntimeException,
)

from .contextual_dataset import ContextualTimingDataset
from .contextual_export import export_contextual_package
from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ARCHITECTURE, ContextualTimingModel
from .contextual_snap import SNAP_GRID, calibrate_snap_outputs
from .contextual_training import load_contextual_corpus, predict_contextual_recording
from .export import file_hash
from .feedback import feedback_report, load_feedback_spec
from .frontend import context_window, normalize, save_json
from .initialization import load_initial_weights
from .packages import validate_version
from .refinement_calibration import GENERATION_GRID, calibrate_generation_outputs, generation_report
from .selection import REFINEMENT_GUARDS, refinement_is_eligible, refinement_rank, refinement_summary
from .train import atomic_torch_save, source_hash

INFERENCE_SOURCES = ("contextual_model.py", "contextual_dataset.py", "contextual_training.py", "model.py",
                     "frontend.py", "decoder.py", "domains.py", "evaluate.py", "metrics.py", "selection.py",
                     "feedback.py", "replay.py", "context_features.py", "whisper_frontend.py", "speech_encoder.py",
                     "initialization.py", "refinement_calibration.py", "contextual_initialization.py",
                     "contextual_snap.py", "candidate_comparison.py")


def _snapshot_identity(directory: Path, expected: str) -> dict:
    digest = hashlib.sha256()
    files = sorted(directory.glob("*.py"))
    if not files:
        raise ValueError("Source training snapshot is missing.")
    hashes = {}
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise ValueError("Training snapshot sources must be regular files.")
        payload = path.read_bytes()
        digest.update(path.name.encode())
        digest.update(payload)
        hashes[path.name] = hashlib.sha256(payload).hexdigest()
    if digest.hexdigest() != expected:
        raise ValueError("Source training snapshot checksum does not match its configuration.")
    for filename in INFERENCE_SOURCES:
        current = Path(__file__).parent / filename
        if hashes.get(filename) != file_hash(current):
            raise ValueError(f"Current inference source differs from the training snapshot: {filename}")
    return {"source_code_sha256": expected, "inference_source_hashes": {name: hashes[name] for name in INFERENCE_SOURCES}}


def _strict_state(model: ContextualTimingModel, state: dict) -> None:
    expected = model.state_dict()
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("Checkpoint state must contain exactly the fusion model tensors.")
    for key, value in state.items():
        if (not isinstance(value, torch.Tensor) or value.dtype != expected[key].dtype
                or value.shape != expected[key].shape or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid fusion checkpoint tensor: {key}")
    if not any(torch.count_nonzero(state[key]).item() for key in ("correction.weight", "correction.bias")):
        raise ValueError("Joint calibration requires a trained nonzero correction branch.")
    model.load_state_dict(state, strict=True)


def _same_summary(first: dict, second: dict) -> bool:
    if first.keys() != second.keys():
        return False
    return all(_same_summary(value, second[key]) if isinstance(value, dict) else
               math.isfinite(value) and math.isfinite(second[key]) and abs(value - second[key]) <= 1e-8
               for key, value in first.items())


def _predict_ort(session: ort.InferenceSession, record: dict, frontend: dict, slots: int) -> np.ndarray:
    if record["split"] not in ("train", "validation"):
        raise ValueError("Final verification cannot read test features.")
    raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
    contexts = np.load(record["context_features_path"], mmap_mode="r", allow_pickle=False)
    result = np.empty((len(raw), slots, 3), dtype=np.float32)
    for core, begin in enumerate(range(0, len(raw), 1024)):
        left, right = max(0, begin - 512), min(len(raw), begin + 1536)
        features = context_window(normalize(raw[left:right], frontend), begin - left, frontend)[None]
        context = np.ascontiguousarray(contexts[core:core + 1], dtype=np.float32)
        probabilities = session.run(["probabilities"], {"features": features, "context": context})[0]
        if (probabilities.shape != (1, 1024, slots, 3) or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0) or np.any(probabilities > 1)):
            raise ValueError("Final ORT verification produced invalid probabilities.")
        length = min(1024, len(raw) - begin)
        result[begin:begin + length] = probabilities[0, :length]
    return result


def _verify_ort(package: Path, records: list[dict], frontend: dict, decoder: dict, baseline: dict, spec: dict,
                slots: int, pytorch_outputs: list[tuple[dict, np.ndarray]], *,
                quality_baseline: list[tuple[dict, np.ndarray]] | None = None,
                quality_decoder: dict | None = None,
                quality_baseline_feedback: list[tuple[dict, np.ndarray]] | None = None) -> tuple[dict, dict, dict]:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("optimization.enable_gelu_approximation", "0")
    options.add_session_config_entry("mlas.enable_gemm_fastmath_arm64_bfloat16", "0")
    session = ort.InferenceSession(str(package / "model.onnx"), options, providers=["CPUExecutionProvider"])
    expected = {record["id"]: values for record, values in pytorch_outputs}
    outputs, errors = [], {}
    for record in records:
        values = _predict_ort(session, record, frontend, slots)
        reference = expected[record["id"]]
        errors[record["id"]] = float(np.max(np.abs(values - reference)))
        if values.shape != reference.shape or not np.allclose(values, reference, atol=1e-5, rtol=1e-4):
            raise ValueError("Final CPU ORT probabilities differ from the PyTorch selection beyond the declared gate.")
        outputs.append((record, values))
    validation = [(record, values) for record, values in outputs if record["split"] == "validation"]
    feedback = [(record, values) for record, values in outputs if record["split"] == "train"]
    report = generation_report(validation, decoder)
    checked = feedback_report(feedback, decoder, spec)
    summary = refinement_summary(report)
    passed = (refinement_is_eligible(summary, baseline) and refinement_rank(summary) > refinement_rank(baseline)
              and checked["passed"])
    audit = {"passed": passed, "summary": summary, "probability_maximum_errors": errors,
             "probability_absolute_tolerance": 1e-5, "probability_relative_tolerance": 1e-4,
             "provider": "CPUExecutionProvider", "intra_op_threads": 4, "inter_op_threads": 1}
    if quality_baseline is not None:
        from .candidate_comparison import compare_candidate_outputs

        comparison = compare_candidate_outputs(quality_baseline, validation, quality_decoder, decoder,
                                                feedback_spec=spec, baseline_feedback_outputs=quality_baseline_feedback,
                                                candidate_feedback_outputs=feedback)
        audit["actual_quality_comparison"] = comparison
        audit["passed"] = passed and comparison["eligible"]
    return report, checked, audit


def _reuse_completed(output: Path, configuration: dict) -> dict:
    result = json.loads((output / "calibration-summary.json").read_text())
    if (result.get("completed_configuration_sha256") != file_hash(output / "configuration.json")
            or result.get("status") not in ("parent_retained", "validation_improved")
            or not isinstance(result.get("completion_artifacts"), dict)
            or not {"configuration.json", "best.pt", "selected-decoder.json", "selected-validation.json"}
            <= result["completion_artifacts"].keys()):
        raise ValueError("Completed calibration identity is incomplete or changed.")
    for relative, checksum in result["completion_artifacts"].items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("Invalid completed calibration artifact path.")
        current = output
        for part in path.parts:
            current /= part
            if current.is_symlink():
                raise ValueError("Completed calibration artifacts must remain regular files.")
        if not current.is_file() or file_hash(current) != checksum:
            raise ValueError(f"Completed calibration artifact changed: {relative}")
    if result["status"] == "validation_improved":
        package = output / "package"
        manifest_path = package / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if result.get("final_manifest_sha256") != file_hash(manifest_path):
            raise ValueError("Completed calibration package manifest changed.")
        filenames = {"model": "model.onnx", "frontend": "frontend.json", "decoder": "decoder.json",
                     "encoder": "encoder.onnx", "encoderFrontend": "encoder-frontend.json", "encoderLicense": "WHISPER-LICENSE.txt"}
        for prefix, expected_filename in filenames.items():
            filename = manifest.get(prefix + "File")
            if filename != expected_filename:
                raise ValueError("Completed package payload filenames must stay inside the package.")
            if file_hash(package / filename) != manifest.get(prefix + "Sha256"):
                raise ValueError("Completed calibration package payload changed.")
        report = json.loads((output / "selected-ort-validation.json").read_text())
        feedback = json.loads((output / "selected-ort-feedback.json").read_text())
        proof = json.loads((output / "ort-verification.json").read_text())
        validation_sha = file_hash(output / "selected-ort-validation.json")
        feedback_sha = file_hash(output / "selected-ort-feedback.json")
        embedded = manifest.get("training", {}).get("cpuOrtValidation", {})
        summary = refinement_summary(report)
        checkpoint = next((row for row in configuration["checkpoints"] if row["epoch"] == result["selected_epoch"]), None)
        if (not result.get("ort_verified") or checkpoint is None or result.get("source_checkpoint") != checkpoint
                or manifest.get("training", {}).get("sourceCheckpoint") != checkpoint
                or manifest["training"].get("calibration") != configuration or not proof.get("passed")
                or result.get("ort_verification_sha256") != file_hash(output / "ort-verification.json")
                or result.get("ort_validation_report_sha256") != validation_sha
                or result.get("ort_feedback_report_sha256") != feedback_sha
                or embedded.get("passed") is not True or embedded.get("validation_report_sha256") != validation_sha
                or embedded.get("feedback_report_sha256") != feedback_sha
                or any(embedded.get(prefix + "_sha256") != manifest[prefix + "Sha256"] for prefix in ("model", "decoder", "encoder"))
                or not feedback.get("passed") or not _same_summary(summary, result["selected"])
                or not refinement_is_eligible(summary, configuration["baseline"])
                or refinement_rank(summary) <= refinement_rank(configuration["baseline"])
                or file_hash(output / "selected-decoder.json") != manifest["decoderSha256"]):
            raise ValueError("Completed calibration final verification proof is inconsistent.")
    elif result.get("selected_epoch") != 0 or (output / "package").exists():
        raise ValueError("Parent-retained calibration must not contain a selected package.")
    return result


def calibrate_contextual_run(prepared: Path, context_root: Path, initial_package: Path, source_run: Path,
                             output: Path, *, version: str, epoch_numbers: list[int] | None = None,
                             acceptance_manifest: Path, device: str = "cpu") -> dict:
    validate_version(version)
    if device != "cpu":
        raise ValueError("Joint contextual calibration uses the declared CPU baseline.")
    protected = [path.resolve() for path in (prepared, context_root, initial_package, source_run)]
    prepared, context_root, initial_package, source_run = protected
    if output.is_symlink():
        raise ValueError("Calibration output cannot be a symbolic link.")
    output = output.resolve()
    if any(output == path or output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Calibration output must be separate from source, prepared, context and parent resources.")
    for directory in (output, source_run):
        if any((directory / name).exists() for name in ("evaluation-freeze.json", "frozen-test.json")):
            raise ValueError("Frozen evaluation runs cannot be recalibrated in place or reused for selection.")
    source_bytes = (source_run / "configuration.json").read_bytes()
    source_configuration_sha = hashlib.sha256(source_bytes).hexdigest()
    source_configuration = json.loads(source_bytes)
    completed = json.loads((source_run / "contextual-summary.json").read_text())
    if (source_configuration.get("architecture") != ARCHITECTURE
            or source_configuration.get("purpose") != "validation_only_contextual_training"
            or source_configuration.get("encoder_frozen") is not True
            or completed.get("model_version") != source_configuration.get("model_version")
            or completed.get("status") not in ("parent_retained", "validation_improved")):
        raise ValueError("Joint calibration requires a completed, identified contextual training run.")
    snapshot = _snapshot_identity(source_run / "source-snapshot", source_configuration["source_code_sha256"])
    corpus, records, frontend, context_identity = load_contextual_corpus(prepared, context_root)
    if any(record.get("split") not in ("train", "validation") for record in records):
        raise ValueError("Joint calibration must not load test features.")
    if context_identity != source_configuration.get("context_identity"):
        raise ValueError("Contextual data or encoder identity differs from source training.")
    slots, context_width = source_configuration.get("slots"), source_configuration.get("context_width")
    if type(slots) is not int or not 1 <= slots <= 6 or type(context_width) is not int or context_width < 1:
        raise ValueError("Invalid source fusion model dimensions.")
    model = ContextualTimingModel(slots, context_width=context_width).eval()
    initial_state, initialization = load_initial_weights(initial_package, model.local,
                                                        file_hash(prepared / "corpus.json"), file_hash(prepared / "frontend.json"))
    if initialization != source_configuration.get("initialization"):
        raise ValueError("Parent package identity differs from the completed source run.")
    model.initialize_local(initial_state)
    decoder = initialization["decoder"]
    contextual_parent = source_configuration.get("context_initialization")
    if contextual_parent is not None:
        state, parent_identity = load_contextual_initial_weights(
            Path(contextual_parent["packageDirectory"]), model, file_hash(prepared / "corpus.json"),
            file_hash(prepared / "frontend.json"), context_identity["encoder_sha256"],
            context_identity["encoder_frontend_sha256"])
        if parent_identity != contextual_parent:
            raise ValueError("Contextual parent identity differs from the completed source run.")
        if any(not torch.equal(state["local." + key], value) for key, value in initial_state.items()):
            raise ValueError("Contextual parent differs from the declared acoustic ancestor.")
        model.load_state_dict(state, strict=True)
        decoder = contextual_parent["decoder"]
    parent_state = {key: value.clone() for key, value in model.state_dict().items()}
    spec, feedback_identity = load_feedback_spec(acceptance_manifest, corpus, file_hash(prepared / "corpus.json"))
    source_feedback = source_configuration.get("feedback_acceptance") or {}
    if any(feedback_identity[key] != source_feedback.get(key) for key in
           ("manifest_sha256", "corpus_sha256", "acceptance", "policy")):
        raise ValueError("Reviewed feedback policy differs from the source training identity.")
    last = torch.load(source_run / "last.pt", map_location="cpu", weights_only=True)
    if last.get("configuration_sha256") != source_configuration_sha or type(last.get("epoch")) is not int:
        raise ValueError("Completed source checkpoint does not match its configuration.")
    available = {int(match.group(1)): path for path in (source_run / "epochs").glob("epoch-*.pt")
                 if (match := re.fullmatch(r"epoch-([1-9][0-9]*)\.pt", path.name))}
    if epoch_numbers is None and set(available) != set(range(1, last["epoch"] + 2)):
        raise ValueError("Default all-epoch calibration requires every completed epoch checkpoint.")
    epochs = sorted(available) if epoch_numbers is None else list(epoch_numbers)
    if (not epochs or any(type(epoch) is not int or epoch not in available or epoch > last["epoch"] + 1 for epoch in epochs)
            or len(set(epochs)) != len(epochs)):
        raise ValueError("Calibration requires unique completed nonzero epoch checkpoints.")
    epochs = sorted(epochs)
    states, checkpoint_identity = {}, []
    for epoch in epochs:
        path = available[epoch]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Source epoch checkpoints must be regular files.")
        payload = path.read_bytes()
        checkpoint = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
        if checkpoint.get("configuration_sha256") != source_configuration_sha or checkpoint.get("epoch") != epoch:
            raise ValueError("Epoch checkpoint does not match its frozen source configuration or epoch.")
        state = checkpoint.get("model")
        _strict_state(model, state)
        if source_configuration.get("parent_acoustics_frozen") is True and any(
                not torch.equal(state["local." + key], value) for key, value in initial_state.items()):
            raise ValueError("Frozen parent weights changed inside the source checkpoint.")
        states[epoch] = state
        checkpoint_identity.append({"epoch": epoch, "path": str(path), "sha256": hashlib.sha256(payload).hexdigest()})
    model.load_state_dict(parent_state, strict=True)
    feedback_ids = set(feedback_identity["recording_ids"])
    validation_records = [record for record in records if record["split"] == "validation"]
    feedback_records = [record for record in records if record["id"] in feedback_ids]
    prediction_records = [*validation_records, *feedback_records]
    if not validation_records or {record["id"] for record in feedback_records} != feedback_ids:
        raise ValueError("Complete validation and reviewed training feedback records are required.")
    validation_dataset = ContextualTimingDataset(validation_records, frontend, slots, "validation")
    ContextualTimingDataset(feedback_records, frontend, slots, "train")
    input_identity = [{"recording_id": record["id"], "split": record["split"],
                       "features_sha256": file_hash(Path(record["features_path"])),
                       "context_features_sha256": record["context_features_sha256"]} for record in prediction_records]
    baseline = completed["baseline"]
    configuration = {"schema_version": 1, "model_version": version, "mode": "validation_only_joint_contextual_calibration",
                     "architecture": ARCHITECTURE, "device": device, "source_run": str(source_run),
                     "source_configuration_sha256": source_configuration_sha,
                     "source_summary_sha256": file_hash(source_run / "contextual-summary.json"),
                     "source_parent_validation_sha256": file_hash(source_run / "parent-validation.json"),
                     "source_last_checkpoint_sha256": file_hash(source_run / "last.pt"),
                     "source_training_snapshot": snapshot, "source_training_configuration": source_configuration,
                     "checkpoints": checkpoint_identity, "context_identity": context_identity,
                     "initialization": initialization, "prediction_inputs": input_identity,
                     "feedback_acceptance": feedback_identity, "snap_grid": SNAP_GRID, "generation_grid": GENERATION_GRID,
                     "validation_guards": list(REFINEMENT_GUARDS), "baseline": baseline,
                     "calibration_source_code_sha256": source_hash(), "torch_version": torch.__version__,
                     "onnxruntime_version": ort.__version__, "weights_retrained": False,
                     "final_verification": "cpu_ort_full_validation_feedback_and_probability_gate",
                     "independent_quality_acceptance": False}
    configuration_path = output / "configuration.json"
    if configuration_path.exists():
        if json.loads(configuration_path.read_text()) != configuration:
            raise ValueError("Calibration identity changed; use a new version/run directory.")
        if (output / "calibration-summary.json").exists():
            return _reuse_completed(output, configuration)
    elif output.exists() and any(path.name != "console.log" for path in output.iterdir()):
        raise ValueError("Calibration output contains unrelated files.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(configuration_path, configuration)
    current_snapshot = output / "calibration-source-snapshot"
    if not current_snapshot.exists():
        current_snapshot.mkdir()
        for path in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(path, current_snapshot / path.name)
    parent_outputs = [(record, predict_contextual_recording(model, record, frontend, device)) for record in validation_records]
    parent_feedback_outputs = ([(record, predict_contextual_recording(model, record, frontend, device))
                                for record in feedback_records] if source_configuration.get("guard_actual_quality") else [])
    parent_report = generation_report(parent_outputs, decoder)
    parent_summary = refinement_summary(parent_report)
    original_parent = refinement_summary(json.loads((source_run / "parent-validation.json").read_text()))
    if not _same_summary(parent_summary, baseline) or not _same_summary(original_parent, baseline):
        raise ValueError("Recomputed CPU parent baseline differs from the original fixed validation guards.")
    save_json(output / "parent-validation.json", parent_report)
    best, best_epoch, best_state, best_decoder = baseline, 0, parent_state, copy.deepcopy(decoder)
    best_report, best_feedback, best_outputs = parent_report, None, []
    epoch_results = []
    for epoch in epochs:
        model.load_state_dict(states[epoch], strict=True)
        outputs = [(record, predict_contextual_recording(model, record, frontend, device)) for record in prediction_records]
        directory = output / "predictions" / f"epoch-{epoch}"
        directory.mkdir(parents=True, exist_ok=True)
        prediction_identity = []
        for record, values in outputs:
            path = directory / (record["id"] + ".npy")
            np.save(path, values, allow_pickle=False)
            prediction_identity.append({"recording_id": record["id"], "split": record["split"], "path": str(path),
                                        "sha256": file_hash(path), "shape": list(values.shape)})
        save_json(directory / "identity.json", {"checkpoint": next(row for row in checkpoint_identity if row["epoch"] == epoch),
                                                "configuration_sha256": file_hash(configuration_path), "predictions": prediction_identity})
        validation_outputs = [(record, values) for record, values in outputs if record["split"] == "validation"]
        feedback_outputs = [(record, values) for record, values in outputs if record["split"] == "train"]
        calibrated, snap_audit = calibrate_snap_outputs(validation_outputs, feedback_outputs, decoder, baseline, spec)
        audit_directory = output / "audits" / f"epoch-{epoch}"
        save_json(audit_directory / "snap-grid.json", snap_audit)
        if calibrated is None:
            epoch_results.append({"epoch": epoch, "eligible": False, "reason": "no_nonregressing_snap_thresholds"})
            continue
        gate = lambda candidate, captured=feedback_outputs: feedback_report(captured, candidate, spec)
        candidate, report, audit = calibrate_generation_outputs(validation_outputs, calibrated, baseline, candidate_gate=gate)
        checked = gate(candidate)
        summary = refinement_summary(report)
        eligible = audit["selected_eligible"] and checked["passed"] and refinement_is_eligible(summary, baseline)
        comparison = None
        if source_configuration.get("guard_actual_quality") and eligible:
            from .candidate_comparison import compare_candidate_outputs

            comparison = compare_candidate_outputs(parent_outputs, validation_outputs, decoder, candidate,
                                                    feedback_spec=spec, baseline_feedback_outputs=parent_feedback_outputs,
                                                    candidate_feedback_outputs=feedback_outputs)
            eligible = comparison["eligible"]
            save_json(audit_directory / "actual-quality-comparison.json", comparison)
        save_json(audit_directory / "generation-grid.json", audit)
        save_json(audit_directory / "validation.json", report)
        save_json(audit_directory / "feedback.json", checked)
        epoch_results.append({"epoch": epoch, "eligible": eligible, "summary": summary,
                              "actual_quality_passed": comparison["eligible"] if comparison is not None else None,
                              "snap_thresholds": {edge: candidate["profiles"]["default"]["snap" + edge.title() + "Threshold"]
                                                  for edge in SNAP_GRID}, "generation_thresholds": audit["selected_thresholds"]})
        if eligible and refinement_rank(summary) > refinement_rank(best):
            best, best_epoch, best_state, best_decoder = summary, epoch, states[epoch], copy.deepcopy(candidate)
            best_report, best_feedback, best_outputs = report, checked, outputs
    result = {"status": "parent_retained", "model_version": version, "selected_epoch": 0,
              "baseline": baseline, "selected": baseline, "source_run": str(source_run),
              "source_configuration_sha256": source_configuration_sha, "epoch_results": epoch_results,
              "independent_quality_acceptance": False}
    if best_epoch:
        model.load_state_dict(best_state, strict=True)
        checkpoint = next(row for row in checkpoint_identity if row["epoch"] == best_epoch)
        identity = {"purpose": "validation_only_contextual_joint_calibration", "trained": True, "weightsRetrained": False,
                    "sourceTraining": source_configuration, "sourceCheckpoint": checkpoint, "selectedEpoch": best_epoch,
                    "corpus_sha256": file_hash(prepared / "corpus.json"), "frontend_sha256": file_hash(prepared / "frontend.json"),
                    "context_identity": context_identity, "calibration": configuration,
                    "qualityAcceptance": {"status": "not_met", "reason": "validation_only_joint_contextual_calibration"}}
        features, context, _, _ = validation_dataset[0]
        export_contextual_package(model, frontend, best_decoder, context_root / "encoder-package", output / "package",
                                  f"koumori-context-{version}-s{source_configuration['seed']}-joint-calibrated", identity,
                                  model_version=version, example_features=features[None], example_context=context[None])
        try:
            quality_options = ({"quality_baseline": parent_outputs, "quality_decoder": decoder,
                                "quality_baseline_feedback": parent_feedback_outputs}
                               if source_configuration.get("guard_actual_quality") else {})
            ort_report, ort_feedback, ort_audit = _verify_ort(output / "package", prediction_records, frontend,
                                                            best_decoder, baseline, spec, slots, best_outputs,
                                                            **quality_options)
        except (ValueError, RuntimeError, Fail, InvalidArgument, InvalidGraph, NoSuchFile, RuntimeException) as error:
            ort_report, ort_feedback = {"verification_error": str(error)}, {"passed": False, "verification_error": str(error)}
            ort_audit = {"passed": False, "verification_error": str(error)}
        save_json(output / "selected-pytorch-validation.json", best_report)
        save_json(output / "selected-pytorch-feedback.json", best_feedback)
        save_json(output / "selected-ort-validation.json", ort_report)
        save_json(output / "selected-ort-feedback.json", ort_feedback)
        save_json(output / "ort-verification.json", ort_audit)
        if ort_audit["passed"]:
            best = ort_audit["summary"]
            result.update(status="validation_improved", selected_epoch=best_epoch, selected=best,
                          package=str(output / "package"), source_checkpoint=checkpoint, ort_verified=True)
            manifest_path = output / "package" / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["training"]["cpuOrtValidation"] = {**ort_audit,
                "validation_report_sha256": file_hash(output / "selected-ort-validation.json"),
                "feedback_report_sha256": file_hash(output / "selected-ort-feedback.json"),
                "decoder_sha256": manifest["decoderSha256"], "model_sha256": manifest["modelSha256"],
                "encoder_sha256": manifest["encoderSha256"]}
            save_json(manifest_path, manifest)
        else:
            rejected = output / "rejected-package-ort"
            if rejected.exists():
                raise ValueError("A rejected ORT package already exists; use a new calibration run.")
            (output / "package").rename(rejected)
            result["rejected_ort_candidate"] = {"epoch": best_epoch, "package": str(rejected), "audit": ort_audit}
            best_state, best_decoder, best_report = parent_state, copy.deepcopy(decoder), parent_report
    atomic_torch_save(output / "best.pt", best_state)
    save_json(output / "selected-decoder.json", best_decoder)
    save_json(output / "selected-validation.json", best_report if not result.get("ort_verified") else ort_report)
    if result.get("ort_verified"):
        save_json(output / "selected-feedback.json", ort_feedback)
    if file_hash(source_run / "configuration.json") != source_configuration_sha:
        raise ValueError("Source configuration changed during calibration.")
    result["completed_configuration_sha256"] = file_hash(configuration_path)
    if result.get("ort_verified"):
        result["final_manifest_sha256"] = file_hash(output / "package" / "manifest.json")
        result["ort_verification_sha256"] = file_hash(output / "ort-verification.json")
        result["ort_validation_report_sha256"] = file_hash(output / "selected-ort-validation.json")
        result["ort_feedback_report_sha256"] = file_hash(output / "selected-ort-feedback.json")
    result["completion_artifacts"] = {str(path.relative_to(output)): file_hash(path)
                                       for path in sorted(output.rglob("*")) if path.is_file()
                                       and path.name not in ("console.log", "calibration-summary.json")}
    save_json(output / "calibration-summary.json", result)
    return result
