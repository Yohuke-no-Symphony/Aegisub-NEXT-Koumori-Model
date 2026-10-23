"""Calibrate a preregistered finite trust region over completed frozen end-head checkpoints."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import onnxruntime as ort
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidGraph,
    NoSuchFile,
    RuntimeException,
)

from koumori.ml.contextual_snap import SNAP_GRID
from koumori.ml.end_head_core import fold_end_delta, load_frozen_parent, predict_cached_end, verify_fold_examples
from koumori.ml.end_head_dataset import FrozenEndDataset
from koumori.ml.end_head_export import export_end_head_package
from koumori.ml.end_head_probe import canonical_examples
from koumori.ml.end_head_selection import select_end_head_candidate
from koumori.ml.end_head_training import _reuse as verify_training_completion
from koumori.ml.end_head_training import verify_end_package
from koumori.ml.export import file_hash
from koumori.ml.feedback import load_feedback_spec
from koumori.ml.frontend import save_json
from koumori.ml.initialization import _json_object
from koumori.ml.packages import validate_version
from koumori.ml.refinement_calibration import GENERATION_GRID, generation_report
from koumori.ml.replay import replay_sampling
from koumori.ml.selection import refinement_rank, refinement_summary
from koumori.ml.train import atomic_torch_save, source_hash

ROOT = Path(__file__).resolve().parents[1]
ML_SOURCE = ROOT / "src/koumori/ml"
SCALES = [0.05, 0.1, 0.25, 0.5]
SUMMARY_NAME = "trust-region-summary.json"
PAYLOADS = {"model": "model.onnx", "frontend": "frontend.json", "decoder": "decoder.json",
            "encoder": "encoder.onnx", "encoderFrontend": "encoder-frontend.json",
            "encoderLicense": "WHISPER-LICENSE.txt"}
COMMAND_PATHS = ("end-cache", "prepared", "context-root", "feedback-manifest", "capability-report")


def _regular(path: Path) -> Path:
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents) or not path.is_file():
        raise ValueError(f"Expected a regular, nonsymlink search artifact: {path}")
    return path


def _checked(path: Path, checksum: str, inputs: dict) -> Path:
    if not isinstance(checksum, str) or len(checksum) != 64 or file_hash(_regular(path)) != checksum:
        raise ValueError(f"Trust-region input SHA-256 mismatch: {path}")
    key = str(path.resolve())
    if key in inputs and inputs[key] != checksum:
        raise ValueError("Trust-region input has conflicting declared identities.")
    inputs[key] = checksum
    return path


def _read(path: Path) -> dict:
    return _json_object(_regular(path).read_bytes(), path.name)


def _own_artifact(directory: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Search artifact paths must remain inside their owning directory.")
    return directory / path


def _snapshot(directory: Path, expected: str, inputs: dict) -> None:
    current = {path.name: file_hash(_regular(path)) for path in ML_SOURCE.glob("*.py")}
    files = sorted(directory.glob("*.py"))
    digest, actual = hashlib.sha256(), {}
    for path in files:
        payload = _regular(path).read_bytes()
        digest.update(path.name.encode())
        digest.update(payload)
        actual[path.name] = hashlib.sha256(payload).hexdigest()
        _checked(path, actual[path.name], inputs)
    if not files or digest.hexdigest() != expected or actual != current:
        raise ValueError("Completed end-head source snapshot differs from the registered current source.")


def _command(path: Path, inputs: dict) -> dict:
    payload = _regular(path).read_bytes()
    _checked(path, hashlib.sha256(payload).hexdigest(), inputs)
    values = json.loads(payload)
    if (not isinstance(values, list) or not all(isinstance(value, str) for value in values)
            or values[1:4] != ["-m", "koumori.ml", "train-end-head"] or len(values[4:]) % 2):
        raise ValueError("Matrix command must explicitly identify its end-head training invocation.")
    options = {}
    for flag, value in zip(values[4::2], values[5::2], strict=True):
        if not flag.startswith("--") or flag in options or value.startswith("--"):
            raise ValueError("Invalid or duplicate recorded matrix command argument.")
        options[flag.removeprefix("--")] = value
    if not {*COMMAND_PATHS, "output", "version"} <= options.keys():
        raise ValueError("Recorded matrix command is missing its explicit source paths.")
    return options


def _supervision(identity: dict, split: str, cache: dict, inputs: dict) -> Path:
    metadata_path = _checked(Path(identity["metadata_path"]), identity.get("metadata_sha256"), inputs)
    metadata = _read(metadata_path)
    definition = metadata.get("identity", {})
    encoded = json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()
    if (hashlib.sha256(encoded).hexdigest() != identity.get("identity_sha256")
            or metadata.get("identity_sha256") != identity.get("identity_sha256")
            or definition.get("split") != split or definition.get("parent_manifest_sha256")
            != cache["parent_initialization"]["manifestSha256"]
            or definition.get("prepared_corpus_sha256") != cache["prepared_corpus_sha256"]
            or metadata.get("payloads") != identity.get("payloads")
            or set(metadata.get("payloads", {})) != {"target.npy", "mask.npy", "capture.npy", "protection.npy", "assignment.npy"}):
        raise ValueError("Frozen supervision identity, source or payload registration changed.")
    for relative, checksum in metadata["payloads"].items():
        _checked(_own_artifact(metadata_path.parent, relative), checksum, inputs)
    return metadata_path.parent


def _capability(path: Path, matrix: dict, cache: dict, parent, inputs: dict) -> tuple[dict, dict]:
    report = _read(_checked(path, matrix["capability_report_sha256"], inputs))
    config_path = _checked(path.parent / "configuration.json", report.get("configuration_sha256"), inputs)
    configuration = _read(config_path)
    if (report.get("passed") is not True or report.get("frozen_test_read") is not False
            or configuration.get("cache_corpus_sha256") != matrix["cache_corpus_sha256"]
            or configuration.get("parent_manifest_sha256") != matrix["baseline_manifest_sha256"]
            or configuration.get("thresholds_calibrated") is not False):
        raise ValueError("Capacity proof does not belong to the fixed training cache and parent.")
    train = {record["id"]: record for record in cache["recordings"] if record["split"] == "train"}
    windows = configuration.get("windows")
    if (not isinstance(windows, list) or not windows or any(
            item.get("recording_id") not in train or type(item.get("begin_frame")) is not int
            or item["begin_frame"] < 0 or item["begin_frame"] % 1024
            or item["begin_frame"] >= train[item["recording_id"]]["frame_count"] for item in windows)):
        raise ValueError("Capacity proof windows must exclusively use canonical reviewed training cores.")
    _supervision(configuration["supervision"], "train", cache, inputs)
    results = report.get("results", [])
    if [row.get("learning_rate") for row in results] != configuration.get("learning_rates"):
        raise ValueError("Capacity proof does not cover its declared learning rates.")
    for row in results:
        checkpoint = path.parent / f"delta-{row['learning_rate']}.pt"
        _checked(checkpoint, file_hash(_regular(checkpoint)), inputs)
        delta = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(delta, dict) or set(delta) != {"delta_weight", "delta_bias"}:
            raise ValueError("Capacity proof must contain exactly its trained terminal deltas.")
        _, proof = fold_end_delta(parent, **delta)
        if (row.get("fold") != proof or row.get("full_forward_proof", {}).get("passed") is not True
                or row["full_forward_proof"].get("coverage_start_exact") is not True):
            raise ValueError("Capacity delta hashes or full-model non-end proof changed.")
    return report, configuration


def _register_cache(cache_root: Path, cache: dict, inputs: dict) -> None:
    _checked(cache_root / "configuration.json", cache["configuration_sha256"], inputs)
    _checked(Path(cache["parent_state_path"]), cache["parent_state_sha256"], inputs)
    for record, source in zip(cache["recordings"], cache["extraction_identity"]["inputs"], strict=True):
        _checked(Path(record["end_cache_metadata_path"]), record["end_cache_metadata_sha256"], inputs)
        for name in ("fused", "acoustic", "parent"):
            _checked(Path(record[f"end_cache_{name}_path"]), record[f"end_cache_{name}_sha256"], inputs)
        for name in ("features", "context_features"):
            _checked(Path(record[name + "_path"]), source[name + "_sha256"], inputs)


def _validate_run(directory: Path, row: dict, registered: dict, matrix: dict, command: dict, cache: dict,
                  training: FrozenEndDataset, validation: FrozenEndDataset, feedback: dict, replay: dict,
                  parent, inputs: dict) -> tuple[dict, dict, list]:
    configuration_path = directory / "configuration.json"
    configuration, summary = _read(configuration_path), _read(directory / "end-head-summary.json")
    verify_training_completion(directory, configuration)
    for path in (configuration_path, directory / "end-head-summary.json"):
        _checked(path, file_hash(path), inputs)
    for relative, checksum in summary["completion_artifacts"].items():
        _checked(_own_artifact(directory, relative), checksum, inputs)
    if (summary.get("status") != "parent_retained" or summary.get("selected_epoch") != 0
            or summary.get("model_version") != registered["version"] or summary.get("frozen_test_read") is not False
            or configuration.get("purpose") != "validation_only_frozen_terminal_output_training"
            or configuration.get("model_version") != registered["version"]
            or configuration.get("source_code_sha256") != matrix["source_code_sha256"]
            or configuration.get("parent_initialization") != cache["parent_initialization"]
            or configuration.get("cache_corpus_sha256") != matrix["cache_corpus_sha256"]
            or configuration.get("capability_report_sha256") != matrix["capability_report_sha256"]
            or configuration.get("prepared_corpus_sha256") != cache["prepared_corpus_sha256"]
            or configuration.get("frontend_sha256") != cache["frontend_sha256"]
            or configuration.get("context_identity") != cache["context_identity"]
            or configuration.get("feedback") != feedback or configuration.get("replay") != replay
            or configuration.get("train_supervision") != training.supervision_identity
            or configuration.get("validation_supervision") != validation.supervision_identity
            or configuration.get("epoch_samples") != len(training) or configuration.get("training_windows") != len(training)
            or configuration.get("validation_windows") != len(validation)
            or configuration.get("trainable_parameters") != cache["slots"] * (cache["context_width"] + 1)
            or configuration.get("frozen_test_read") is not False):
        raise ValueError("Completed end-head training differs from its registered corpus, parent, feedback or complete epochs.")
    for key in ("epochs", "patience", "batch_size", "epoch_samples", "device"):
        if configuration.get(key) != matrix.get(key):
            raise ValueError(f"Completed matrix training changed {key}.")
    for key in ("seed", "learning_rate"):
        if configuration.get(key) != registered[key] or command.get(key.replace("_", "-")) != str(registered[key]):
            raise ValueError("Completed matrix optimizer settings differ from the plan and recorded invocation.")
    for key in ("objective", "localization_weight", "capture_weight", "teacher_weight"):
        if (configuration.get("loss_options", {}).get(key) != registered[key]
                or command.get(key.replace("_", "-")) != str(registered[key])):
            raise ValueError("Completed matrix loss differs from its original finite training plan.")
    if any(row.get(key) != value for key, value in registered.items()):
        raise ValueError("Matrix progress changed a registered experiment setting.")
    _snapshot(directory / "source-snapshot", configuration["source_code_sha256"], inputs)
    last = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    completed = last.get("epoch")
    if (type(completed) is not int or not 1 <= completed <= configuration["epochs"]
            or last.get("configuration_sha256") != file_hash(configuration_path)
            or last.get("best_epoch") != 0
            or completed < configuration["epochs"] and last.get("stale", 0) < configuration["patience"]
            or {path.name for path in (directory / "epochs").iterdir()} != {f"epoch-{epoch}.pt" for epoch in range(1, completed + 1)}):
        raise ValueError("Completed end-head checkpoint set or stopping identity is incomplete.")
    checkpoints = []
    for epoch in range(1, completed + 1):
        path = directory / "epochs" / f"epoch-{epoch}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("configuration_sha256") != file_hash(configuration_path) or state.get("epoch") != epoch:
            raise ValueError("End-head epoch checkpoint does not match its configuration or epoch.")
        delta = {key: state.get(key) for key in ("delta_weight", "delta_bias")}
        folded, proof = fold_end_delta(parent, **delta)
        expected, actual = folded.state_dict(), state.get("model")
        if (not isinstance(actual, dict) or actual.keys() != expected.keys() or any(
                not isinstance(actual[key], torch.Tensor) or actual[key].dtype != torch.float32
                or actual[key].shape != value.shape or not torch.isfinite(actual[key]).all()
                or not torch.equal(actual[key], value) for key, value in expected.items())
                or state.get("non_end_invariance") != proof):
            raise ValueError("Alpha=1 terminal fold does not reproduce the complete checkpoint model exactly.")
        checkpoints.append({"run": str(directory), "epoch": epoch, "path": str(path),
                            "sha256": summary["completion_artifacts"][str(path.relative_to(directory))],
                            "configuration_sha256": file_hash(configuration_path), "alpha_one_fold": proof,
                            "delta": {key: value.detach().cpu().clone() for key, value in delta.items()}})
    if any(not isinstance(last.get(key), torch.Tensor) or not torch.equal(last[key], value)
           for key, value in checkpoints[-1]["delta"].items()):
        raise ValueError("Last checkpoint deltas differ from the final complete epoch.")
    return configuration, summary, checkpoints


def _reuse(output: Path, plan: dict, plan_sha: str) -> dict:
    result = _read(output / SUMMARY_NAME)
    configuration = _read(output / "configuration.json")
    if (result.get("status") not in ("parent_retained", "validation_improved")
            or result.get("configuration_sha256") != file_hash(output / "configuration.json")
            or configuration.get("plan") != plan or configuration.get("plan_sha256") != plan_sha
            or configuration.get("script_sha256") != file_hash(Path(__file__))
            or configuration.get("source_code_sha256") != source_hash()
            or configuration.get("torch_version") != torch.__version__
            or configuration.get("onnxruntime_version") != ort.__version__):
        raise ValueError("Completed trust-region search identity differs from its plan, code or runtime.")
    for path, checksum in configuration.get("input_artifacts", {}).items():
        _checked(Path(path), checksum, {})
    artifacts = result.get("completion_artifacts", {})
    required = {"configuration.json", "best.pt", "selected-delta.pt", "selected-decoder.json", "selected-validation.json",
                "parent-validation.json", "selection-matrix.json"}
    actual = {str(path.relative_to(output)) for path in output.rglob("*")
              if path.is_file() and path.name not in ("console.log", SUMMARY_NAME)}
    if not required <= artifacts.keys() or actual != set(artifacts):
        raise ValueError("Completed trust-region search artifact registration is incomplete or changed.")
    for relative, checksum in artifacts.items():
        _checked(_own_artifact(output, relative), checksum, {})
    matrix = _read(output / "selection-matrix.json")
    expected = [(row["run"], row["epoch"], row["sha256"], scale)
                for row in configuration["checkpoints"] for scale in plan["scales"]]
    observed = [(row["checkpoint"]["run"], row["checkpoint"]["epoch"], row["checkpoint"]["sha256"], row["scale"])
                for row in matrix.get("candidates", [])]
    if (matrix.get("complete") is not True or result.get("counts") != matrix.get("counts") or observed != expected
            or result["counts"].get("scale_candidates") != len(expected)
            or result.get("all_registered_checkpoint_scales_screened") is not True):
        raise ValueError("Completed trust-region enumeration or evaluation counts changed.")
    if result["status"] == "validation_improved":
        manifest = _read(output / "package/manifest.json")
        proof, comparison = _read(output / "ort-verification.json"), _read(output / "selected-ort-comparison.json")
        embedded = {**proof, "comparison_sha256": file_hash(output / "selected-ort-comparison.json"),
                    "validation_sha256": file_hash(output / "selected-ort-validation.json")}
        if (proof.get("passed") is not True or proof.get("coverage_start_bitwise_unchanged") is not True
                or comparison.get("eligible") is not True or manifest.get("modelVersion") != plan["version"]
                or manifest.get("training", {}).get("qualityAcceptance", {}).get("status") != "not_met"
                or file_hash(output / "package/manifest.json") != result.get("manifest_sha256")
                or manifest.get("training", {}).get("trustRegionSearch") != configuration
                or manifest.get("training", {}).get("cpuOrtValidation") != embedded):
            raise ValueError("Completed trust-region package lacks its unchanged full ORT upgrade proof.")
        for prefix, filename in PAYLOADS.items():
            if manifest.get(prefix + "File") != filename:
                raise ValueError("Completed trust-region package has an unsafe payload filename.")
            _checked(output / "package" / filename, manifest.get(prefix + "Sha256"), {})
    elif (output / "package").exists():
        raise ValueError("Parent-retained trust-region search must not expose a candidate package.")
    return result


def run_search(matrix_directory: Path, output: Path, version: str) -> dict:
    """Evaluate only the registered four scales of every completed terminal checkpoint, then freeze the result."""
    validate_version(version)
    if matrix_directory.is_symlink() or output.is_symlink():
        raise ValueError("Trust-region search roots cannot be symbolic links.")
    matrix_directory, output = matrix_directory.resolve(), output.resolve()
    plan_path = matrix_directory / "trust-region-plan.json"
    plan, inputs = _read(plan_path), {}
    plan_sha = file_hash(plan_path)
    if (plan.get("purpose") != "validation_only_terminal_trust_region_calibration"
            or plan.get("version") != version or Path(plan.get("output", "")) != output
            or Path(plan.get("matrix_directory", "")) != matrix_directory
            or plan.get("scales") != SCALES or plan.get("end_thresholds") != SNAP_GRID["end"]
            or plan.get("generation_grid") != "unchanged_original_75_plus_inherited"
            or plan.get("start_snap") != "unchanged_parent" or plan.get("publish") is not False
            or plan.get("full_upgrade_guards") != "all_existing_plus_exact_coverage_start"
            or plan.get("test_features_read") is not False or plan.get("only_if_matrix_has_no_qualified_upgrade") is not True
            or source_hash() != plan.get("source_code_sha256")):
        raise ValueError("Trust-region arguments, sources or grids differ from the preregistered plan.")
    if output == matrix_directory or output.is_relative_to(matrix_directory) or matrix_directory.is_relative_to(output):
        raise ValueError("Trust-region output must be separate from its protected matrix inputs.")
    if output.exists():
        if (output / SUMMARY_NAME).exists():
            return _reuse(output, plan, plan_sha)
        raise ValueError("Trust-region output already exists without a completed search; refusing overwrite.")
    _checked(plan_path, plan_sha, inputs)
    matrix = _read(_checked(matrix_directory / "matrix-plan.json", plan["matrix_plan_sha256"], inputs))
    progress_path = matrix_directory / "matrix-progress.json"
    progress = _read(_checked(progress_path, file_hash(_regular(progress_path)), inputs))
    registered, rows = matrix.get("matrix", []), progress.get("experiments", [])
    if (progress.get("status") != "complete" or not registered
            or [row.get("version") for row in rows] != [row.get("version") for row in registered]
            or len({row.get("version") for row in registered}) != len(registered)
            or any(row.get("status") != "parent_retained" or row.get("selected_epoch") != 0 for row in rows)
            or matrix.get("source_code_sha256") != plan["source_code_sha256"]
            or matrix.get("cache_corpus_sha256") != plan["cache_corpus_sha256"]
            or matrix.get("baseline_manifest_sha256") != plan["parent_manifest_sha256"]
            or matrix.get("test_features_read") is not False or matrix.get("publish") is not False):
        raise ValueError("Trust-region search requires the complete unchanged matrix with every parent retained.")
    commands = [_command(matrix_directory / (row["version"] + "-command.json"), inputs) for row in registered]
    if any(command.get(key) != commands[0].get(key) for command in commands for key in COMMAND_PATHS):
        raise ValueError("Matrix runs do not share the same fixed cache, prepared, context, feedback and capability sources.")
    command = commands[0]
    cache_root, prepared, context_root, feedback_path, capability_path = [Path(command[key]).resolve() for key in COMMAND_PATHS]
    for protected in (cache_root, prepared, context_root, capability_path.parent, *[Path(row["run"]) for row in rows]):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Trust-region output overlaps a protected source directory.")
    _checked(cache_root / "corpus.json", plan["cache_corpus_sha256"], inputs)
    cache, parent, frontend = load_frozen_parent(cache_root, prepared)
    parent_package = Path(cache["parent_initialization"]["packageDirectory"])
    _checked(parent_package / "manifest.json", plan["parent_manifest_sha256"], inputs)
    manifest = _read(parent_package / "manifest.json")
    for prefix, filename in PAYLOADS.items():
        if manifest.get(prefix + "File") != filename:
            raise ValueError("Parent package payload must use its canonical schema-v2 filename.")
        _checked(parent_package / filename, manifest.get(prefix + "Sha256"), inputs)
    if output == parent_package or output.is_relative_to(parent_package) or parent_package.is_relative_to(output):
        raise ValueError("Trust-region output overlaps the unchanged parent package.")
    _checked(prepared / "corpus.json", cache["prepared_corpus_sha256"], inputs)
    _checked(prepared / "frontend.json", cache["frontend_sha256"], inputs)
    _checked(context_root / "corpus.json", cache["context_identity"]["context_corpus_sha256"], inputs)
    _register_cache(cache_root, cache, inputs)
    _, capability_config = _capability(capability_path, matrix, cache, parent, inputs)
    first_configuration = _read(Path(rows[0]["run"]) / "configuration.json")
    train_root = _supervision(first_configuration["train_supervision"], "train", cache, inputs)
    validation_root = _supervision(first_configuration["validation_supervision"], "validation", cache, inputs)
    training = FrozenEndDataset(cache, frontend, "train", cache["parent_initialization"]["decoder"], train_root)
    validation = FrozenEndDataset(cache, frontend, "validation", cache["parent_initialization"]["decoder"], validation_root)
    if capability_config["supervision"] != training.supervision_identity:
        raise ValueError("Capacity proof and completed training used different fixed parent-slot supervision.")
    domains = Counter(training.domains)
    if "speech" in domains and "singing" in domains:
        mean = (domains["speech"] + domains["singing"]) / 2
        training.weights = [weight * mean / domains[domain] if domain in ("speech", "singing") else weight
                            for weight, domain in zip(training.weights, training.domains)]
    feedback_hash = first_configuration["feedback"]["manifest_sha256"]
    _checked(feedback_path, feedback_hash, inputs)
    spec, feedback_identity = load_feedback_spec(feedback_path, {"recordings": cache["recordings"]}, cache["prepared_corpus_sha256"])
    _, replay = replay_sampling(training, cache["recordings"], feedback_path, cache["prepared_corpus_sha256"], 0.02)
    checkpoints, baseline_files = [], []
    for row, entry, invocation in zip(rows, registered, commands, strict=True):
        directory = Path(row["run"]).resolve()
        if invocation["output"] != str(directory) or invocation["version"] != entry["version"]:
            raise ValueError("Matrix command points to a different run directory or model version.")
        for name in ("epochs", "patience", "batch_size", "device"):
            if invocation.get(name.replace("_", "-")) != str(matrix[name]):
                raise ValueError("Matrix invocation changes a shared training setting.")
        _, _, states = _validate_run(directory, row, entry, matrix, invocation, cache, training, validation,
                                     feedback_identity, replay, parent, inputs)
        checkpoints.extend(states)
        baseline_files.append(directory / "parent-validation.json")
    feedback_ids = set(feedback_identity["recording_ids"])
    records = validation.recordings + [record for record in cache["recordings"] if record["id"] in feedback_ids]
    if {record["id"] for record in records if record["split"] == "train"} != feedback_ids:
        raise ValueError("Complete reviewed training feedback outputs are required.")
    decoder = cache["parent_initialization"]["decoder"]
    zero = {"delta_weight": torch.zeros(cache["slots"], cache["context_width"], 1), "delta_bias": torch.zeros(cache["slots"])}
    baseline_all = [(record, predict_cached_end(record, **zero)) for record in records]
    baseline_outputs = [row for row in baseline_all if row[0]["split"] == "validation"]
    baseline_feedback = [row for row in baseline_all if row[0]["split"] == "train"]
    baseline_report = generation_report(baseline_outputs, decoder)
    if any(_read(path) != baseline_report for path in baseline_files):
        raise ValueError("Zero-delta current-parent baseline differs from the completed .25.1 parent validation reports.")
    baseline = refinement_summary(baseline_report)
    configuration = {"purpose": plan["purpose"], "model_version": version, "plan": plan, "plan_sha256": plan_sha,
                     "script_sha256": file_hash(Path(__file__)), "source_code_sha256": source_hash(),
                     "torch_version": torch.__version__, "onnxruntime_version": ort.__version__,
                     "cache_corpus_sha256": plan["cache_corpus_sha256"], "parent_initialization": cache["parent_initialization"],
                     "feedback": feedback_identity, "baseline": baseline, "input_artifacts": inputs,
                     "checkpoints": [{key: value for key, value in checkpoint.items() if key != "delta"}
                                     for checkpoint in checkpoints]}
    output.mkdir(parents=True)
    save_json(output / "configuration.json", configuration)
    save_json(output / "parent-validation.json", baseline_report)
    best, matrix_rows = None, []
    generation_count = 1 + math.prod(len(values) for values in GENERATION_GRID.values())
    counts = {"source_checkpoints": len(checkpoints), "scale_candidates": 0, "end_thresholds_evaluated": 0,
              "generation_evaluated": 0, "generation_pruned_by_necessary_end_guards": 0,
              "full_upgrade_comparisons": 0, "full_model_examples": 0, "ort_package_verification_attempts": 0,
              "ort_package_verifications": 0, "export_attempts": 0, "exports_completed": 0}
    for checkpoint in checkpoints:
        for scale in plan["scales"]:
            delta = {key: value * scale for key, value in checkpoint["delta"].items()}
            outputs = [(record, predict_cached_end(record, **delta)) for record in records]
            values, feedback_values = ([row for row in outputs if row[0]["split"] == split] for split in ("validation", "train"))
            directory = output / "audits" / Path(checkpoint["run"]).name / f"epoch-{checkpoint['epoch']}" / f"alpha-{scale:g}"
            selected_decoder, report, audit = select_end_head_candidate(
                baseline_outputs, values, decoder, baseline_feedback=baseline_feedback, feedback_outputs=feedback_values,
                spec=spec, directory=directory)
            save_json(directory / "selection.json", audit)
            evaluated = len(audit["generation_candidates"])
            pruned = audit.get("generation_pruned_by_necessary_end_guards", 0)
            if evaluated + pruned != generation_count:
                raise ValueError("Selection audit does not account truthfully for every original generation configuration.")
            row = {"checkpoint": {key: value for key, value in checkpoint.items() if key != "delta"}, "scale": scale,
                   "eligible": audit["selected_eligible"], "end_thresholds_evaluated": len(audit["end_thresholds"]),
                   "generation_evaluated": evaluated, "generation_pruned_by_necessary_end_guards": pruned,
                   "full_upgrade_comparisons": sum(bool(item.get("raw_eligible")) for item in audit["generation_candidates"]),
                   "summary": refinement_summary(report) if report is not None else None,
                   "reason": "all_upgrade_guards_passed" if audit["selected_eligible"] else
                             "necessary_end_guards_infeasible" if pruned else "no_generation_passes_all_upgrade_guards",
                   "search_script_sha256": configuration["script_sha256"]}
            if bool(selected_decoder is not None and report is not None) != bool(row["eligible"]):
                raise ValueError("Terminal selection returned inconsistent eligibility evidence.")
            save_json(directory / "summary.json", row)
            if report is not None:
                save_json(directory / "selected-validation.json", report)
                save_json(directory / "selected-decoder.json", selected_decoder)
            if row["eligible"] and (best is None or refinement_rank(row["summary"]) > refinement_rank(best["summary"])):
                best = {"checkpoint": checkpoint, "scale": scale, "delta": delta, "decoder": selected_decoder,
                        "report": report, "summary": row["summary"], "outputs": outputs}
            matrix_rows.append(row)
            counts["scale_candidates"] += 1
            for key in ("end_thresholds_evaluated", "generation_evaluated", "generation_pruned_by_necessary_end_guards", "full_upgrade_comparisons"):
                counts[key] += row[key]
            save_json(output / "selection-matrix.json", {"complete": False, "counts": counts, "candidates": matrix_rows})
            print(json.dumps({"event": "terminal_trust_region_candidate", **row}), flush=True)
    result = {"status": "parent_retained", "model_version": version, "baseline": baseline, "selected": baseline,
              "counts": counts, "selected_epoch": 0, "selected_scale": None, "weights_retrained": False,
              "all_registered_checkpoint_scales_screened": counts["scale_candidates"] == len(checkpoints) * len(SCALES),
              "frozen_test_read": False, "independent_quality_acceptance": False, "published": False}
    best_delta, best_decoder, best_report = zero, copy.deepcopy(decoder), baseline_report
    selected_model, fold = fold_end_delta(parent, **zero)
    if best is not None:
        selected_model, fold = fold_end_delta(parent, **best["delta"])
        examples = canonical_examples(training, [0, min(len(training) - 1, len(training) // 2)], frontend)
        identity = {"trained": True, "purpose": plan["purpose"], "weightsRetrained": False,
                    "trustRegionSearch": configuration, "sourceCheckpoint": {key: value for key, value in best["checkpoint"].items()
                                                                             if key != "delta"},
                    "terminalDeltaScale": best["scale"], "corpus_sha256": cache["prepared_corpus_sha256"],
                    "frontend_sha256": cache["frontend_sha256"], "context_identity": cache["context_identity"],
                    "qualityAcceptance": {"status": "not_met", "reason": "validation_only_historical_source_regression"}}
        package = output / "package"
        try:
            full_forward = verify_fold_examples(parent, selected_model, examples)
            if full_forward.get("passed") is not True:
                raise ValueError("Selected trust-region model failed full-forward non-end invariance.")
            counts["full_model_examples"] = len(examples)
            save_json(output / "full-forward-invariance.json", full_forward)
            counts["export_attempts"] += 1
            export_end_head_package(parent_package, selected_model, package, version=version,
                                    model_id=f"koumori-context-{version}-terminal-trust-region", decoder=best["decoder"],
                                    training=identity, examples=examples)
            counts["exports_completed"] += 1
            counts["ort_package_verification_attempts"] += 1
            ort_report, comparison, proof = verify_end_package(parent_package, package, records, frontend, decoder,
                                                              best["decoder"], spec, best["outputs"], cache["slots"])
            counts["ort_package_verifications"] += 1
        except (ValueError, RuntimeError, OSError, Fail, InvalidArgument, InvalidGraph, NoSuchFile, RuntimeException) as error:
            ort_report, comparison = {"verification_error": str(error)}, {"eligible": False, "verification_error": str(error)}
            proof = {"passed": False, "verification_error": str(error), "deployment_not_accepted": True}
        save_json(output / "selected-ort-validation.json", ort_report)
        save_json(output / "selected-ort-comparison.json", comparison)
        save_json(output / "ort-verification.json", proof)
        if proof.get("passed") is True and comparison.get("eligible") is True and proof.get("coverage_start_bitwise_unchanged") is True:
            best_delta, best_decoder, best_report = best["delta"], best["decoder"], ort_report
            manifest_path = package / "manifest.json"
            selected_manifest = _read(manifest_path)
            selected_manifest["training"]["cpuOrtValidation"] = {**proof,
                "comparison_sha256": file_hash(output / "selected-ort-comparison.json"),
                "validation_sha256": file_hash(output / "selected-ort-validation.json")}
            save_json(manifest_path, selected_manifest)
            result.update(status="validation_improved", selected=refinement_summary(ort_report),
                          selected_epoch=best["checkpoint"]["epoch"], selected_scale=best["scale"],
                          selected_source_run=best["checkpoint"]["run"], selected_source_checkpoint=identity["sourceCheckpoint"],
                          package=str(package), ort_verified=True, manifest_sha256=file_hash(manifest_path))
        else:
            if package.exists():
                package.rename(output / "rejected-package-ort")
            result["rejected_candidate"] = {"source_checkpoint": identity["sourceCheckpoint"], "scale": best["scale"], "proof": proof}
            selected_model, fold = fold_end_delta(parent, **zero)
    atomic_torch_save(output / "best.pt", {key: value.detach().cpu().clone() for key, value in selected_model.state_dict().items()})
    atomic_torch_save(output / "selected-delta.pt", best_delta)
    save_json(output / "selected-decoder.json", best_decoder)
    save_json(output / "selected-validation.json", best_report)
    save_json(output / "selection-matrix.json", {"complete": True, "counts": counts, "candidates": matrix_rows})
    for path, checksum in inputs.items():
        _checked(Path(path), checksum, {})
    if source_hash() != configuration["source_code_sha256"] or file_hash(Path(__file__)) != configuration["script_sha256"]:
        raise ValueError("Trust-region source or script changed during the finite search.")
    result.update(configuration_sha256=file_hash(output / "configuration.json"), non_end_weights=fold,
                  completion_artifacts={str(path.relative_to(output)): file_hash(path) for path in sorted(output.rglob("*"))
                                        if path.is_file() and path.name not in ("console.log", SUMMARY_NAME)})
    save_json(output / SUMMARY_NAME, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run_search(arguments.matrix_directory, arguments.output, arguments.version), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
