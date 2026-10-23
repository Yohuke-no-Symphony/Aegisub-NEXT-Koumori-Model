"""Reproducible promotion candidates from completed frozen-end training checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidGraph,
    NoSuchFile,
    RuntimeException,
)

from .end_head_core import fold_end_delta, load_frozen_parent, predict_cached_end, verify_fold_examples
from .end_head_training import _reuse
from .export import file_hash
from .feedback import load_feedback_spec
from .frontend import context_window, normalize, save_json
from .generation_snap_export import export_generation_snap_package
from .generation_snap_validation import _package_snapshot, verify_generation_snap_package
from .initialization import _json_object, _read_regular_file
from .packages import validate_version
from .selection import refinement_summary
from .train import source_hash


def _snapshot_hash(directory: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(directory.glob("*.py"))
    if not files:
        raise ValueError("The completed training source snapshot is missing.")
    for path in files:
        digest.update(path.name.encode())
        digest.update(_read_regular_file(path))
    return digest.hexdigest()


def _completed(output: Path, configuration: dict) -> dict:
    result = json.loads((output / "generation-snap-summary.json").read_text())
    if result.get("configuration_sha256") != file_hash(output / "configuration.json"):
        raise ValueError("Completed generation/snap configuration changed.")
    if json.loads((output / "configuration.json").read_text()) != configuration:
        raise ValueError("Completed generation/snap inputs changed; use a new version directory.")
    expected = result.get("completion_artifacts", {})
    actual = {str(path.relative_to(output)) for path in output.rglob("*")
              if path.is_file() and str(path.relative_to(output)) not in ("generation-snap-summary.json", "console.log")}
    if not expected or actual != set(expected):
        raise ValueError("Completed generation/snap evidence set changed.")
    for relative, checksum in expected.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or (output / path).is_symlink() or file_hash(output / path) != checksum:
            raise ValueError("Completed generation/snap artifact changed.")
    if result.get("status") not in ("validation_improved", "candidate_rejected"):
        raise ValueError("Completed generation/snap result is invalid.")
    proof = json.loads((output / "ort-verification.json").read_text())
    comparison = json.loads((output / "selected-ort-comparison.json").read_text())
    report = json.loads((output / "selected-ort-validation.json").read_text())
    selected = refinement_summary(report) if "recordings" in report else None
    if (result.get("selected") != selected or result.get("model_version") != configuration["model_version"]
            or result.get("selected_epoch") != configuration["selected_epoch"]):
        raise ValueError("Completed generation/snap summary differs from its verified report/configuration.")
    passed = comparison.get("eligible") is True and all(proof.get(key) is True for key in (
        "generation_probabilities_bitwise_unchanged", "snap_coverage_start_bitwise_unchanged", "probability_parity"))
    if (proof.get("passed") is not passed or result.get("ort_verified") is not passed
            or (result["status"] == "validation_improved") is not passed
            or _snapshot_hash(output / "source-snapshot") != configuration["source_code_sha256"]):
        raise ValueError("Completed generation/snap result is inconsistent with its deployment evidence.")
    if passed:
        package = output / "package"
        manifest = json.loads((package / "manifest.json").read_text())
        acceptance = manifest.get("training", {}).get("cpuOrtValidation", {})
        if (result.get("package") != str(package) or (output / "rejected-package").exists()
                or result.get("manifest_sha256") != file_hash(package / "manifest.json")
                or manifest.get("schemaVersion") != 3 or manifest.get("modelVersion") != configuration["model_version"]
                or manifest.get("training", {}).get("configuration") != configuration
                or manifest.get("training", {}).get("sourceCheckpoint") != {
                    "path": configuration["source_checkpoint"], "sha256": configuration["source_checkpoint_sha256"]}
                or manifest.get("generationSnapExport", {}).get("fullValidationVerified") is not True
                or any(acceptance.get(key) != value for key, value in proof.items())
                or acceptance.get("comparison_sha256") != file_hash(output / "selected-ort-comparison.json")
                or acceptance.get("validation_sha256") != file_hash(output / "selected-ort-validation.json")):
            raise ValueError("Completed generation/snap package is not bound to its final ORT evidence.")
        _, parent_hashes = _package_snapshot(Path(configuration["parent_package"]), False)
        _, candidate_hashes = _package_snapshot(package, True)
        candidate_proof = proof.get("candidate_package_sha256", {})
        if (proof.get("parent_package_sha256") != parent_hashes
                or proof.get("candidate_manifest_phase") != "before_adding_verification_metadata"
                or set(candidate_proof) != set(candidate_hashes)
                or any(candidate_proof[name] != checksum for name, checksum in candidate_hashes.items()
                       if name != "manifest.json")
                or parent_hashes["manifest.json"] != configuration["parent_manifest_sha256"]):
            raise ValueError("Completed generation/snap payloads differ from the actual ORT verification snapshot.")
    elif result.get("package") is not None or (output / "package").exists() or not (output / "rejected-package").is_dir():
        raise ValueError("Rejected generation/snap package was not isolated.")
    return result


def build_generation_snap(cache_root: Path, prepared: Path, checkpoint: Path, output: Path, *,
                          version: str, feedback_manifest: Path, snap_end_threshold: float = .25) -> dict:
    """Export a verified endpoint checkpoint as a generation-preserving dual-head candidate, without publishing."""
    validate_version(version)
    if (isinstance(snap_end_threshold, bool) or not isinstance(snap_end_threshold, (int, float))
            or not math.isfinite(snap_end_threshold) or not 0 < snap_end_threshold <= 1):
        raise ValueError("Snap end threshold must be finite and in (0, 1].")
    if checkpoint.is_symlink() or output.is_symlink():
        raise ValueError("Generation/snap checkpoint and output cannot be symbolic links.")
    cache_root, prepared, checkpoint, output = [path.resolve() for path in (cache_root, prepared, checkpoint, output)]
    source_run = checkpoint.parent.parent
    source_configuration = _json_object(_read_regular_file(source_run / "configuration.json"), "training configuration")
    source_summary = _reuse(source_run, source_configuration)
    if (source_configuration.get("purpose") != "validation_only_frozen_terminal_output_training"
            or _snapshot_hash(source_run / "source-snapshot") != source_configuration.get("source_code_sha256")):
        raise ValueError("Generation/snap input must be a completed, source-verified frozen-end training run.")
    cache, parent, frontend = load_frozen_parent(cache_root, prepared)
    parent_package = Path(cache["parent_initialization"]["packageDirectory"])
    for source in (source_run, cache_root, prepared, parent_package):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Generation/snap output must be separate from all source inputs.")
    for key in ("parent_initialization", "prepared_corpus_sha256", "frontend_sha256", "context_identity"):
        if source_configuration.get(key) != cache.get(key):
            raise ValueError(f"Generation/snap training/cache identity differs: {key}")
    if source_configuration.get("cache_corpus_sha256") != file_hash(cache_root / "corpus.json"):
        raise ValueError("Generation/snap cache checksum differs from the training input.")
    spec, feedback_identity = load_feedback_spec(feedback_manifest, cache, cache["prepared_corpus_sha256"])
    if feedback_identity != source_configuration.get("feedback"):
        raise ValueError("Generation/snap feedback identity differs from the training input.")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    last = torch.load(source_run / "last.pt", map_location="cpu", weights_only=True)
    if (state.get("configuration_sha256") != file_hash(source_run / "configuration.json")
            or type(state.get("epoch")) is not int or state["epoch"] < 1
            or type(last.get("epoch")) is not int or state["epoch"] > last["epoch"]
            or checkpoint != source_run / "epochs" / f"epoch-{state['epoch']}.pt"
            or source_summary["completion_artifacts"].get(str(checkpoint.relative_to(source_run))) != file_hash(checkpoint)):
        raise ValueError("Generation/snap checkpoint does not belong to its source training configuration/epoch.")
    candidate, invariant = fold_end_delta(parent, state["delta_weight"], state["delta_bias"])
    if (not invariant["changed_end_rows"] or state.get("model", {}).keys() != candidate.state_dict().keys()
            or any(not torch.equal(value, state["model"][key]) for key, value in candidate.state_dict().items())):
        raise ValueError("Generation/snap checkpoint is not exactly the folded nonzero end-only delta.")
    configuration = {"purpose": "validation_only_generation_preserving_snap_build", "model_version": version,
                     "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": file_hash(checkpoint),
                     "source_configuration_sha256": file_hash(source_run / "configuration.json"),
                     "source_completion_sha256": file_hash(source_run / "end-head-summary.json"),
                     "source_training_status": source_summary["status"], "selected_epoch": state["epoch"],
                     "cache_corpus_sha256": file_hash(cache_root / "corpus.json"),
                     "parent_package": str(parent_package),
                     "parent_manifest_sha256": file_hash(parent_package / "manifest.json"),
                     "feedback": feedback_identity, "snap_end_threshold": float(snap_end_threshold),
                     "source_code_sha256": source_hash(), "test_features_read": False,
                     "independent_quality_acceptance": False, "publish": False}
    if output.exists():
        return _completed(output, configuration)
    output.mkdir(parents=True)
    save_json(output / "configuration.json", configuration)
    snapshot = output / "source-snapshot"
    snapshot.mkdir()
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    train_records = [record for record in cache["recordings"] if record["split"] == "train"]
    examples = []
    for record in train_records[:2]:
        raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
        context = np.load(record["context_features_path"], mmap_mode="r", allow_pickle=False)
        examples.append((context_window(normalize(raw[:1536], frontend), 0, frontend), context[0].copy()))
    save_json(output / "full-forward-invariance.json", verify_fold_examples(parent, candidate, examples))
    identity = {"trained": True, "purpose": configuration["purpose"], "configuration": configuration,
                "corpus_sha256": cache["prepared_corpus_sha256"], "frontend_sha256": cache["frontend_sha256"],
                "context_identity": cache["context_identity"], "selectedEpoch": state["epoch"],
                "sourceCheckpoint": {"path": str(checkpoint), "sha256": file_hash(checkpoint)},
                "qualityAcceptance": {"status": "not_met", "reason": "historical_source_regression_without_independent_acceptance"}}
    package = output / "package"
    manifest = export_generation_snap_package(
        parent_package, candidate, package, version=version, model_id=f"koumori-generation-snap-{version}",
        snap_end_threshold=snap_end_threshold, training=identity, examples=examples)
    feedback_ids = set(feedback_identity["recording_ids"])
    records = [record for record in cache["recordings"] if record["split"] == "validation"] + [
        record for record in cache["recordings"] if record["id"] in feedback_ids]
    expected_generation = [(record, predict_cached_end(
        record, torch.zeros_like(state["delta_weight"]), torch.zeros_like(state["delta_bias"]))) for record in records]
    expected_snap = [(record, predict_cached_end(record, state["delta_weight"], state["delta_bias"])) for record in records]
    try:
        report, comparison, proof = verify_generation_snap_package(
            parent_package, package, records, frontend, spec, expected_generation, expected_snap)
    except (ValueError, RuntimeError, OSError, Fail, InvalidArgument, InvalidGraph, NoSuchFile, RuntimeException) as error:
        report = {"verification_error": str(error)}
        comparison = {"eligible": False, "verification_error": str(error)}
        proof = {"passed": False, "verification_error": str(error),
                 "generation_probabilities_bitwise_unchanged": False,
                 "snap_coverage_start_bitwise_unchanged": False, "probability_parity": False,
                 "deployment_not_accepted": True, "test_features_read": False}
    save_json(output / "selected-ort-validation.json", report)
    save_json(output / "selected-ort-comparison.json", comparison)
    save_json(output / "ort-verification.json", proof)
    if proof["passed"]:
        manifest["generationSnapExport"]["fullValidationVerified"] = True
        manifest["training"]["cpuOrtValidation"] = {
            **proof, "comparison_sha256": file_hash(output / "selected-ort-comparison.json"),
            "validation_sha256": file_hash(output / "selected-ort-validation.json")}
        save_json(package / "manifest.json", manifest)
    else:
        package.rename(output / "rejected-package")
    result = {"status": "validation_improved" if proof["passed"] else "candidate_rejected",
              "model_version": version, "selected_epoch": state["epoch"],
              "selected": refinement_summary(report) if "recordings" in report else None,
              "ort_verified": proof["passed"], "package": str(package) if proof["passed"] else None,
              "manifest_sha256": file_hash(package / "manifest.json") if proof["passed"] else None,
              "generation_model_unchanged": proof["generation_probabilities_bitwise_unchanged"],
              "trainable_parameters": invariant["delta_parameter_count"],
              "independent_quality_acceptance": False, "test_features_read": False, "published": False,
              "configuration_sha256": file_hash(output / "configuration.json"),
              "completion_artifacts": {str(path.relative_to(output)): file_hash(path)
                                       for path in sorted(output.rglob("*")) if path.is_file()}}
    save_json(output / "generation-snap-summary.json", result)
    return result
