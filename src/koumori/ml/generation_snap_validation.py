"""Real paired-head CPU ORT verification with the unchanged upgrade policy."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .candidate_comparison import compare_candidate_outputs, generation_snap_report
from .contextual_calibration import _predict_ort
from .end_head_export import _session
from .export import file_hash
from .generation_snap_export import ARCHITECTURE
from .initialization import _json_object, _read_regular_file

PAYLOADS = (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
            ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
            ("encoderLicense", "WHISPER-LICENSE.txt"))


def _package_snapshot(package: Path, dual: bool) -> tuple[dict, dict]:
    if package.is_symlink() or not package.is_dir():
        raise ValueError("Verification requires a regular model package directory.")
    payload = _read_regular_file(package / "manifest.json")
    manifest = _json_object(payload, "verification manifest")
    if type(manifest.get("schemaVersion")) is not int or manifest["schemaVersion"] != (3 if dual else 2):
        raise ValueError("Generation/snap verification requires a schema-v2 parent and schema-v3 candidate.")
    if manifest.get("architecture") != (ARCHITECTURE if dual else "whisper-small-local-fusion-v1"):
        raise ValueError("Generation/snap candidate architecture is invalid.")
    hashes = {"manifest.json": hashlib.sha256(payload).hexdigest()}
    bindings = (*PAYLOADS, ("snapModel", "snap-model.onnx")) if dual else PAYLOADS
    for prefix, filename in bindings:
        if manifest.get(prefix + "File") != filename:
            raise ValueError("Verification payloads must have the canonical direct-child names.")
        path = package / filename
        if path.is_symlink() or not path.is_file() or file_hash(path) != manifest.get(prefix + "Sha256"):
            raise ValueError(f"Verification package payload hash changed: {filename}")
        hashes[filename] = manifest[prefix + "Sha256"]
    return manifest, hashes


def _expected(records: list, outputs: list, slots: int) -> dict:
    if len(records) != len(outputs):
        raise ValueError("Expected outputs must exactly cover the ordered verification recordings.")
    result = {}
    for record, (identity, values) in zip(records, outputs, strict=True):
        if (record != identity or record["id"] in result or not isinstance(values, np.ndarray)
                or values.ndim != 3 or values.shape[1:] != (slots, 3) or not values.shape[0]
                or values.dtype != np.float32 or not np.isfinite(values).all()
                or np.any(values < 0) or np.any(values > 1)):
            raise ValueError("Expected outputs have inconsistent identities, shapes or probabilities.")
        result[record["id"]] = values
    return result


def verify_generation_snap_package(parent_package: Path, package: Path, records: list, frontend: dict,
                                   spec: dict, expected_generation_outputs: list,
                                   expected_snap_outputs: list) -> tuple[dict, dict, dict]:
    """Run both exported heads and the parent over every validation/reviewed recording before promotion."""
    if not records or any(record.get("split") not in ("train", "validation") for record in records):
        raise ValueError("Generation/snap verification cannot read test features.")
    parent, parent_hashes = _package_snapshot(parent_package, False)
    manifest, hashes = _package_snapshot(package, True)
    if any(manifest.get(key) != parent.get(key) for key in (
            "inputName", "contextInputName", "outputName", "encoderInputName", "encoderOutputName",
            "inputFrames", "outputFrames", "contextFrames", "featureCount", "sampleRate", "slots", "channels")):
        raise ValueError("Generation/snap tensor contract must match the verified parent.")
    for filename in ("model.onnx", "frontend.json", "encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt"):
        if hashes[filename] != parent_hashes[filename]:
            raise ValueError("Generation/snap package changed a frozen generation or encoder payload.")
    if json.loads((package / "frontend.json").read_text()) != frontend:
        raise ValueError("Verification frontend differs from the exported frontend.")
    parent_decoder = json.loads((parent_package / "decoder.json").read_text())
    decoder = json.loads((package / "decoder.json").read_text())
    permitted_decoder = copy.deepcopy(parent_decoder)
    permitted_decoder["profiles"]["default"]["snapEndThreshold"] = decoder["profiles"]["default"]["snapEndThreshold"]
    if decoder != permitted_decoder:
        raise ValueError("Generation/snap export changed generation decoder behavior.")
    slots = manifest["slots"]
    expected_generation = _expected(records, expected_generation_outputs, slots)
    expected_snap = _expected(records, expected_snap_outputs, slots)
    parent_session = _session(parent_package / "model.onnx", slots)
    generation_session = _session(package / "model.onnx", slots)
    snap_session = _session(package / "snap-model.onnx", slots)
    old_outputs, generation_outputs, snap_outputs, errors = [], [], [], {}
    exact, non_end_exact, parity = True, True, True
    for record in records:
        old = _predict_ort(parent_session, record, frontend, slots)
        generation = _predict_ort(generation_session, record, frontend, slots)
        snap = _predict_ort(snap_session, record, frontend, slots)
        identity = record["id"]
        if generation.shape != expected_generation[identity].shape or snap.shape != expected_snap[identity].shape:
            raise ValueError("Exported output frame count differs from the verified cache.")
        exact &= np.array_equal(old, generation)
        non_end_exact &= np.array_equal(old[..., :2], snap[..., :2])
        errors[identity] = {
            "generation": float(np.max(np.abs(generation - expected_generation[identity]))),
            "snap": float(np.max(np.abs(snap - expected_snap[identity])))}
        parity &= np.allclose(generation, expected_generation[identity], atol=1e-5, rtol=1e-4)
        parity &= np.allclose(snap, expected_snap[identity], atol=1e-5, rtol=1e-4)
        old_outputs.append((record, old))
        generation_outputs.append((record, generation))
        snap_outputs.append((record, snap))
    def validation(outputs):
        return [item for item in outputs if item[0]["split"] == "validation"]

    def feedback(outputs):
        return [item for item in outputs if item[0]["split"] == "train"]

    comparison = compare_candidate_outputs(
        validation(old_outputs), validation(generation_outputs), parent_decoder, decoder,
        candidate_snap_outputs=validation(snap_outputs), feedback_spec=spec,
        baseline_feedback_outputs=feedback(old_outputs), candidate_feedback_outputs=feedback(generation_outputs),
        candidate_feedback_snap_outputs=feedback(snap_outputs))
    report = generation_snap_report(validation(generation_outputs), validation(snap_outputs), decoder)
    if (_package_snapshot(parent_package, False)[1] != parent_hashes
            or _package_snapshot(package, True)[1] != hashes):
        raise ValueError("Model packages changed during full CPU verification.")
    proof = {"passed": bool(exact and non_end_exact and parity and comparison["eligible"]),
             "provider": "CPUExecutionProvider", "generation_probabilities_bitwise_unchanged": bool(exact),
             "snap_coverage_start_bitwise_unchanged": bool(non_end_exact), "probability_parity": bool(parity),
             "maximum_probability_errors": errors, "absolute_tolerance": 1e-5, "relative_tolerance": 1e-4,
             "full_validation_recordings": len(validation(generation_outputs)),
             "reviewed_training_recordings": len(feedback(generation_outputs)),
             "parent_package_sha256": parent_hashes, "candidate_package_sha256": hashes,
             "candidate_manifest_phase": "before_adding_verification_metadata",
             "routing": {"generation": "model.onnx", "snap": "snap-model.onnx", "shared_encoder": "encoder.onnx"},
             "independent_quality_acceptance": False, "test_features_read": False}
    return report, comparison, proof
