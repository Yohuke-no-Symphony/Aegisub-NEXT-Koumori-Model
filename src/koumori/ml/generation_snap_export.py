"""Generation-preserving schema-v3 packages with an independently trained snap head."""

from __future__ import annotations

import copy
import math
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np

from .contextual_model import ContextualTimingModel
from .end_head_export import _json_bytes, export_end_head_package
from .export import file_hash
from .initialization import _json_object, _read_regular_file
from .packages import validate_version

ARCHITECTURE = "whisper-small-generation-snap-v1"


def export_generation_snap_package(parent_package: Path, candidate: ContextualTimingModel, output: Path, *,
                                   version: str, model_id: str, snap_end_threshold: float,
                                   training: dict, examples: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Keep the parent's generation graph exact and deploy only learned end changes for snapping."""
    validate_version(version)
    if (isinstance(snap_end_threshold, bool) or not isinstance(snap_end_threshold, (int, float))
            or not math.isfinite(snap_end_threshold) or not 0 < snap_end_threshold <= 1):
        raise ValueError("Snap end threshold must be finite and in (0, 1].")
    if parent_package.is_symlink() or output.is_symlink():
        raise ValueError("Generation/snap package roots must not be symbolic links.")
    parent_package, output = parent_package.resolve(), output.resolve()
    if (output.exists() or output == parent_package or output.is_relative_to(parent_package)
            or parent_package.is_relative_to(output)):
        raise ValueError("Generation/snap export requires a new output separate from the parent package.")
    parent_manifest_bytes = _read_regular_file(parent_package / "manifest.json")
    parent_manifest = _json_object(parent_manifest_bytes, "parent manifest")
    parent_decoder_bytes = _read_regular_file(parent_package / "decoder.json")
    parent_decoder = _json_object(parent_decoder_bytes, "parent decoder")
    decoder = copy.deepcopy(parent_decoder)
    decoder["profiles"]["default"]["snapEndThreshold"] = float(snap_end_threshold)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".generation-snap-" + uuid4().hex)
    try:
        # The end exporter verifies all parent files, tensor invariance and real CPU ORT parity.
        manifest = export_end_head_package(parent_package, candidate, stage, version=version, model_id=model_id,
                                           decoder=decoder, training=training, examples=examples)
        (stage / "model.onnx").rename(stage / "snap-model.onnx")
        shutil.copyfile(parent_package / parent_manifest["modelFile"], stage / "model.onnx")
        if file_hash(stage / "model.onnx") != parent_manifest["modelSha256"]:
            raise ValueError("Generation graph changed while constructing the dual-purpose package.")
        manifest["schemaVersion"] = 3
        manifest["architecture"] = ARCHITECTURE
        manifest["snapModelFile"] = "snap-model.onnx"
        manifest["snapModelSha256"] = manifest["modelSha256"]
        manifest["modelSha256"] = parent_manifest["modelSha256"]
        manifest["generationSnapExport"] = {
            "passed": True, "generationModelBitwiseUnchanged": True,
            "generationDecoderUnchanged": True, "sharedEncoder": True,
            "encoderExecutionsPerCore": 1, "headExecutionsPerCore": 2,
            "parentManifestSha256": file_hash(parent_package / "manifest.json"),
            "parentGenerationModelSha256": parent_manifest["modelSha256"],
            "parentDecoderSha256": parent_manifest["decoderSha256"],
            "decoderChanges": {"profiles.default.snapEndThreshold": float(snap_end_threshold)},
            "routing": {"segments": "model.onnx", "boundaries": "snap-model.onnx"},
            "fullValidationVerified": False, "independentQualityAcceptance": False,
        }
        if (_read_regular_file(parent_package / "manifest.json") != parent_manifest_bytes
                or _read_regular_file(parent_package / "decoder.json") != parent_decoder_bytes):
            raise ValueError("Parent metadata changed during generation/snap export.")
        (stage / "manifest.json").write_bytes(_json_bytes(manifest))
        if output.exists() or output.is_symlink():
            raise ValueError("Generation/snap output appeared during export; refusing to overwrite it.")
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)
