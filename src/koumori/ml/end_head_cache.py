"""Verified, immutable frozen-fusion caches for end-head-only training."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import onnx
import torch
from google.protobuf.message import DecodeError

from .context_features import _exclusive_lock
from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ARCHITECTURE, ContextualTimingModel
from .contextual_training import load_contextual_corpus
from .export import file_hash
from .frontend import context_window, normalize
from .initialization import _json_object, _read_regular_file, _sha256_text

CACHE_CONTRACT = "frozen-context-end-head-v1"
PAYLOAD_NAMES = ("fused", "acoustic", "parent")
EXTRACTION_SOURCES = ("end_head_cache.py", "contextual_model.py", "model.py", "frontend.py",
                      "contextual_training.py", "contextual_initialization.py", "initialization.py",
                      "context_features.py")


def _document_sha256(document: dict) -> str:
    content = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(content).hexdigest()


def _read_json(path: Path) -> dict:
    return _json_object(_read_regular_file(path), path.name)


def _atomic_write(path: Path, content: bytes) -> None:
    partial = path.with_name("." + path.name + ".partial")
    if partial.exists() or partial.is_symlink():
        raise ValueError(f"Uncleared end-head cache temporary file: {partial}")
    try:
        with partial.open("xb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)


def _atomic_json(path: Path, document: dict) -> None:
    _atomic_write(path, (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())


def _load_parent(package: Path, prepared: Path, context_identity: dict) -> tuple[ContextualTimingModel, dict, dict]:
    manifest = _read_json(package / "manifest.json")
    if (manifest.get("schemaVersion") != 2 or manifest.get("architecture") != ARCHITECTURE
            or type(manifest.get("slots")) is not int or not 1 <= manifest["slots"] <= 6):
        raise ValueError("End-head extraction requires a schema-v2 fusion package.")
    model_path = package / "model.onnx"
    model_bytes = _read_regular_file(model_path)
    if hashlib.sha256(model_bytes).hexdigest() != _sha256_text(manifest.get("modelSha256"), "modelSha256"):
        raise ValueError("End-head extraction parent model hash changed.")
    try:
        proto = onnx.load_model_from_string(model_bytes)
    except DecodeError as error:
        raise ValueError("Invalid end-head extraction parent ONNX model.") from error
    dimensions = {tensor.name: list(tensor.dims) for tensor in proto.graph.initializer}
    acoustic = dimensions.get("model.local.projection.weight", [])
    fusion = dimensions.get("model.context_projection.weight", [])
    if (len(acoustic) != 3 or acoustic[1:] != [82, 1] or not 1 <= acoustic[0] <= 1024
            or len(fusion) != 3 or fusion[1:] != [768, 1] or not 1 <= fusion[0] <= 1024):
        raise ValueError("End-head extraction parent dimensions differ from the fusion architecture.")
    model = ContextualTimingModel(manifest["slots"], width=acoustic[0], context_width=fusion[0])
    state, identity = load_contextual_initial_weights(
        package, model, file_hash(prepared / "corpus.json"), file_hash(prepared / "frontend.json"),
        context_identity["encoder_sha256"], context_identity["encoder_frontend_sha256"])
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model, state, identity


def _input_identity(record: dict) -> dict:
    if record.get("split") not in ("train", "validation"):
        raise ValueError("End-head extraction never reads frozen test features.")
    if (not isinstance(record.get("id"), str) or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", record["id"]) is None
            or type(record.get("frame_count")) is not int or record["frame_count"] < 1):
        raise ValueError("End-head extraction requires a safe recording ID and positive frame count.")
    paths = {name: Path(record[field]) for name, field in (("features", "features_path"),
                                                         ("context_features", "context_features_path"))}
    for path in paths.values():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"End-head input must be an existing regular file: {path}")
    hashes = {name + "_sha256": file_hash(path) for name, path in paths.items()}
    if hashes["context_features_sha256"] != record.get("context_features_sha256"):
        raise ValueError("End-head input context SHA-256 differs from its frozen metadata.")
    cores = math.ceil(record["frame_count"] / 1024)
    for name, shape in (("features", (record["frame_count"], 82)), ("context_features", (cores, 768, 512))):
        values = np.load(paths[name], mmap_mode="r", allow_pickle=False)
        if values.shape != shape or values.dtype != np.float32:
            raise ValueError(f"End-head {name} input has incompatible shape or dtype.")
        block = 16384 if name == "features" else 16
        for begin in range(0, len(values), block):
            if not np.isfinite(values[begin:begin + block]).all():
                raise ValueError(f"End-head {name} input contains nonfinite values.")
    return {"recording_id": record["id"], "split": record["split"], "metadata_sha256": _document_sha256(record),
            **hashes}


def _expected_shapes(record: dict, model: ContextualTimingModel) -> dict:
    cores = math.ceil(record["frame_count"] / 1024)
    return {"fused": [cores, model.context_width, 1024],
            "acoustic": [cores, model.slots, 3, 1024], "parent": [cores, model.slots, 3, 1024]}


def _validate_children(directory: Path, allowed: set[str]) -> None:
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"End-head cache requires a real directory: {directory}")
    for path in directory.iterdir():
        if path.name not in allowed or path.is_symlink():
            raise ValueError(f"Unknown or unsafe end-head cache content: {path}")


def _validate_payload(path: Path, shape: list[int], checksum: str) -> None:
    if path.is_symlink() or not path.is_file() or file_hash(path) != checksum:
        raise ValueError(f"End-head cache payload SHA-256 mismatch: {path}")
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if list(values.shape) != shape or values.dtype != np.float32:
        raise ValueError(f"End-head cache payload shape or dtype changed: {path}")
    for begin in range(0, len(values), 16):
        if not np.isfinite(values[begin:begin + 16]).all():
            raise ValueError(f"End-head cache contains nonfinite values: {path}")


def _record_metadata(directory: Path, record: dict, source: dict, shapes: dict,
                     configuration_sha256: str) -> dict:
    metadata = _read_json(directory / "metadata.json")
    expected = {"schema_version": 1, "cache_contract": CACHE_CONTRACT, "complete": True,
                "configuration_sha256": configuration_sha256, "input_identity": source}
    if (metadata.get("complete") is not True or type(metadata.get("schema_version")) is not int
            or set(metadata) != {*expected, "payloads"}
            or any(metadata.get(key) != value for key, value in expected.items())
            or not isinstance(metadata.get("payloads"), dict) or set(metadata["payloads"]) != set(PAYLOAD_NAMES)):
        raise ValueError("End-head committed recording metadata identity changed.")
    for name, shape in shapes.items():
        payload = metadata["payloads"][name]
        if (not isinstance(payload, dict) or set(payload) != {"file", "sha256", "shape", "dtype"}
                or payload.get("file") != name + ".npy" or payload.get("shape") != shape
                or payload.get("dtype") != "float32"):
            raise ValueError("End-head committed payload metadata changed.")
        _validate_payload(directory / payload["file"], shape, _sha256_text(payload.get("sha256"), "payload sha256"))
    result = {**record, "end_cache_contract": CACHE_CONTRACT,
              "end_cache_key": _document_sha256({"configuration_sha256": configuration_sha256, "input_identity": source}),
              "end_cache_dtype": "float32", "end_cache_metadata_path": str(directory / "metadata.json"),
              "end_cache_metadata_sha256": file_hash(directory / "metadata.json")}
    for name, payload in metadata["payloads"].items():
        result.update({f"end_cache_{name}_path": str(directory / payload["file"]),
                       f"end_cache_{name}_sha256": payload["sha256"], f"end_cache_{name}_shape": payload["shape"]})
    return result


def _extract_record(model: ContextualTimingModel, record: dict, frontend: dict,
                    directory: Path, shapes: dict, device: str) -> None:
    raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
    contexts = np.load(record["context_features_path"], mmap_mode="r", allow_pickle=False)
    arrays = {}
    try:
        for name, shape in shapes.items():
            arrays[name] = np.lib.format.open_memmap(directory / ("." + name + ".npy.partial"),
                                                     mode="w+", dtype=np.float32, shape=tuple(shape))
        last_progress = time.monotonic()
        with torch.inference_mode():
            for core, begin in enumerate(range(0, len(raw), 1024)):
                left, right = max(0, begin - 512), min(len(raw), begin + 1536)
                local = context_window(normalize(raw[left:right], frontend), begin - left, frontend)
                features = torch.from_numpy(local[None]).to(device)
                context = torch.from_numpy(np.array(contexts[core:core + 1], dtype=np.float32, copy=True)).to(device)
                acoustic, fused = model.encode(features, context)
                correction = model.correction(fused)
                parent = (acoustic.reshape(1, model.slots * 3, 1024) + correction).reshape(1, model.slots, 3, 1024)
                values = {"fused": fused, "acoustic": acoustic, "parent": parent}
                for name, value in values.items():
                    actual = value.detach().cpu().numpy()
                    if (list(actual.shape) != [1, *shapes[name][1:]] or actual.dtype != np.float32
                            or not np.isfinite(actual).all()):
                        raise ValueError("End-head extraction returned incompatible or nonfinite features.")
                    arrays[name][core] = actual[0]
                if time.monotonic() - last_progress >= 30:
                    print(json.dumps({"event": "end_head_cache", "recording": record["id"], "split": record["split"],
                                      "completed_cores": core + 1, "total_cores": shapes["fused"][0]}), flush=True)
                    last_progress = time.monotonic()
    finally:
        for array in arrays.values():
            array.flush()
            array._mmap.close()
    for name in shapes:
        partial = directory / ("." + name + ".npy.partial")
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        partial.replace(directory / (name + ".npy"))


def prepare_end_head_cache(prepared: Path, context_root: Path, parent_package: Path,
                           output: Path, device: str = "cpu") -> dict:
    """Extract or strictly reuse canonical frozen parent features for train and validation only."""
    for path in (prepared, context_root, parent_package, output):
        if path.is_symlink():
            raise ValueError("End-head cache roots cannot be symbolic links.")
    prepared, context_root, parent_package, output = (path.resolve() for path in
                                                     (prepared, context_root, parent_package, output))
    if any(output == path or output.is_relative_to(path) or path.is_relative_to(output)
           for path in (prepared, context_root, parent_package)):
        raise ValueError("End-head cache output must be separate from source resources.")
    _, records, frontend, context_identity = load_contextual_corpus(prepared, context_root)
    if not records or any(record.get("split") not in ("train", "validation") for record in records):
        raise ValueError("End-head extraction requires only train and validation recordings.")
    model, parent_state, parent_identity = _load_parent(parent_package, prepared, context_identity)
    sources = [_input_identity(record) for record in records]
    if len({source["recording_id"] for source in sources}) != len(sources):
        raise ValueError("End-head recording identities must be unique.")
    state_buffer = io.BytesIO()
    np.savez(state_buffer, **{key: value.detach().cpu().numpy() for key, value in parent_state.items()})
    state_bytes = state_buffer.getvalue()
    state_sha = hashlib.sha256(state_bytes).hexdigest()
    configuration = {"schema_version": 1, "cache_contract": CACHE_CONTRACT,
                     "prepared_corpus_sha256": file_hash(prepared / "corpus.json"),
                     "frontend_sha256": file_hash(prepared / "frontend.json"), "context_identity": context_identity,
                     "parent_initialization": parent_identity, "parent_state_sha256": state_sha,
                     "slots": model.slots, "local_width": model.width, "context_width": model.context_width,
                     "device": device, "torch_version": torch.__version__, "dtype": "float32", "core_frames": 1024,
                     "known_and_unknown_padding_preserved": True, "frozen_test_read": False,
                     "extraction_source_sha256": {name: file_hash(Path(__file__).parent / name)
                                                   for name in EXTRACTION_SOURCES}, "inputs": sources}
    allowed_top = {"configuration.json", "corpus.json", "parent-state.npz", "recordings", "extraction.lock",
                   ".configuration.json.partial", ".corpus.json.partial", ".parent-state.npz.partial"}
    if output.exists():
        _validate_children(output, allowed_top)
        if not (output / "configuration.json").is_file():
            raise ValueError("Existing end-head cache has no committed configuration; refusing unknown contents.")
    output.mkdir(parents=True, exist_ok=True)
    with _exclusive_lock(output / "extraction.lock"):
        _validate_children(output, allowed_top)
        configuration_path = output / "configuration.json"
        if configuration_path.exists():
            if _read_json(configuration_path) != configuration:
                raise ValueError("End-head cache configuration identity changed; use a new output directory.")
        else:
            _atomic_json(configuration_path, configuration)
        configuration_sha = file_hash(configuration_path)
        existing = _read_json(output / "corpus.json") if (output / "corpus.json").exists() else None
        for filename in ("configuration.json", "corpus.json", "parent-state.npz"):
            partial = output / ("." + filename + ".partial")
            if partial.exists():
                partial.unlink()
        state_path = output / "parent-state.npz"
        if state_path.exists():
            if file_hash(state_path) != state_sha:
                raise ValueError("End-head parent state SHA-256 changed.")
        elif existing is not None:
            raise ValueError("Complete end-head cache is missing its parent state.")
        else:
            _atomic_write(state_path, state_bytes)
        recordings_root = output / "recordings"
        if recordings_root.exists():
            _validate_children(recordings_root, {record["id"] for record in records})
        else:
            recordings_root.mkdir()
        model.to(device).eval().requires_grad_(False)
        augmented = []
        for record, source in zip(records, sources, strict=True):
            directory = recordings_root / record["id"]
            directory.mkdir(exist_ok=True)
            shapes = _expected_shapes(record, model)
            allowed = {"metadata.json", ".metadata.json.partial", *(name + ".npy" for name in PAYLOAD_NAMES),
                       *("." + name + ".npy.partial" for name in PAYLOAD_NAMES)}
            _validate_children(directory, allowed)
            if (directory / "metadata.json").exists():
                if any(path.name.startswith(".") for path in directory.iterdir()):
                    raise ValueError("Committed end-head recording contains unexpected temporary files.")
            else:
                if existing is not None:
                    raise ValueError("Complete end-head cache is missing committed recording metadata.")
                for path in directory.iterdir():
                    if not path.is_file():
                        raise ValueError("End-head temporary payloads must be regular files.")
                    path.unlink()
                _extract_record(model, record, frontend, directory, shapes, device)
                for key, path_key in (("features_sha256", "features_path"),
                                      ("context_features_sha256", "context_features_path")):
                    if file_hash(Path(record[path_key])) != source[key]:
                        raise ValueError("End-head extraction input changed while generating the cache.")
                metadata = {"schema_version": 1, "cache_contract": CACHE_CONTRACT, "complete": True,
                            "configuration_sha256": configuration_sha, "input_identity": source,
                            "payloads": {name: {"file": name + ".npy", "sha256": file_hash(directory / (name + ".npy")),
                                                "shape": shape, "dtype": "float32"} for name, shape in shapes.items()}}
                _atomic_json(directory / "metadata.json", metadata)
            current = _record_metadata(directory, record, source, shapes, configuration_sha)
            if existing is not None:
                previous = existing.get("recordings", [])
                if len(previous) <= len(augmented) or previous[len(augmented)] != current:
                    raise ValueError("Complete end-head corpus recording metadata or hashes changed.")
            augmented.append(current)
            print(json.dumps({"event": "end_head_cache_recording", "recording": record["id"], "split": record["split"],
                              "completed_recordings": len(augmented), "total_recordings": len(records),
                              "cores": shapes["fused"][0]}), flush=True)
        snapshots = ((prepared / "corpus.json", configuration["prepared_corpus_sha256"]),
                     (prepared / "frontend.json", configuration["frontend_sha256"]),
                     (context_root / "corpus.json", context_identity["context_corpus_sha256"]),
                     (parent_package / "manifest.json", parent_identity["manifestSha256"]),
                     (parent_package / parent_identity["modelFile"], parent_identity["modelSha256"]))
        if any(path.is_symlink() or not path.is_file() or file_hash(path) != checksum for path, checksum in snapshots):
            raise ValueError("End-head source metadata or parent identity changed during extraction.")
        result = {"schema_version": 1, "cache_contract": CACHE_CONTRACT, "complete": True, "frozen_test_read": False,
                  "slots": model.slots, "local_width": model.width, "context_width": model.context_width,
                  "parent_initialization": parent_identity, "parent_state_path": str(state_path),
                  "parent_state_sha256": state_sha,
                  "parent_state_shapes": {key: list(value.shape) for key, value in parent_state.items()},
                  "prepared_corpus_sha256": configuration["prepared_corpus_sha256"],
                  "frontend_sha256": configuration["frontend_sha256"], "context_identity": context_identity,
                  "configuration_sha256": configuration_sha, "extraction_identity": configuration,
                  "recordings": augmented}
        if existing is not None:
            if existing != result:
                raise ValueError("Complete end-head corpus identity or metadata changed.")
        else:
            _atomic_json(output / "corpus.json", result)
        return result
