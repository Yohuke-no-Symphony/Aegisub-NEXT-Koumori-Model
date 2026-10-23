"""Recover a complete training state from a verified, self-contained ONNX package."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path, PureWindowsPath

import numpy as np
import onnx
import torch
from google.protobuf.message import DecodeError
from onnx import numpy_helper

from .model import TimingModel


def load_initial_weights(package: Path, model: TimingModel, corpus_sha256: str,
                         frontend_sha256: str) -> tuple[dict, dict]:
    """Return detached CPU weights and their parent provenance without changing the model.

    Only packages trained on the same corpus and frontend can initialize a run. Payload
    hashes cover the exact bytes decoded here; ONNX graphs and pickle are never executed.
    """
    if package.is_symlink() or not package.is_dir():
        raise ValueError(f"Initialization package must be a real directory: {package}")
    directory = package.resolve()
    manifest_bytes = _read_regular_file(directory / "manifest.json")
    manifest = _json_object(manifest_bytes, "manifest")
    if type(manifest.get("schemaVersion")) is not int or manifest["schemaVersion"] != 1:
        raise ValueError("Unsupported initialization manifest schemaVersion.")
    if not isinstance(manifest.get("modelId"), str) or not manifest["modelId"].strip():
        raise ValueError("Initialization manifest modelId is required.")
    if type(manifest.get("slots")) is not int or manifest["slots"] != model.slots:
        raise ValueError("Initialization manifest slots do not match the target model.")
    training = manifest.get("training")
    if not isinstance(training, dict) or training.get("trained") is not True:
        raise ValueError("Initialization requires an explicitly trained parent package.")
    expected = {"corpus_sha256": _sha256_text(corpus_sha256, "corpus_sha256"),
                "frontend_sha256": _sha256_text(frontend_sha256, "frontend_sha256")}
    for key, value in expected.items():
        if _sha256_text(training.get(key), key) != value:
            raise ValueError(f"Initialization parent {key} does not match the prepared data.")

    payloads = {}
    for prefix in ("model", "frontend", "decoder"):
        filename = manifest.get(prefix + "File")
        if (not isinstance(filename, str) or not filename or filename in (".", "..")
                or Path(filename).name != filename or PureWindowsPath(filename).name != filename
                or PureWindowsPath(filename).drive or "\\" in filename or "\x00" in filename):
            raise ValueError(f"Initialization manifest {prefix}File must be a single package filename.")
        content = _read_regular_file(directory / filename)
        if hashlib.sha256(content).hexdigest() != _sha256_text(manifest.get(prefix + "Sha256"), prefix + "Sha256"):
            raise ValueError(f"Initialization {prefix} hash does not match the manifest.")
        payloads[prefix] = content
    if _sha256_text(manifest["frontendSha256"], "frontend_sha256") != expected["frontend_sha256"]:
        raise ValueError("Initialization frontend_sha256 payload does not match the prepared frontend.")
    decoder = _json_object(payloads["decoder"], "decoder")
    try:
        proto = onnx.load_model_from_string(payloads["model"])
    except DecodeError as error:
        raise ValueError("Invalid initialization ONNX model.") from error
    _reject_external_tensors(proto)

    initializers = {}
    for tensor in proto.graph.initializer:
        if not tensor.name or tensor.name in initializers:
            raise ValueError(f"Duplicate or unnamed ONNX initializer: {tensor.name!r}")
        initializers[tensor.name] = tensor
    target = model.state_dict()
    required = {"model." + key for key in target}
    if missing := required - initializers.keys():
        raise ValueError(f"Missing initialization tensor: {sorted(missing)}")
    if unexpected := {name for name in initializers if name.startswith("model.")} - required:
        raise ValueError(f"Unexpected initialization tensor: {sorted(unexpected)}")
    state = {key: _read_weight(initializers["model." + key], value) for key, value in target.items()}
    return state, {
        "packageDirectory": str(directory), "modelId": manifest["modelId"], "modelFile": manifest["modelFile"],
        "manifestSha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "modelSha256": _sha256_text(manifest["modelSha256"], "modelSha256"),
        "parentTraining": copy.deepcopy(training), "decoder": decoder,
    }


def _read_regular_file(path: Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Initialization package file must be a regular file: {path}")
    return path.read_bytes()


def _sha256_text(value: object, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
        raise ValueError(f"Initialization {name} must be a SHA-256 hash.")
    return value.lower()


def _json_object(content: bytes, name: str) -> dict:
    try:
        value = json.loads(content, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        if not isinstance(value, dict):
            raise TypeError("The JSON root must be an object.")
    except (UnicodeDecodeError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid initialization {name} JSON: {error}") from error
    return value


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON property: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON value: {value}")


def _reject_external_tensors(proto: onnx.ModelProto) -> None:
    pending = [proto]
    while pending:
        message = pending.pop()
        if isinstance(message, onnx.TensorProto) and (message.data_location == onnx.TensorProto.EXTERNAL
                                                     or message.external_data):
            raise ValueError("Initialization ONNX external tensor data is forbidden.")
        for field, value in message.ListFields():
            if field.message_type is not None:
                pending.extend(value if field.is_repeated else [value])


def _read_weight(tensor: onnx.TensorProto, expected: torch.Tensor) -> torch.Tensor:
    if tensor.HasField("segment") or tuple(tensor.dims) != tuple(expected.shape):
        raise ValueError(f"Initialization tensor {tensor.name!r} has an incompatible shape or segment.")
    try:
        expected_dtype = torch.empty((), dtype=expected.dtype).numpy().dtype
        if np.dtype(onnx.helper.tensor_dtype_to_np_dtype(tensor.data_type)) != expected_dtype:
            raise ValueError("dtype does not match the target model")
        array = numpy_helper.to_array(tensor)
        if array.dtype != expected_dtype or array.shape != tuple(expected.shape) or not np.isfinite(array).all():
            raise ValueError("invalid shape, dtype or non-finite values")
        return torch.from_numpy(np.array(array, copy=True, order="C"))
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"Invalid initialization tensor {tensor.name!r}: {error}") from error
