"""Recover complete fusion weights from an identified schema-v2 ONNX package."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import onnx
import torch
from google.protobuf.message import DecodeError

from .contextual_model import ARCHITECTURE, ContextualTimingModel
from .initialization import _json_object, _read_regular_file, _read_weight, _reject_external_tensors, _sha256_text

_PAYLOADS = (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
             ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
             ("encoderLicense", "WHISPER-LICENSE.txt"))
_CONTRACT = {"architecture": ARCHITECTURE, "inputName": "features", "contextInputName": "context",
             "outputName": "probabilities", "encoderInputName": "mel", "encoderOutputName": "hidden",
             "inputFrames": 2048, "outputFrames": 1024, "contextFrames": 512,
             "featureCount": 82, "sampleRate": 16000, "channels": ["coverage", "start", "end"]}


def load_contextual_initial_weights(package: Path, model: ContextualTimingModel, corpus_sha256: str,
                                    frontend_sha256: str, encoder_sha256: str,
                                    encoder_frontend_sha256: str) -> tuple[dict[str, torch.Tensor], dict]:
    """Return independent CPU tensors and lineage without executing a graph or mutating the model.

    The complete six-payload package must match the prepared corpus and the exact
    frozen encoder cache. Encoder weights are hashed as a stream, never unpickled
    or materialized as a second in-memory model.
    """
    if package.is_symlink() or not package.is_dir():
        raise ValueError(f"Contextual initialization package must be a real directory: {package}")
    directory = package.resolve()
    manifest_bytes = _read_regular_file(directory / "manifest.json")
    manifest = _json_object(manifest_bytes, "manifest")
    if type(manifest.get("schemaVersion")) is not int or manifest["schemaVersion"] != 2:
        raise ValueError("Contextual initialization requires manifest schemaVersion 2.")
    if not isinstance(manifest.get("modelId"), str) or not manifest["modelId"].strip():
        raise ValueError("Contextual initialization manifest modelId is required.")
    if type(manifest.get("slots")) is not int or manifest["slots"] != model.slots:
        raise ValueError("Contextual initialization slots do not match the target model.")
    for key, expected in _CONTRACT.items():
        actual = manifest.get(key)
        if actual != expected or type(actual) is not type(expected):
            raise ValueError(f"Unsupported contextual initialization {key} contract.")
    training = manifest.get("training")
    if not isinstance(training, dict) or training.get("trained") is not True:
        raise ValueError("Contextual initialization requires an explicitly trained parent package.")
    expected_data = {"corpus_sha256": _sha256_text(corpus_sha256, "corpus_sha256"),
                     "frontend_sha256": _sha256_text(frontend_sha256, "frontend_sha256")}
    for key, expected in expected_data.items():
        if _sha256_text(training.get(key), key) != expected:
            raise ValueError(f"Contextual initialization parent {key} differs from prepared data.")
    expected_encoder = {"encoder_sha256": _sha256_text(encoder_sha256, "encoder_sha256"),
                        "encoder_frontend_sha256": _sha256_text(encoder_frontend_sha256, "encoder_frontend_sha256")}
    context = training.get("context_identity")
    if not isinstance(context, dict) or not context:
        raise ValueError("Contextual initialization requires the parent context_identity.")
    for key, expected in expected_encoder.items():
        if _sha256_text(context.get(key), key) != expected:
            raise ValueError(f"Contextual initialization parent {key} differs from the frozen cache.")

    payloads = {}
    hashes = {}
    for prefix, filename in _PAYLOADS:
        if manifest.get(prefix + "File") != filename:
            raise ValueError(f"Contextual initialization {prefix}File must be {filename!r}.")
        path = directory / filename
        declared = _sha256_text(manifest.get(prefix + "Sha256"), prefix + "Sha256")
        if prefix == "encoder":
            actual = _streaming_sha256(path)
        else:
            content = _read_regular_file(path)
            actual = hashlib.sha256(content).hexdigest()
            payloads[prefix] = content
        if actual != declared:
            raise ValueError(f"Contextual initialization {prefix} hash does not match the manifest.")
        hashes[prefix] = actual
    for prefix, expected in (("frontend", expected_data["frontend_sha256"]),
                             ("encoder", expected_encoder["encoder_sha256"]),
                             ("encoderFrontend", expected_encoder["encoder_frontend_sha256"])):
        if hashes[prefix] != expected:
            raise ValueError(f"Contextual initialization {prefix} payload identity differs from the prepared cache.")
    _json_object(payloads["frontend"], "frontend")
    _json_object(payloads["encoderFrontend"], "encoder frontend")
    decoder = _json_object(payloads["decoder"], "decoder")
    try:
        proto = onnx.load_model_from_string(payloads["model"])
    except DecodeError as error:
        raise ValueError("Invalid contextual initialization ONNX model.") from error
    _reject_external_tensors(proto)
    _validate_graph_contract(proto, model.slots)
    initializers = {}
    for tensor in proto.graph.initializer:
        if not tensor.name or tensor.name in initializers:
            raise ValueError(f"Duplicate or unnamed contextual ONNX initializer: {tensor.name!r}")
        initializers[tensor.name] = tensor
    target = model.state_dict()
    required = {"model." + key for key in target}
    if missing := required - initializers.keys():
        raise ValueError(f"Missing contextual initialization tensor: {sorted(missing)}")
    if unexpected := {name for name in initializers if name.startswith("model.")} - required:
        raise ValueError(f"Unexpected contextual initialization tensor: {sorted(unexpected)}")
    state = {key: _read_weight(initializers["model." + key], value) for key, value in target.items()}
    return state, {"packageDirectory": str(directory), "modelId": manifest["modelId"],
                   "modelFile": manifest["modelFile"], "manifestSha256": hashlib.sha256(manifest_bytes).hexdigest(),
                   "modelSha256": hashes["model"], "parentTraining": copy.deepcopy(training), "decoder": decoder,
                   "encoderSha256": hashes["encoder"], "encoderFrontendSha256": hashes["encoderFrontend"]}


def _streaming_sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Contextual initialization package file must be a regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_graph_contract(proto: onnx.ModelProto, slots: int) -> None:
    expected_inputs = {"features": [1, 82, 2048], "context": [1, 768, 512]}
    expected_outputs = {"probabilities": [1, 1024, slots, 3]}
    for values, expected in ((proto.graph.input, expected_inputs), (proto.graph.output, expected_outputs)):
        if len(values) != len(expected) or {value.name for value in values} != expected.keys():
            raise ValueError("Contextual initialization ONNX input/output names differ from the tensor contract.")
        for value in values:
            tensor = value.type.tensor_type
            shape = [dimension.dim_value if dimension.HasField("dim_value") else None for dimension in tensor.shape.dim]
            if tensor.elem_type != onnx.TensorProto.FLOAT or shape != expected[value.name]:
                raise ValueError(f"Contextual initialization ONNX tensor contract differs for {value.name!r}.")
