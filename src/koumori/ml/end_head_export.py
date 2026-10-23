"""Initializer-only end-head deployment exports with exact non-end ORT invariance."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ARCHITECTURE, ContextualExportModel, ContextualTimingModel
from .decoder import decode
from .end_head_core import _invariant_weights, _state_cpu
from .export import file_hash
from .initialization import _json_object, _read_regular_file
from .packages import validate_version
from .speech_encoder import SESSION_CONFIGURATION

REPLACED_INITIALIZERS = ("model.correction.weight", "model.correction.bias")
COPY_PAYLOADS = (("frontend", "frontend.json"), ("encoder", "encoder.onnx"),
                 ("encoderFrontend", "encoder-frontend.json"), ("encoderLicense", "WHISPER-LICENSE.txt"))
PROBABILITY_ABSOLUTE_TOLERANCE = 1e-5
PROBABILITY_RELATIVE_TOLERANCE = 1e-4


def _structure_bytes(proto: onnx.ModelProto) -> bytes:
    structural = copy.deepcopy(proto)
    for tensor in structural.graph.initializer:
        if tensor.name in REPLACED_INITIALIZERS:
            tensor.ClearField("raw_data")
            tensor.ClearField("float_data")
    return structural.SerializeToString(deterministic=True)


def _json_bytes(document: dict) -> bytes:
    return (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _session(path: Path, slots: int) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    for key, value in SESSION_CONFIGURATION.items():
        options.add_session_config_entry(key, value)
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if ({value.name: value.shape for value in session.get_inputs()}
            != {"features": [1, 82, 2048], "context": [1, 768, 512]}
            or any(value.type != "tensor(float)" for value in session.get_inputs())
            or [(value.name, value.shape, value.type) for value in session.get_outputs()]
            != [("probabilities", [1, 1024, slots, 3], "tensor(float)")]):
        raise ValueError("Initializer-only export graph violates the schema-v2 tensor contract.")
    return session


def _verify_probabilities(parent_path: Path, candidate_path: Path, parent: ContextualTimingModel,
                          candidate: ContextualTimingModel, examples: list) -> dict:
    parent_session, candidate_session = _session(parent_path, parent.slots), _session(candidate_path, candidate.slots)
    parent_wrapper = ContextualExportModel(copy.deepcopy(parent).cpu().eval().requires_grad_(False))
    candidate_wrapper = ContextualExportModel(copy.deepcopy(candidate).cpu().eval().requires_grad_(False))
    rng = np.random.default_rng(1729)
    probes = [("zero", np.zeros((82, 2048), np.float32), np.zeros((768, 512), np.float32)),
              ("random", rng.normal(size=(82, 2048)).astype(np.float32),
               rng.normal(size=(768, 512)).astype(np.float32)),
              *(("real_" + str(index), features, context) for index, (features, context) in enumerate(examples))]
    errors = {}
    with torch.inference_mode():
        for name, features, context in probes:
            local, hidden = np.array(features[None], copy=True), np.array(context[None], copy=True)
            inputs = {"features": local, "context": hidden}
            old = parent_session.run(["probabilities"], inputs)[0]
            new = candidate_session.run(["probabilities"], inputs)[0]
            old_torch = parent_wrapper(torch.from_numpy(local), torch.from_numpy(hidden)).numpy()
            new_torch = candidate_wrapper(torch.from_numpy(local), torch.from_numpy(hidden)).numpy()
            for values in (old, new, old_torch, new_torch):
                if (values.shape != (1, 1024, parent.slots, 3) or values.dtype != np.float32
                        or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
                    raise ValueError("Initializer-only export produced invalid probabilities.")
            if not np.array_equal(old[..., :2], new[..., :2]):
                raise ValueError(f"Initializer-only export changed CPU ORT coverage/start probabilities on {name}.")
            if not np.array_equal(old_torch[..., :2], new_torch[..., :2]):
                raise ValueError(f"Folded full-model coverage/start probabilities changed on {name}.")
            for label, expected, actual in (("parent", old_torch, old), ("candidate", new_torch, new)):
                if not np.allclose(expected, actual, atol=PROBABILITY_ABSOLUTE_TOLERANCE,
                                   rtol=PROBABILITY_RELATIVE_TOLERANCE):
                    raise ValueError(f"Initializer-only {label} PyTorch/CPU ORT parity failed on {name}.")
            errors[name] = {"parentMaximumAbsoluteError": float(np.max(np.abs(old_torch - old))),
                            "candidateMaximumAbsoluteError": float(np.max(np.abs(new_torch - new))),
                            "nonEndProbabilitiesExact": True,
                            "maximumEndProbabilityChange": float(np.max(np.abs(new[..., 2] - old[..., 2])))}
    return {"passed": True, "provider": "CPUExecutionProvider", "intraOpThreads": 4, "interOpThreads": 1,
            "sessionConfiguration": SESSION_CONFIGURATION, "nonEndProbabilitiesExact": True,
            "probabilityAbsoluteTolerance": PROBABILITY_ABSOLUTE_TOLERANCE,
            "probabilityRelativeTolerance": PROBABILITY_RELATIVE_TOLERANCE, "probabilityErrors": errors,
            "realExampleCount": len(examples), "fullModelForwards": True}


def export_end_head_package(parent_package: Path, candidate: ContextualTimingModel, output: Path, *,
                            version: str, model_id: str, decoder: dict, training: dict,
                            examples: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Copy a verified parent graph and fold only its end rows, with strict CPU deployment checks."""
    validate_version(version)
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Initializer-only export requires a nonempty model ID.")
    if not isinstance(training, dict) or training.get("trained") is not True:
        raise ValueError("End-head export requires trained experimental weights and cannot claim passed quality acceptance.")
    quality = training.get("qualityAcceptance", {})
    if not isinstance(quality, dict) or quality.get("status") == "passed":
        raise ValueError("End-head export quality acceptance must be an experimental metadata object.")
    if parent_package.is_symlink() or output.is_symlink():
        raise ValueError("Initializer-only export roots cannot be symbolic links.")
    parent_package, output = parent_package.resolve(), output.resolve()
    if (output == parent_package or output.is_relative_to(parent_package) or parent_package.is_relative_to(output)
            or output.exists()):
        raise ValueError("Initializer-only export requires a new output directory separate from the parent package.")
    if not examples:
        raise ValueError("Initializer-only export requires at least one explicit real training example.")
    checked_examples = []
    for features, context in examples:
        if (not isinstance(features, np.ndarray) or not isinstance(context, np.ndarray)
                or features.shape != (82, 2048) or context.shape != (768, 512)
                or features.dtype != np.float32 or context.dtype != np.float32
                or not np.isfinite(features).all() or not np.isfinite(context).all()):
            raise ValueError("Export examples must be finite FP32 [82,2048] and [768,512] arrays.")
        checked_examples.append((np.array(features, copy=True), np.array(context, copy=True)))
    parent_manifest_bytes = _read_regular_file(parent_package / "manifest.json")
    manifest = _json_object(parent_manifest_bytes, "parent manifest")
    if manifest.get("architecture") != ARCHITECTURE or manifest.get("schemaVersion") != 2:
        raise ValueError("Initializer-only export requires the schema-v2 fusion architecture.")
    parent_training = manifest.get("training")
    if not isinstance(parent_training, dict) or not parent_training:
        raise ValueError("Initializer-only export requires the complete trained parent identity.")
    context_identity = parent_training.get("context_identity")
    if not isinstance(context_identity, dict) or not context_identity:
        raise ValueError("Initializer-only export requires the frozen parent encoder identity.")
    if (training.get("corpus_sha256") != parent_training.get("corpus_sha256")
            or training.get("frontend_sha256") != parent_training.get("frontend_sha256")
            or not isinstance(training.get("context_identity"), dict)
            or any(training["context_identity"].get(key) != context_identity.get(key)
                   for key in ("encoder_sha256", "encoder_frontend_sha256"))):
        raise ValueError("End-head candidate training must use the same prepared corpus, frontend and frozen encoder.")
    parent = ContextualTimingModel(candidate.slots, width=candidate.width, context_width=candidate.context_width)
    parent_state, identity = load_contextual_initial_weights(
        parent_package, parent, parent_training.get("corpus_sha256"), parent_training.get("frontend_sha256"),
        context_identity.get("encoder_sha256"), context_identity.get("encoder_frontend_sha256"))
    if identity["manifestSha256"] != hashlib.sha256(parent_manifest_bytes).hexdigest():
        raise ValueError("Parent package manifest changed before initializer-only export.")
    parent.load_state_dict(parent_state, strict=True)
    parent.eval().requires_grad_(False)
    _, candidate_state, end_rows = _invariant_weights(parent, candidate)
    before_candidate = _state_cpu(candidate)
    decoder_bytes, training_bytes = _json_bytes(decoder), _json_bytes(training)
    decoded = _json_object(decoder_bytes, "candidate decoder")
    if (decoded.get("schemaVersion") != 1 or decoded.get("algorithm") not in
            ("coverage-boundary-slots-v1", "coverage-boundary-slots-v2") or decoded.get("frameSeconds") != 0.01
            or not isinstance(decoded.get("profiles"), dict) or "default" not in decoded["profiles"]):
        raise ValueError("Initializer-only export requires the supported decoder time contract.")
    try:
        for profile in decoded["profiles"]:
            decode(np.zeros((1, parent.slots, 3), dtype=np.float32), decoded, 0.01, profile)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Initializer-only export decoder profiles are invalid.") from error
    proto_bytes = _read_regular_file(parent_package / identity["modelFile"])
    if hashlib.sha256(proto_bytes).hexdigest() != identity["modelSha256"]:
        raise ValueError("Parent ONNX graph changed before initializer replacement.")
    proto = onnx.load_model_from_string(proto_bytes)
    onnx.checker.check_model(proto)
    original = copy.deepcopy(proto)
    original_structure = _structure_bytes(original)
    replaced, changed = [], []
    for tensor in proto.graph.initializer:
        if tensor.name not in REPLACED_INITIALIZERS:
            continue
        before = tensor.SerializeToString(deterministic=True)
        values = candidate_state[tensor.name.removeprefix("model.")].contiguous().numpy()
        tensor.ClearField("float_data")
        tensor.raw_data = values.tobytes(order="C")
        replaced.append(tensor.name)
        if tensor.SerializeToString(deterministic=True) != before:
            changed.append(tensor.name)
    if set(replaced) != set(REPLACED_INITIALIZERS) or _structure_bytes(proto) != original_structure:
        raise ValueError("Initializer-only export changed graph structure or did not replace exactly the two head tensors.")
    for first, second in zip(original.graph.initializer, proto.graph.initializer, strict=True):
        if first.name not in REPLACED_INITIALIZERS and first.SerializeToString() != second.SerializeToString():
            raise ValueError("Initializer-only export changed a non-head ONNX initializer.")
    onnx.checker.check_model(proto)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".end-head-" + uuid4().hex)
    stage.mkdir()
    try:
        (stage / "model.onnx").write_bytes(proto.SerializeToString())
        numeric = _verify_probabilities(parent_package / identity["modelFile"], stage / "model.onnx", parent,
                                        candidate, checked_examples)
        for prefix, filename in COPY_PAYLOADS:
            source = parent_package / filename
            shutil.copyfile(source, stage / filename)
            if file_hash(stage / filename) != manifest[prefix + "Sha256"]:
                raise ValueError("Initializer-only export copied a changed parent payload.")
        (stage / "decoder.json").write_bytes(decoder_bytes)
        proof = {"passed": True, "initializerOnly": True, "replacedInitializerKeys": sorted(replaced),
                 "changedInitializerKeys": sorted(changed), "endRows": end_rows,
                 "deltaParameterCount": parent.slots * (parent.context_width + 1),
                 "nonEndWeightsExact": True, "nonHeadInitializersExact": True,
                 "graphStructureExact": True, "graphStructureSha256": hashlib.sha256(original_structure).hexdigest(),
                 "parentManifestSha256": identity["manifestSha256"], "parentModelSha256": identity["modelSha256"],
                 "parentUnchanged": True, "candidateUnchanged": True, "exportPerformed": False,
                 "graphReexportPerformed": False,
                 **numeric}
        contract_keys = ("schemaVersion", "architecture", "inputName", "contextInputName", "outputName",
                         "encoderInputName", "encoderOutputName", "inputFrames", "outputFrames", "contextFrames",
                         "featureCount", "sampleRate", "slots", "channels")
        result = {key: copy.deepcopy(manifest[key]) for key in contract_keys}
        result.update(modelId=model_id, modelVersion=version, training=json.loads(training_bytes),
                      onnxRuntimeVersion=ort.__version__, parameterCount=sum(value.numel() for value in candidate_state.values()),
                      onnxMaxAbsoluteError=max(row["candidateMaximumAbsoluteError"]
                                               for row in numeric["probabilityErrors"].values()), endHeadExport=proof)
        if "encoderSource" in manifest:
            result["encoderSource"] = copy.deepcopy(manifest["encoderSource"])
        for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
                                 ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                                 ("encoderLicense", "WHISPER-LICENSE.txt")):
            result[prefix + "File"] = filename
            result[prefix + "Sha256"] = file_hash(stage / filename)
        if _read_regular_file(parent_package / "manifest.json") != parent_manifest_bytes:
            raise ValueError("Parent package manifest changed during initializer-only export.")
        for prefix, filename in (("model", "model.onnx"), ("decoder", "decoder.json"), *COPY_PAYLOADS):
            path = parent_package / filename
            if path.is_symlink() or not path.is_file() or file_hash(path) != manifest[prefix + "Sha256"]:
                raise ValueError("Parent package payload changed during initializer-only export.")
        if any(not torch.equal(before_candidate[key], value.detach().cpu()) for key, value in candidate.state_dict().items()):
            raise ValueError("Initializer-only export mutated the supplied candidate model.")
        (stage / "manifest.json").write_bytes(_json_bytes(result))
        if output.exists() or output.is_symlink():
            raise ValueError("Initializer-only output appeared during export; refusing to overwrite it.")
        stage.rename(output)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)
