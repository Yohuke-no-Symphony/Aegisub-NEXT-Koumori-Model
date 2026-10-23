"""Verified schema-v2 warm starts preserve the complete fusion branch and lineage."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from koumori.ml.contextual_initialization import load_contextual_initial_weights
from koumori.ml.contextual_model import ARCHITECTURE, ContextualExportModel, ContextualTimingModel

CORPUS_SHA256 = "a" * 64
FRONTEND_BYTES = b'{"schemaVersion":1,"sampleRate":16000}'
ENCODER_BYTES = b"verified synthetic frozen encoder"
ENCODER_FRONTEND_BYTES = b'{"schemaVersion":1,"algorithm":"synthetic"}'
FRONTEND_SHA256 = hashlib.sha256(FRONTEND_BYTES).hexdigest()
ENCODER_SHA256 = hashlib.sha256(ENCODER_BYTES).hexdigest()
ENCODER_FRONTEND_SHA256 = hashlib.sha256(ENCODER_FRONTEND_BYTES).hexdigest()


def make_model(seed=17):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        model = ContextualTimingModel(slots=2, width=2, context_width=2)
        with torch.no_grad():
            model.correction.weight.normal_(std=0.1)
            model.correction.bias.normal_(std=0.1)
        return model


def make_package(path, model=None, model_bytes=None):
    model = make_model() if model is None else model
    path.mkdir()
    initializers = [numpy_helper.from_array(value.detach().cpu().numpy().copy(), "model." + key)
                    for key, value in model.state_dict().items()]
    initializers.append(numpy_helper.from_array(np.array([1, 2, 3], dtype=np.int64), "shape_constant"))
    graph = helper.make_graph([], "contextual-initialization", [
        helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 82, 2048]),
        helper.make_tensor_value_info("context", TensorProto.FLOAT, [1, 768, 512])], [
        helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 1024, model.slots, 3])], initializers)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    (path / "model.onnx").write_bytes(proto.SerializeToString() if model_bytes is None else model_bytes)
    (path / "frontend.json").write_bytes(FRONTEND_BYTES)
    (path / "decoder.json").write_bytes(b'{"schemaVersion":2}')
    (path / "encoder.onnx").write_bytes(ENCODER_BYTES)
    (path / "encoder-frontend.json").write_bytes(ENCODER_FRONTEND_BYTES)
    (path / "WHISPER-LICENSE.txt").write_text("MIT synthetic fixture")
    manifest = {"schemaVersion": 2, "architecture": ARCHITECTURE, "modelId": "trained-context-parent",
                "slots": model.slots, "inputName": "features", "contextInputName": "context",
                "outputName": "probabilities", "encoderInputName": "mel", "encoderOutputName": "hidden",
                "inputFrames": 2048, "outputFrames": 1024, "contextFrames": 512,
                "featureCount": 82, "sampleRate": 16000, "channels": ["coverage", "start", "end"],
                "training": {"trained": True, "corpus_sha256": CORPUS_SHA256,
                             "frontend_sha256": FRONTEND_SHA256, "context_identity": {
                                 "encoder_sha256": ENCODER_SHA256,
                                 "encoder_frontend_sha256": ENCODER_FRONTEND_SHA256},
                             "history": [{"split": "train", "seen": True}]}}
    for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
                             ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                             ("encoderLicense", "WHISPER-LICENSE.txt")):
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = hashlib.sha256((path / filename).read_bytes()).hexdigest()
    write_manifest(path, manifest)
    return model, manifest


def write_manifest(package, manifest):
    (package / "manifest.json").write_text(json.dumps(manifest))


def change_model(package, manifest, change):
    proto = onnx.load_model_from_string((package / "model.onnx").read_bytes())
    change(proto)
    content = proto.SerializeToString()
    (package / "model.onnx").write_bytes(content)
    manifest["modelSha256"] = hashlib.sha256(content).hexdigest()
    write_manifest(package, manifest)


def load(package, model, **overrides):
    options = {"corpus_sha256": CORPUS_SHA256, "frontend_sha256": FRONTEND_SHA256,
               "encoder_sha256": ENCODER_SHA256, "encoder_frontend_sha256": ENCODER_FRONTEND_SHA256}
    return load_contextual_initial_weights(package, model, **{**options, **overrides})


def test_recovers_complete_fusion_state_without_mutating_or_aliasing_the_target(tmp_path):
    package = tmp_path / "package"
    source, manifest = make_package(package)
    target = make_model(29)
    original = {key: value.clone() for key, value in target.state_dict().items()}
    state, identity = load(package, target)
    assert state.keys() == source.state_dict().keys()
    for key, expected in source.state_dict().items():
        torch.testing.assert_close(state[key], expected, rtol=0, atol=0)
        torch.testing.assert_close(target.state_dict()[key], original[key], rtol=0, atol=0)
        assert state[key].device.type == "cpu"
        assert state[key].requires_grad is False
        assert state[key].data_ptr() != expected.data_ptr()
    assert identity == {"packageDirectory": str(package.resolve()), "modelId": manifest["modelId"],
                        "modelFile": "model.onnx", "modelSha256": manifest["modelSha256"],
                        "manifestSha256": hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest(),
                        "parentTraining": manifest["training"], "decoder": {"schemaVersion": 2},
                        "encoderSha256": ENCODER_SHA256, "encoderFrontendSha256": ENCODER_FRONTEND_SHA256}
    identity["parentTraining"]["history"].clear()
    assert manifest["training"]["history"]
    target.load_state_dict(state, strict=True)
    state["correction.weight"].zero_()
    assert torch.count_nonzero(target.correction.weight) > 0


@pytest.mark.parametrize("filename", ["model.onnx", "frontend.json", "decoder.json", "encoder.onnx",
                                      "encoder-frontend.json", "WHISPER-LICENSE.txt"])
def test_every_payload_hash_is_verified_and_failure_preserves_the_target(tmp_path, filename):
    package = tmp_path / "package"
    model, _ = make_package(package)
    original = {key: value.clone() for key, value in model.state_dict().items()}
    (package / filename).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        load(package, model)
    for key, expected in original.items():
        torch.testing.assert_close(model.state_dict()[key], expected, rtol=0, atol=0)


@pytest.mark.parametrize("field", ["corpus_sha256", "frontend_sha256", "encoder_sha256", "encoder_frontend_sha256"])
def test_prepared_and_frozen_encoder_identity_must_match_parent_training(tmp_path, field):
    package = tmp_path / "package"
    model, _ = make_package(package)
    with pytest.raises(ValueError, match=field):
        load(package, model, **{field: "c" * 64})


@pytest.mark.parametrize("prefix", ["frontend", "encoder", "encoderFrontend"])
def test_payload_must_match_cache_even_if_parent_training_claims_the_expected_hash(tmp_path, prefix):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    content = b'{"different":true}'
    (package / manifest[prefix + "File"]).write_bytes(content)
    manifest[prefix + "Sha256"] = hashlib.sha256(content).hexdigest()
    write_manifest(package, manifest)
    with pytest.raises(ValueError, match="payload identity"):
        load(package, model)


@pytest.mark.parametrize("field,value", [("schemaVersion", 1), ("schemaVersion", True), ("architecture", "other"),
                                         ("slots", 3), ("slots", True), ("featureCount", 80),
                                         ("contextFrames", 1024), ("sampleRate", 44100),
                                         ("inputName", "audio"), ("channels", ["end", "start", "coverage"])])
def test_manifest_must_declare_the_exact_fusion_tensor_contract(tmp_path, field, value):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest[field] = value
    write_manifest(package, manifest)
    with pytest.raises(ValueError):
        load(package, model)


@pytest.mark.parametrize("trained", [False, 1, "true", None])
def test_parent_must_be_explicitly_trained(tmp_path, trained):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest["training"]["trained"] = trained
    write_manifest(package, manifest)
    with pytest.raises(ValueError, match="trained"):
        load(package, model)


@pytest.mark.parametrize("filename", ["../model.onnx", "/tmp/model.onnx", "nested/model.onnx",
                                      "..\\model.onnx", "C:\\model.onnx", "C:model.onnx"])
def test_unsafe_or_noncanonical_payload_filenames_are_rejected(tmp_path, filename):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest["modelFile"] = filename
    write_manifest(package, manifest)
    with pytest.raises(ValueError, match="modelFile"):
        load(package, model)


@pytest.mark.parametrize("filename", ["model.onnx", "encoder.onnx"])
def test_symlinked_payloads_are_rejected(tmp_path, filename):
    package = tmp_path / "package"
    model, _ = make_package(package)
    moved = tmp_path / ("outside-" + filename)
    (package / filename).rename(moved)
    (package / filename).symlink_to(moved)
    with pytest.raises(ValueError, match="regular file"):
        load(package, model)


@pytest.mark.parametrize("content", [b"[]", b'{"value":NaN}', b'{"value":1,"value":2}', b"invalid JSON"])
def test_invalid_decoder_json_is_rejected_even_with_a_matching_hash(tmp_path, content):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    (package / "decoder.json").write_bytes(content)
    manifest["decoderSha256"] = hashlib.sha256(content).hexdigest()
    write_manifest(package, manifest)
    with pytest.raises(ValueError, match="decoder JSON"):
        load(package, model)


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "nan", "truncated", "duplicate", "unexpected", "segment"])
def test_invalid_model_tensors_cannot_initialize_a_fusion_branch(tmp_path, fault):
    package = tmp_path / "package"
    model, manifest = make_package(package)

    def corrupt(proto):
        tensor = proto.graph.initializer[0]
        if fault == "missing":
            del proto.graph.initializer[0]
        elif fault == "shape":
            tensor.dims[0] += 1
        elif fault == "dtype":
            tensor.CopyFrom(numpy_helper.from_array(np.zeros(tuple(tensor.dims), dtype=np.float64), tensor.name))
        elif fault == "nan":
            values = numpy_helper.to_array(tensor).copy()
            values.flat[0] = np.nan
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
        elif fault == "truncated":
            tensor.raw_data = tensor.raw_data[:-4]
        elif fault == "duplicate":
            proto.graph.initializer.append(tensor)
        elif fault == "unexpected":
            proto.graph.initializer.append(numpy_helper.from_array(np.ones(1, dtype=np.float32), "model.unknown"))
        else:
            tensor.segment.begin, tensor.segment.end = 0, 1

    change_model(package, manifest, corrupt)
    with pytest.raises(ValueError, match="tensor|initializer"):
        load(package, model)


@pytest.mark.parametrize("location", ["initializer", "attribute"])
def test_external_tensor_data_is_rejected_without_reading_it(tmp_path, location):
    package = tmp_path / "package"
    model, manifest = make_package(package)

    def externalize(proto):
        tensor = proto.graph.initializer[0] if location == "initializer" else TensorProto(name="external")
        tensor.ClearField("raw_data")
        tensor.data_location = TensorProto.EXTERNAL
        entry = tensor.external_data.add()
        entry.key, entry.value = "location", "../private.bin"
        if location == "attribute":
            proto.graph.node.append(helper.make_node("Constant", [], ["unused"], value=tensor))

    change_model(package, manifest, externalize)
    with pytest.raises(ValueError, match="external"):
        load(package, model)


@pytest.mark.parametrize("fault", ["name", "shape", "dtype", "dynamic", "extra"])
def test_actual_graph_io_must_match_the_declared_contract(tmp_path, fault):
    package = tmp_path / "package"
    model, manifest = make_package(package)

    def corrupt(proto):
        value = proto.graph.input[0]
        if fault == "name":
            value.name = "audio"
        elif fault == "shape":
            value.type.tensor_type.shape.dim[1].dim_value = 80
        elif fault == "dtype":
            value.type.tensor_type.elem_type = TensorProto.DOUBLE
        elif fault == "dynamic":
            value.type.tensor_type.shape.dim[0].dim_param = "batch"
        else:
            proto.graph.input.append(value)

    change_model(package, manifest, corrupt)
    with pytest.raises(ValueError, match="contract"):
        load(package, model)


def test_context_width_must_match_every_recovered_tensor(tmp_path):
    package = tmp_path / "package"
    make_package(package)
    target = ContextualTimingModel(slots=2, width=2, context_width=4)
    with pytest.raises(ValueError, match="shape"):
        load(package, target)


def test_frozen_encoder_is_hashed_without_reading_the_whole_file(tmp_path, monkeypatch):
    package = tmp_path / "package"
    model, _ = make_package(package)
    read_bytes = Path.read_bytes

    def guarded_read(path):
        assert path.name != "encoder.onnx", "The frozen encoder must use bounded streaming reads."
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    load(package, model)


def test_restored_real_onnx_export_preserves_dual_input_probabilities(tmp_path):
    source = make_model().eval()
    exported = tmp_path / "fusion.onnx"
    torch.onnx.export(ContextualExportModel(source).eval(),
                      (torch.zeros((1, 82, 2048)), torch.zeros((1, 768, 512))), exported,
                      input_names=["features", "context"], output_names=["probabilities"], opset_version=18,
                      dynamo=True, external_data=False)
    package = tmp_path / "package"
    make_package(package, source, exported.read_bytes())
    target = make_model(29).eval()
    state, _ = load(package, target)
    target.load_state_dict(state, strict=True)
    rng = np.random.default_rng(43)
    features = rng.normal(size=(1, 82, 2048)).astype(np.float32)
    context = rng.normal(size=(1, 768, 512)).astype(np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(package / "model.onnx"), options, providers=["CPUExecutionProvider"])
    expected = session.run(["probabilities"], {"features": features, "context": context})[0]
    with torch.inference_mode():
        actual = ContextualExportModel(target)(torch.from_numpy(features), torch.from_numpy(context)).numpy()
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
