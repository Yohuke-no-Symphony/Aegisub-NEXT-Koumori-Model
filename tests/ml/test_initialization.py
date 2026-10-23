"""Hashed ONNX warm starts recover weights without executing untrusted checkpoints."""

import hashlib
import json

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper

from koumori.ml.initialization import load_initial_weights
from koumori.ml.model import ExportModel, TimingModel

CORPUS_SHA256 = "a" * 64
FRONTEND_BYTES = b'{"schemaVersion":1,"sampleRate":16000}'
FRONTEND_SHA256 = hashlib.sha256(FRONTEND_BYTES).hexdigest()


def make_model(seed=17):
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return TimingModel(slots=2, width=2)


def make_package(path, model=None, model_bytes=None):
    model = make_model() if model is None else model
    path.mkdir()
    initializers = [numpy_helper.from_array(value.detach().numpy().copy(), "model." + key)
                    for key, value in model.state_dict().items()]
    initializers.append(numpy_helper.from_array(np.array([1, 2, 3], dtype=np.int64), "shape_constant"))
    graph = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])], "initialization", [
        helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])], [
        helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])], initializers)
    proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    (path / "model.onnx").write_bytes(proto.SerializeToString() if model_bytes is None else model_bytes)
    (path / "frontend.json").write_bytes(FRONTEND_BYTES)
    (path / "decoder.json").write_bytes(b'{"schemaVersion":1}')
    manifest = {
        "schemaVersion": 1, "modelId": "trained-parent", "slots": model.slots,
        "training": {"trained": True, "corpus_sha256": CORPUS_SHA256,
                     "frontend_sha256": FRONTEND_SHA256, "selectedSeed": 17,
                     "evaluationContext": {"sourceExposure": [
                         {"mediaSha256": "b" * 64, "split": "train", "previouslySeen": True}]}},
    }
    for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json")):
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = hashlib.sha256((path / filename).read_bytes()).hexdigest()
    write_manifest(path, manifest)
    return model, manifest


def write_manifest(package, manifest):
    (package / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def change_model(package, manifest, change):
    proto = onnx.load_model_from_string((package / "model.onnx").read_bytes())
    change(proto)
    serialized = proto.SerializeToString()
    (package / "model.onnx").write_bytes(serialized)
    manifest["modelSha256"] = hashlib.sha256(serialized).hexdigest()
    write_manifest(package, manifest)


def test_recovers_every_state_tensor_and_records_an_independent_parent_identity(tmp_path):
    package = tmp_path / "package"
    source, manifest = make_package(package)
    target = make_model(29)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    manifest_hash = hashlib.sha256((package / "manifest.json").read_bytes()).hexdigest()

    state, identity = load_initial_weights(package, target, CORPUS_SHA256, FRONTEND_SHA256)

    assert state.keys() == source.state_dict().keys()
    for key, value in source.state_dict().items():
        torch.testing.assert_close(state[key], value, rtol=0, atol=0)
        torch.testing.assert_close(target.state_dict()[key], before[key], rtol=0, atol=0)
        assert state[key].data_ptr() != value.data_ptr()
    assert identity == {
        "packageDirectory": str(package.resolve()), "modelId": manifest["modelId"], "modelFile": manifest["modelFile"],
        "manifestSha256": manifest_hash, "modelSha256": manifest["modelSha256"],
        "parentTraining": manifest["training"], "decoder": {"schemaVersion": 1},
    }
    target.load_state_dict(state, strict=True)
    state["projection.weight"].zero_()
    assert torch.count_nonzero(target.projection.weight) > 0
    identity["parentTraining"]["evaluationContext"]["sourceExposure"].clear()
    assert manifest["training"]["evaluationContext"]["sourceExposure"]


@pytest.mark.parametrize("filename", ["model.onnx", "frontend.json", "decoder.json"])
def test_hash_tampering_is_rejected_without_mutating_the_model(tmp_path, filename):
    package = tmp_path / "package"
    model, _ = make_package(package)
    original = model.projection.weight.clone()
    (package / filename).write_bytes(b"tampered")

    with pytest.raises(ValueError, match="hash"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)

    torch.testing.assert_close(model.projection.weight, original, rtol=0, atol=0)


@pytest.mark.parametrize("trained", [False, 1, "true", None])
def test_only_explicitly_trained_packages_are_accepted(tmp_path, trained):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest["training"]["trained"] = trained
    write_manifest(package, manifest)

    with pytest.raises(ValueError, match="trained"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


@pytest.mark.parametrize("field", ["corpus_sha256", "frontend_sha256"])
def test_parent_training_must_match_the_prepared_data_identity(tmp_path, field):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest["training"][field] = "c" * 64
    write_manifest(package, manifest)

    with pytest.raises(ValueError, match=field):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


def test_frontend_payload_identity_must_match_even_if_training_claims_a_match(tmp_path):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    replacement = b'{"different":true}'
    (package / "frontend.json").write_bytes(replacement)
    manifest["frontendSha256"] = hashlib.sha256(replacement).hexdigest()
    write_manifest(package, manifest)

    with pytest.raises(ValueError, match="frontend_sha256"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


@pytest.mark.parametrize("filename", ["../model.onnx", "/tmp/model.onnx", "nested/model.onnx",
                                     "..\\model.onnx", "C:\\model.onnx", "C:model.onnx"])
def test_manifest_filenames_cannot_escape_the_package(tmp_path, filename):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    manifest["modelFile"] = filename
    write_manifest(package, manifest)

    with pytest.raises(ValueError, match="modelFile"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


def test_symlinked_payloads_are_rejected(tmp_path):
    package = tmp_path / "package"
    model, _ = make_package(package)
    (package / "model.onnx").rename(tmp_path / "outside.onnx")
    (package / "model.onnx").symlink_to(tmp_path / "outside.onnx")

    with pytest.raises(ValueError, match="regular file"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


@pytest.mark.parametrize("content", [b"[]", b'{"value":NaN}', b'{"value":1,"value":2}', b"invalid JSON"])
def test_invalid_decoder_metadata_is_rejected_even_with_a_matching_hash(tmp_path, content):
    package = tmp_path / "package"
    model, manifest = make_package(package)
    (package / "decoder.json").write_bytes(content)
    manifest["decoderSha256"] = hashlib.sha256(content).hexdigest()
    write_manifest(package, manifest)

    with pytest.raises(ValueError, match="decoder JSON"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


@pytest.mark.parametrize("fault", ["missing", "shape", "dtype", "nan", "infinity", "truncated",
                                  "duplicate", "unexpected", "segment"])
def test_invalid_weight_tensors_are_rejected_after_valid_hashes(tmp_path, fault):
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
        elif fault in ("nan", "infinity"):
            values = numpy_helper.to_array(tensor).copy()
            values.flat[0] = np.nan if fault == "nan" else np.inf
            tensor.CopyFrom(numpy_helper.from_array(values, tensor.name))
        elif fault == "truncated":
            tensor.raw_data = tensor.raw_data[:-4]
        elif fault == "duplicate":
            proto.graph.initializer.append(tensor)
        elif fault == "unexpected":
            proto.graph.initializer.append(numpy_helper.from_array(np.array([1], dtype=np.float32), "model.unknown"))
        else:
            tensor.segment.begin, tensor.segment.end = 0, 1

    change_model(package, manifest, corrupt)
    with pytest.raises(ValueError, match="tensor|initializer"):
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


@pytest.mark.parametrize("location", ["initializer", "attribute"])
def test_external_tensor_data_is_rejected_before_loading_it(tmp_path, location):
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
        load_initial_weights(package, model, CORPUS_SHA256, FRONTEND_SHA256)


def test_restored_exported_weights_match_onnx_on_random_features(tmp_path):
    source = make_model().eval()
    exported = tmp_path / "exported.onnx"
    torch.onnx.export(ExportModel(source).eval(), (torch.zeros((1, 82, 2048)),), exported,
                      input_names=["features"], output_names=["probabilities"], opset_version=18,
                      dynamo=True, external_data=False)
    package = tmp_path / "package"
    make_package(package, source, exported.read_bytes())
    restored = make_model(29).eval()

    state, _ = load_initial_weights(package, restored, CORPUS_SHA256, FRONTEND_SHA256)
    restored.load_state_dict(state, strict=True)
    features = np.random.default_rng(43).normal(size=(1, 82, 2048)).astype(np.float32)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(package / "model.onnx"), options, providers=["CPUExecutionProvider"])
    expected = session.run(["probabilities"], {"features": features})[0]
    with torch.inference_mode():
        actual = ExportModel(restored)(torch.from_numpy(features)).numpy()

    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
