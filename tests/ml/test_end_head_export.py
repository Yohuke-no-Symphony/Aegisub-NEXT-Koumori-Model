"""Head-only exports preserve the parent's CPU ORT coverage/start probabilities bit for bit."""

import copy
import json
import shutil
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from test_end_head_cache import setup_inputs

from koumori.ml import end_head_export as module
from koumori.ml.contextual_model import ContextualExportModel
from koumori.ml.end_head_core import fold_end_delta
from koumori.ml.frontend import context_window, normalize, save_json


@pytest.fixture(scope="module")
def real_parent(tmp_path_factory):
    root = tmp_path_factory.mktemp("head-export-parent")
    inputs = setup_inputs(root)
    parent, model = inputs[2], inputs[6]
    torch.onnx.export(ContextualExportModel(model).eval(), (torch.zeros(1, 82, 2048), torch.zeros(1, 768, 512)),
                      parent / "model.onnx", input_names=["features", "context"], output_names=["probabilities"],
                      opset_version=18, dynamo=True, external_data=False)
    manifest = json.loads((parent / "manifest.json").read_text())
    manifest["modelSha256"] = module.file_hash(parent / "model.onnx")
    manifest["cpuBenchmark"] = {"stale": True}
    manifest["onnxParity"] = {"stale": True}
    save_json(parent / "manifest.json", manifest)
    record, frontend = inputs[4][0], inputs[5]
    raw = np.load(record["features_path"], allow_pickle=False)
    context = np.load(record["context_features_path"], allow_pickle=False)
    example = (context_window(normalize(raw[:1536], frontend), 0, frontend), context[0].copy())
    return parent, model, manifest, [example]


def parameters(real_parent):
    parent, model, manifest, examples = real_parent
    candidate, _ = fold_end_delta(model, torch.full((3, 4, 1), 0.01), torch.tensor([0.1, -0.2, 0.3]))
    training = {**copy.deepcopy(manifest["training"]), "purpose": "synthetic_end_head_test",
                "qualityAcceptance": {"status": "not_met"}}
    decoder = json.loads((parent / "decoder.json").read_text())
    decoder["profiles"]["default"]["snapEndThreshold"] = 0.35
    return parent, candidate, decoder, training, examples


def test_initializer_only_export_preserves_graph_and_non_end_ort_probabilities(tmp_path, real_parent, monkeypatch):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    output = tmp_path / "package"
    before_parent = {path.name: path.read_bytes() for path in parent.iterdir()}
    before_candidate = {key: value.clone() for key, value in candidate.state_dict().items()}
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: pytest.fail("The parent graph must not be reexported."))
    manifest = module.export_end_head_package(parent, candidate, output, version="test-head-1", model_id="test-head",
                                               decoder=decoder, training=training, examples=examples)
    assert manifest["schemaVersion"] == 2
    assert manifest["modelVersion"] == "test-head-1"
    assert manifest["modelId"] == "test-head"
    assert "cpuBenchmark" not in manifest
    assert "onnxParity" not in manifest
    assert len(list(output.iterdir())) == 7
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert json.loads((output / "decoder.json").read_text()) == decoder
    proof = manifest["endHeadExport"]
    assert proof["passed"] is True
    assert proof["initializerOnly"] is True
    assert proof["replacedInitializerKeys"] == proof["changedInitializerKeys"] == sorted(module.REPLACED_INITIALIZERS)
    assert proof["endRows"] == [2, 5, 8]
    assert proof["deltaParameterCount"] == 15
    assert proof["nonEndProbabilitiesExact"] is True
    assert proof["nonEndWeightsExact"] is True
    assert proof["graphStructureExact"] is True
    assert set(proof["probabilityErrors"]) == {"zero", "random", "real_0"}
    old, new = onnx.load(parent / "model.onnx"), onnx.load(output / "model.onnx")
    assert module._structure_bytes(old) == module._structure_bytes(new)
    for first, second in zip(old.graph.initializer, new.graph.initializer, strict=True):
        if first.name not in module.REPLACED_INITIALIZERS:
            assert first.SerializeToString() == second.SerializeToString()
    for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"),
                             ("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                             ("encoderLicense", "WHISPER-LICENSE.txt")):
        assert module.file_hash(output / filename) == manifest[prefix + "Sha256"]
    for _, filename in module.COPY_PAYLOADS:
        assert (output / filename).read_bytes() == before_parent[filename]
    assert before_parent == {path.name: path.read_bytes() for path in parent.iterdir()}
    assert all(torch.equal(value, before_candidate[key]) for key, value in candidate.state_dict().items())
    parent_session, candidate_session = module._session(parent / "model.onnx", 3), module._session(output / "model.onnx", 3)
    features, context = examples[0]
    kwargs = {"features": features[None], "context": context[None]}
    first, second = parent_session.run(None, kwargs)[0], candidate_session.run(None, kwargs)[0]
    assert np.array_equal(first[..., :2], second[..., :2])
    assert np.max(np.abs(first[..., 2] - second[..., 2])) > 0


@pytest.mark.parametrize("filename", ["model.onnx", "encoder.onnx", "WHISPER-LICENSE.txt"])
def test_tampered_parent_payload_is_rejected_before_output_publication(tmp_path, real_parent, filename):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    damaged = tmp_path / "parent"
    shutil.copytree(parent, damaged)
    (damaged / filename).write_bytes((damaged / filename).read_bytes() + b"tampered")
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="hash"):
        module.export_end_head_package(damaged, candidate, output, version="test", model_id="test", decoder=decoder,
                                       training=training, examples=examples)
    assert not output.exists()


@pytest.mark.parametrize("target", ["shared", "coverage", "start"])
def test_changes_outside_end_rows_are_rejected(tmp_path, real_parent, target):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    with torch.no_grad():
        if target == "shared":
            candidate.context_projection.weight[0, 0, 0] += 0.1
        else:
            candidate.correction.weight[0 if target == "coverage" else 1, 0, 0] += 0.1
    with pytest.raises(ValueError, match="non-end weights"):
        module.export_end_head_package(parent, candidate, tmp_path / "output", version="test", model_id="test",
                                       decoder=decoder, training=training, examples=examples)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("fault", ["passed", "quality_metadata", "corpus", "encoder", "decoder", "example", "version", "model_id"])
def test_invalid_identity_contract_or_acceptance_cannot_create_package(tmp_path, real_parent, fault):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    version, model_id = "test", "test"
    if fault == "passed":
        training["qualityAcceptance"]["status"] = "passed"
    elif fault == "quality_metadata":
        training["qualityAcceptance"] = None
    elif fault == "corpus":
        training["corpus_sha256"] = "0" * 64
    elif fault == "encoder":
        training["context_identity"]["encoder_sha256"] = "0" * 64
    elif fault == "decoder":
        decoder["frameSeconds"] = 0.02
    elif fault == "example":
        examples = []
    elif fault == "version":
        version = "../unsafe"
    else:
        model_id = " "
    with pytest.raises(ValueError):
        module.export_end_head_package(parent, candidate, tmp_path / "output", version=version, model_id=model_id,
                                       decoder=decoder, training=training, examples=examples)
    assert not (tmp_path / "output").exists()


def test_existing_output_is_preserved_and_unsafe_overlap_is_rejected(tmp_path, real_parent):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    output = tmp_path / "output"
    output.mkdir()
    (output / "unrelated").write_text("keep")
    for destination in (output, parent, parent / "nested"):
        with pytest.raises(ValueError, match="new output"):
            module.export_end_head_package(parent, candidate, destination, version="test", model_id="test",
                                           decoder=decoder, training=training, examples=examples)
    assert (output / "unrelated").read_text() == "keep"


def test_failed_numeric_check_leaves_no_output_or_staging_directory(tmp_path, real_parent, monkeypatch):
    parent, candidate, decoder, training, examples = parameters(real_parent)

    def reject(*args, **kwargs):
        raise ValueError("simulated CPU probability mismatch")

    monkeypatch.setattr(module, "_verify_probabilities", reject)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="CPU probability mismatch"):
        module.export_end_head_package(parent, candidate, output, version="test", model_id="test", decoder=decoder,
                                       training=training, examples=examples)
    assert not output.exists()
    assert not list(tmp_path.glob(".output.end-head-*"))


def test_one_ulp_non_end_ort_change_is_rejected_even_within_mixed_tolerance(tmp_path, real_parent, monkeypatch):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    original = module._session

    def changed_session(path, slots):
        session = original(path, slots)
        if path.parent == parent:
            return session

        def run(*args, **kwargs):
            values = session.run(*args, **kwargs)[0].copy()
            values[..., 0] = np.nextafter(values[..., 0], np.float32(1))
            return [values]

        return SimpleNamespace(run=run)

    monkeypatch.setattr(module, "_session", changed_session)
    with pytest.raises(ValueError, match="changed CPU ORT coverage/start"):
        module.export_end_head_package(parent, candidate, tmp_path / "output", version="test", model_id="test",
                                       decoder=decoder, training=training, examples=examples)
    assert not (tmp_path / "output").exists()


def test_external_parent_tensors_are_rejected_even_if_the_model_hash_is_updated(tmp_path, real_parent):
    parent, candidate, decoder, training, examples = parameters(real_parent)
    damaged = tmp_path / "parent"
    shutil.copytree(parent, damaged)
    graph = onnx.load(damaged / "model.onnx")
    tensor = graph.graph.initializer[0]
    tensor.ClearField("raw_data")
    tensor.data_location = onnx.TensorProto.EXTERNAL
    entry = tensor.external_data.add()
    entry.key, entry.value = "location", "../external.bin"
    (damaged / "model.onnx").write_bytes(graph.SerializeToString())
    manifest = json.loads((damaged / "manifest.json").read_text())
    manifest["modelSha256"] = module.file_hash(damaged / "model.onnx")
    save_json(damaged / "manifest.json", manifest)
    with pytest.raises(ValueError, match="external"):
        module.export_end_head_package(damaged, candidate, tmp_path / "output", version="test", model_id="test",
                                       decoder=decoder, training=training, examples=examples)
    assert not (tmp_path / "output").exists()
