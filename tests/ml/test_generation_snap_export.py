"""The dual-purpose package cannot change generation while improving snap outputs."""

import copy
import json

import numpy as np
import pytest
from test_end_head_export import parameters, real_parent

from koumori.ml import generation_snap_export as module
from koumori.ml.end_head_export import _session

__all__ = ["real_parent"]


def test_generation_graph_and_decoder_are_preserved_with_distinct_real_snap_ort(tmp_path, real_parent):
    parent, candidate, _, training, examples = parameters(real_parent)
    before = {path.name: path.read_bytes() for path in parent.iterdir()}
    output = tmp_path / "package"
    manifest = module.export_generation_snap_package(
        parent, candidate, output, version="dual-test", model_id="dual", snap_end_threshold=.25,
        training=training, examples=examples)
    assert manifest["schemaVersion"] == 3
    assert manifest["architecture"] == module.ARCHITECTURE
    assert {path.name for path in output.iterdir()} == {
        "manifest.json", "model.onnx", "snap-model.onnx", "frontend.json", "decoder.json",
        "encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt"}
    assert json.loads((output / "manifest.json").read_text()) == manifest
    assert (output / "model.onnx").read_bytes() == before["model.onnx"]
    expected = json.loads(before["decoder.json"])
    expected["profiles"]["default"]["snapEndThreshold"] = .25
    assert json.loads((output / "decoder.json").read_text()) == expected
    for prefix, name in (("model", "model.onnx"), ("snapModel", "snap-model.onnx")):
        assert module.file_hash(output / name) == manifest[prefix + "Sha256"]
    features, context = examples[0]
    inputs = {"features": features[None], "context": context[None]}
    old = _session(parent / "model.onnx", 3).run(None, inputs)[0]
    generation = _session(output / "model.onnx", 3).run(None, inputs)[0]
    snap = _session(output / "snap-model.onnx", 3).run(None, inputs)[0]
    assert np.array_equal(old, generation)
    assert np.array_equal(old[..., :2], snap[..., :2])
    assert not np.array_equal(old[..., 2], snap[..., 2])
    assert before == {path.name: path.read_bytes() for path in parent.iterdir()}
    assert manifest["endHeadExport"]["passed"]
    assert not manifest["generationSnapExport"]["fullValidationVerified"]
    assert manifest["training"]["qualityAcceptance"]["status"] == "not_met"


@pytest.mark.parametrize("value", [0, -.1, 1.01, float("nan"), float("inf"), True, "0.25"])
def test_invalid_snap_threshold_cannot_publish_a_package(tmp_path, real_parent, value):
    parent, candidate, _, training, examples = parameters(real_parent)
    with pytest.raises(ValueError, match="threshold"):
        module.export_generation_snap_package(
            parent, candidate, tmp_path / "package", version="test", model_id="test",
            snap_end_threshold=value, training=training, examples=examples)
    assert not (tmp_path / "package").exists()


def test_copy_failure_preserves_parent_and_removes_owned_stage(tmp_path, real_parent, monkeypatch):
    parent, candidate, _, training, examples = parameters(real_parent)
    before = {path.name: path.read_bytes() for path in parent.iterdir()}
    original = module.shutil.copyfile

    def failed_copy(source, destination, *args, **kwargs):
        if source == parent / "model.onnx":
            raise OSError("generation copy failed")
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(module.shutil, "copyfile", failed_copy)
    with pytest.raises(OSError, match="generation copy failed"):
        module.export_generation_snap_package(
            parent, candidate, tmp_path / "package", version="test", model_id="test", snap_end_threshold=.25,
            training=copy.deepcopy(training), examples=examples)
    assert not (tmp_path / "package").exists()
    assert not list(tmp_path.glob(".package.*"))
    assert before == {path.name: path.read_bytes() for path in parent.iterdir()}
