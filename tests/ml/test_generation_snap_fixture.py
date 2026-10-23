"""Synthetic cross-core references exercise both task routes without a private corpus."""

import json

import numpy as np
import onnx
import pytest
from test_contextual_export import synthetic_frontend

from koumori.ml import generation_snap_fixture as module


def test_portable_fixture_contains_two_distinct_heads_and_preserves_generation(tmp_path):
    output = tmp_path / "fixture"
    manifest = module.create_generation_snap_contract_fixture(output, synthetic_frontend())
    assert manifest["schemaVersion"] == 3
    assert manifest["training"]["trained"] is False
    assert manifest["training"]["qualityAcceptance"]["status"] == "not_met"
    package = output / "package"
    assert len(list(package.iterdir())) == 8
    first, second = onnx.load(package / "model.onnx"), onnx.load(package / "snap-model.onnx")
    for old, new in zip(first.graph.initializer, second.graph.initializer, strict=True):
        if old.name != "model.correction.bias":
            assert old.SerializeToString() == new.SerializeToString()
    reference = json.loads((output / "context-reference.json").read_text())
    assert [len(case["chunks"]) for case in reference["cases"]] == [1, 3]
    for case in reference["cases"]:
        assert (output / case["pcmFile"]).is_file()
        assert len(case["boundaries"]) > 0
        for chunk in case["chunks"]:
            generation = np.asarray(chunk["output"]).reshape(1, 1024, 3, 3)
            snap = np.asarray(chunk["snapOutput"]).reshape(generation.shape)
            assert np.allclose(generation[..., :2], snap[..., :2], atol=1e-5, rtol=1e-4)
            assert not np.allclose(generation[..., 2], snap[..., 2])
    with pytest.raises(ValueError, match="new output"):
        module.create_generation_snap_contract_fixture(output, synthetic_frontend())
