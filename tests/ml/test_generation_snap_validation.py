"""Full package verification cannot substitute a good score for exact generation preservation."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_end_head_export import parameters, real_parent

from koumori.ml import generation_snap_validation as module
from koumori.ml.contextual_calibration import _predict_ort
from koumori.ml.end_head_export import _session
from koumori.ml.frontend import save_json
from koumori.ml.generation_snap_export import export_generation_snap_package

__all__ = ["real_parent"]


@pytest.fixture(scope="module")
def packages(tmp_path_factory, real_parent):
    parent, candidate, _, training, examples = parameters(real_parent)
    output = tmp_path_factory.mktemp("dual-verification") / "package"
    export_generation_snap_package(parent, candidate, output, version="dual-test", model_id="dual",
                                    snap_end_threshold=.25, training=training, examples=examples)
    corpus = json.loads((parent.parent / "context" / "corpus.json").read_text())
    records = corpus["recordings"]
    frontend = json.loads((parent / "frontend.json").read_text())
    generation = [(record, _predict_ort(_session(parent / "model.onnx", 3), record, frontend, 3)) for record in records]
    snap = [(record, _predict_ort(_session(output / "snap-model.onnx", 3), record, frontend, 3)) for record in records]
    return parent, output, records, frontend, generation, snap


def call(packages):
    parent, package, records, frontend, generation, snap = packages
    return module.verify_generation_snap_package(parent, package, records, frontend, {}, generation, snap)


def test_actual_three_sessions_preserve_generation_and_route_snap_separately(packages, monkeypatch):
    captured = {}

    def compare(baseline, generation, parent_decoder, decoder, **kwargs):
        captured.update(kwargs)
        assert np.array_equal(baseline[0][1], generation[0][1])
        assert not np.array_equal(generation[0][1][..., 2], kwargs["candidate_snap_outputs"][0][1][..., 2])
        return {"eligible": True}

    monkeypatch.setattr(module, "compare_candidate_outputs", compare)
    report, comparison, proof = call(packages)
    assert comparison["eligible"] and proof["passed"]
    assert proof["generation_probabilities_bitwise_unchanged"]
    assert proof["snap_coverage_start_bitwise_unchanged"] and proof["probability_parity"]
    assert proof["full_validation_recordings"] == proof["reviewed_training_recordings"] == 1
    assert len(captured["candidate_feedback_snap_outputs"]) == 1
    assert not proof["test_features_read"] and not proof["independent_quality_acceptance"]
    assert report["recordings"][0]["recording_id"] == "validation"


@pytest.mark.parametrize("fault", ["generation_ulp", "snap_nonend_ulp", "snap_parity", "quality"])
def test_generation_drift_snap_drift_parity_and_quality_are_independent_hard_gates(packages, monkeypatch, fault):
    original = module._predict_ort
    package = packages[1]

    def predict(session, record, frontend, slots):
        result = original(session, record, frontend, slots)
        filename = Path(session._model_path)
        if filename.parent == package:
            if fault == "generation_ulp" and filename.name == "model.onnx":
                result[0, 0, 2] = np.nextafter(result[0, 0, 2], np.float32(1))
            elif fault == "snap_nonend_ulp" and filename.name == "snap-model.onnx":
                result[0, 0, 0] = np.nextafter(result[0, 0, 0], np.float32(1))
            elif fault == "snap_parity" and filename.name == "snap-model.onnx":
                result[0, 0, 2] = 1 - result[0, 0, 2]
        return result

    monkeypatch.setattr(module, "_predict_ort", predict)
    monkeypatch.setattr(module, "compare_candidate_outputs", lambda *args, **kwargs: {"eligible": fault != "quality"})
    _, _, proof = call(packages)
    assert not proof["passed"]
    key = {"generation_ulp": "generation_probabilities_bitwise_unchanged",
           "snap_nonend_ulp": "snap_coverage_start_bitwise_unchanged", "snap_parity": "probability_parity"}.get(fault)
    if key:
        assert not proof[key]
    if fault.endswith("ulp"):
        assert proof["probability_parity"]


def test_test_split_is_rejected_before_a_package_or_feature_is_read(monkeypatch):
    monkeypatch.setattr(module, "_package_snapshot", lambda *args: pytest.fail("test data must not load a package"))
    with pytest.raises(ValueError, match="test features"):
        module.verify_generation_snap_package(Path("parent"), Path("package"), [{"split": "test"}], {}, {}, [], [])


@pytest.mark.parametrize("fault", ["snap_hash", "generation_decoder", "generation_model"])
def test_export_identity_drift_fails_before_native_session_creation(tmp_path, packages, monkeypatch, fault):
    import shutil

    parent, package, records, frontend, generation, snap = packages
    damaged = tmp_path / "package"
    shutil.copytree(package, damaged)
    manifest = json.loads((damaged / "manifest.json").read_text())
    if fault == "snap_hash":
        (damaged / "snap-model.onnx").write_bytes(b"changed")
    elif fault == "generation_decoder":
        decoder = json.loads((damaged / "decoder.json").read_text())
        decoder["profiles"]["default"]["endThreshold"] = .01
        save_json(damaged / "decoder.json", decoder)
        manifest["decoderSha256"] = module.file_hash(damaged / "decoder.json")
    else:
        (damaged / "model.onnx").write_bytes((damaged / "snap-model.onnx").read_bytes())
        manifest["modelSha256"] = module.file_hash(damaged / "model.onnx")
    save_json(damaged / "manifest.json", manifest)
    monkeypatch.setattr(module, "_session", lambda *args: pytest.fail("identity drift must precede native construction"))
    with pytest.raises(ValueError):
        module.verify_generation_snap_package(parent, damaged, records, frontend, {}, generation, snap)
