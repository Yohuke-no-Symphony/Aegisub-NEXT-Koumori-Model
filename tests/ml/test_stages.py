"""Training must stop after validation; frozen-test execution is an explicit command."""

import json
from importlib import import_module

import numpy as np
import pytest
import torch

from koumori.ml.decoder import make_decoder
from koumori.ml.export import file_hash
from koumori.ml.frontend import make_frontend, save_json
from koumori.ml.model import TimingModel


def test_train_never_opens_test_features_or_exports_final_package(tmp_path, monkeypatch):
    training_module = import_module("koumori.ml.train")
    torch.set_num_threads(2)
    features = tmp_path / "features.npy"
    np.save(features, np.zeros((100, 82), dtype=np.float32))
    recordings = []
    for split in ("train", "validation", "test"):
        recordings.append({"id": split, "source_group_id": split, "split": split,
                           "domain": "speech", "capacity": 3, "frame_count": 100, "duration_seconds": 1,
                           "known_ranges": [{"start": 0, "end": 1}],
                           "features_path": str(features if split != "test" else tmp_path / "must_not_open.npy"),
                           "segments": [{"start": 0.2, "end": 0.6, "slot": 0, "domain": "speech"}]})
    save_json(tmp_path / "corpus.json", {"recordings": recordings})
    save_json(tmp_path / "frontend.json", make_frontend())

    def forbidden(*args, **kwargs):
        raise AssertionError("Training must not execute frozen-test export or baseline evaluation.")

    monkeypatch.setattr(training_module, "export_package", forbidden)
    monkeypatch.setattr(training_module, "evaluate_energy_baseline", forbidden)
    original_evaluate = training_module.evaluate_recordings

    def validation_only(model, current, *args, **kwargs):
        assert all(item["split"] == "validation" for item in current)
        return original_evaluate(model, current, *args, **kwargs)

    monkeypatch.setattr(training_module, "evaluate_recordings", validation_only)
    run = tmp_path / "run"
    result = training_module.train(tmp_path, run, [17], 1, 1, 1, "cpu", version="2026.10.23.1")
    assert result["final_evaluation_performed"] is False
    assert json.loads((run / "selected.json").read_text())["selection_split"] == "validation"
    assert (run / "validation.json").exists()
    assert not (run / "frozen-test.json").exists()
    assert not (run / "evaluation-freeze.json").exists()
    assert not (run / "package").exists()
    configuration = (run / "configuration.json").read_bytes()
    assert json.loads(configuration)["model_version"] == "2026.10.23.1"
    checkpoint = torch.load(run / "seed-17/last.pt", map_location="cpu", weights_only=False)
    assert checkpoint["model_version"] == "2026.10.23.1"
    with pytest.raises(ValueError, match="model_version"):
        training_module.train(tmp_path, run, [17], 1, 1, 1, "cpu", version="2026.10.23.2")
    assert (run / "configuration.json").read_bytes() == configuration
    original_frontend = (tmp_path / "frontend.json").read_bytes()
    changed_frontend = json.loads(original_frontend)
    changed_frontend["normalizationMean"][0] = 42
    save_json(tmp_path / "frontend.json", changed_frontend)
    with pytest.raises(ValueError, match="frontend_sha256"):
        training_module.train(tmp_path, run, [17], 1, 1, 1, "cpu", version="2026.10.23.1")
    assert (run / "configuration.json").read_bytes() == configuration
    (tmp_path / "frontend.json").write_bytes(original_frontend)
    exported = {}

    def capture_export(model, frontend, decoder, destination, model_id, training, **kwargs):
        exported.update(training)
        return {"modelId": model_id, "training": training, "modelVersion": kwargs.get("model_version")}

    monkeypatch.setattr(training_module, "export_package", capture_export)
    candidate = training_module.export_validation_candidate(tmp_path, run, "cpu")
    assert candidate["training"]["qualityAcceptance"]["status"] == "not_met"
    assert exported["qualityAcceptance"]["evaluatedSplit"] == "validation"
    assert exported["purpose"] == "validation_only_candidate"
    assert candidate["modelVersion"] == "2026.10.23.1"
    assert "2026.10.23.1" in candidate["modelId"]
    assert not (run / "frozen-test.json").exists()
    assert not (run / "evaluation-freeze.json").exists()
    checkpoint_path = run / "seed-17" / "last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint["loss_objective"] = "pit-balanced-edge-classes-v2"
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="loss objective"):
        training_module.train(tmp_path, run, [17], 1, 1, 1, "cpu", version="2026.10.23.1")


def test_finalized_run_cannot_be_overwritten_by_further_training(tmp_path):
    training_module = import_module("koumori.ml.train")
    (tmp_path / "evaluation-freeze.json").write_text("{}")
    with pytest.raises(ValueError, match="immutable"):
        training_module.train(tmp_path / "missing", tmp_path, [17], 1, 1, 1, "cpu")


def test_orphaned_final_test_report_is_rejected_without_making_a_new_freeze(tmp_path):
    training_module = import_module("koumori.ml.train")
    (tmp_path / "frozen-test.json").write_text("{}")
    with pytest.raises(ValueError, match="without.*freeze"):
        training_module.finalize(tmp_path / "missing", tmp_path, "cpu")
    assert not (tmp_path / "evaluation-freeze.json").exists()


@pytest.mark.parametrize("failure", ["first_best", "later_best", "truncated_best", "stale_best"])
def test_resume_recovers_authoritative_best_weights_after_interrupted_export(tmp_path, monkeypatch, failure):
    module = import_module("koumori.ml.train")
    features = tmp_path / "features.npy"
    np.save(features, np.zeros((100, 82), dtype=np.float32))
    records = [{"id": split, "source_group_id": split, "split": split, "domain": "speech",
                "capacity": 1, "frame_count": 100, "duration_seconds": 1, "features_path": str(features),
                "known_ranges": [{"start": 0, "end": 1}],
                "segments": [{"start": 0.2, "end": 0.6, "slot": 0, "domain": "speech"}]}
               for split in ("train", "validation")]
    save_json(tmp_path / "corpus.json", {"recordings": records})
    save_json(tmp_path / "frontend.json", make_frontend())
    validation_losses = iter([0.6, 0.4 if failure == "later_best" else 0.8])

    def epoch(model, loader, device, optimizer=None, objective=None):
        if optimizer is not None:
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(1)
            return 1.0
        return next(validation_losses)

    monkeypatch.setattr(module, "run_epoch", epoch)
    monkeypatch.setattr(module, "calibrate", lambda *args: (make_decoder(), {"macro_f1_50ms": 0, "macro_iou": 0}))
    monkeypatch.setattr(module, "evaluate_recordings", lambda *args: {})
    save = module.atomic_torch_save
    writes = 0

    def interrupted(path, value):
        nonlocal writes
        if path.name == "best.pt":
            writes += 1
            if writes == (2 if failure == "later_best" else 1):
                raise OSError("simulated interruption after last checkpoint")
        save(path, value)

    run = tmp_path / "run"
    epochs = 1 if failure == "first_best" else 2
    if failure in ("first_best", "later_best"):
        monkeypatch.setattr(module, "atomic_torch_save", interrupted)
        with pytest.raises(OSError, match="simulated interruption"):
            module.train(tmp_path, run, [17], epochs, 10, 1, "cpu", version="resume-test")
        monkeypatch.setattr(module, "atomic_torch_save", save)
    else:
        module.train(tmp_path, run, [17], epochs, 10, 1, "cpu", version="resume-test")
        if failure == "truncated_best":
            (run / "seed-17/best.pt").write_bytes(b"truncated")
        else:
            save(run / "seed-17/best.pt", TimingModel(3).state_dict())
    checkpoint = torch.load(run / "seed-17/last.pt", map_location="cpu", weights_only=False)
    if failure in ("truncated_best", "stale_best"):
        assert checkpoint["best_epoch"] == 0
        assert any(not torch.equal(checkpoint["best_model"][key], value) for key, value in checkpoint["model"].items())
    module.train(tmp_path, run, [17], epochs, 10, 1, "cpu", version="resume-test")
    recovered = torch.load(run / "seed-17/best.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(recovered[key], value) for key, value in checkpoint["best_model"].items())


def test_finalization_binds_version_and_exposure_and_reuses_the_exact_export(tmp_path, monkeypatch):
    module = import_module("koumori.ml.train")
    torch.set_num_threads(2)
    prepared, run = tmp_path / "prepared", tmp_path / "run"
    prepared.mkdir()
    feature_path = prepared / "features.npy"
    np.save(feature_path, np.zeros((100, 82), dtype=np.float32))
    records = [{"id": split, "source_group_id": split, "split": split, "domain": "speech",
                "capacity": 1, "frame_count": 100, "duration_seconds": 1, "features_path": str(feature_path),
                "known_ranges": [{"start": 0, "end": 1}],
                "segments": [{"start": 0.2, "end": 0.6, "slot": 0, "domain": "speech"}]}
               for split in ("train", "test")]
    save_json(prepared / "corpus.json", {"recordings": records})
    save_json(prepared / "frontend.json", make_frontend())
    save_json(run / "configuration.json", {"slots": 1, "model_version": "test-1",
                                           "corpus_sha256": file_hash(prepared / "corpus.json"),
                                           "frontend_sha256": file_hash(prepared / "frontend.json"),
                                           "source_code_sha256": module.source_hash()})
    save_json(run / "selected.json", {"seed": 17})
    seed = run / "seed-17"
    save_json(seed / "decoder.json", make_decoder())
    torch.save(TimingModel(1).state_dict(), seed / "best.pt")
    monkeypatch.setattr(module, "evaluate_energy_baseline", lambda *args: {})
    context = {"historicalAuditSha256": "a" * 64}
    original_frontend = (prepared / "frontend.json").read_bytes()
    (prepared / "frontend.json").write_text("{}")
    with pytest.raises(ValueError, match="frontend_sha256"):
        module.finalize(prepared, run, "cpu", version="test-1", independent_test=False, evaluation_context=context)
    assert not (run / "evaluation-freeze.json").exists()
    (prepared / "frontend.json").write_bytes(original_frontend)
    original_source_hash = module.source_hash
    monkeypatch.setattr(module, "source_hash", lambda: "changed")
    with pytest.raises(ValueError, match="source_code_sha256"):
        module.finalize(prepared, run, "cpu", version="test-1", independent_test=False, evaluation_context=context)
    assert not (run / "evaluation-freeze.json").exists()
    monkeypatch.setattr(module, "source_hash", original_source_hash)
    manifest = module.finalize(prepared, run, "cpu", version="test-1", independent_test=False, evaluation_context=context)
    assert manifest["modelVersion"] == "test-1"
    assert manifest["training"]["qualityAcceptance"]["independentTestVerified"] is False
    freeze = (run / "evaluation-freeze.json").read_bytes()
    package = (run / "package/manifest.json").read_bytes()

    def forbidden(*args, **kwargs):
        raise AssertionError("Finalizing the same frozen version must not regenerate ONNX or benchmark metadata.")

    monkeypatch.setattr(module, "export_package", forbidden)
    assert module.finalize(prepared, run, "cpu", version="test-1", independent_test=False,
                           evaluation_context=context) == manifest
    assert (run / "package/manifest.json").read_bytes() == package
    with pytest.raises(ValueError, match="model_version"):
        module.finalize(prepared, run, "cpu", version="test-2", independent_test=False, evaluation_context=context)
    with pytest.raises(ValueError, match="Frozen-test inputs"):
        module.finalize(prepared, run, "cpu", version="test-1", independent_test=True, evaluation_context=context)
    assert (run / "evaluation-freeze.json").read_bytes() == freeze
