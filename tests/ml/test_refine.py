import copy
import json

import numpy as np
import pytest
import torch

from koumori.ml import refine as module
from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import make_frontend, save_json
from koumori.ml.model import TimingModel


def validation_report(f1=0.5, candidates=10, matches=8):
    return {"macro_f1_50ms": f1, "recordings": [{"metrics": {"mean_iou": 0.8}, "raw_snap": {
        edge: {"reference_count": 10, "candidate_count": candidates, "matches_50ms": matches}
        for edge in ("start", "end")}}]}


def setup_run(tmp_path, monkeypatch, reports):
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    frontend = make_frontend()
    frontend.update(normalizationMean=[0.0] * 82, normalizationStd=[1.0] * 82)
    save_json(prepared / "frontend.json", frontend)
    recordings = []
    for split in ("train", "validation", "test"):
        features = prepared / (split + ".npy")
        if split != "test":
            np.save(features, np.zeros((200, 82), dtype=np.float32))
        recordings.append({"id": split, "split": split, "source_group_id": split, "capacity": 1,
                           "frame_count": 200, "features_path": str(features), "domain": "speech",
                           "known_ranges": [{"start": 0, "end": 2}],
                           "segments": [{"id": "sentence", "start": 0.1, "end": 1.8, "slot": 0,
                                         "domain": "speech", "label_quality": "checked_gold"}]})
    save_json(prepared / "corpus.json", {"recordings": recordings})
    monkeypatch.setattr(module, "TimingModel", lambda slots: TimingModel(slots, width=2))

    def initialize(package, model, corpus_sha256, frontend_sha256):
        state = {key: torch.zeros_like(value) for key, value in model.state_dict().items()}
        return state, {"packageDirectory": str(package), "modelId": "parent", "modelFile": "model.onnx",
                       "modelSha256": "parent-model-sha", "manifestSha256": "parent-manifest-sha",
                       "parentTraining": {"trained": True}, "decoder": {"algorithm": "unchanged"}}

    monkeypatch.setattr(module, "load_initial_weights", initialize)
    monkeypatch.setattr(module, "verify_parent_inference", lambda *args: {"verified": True})
    events = {"epochs": 0, "exports": 0, "evaluation_splits": []}

    def run_epoch(model, loader, device, optimizer=None, objective=None, **kwargs):
        if optimizer is not None:
            events["epochs"] += 1
            with torch.no_grad():
                model.projection.bias.fill_(events["epochs"])
        return 1 / (1 + events["epochs"])

    def evaluate(model, records, frontend, decoder, device):
        events["evaluation_splits"].append([record["split"] for record in records])
        assert decoder == {"algorithm": "unchanged"}
        return copy.deepcopy(reports[events["epochs"]])

    def export(model, frontend, decoder, destination, model_id, training, **kwargs):
        events["exports"] += 1
        events["exported_state"] = model.projection.bias.detach().clone()
        assert decoder == {"algorithm": "unchanged"}
        assert training["qualityAcceptance"]["status"] == "not_met"
        destination.mkdir(parents=True)

    monkeypatch.setattr(module, "run_epoch", run_epoch)
    monkeypatch.setattr(module, "evaluate_recordings", evaluate)
    monkeypatch.setattr(module, "export_package", export)
    return prepared, tmp_path / "parent", tmp_path / "run", events


def test_refinement_rejects_lower_loss_with_worse_snap_precision_and_keeps_epoch_zero(tmp_path, monkeypatch):
    prepared, parent, run, events = setup_run(tmp_path, monkeypatch,
                                            [validation_report(), validation_report(f1=0.9, candidates=20)])
    result = module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu")
    assert result["status"] == "parent_retained"
    assert result["selected_epoch"] == 0
    assert events["exports"] == 0
    assert not (run / "package").exists()
    best = torch.load(run / "best.pt", weights_only=True)
    assert torch.all(best["projection.bias"] == 0)
    assert events["evaluation_splits"] == [["validation"], ["validation"]]


def test_refinement_selects_only_a_nonregressing_fixed_decoder_candidate_and_resumes_without_retraining(tmp_path, monkeypatch):
    prepared, parent, run, events = setup_run(tmp_path, monkeypatch,
                                            [validation_report(), validation_report(f1=0.9, candidates=20),
                                             validation_report(f1=0.6, candidates=8)])
    result = module.refine(prepared, parent, run, version="refine-test", epochs=2, device="cpu")
    assert result["selected_epoch"] == 2
    assert torch.all(events["exported_state"] == 2)
    assert events["evaluation_splits"] == [["validation"], ["validation"], ["validation"]]
    (run / "best.pt").unlink()
    monkeypatch.setattr(module, "export_package", lambda *args, **kwargs: None)
    resumed = module.refine(prepared, parent, run, version="refine-test", epochs=2, device="cpu")
    assert resumed == result
    assert events["epochs"] == 2
    best = torch.load(run / "best.pt", weights_only=True)
    assert torch.all(best["projection.bias"] == 2)
    config = json.loads((run / "configuration.json").read_text())
    assert config["decoder_policy"] == "inherit_unchanged"
    assert config["initialization"]["manifestSha256"] == "parent-manifest-sha"


def test_refinement_rejects_learning_rate_or_parent_identity_changes_on_resume(tmp_path, monkeypatch):
    prepared, parent, run, _ = setup_run(tmp_path, monkeypatch, [validation_report(), validation_report()])
    module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu")
    with pytest.raises(ValueError, match="identity"):
        module.refine(prepared, parent, run, version="refine-test", epochs=1, learning_rate=2e-4, device="cpu")


def test_refinement_never_writes_inside_the_parent_package_or_prepared_corpus(tmp_path, monkeypatch):
    prepared, parent, _, _ = setup_run(tmp_path, monkeypatch, [validation_report()])
    for output in (parent, parent / "child", prepared / "child", tmp_path):
        with pytest.raises(ValueError, match="separate"):
            module.refine(prepared, parent, output, version="refine-test", epochs=1, device="cpu")


def test_refinement_binds_reviewed_replay_manifest_to_resume_identity(tmp_path, monkeypatch):
    prepared, parent, run, _ = setup_run(tmp_path, monkeypatch, [validation_report(), validation_report()])
    manifest = tmp_path / "replay.json"
    value = {"schema_version": 1, "purpose": "reviewed_training_feedback",
             "corpus_sha256": module.file_hash(prepared / "corpus.json"),
             "segments": [{"recording_id": "train", "segment_id": "sentence"}]}
    save_json(manifest, value)
    module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu",
                  replay_manifest=manifest, replay_fraction=0.1)
    configuration = json.loads((run / "configuration.json").read_text())
    assert configuration["replay"]["manifest_sha256"] == module.file_hash(manifest)
    assert configuration["replay"]["selected_windows"] == [{"recording_id": "train", "begin_frame": 0}]
    value["review_note"] = "Changed bytes, even though the requested sample is the same."
    save_json(manifest, value)
    with pytest.raises(ValueError, match="identity"):
        module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu",
                      replay_manifest=manifest, replay_fraction=0.1)


def test_selected_generation_decoder_survives_checkpoint_resume_and_export(tmp_path, monkeypatch):
    prepared, parent, run, events = setup_run(tmp_path, monkeypatch, [validation_report()])
    original_initialize = module.load_initial_weights
    inherited = make_decoder()
    selected = copy.deepcopy(inherited)
    selected["profiles"]["default"].update(startThreshold=0.4, endThreshold=0.25)

    def initialize(*args):
        state, identity = original_initialize(*args)
        return state, {**identity, "decoder": inherited}

    monkeypatch.setattr(module, "load_initial_weights", initialize)
    monkeypatch.setattr(module, "evaluate_recordings", lambda *args: validation_report())
    monkeypatch.setattr(module, "calibrate_generation", lambda *args:
                        (selected, validation_report(f1=0.6, candidates=8), {"candidates": []}))

    def export(model, frontend, decoder, *args, **kwargs):
        events["exported_decoder"] = copy.deepcopy(decoder)

    monkeypatch.setattr(module, "export_package", export)
    result = module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu", calibrate_decoder=True)
    assert result["decoder_recalibrated"] is True
    assert result["selected_epoch"] == 1
    assert events["exported_decoder"] == selected
    (run / "selected-decoder.json").unlink()
    resumed = module.refine(prepared, parent, run, version="refine-test", epochs=1, device="cpu", calibrate_decoder=True)
    assert resumed == result
    assert events["epochs"] == 1
    assert json.loads((run / "selected-decoder.json").read_text()) == selected
    assert events["exported_decoder"] == selected
