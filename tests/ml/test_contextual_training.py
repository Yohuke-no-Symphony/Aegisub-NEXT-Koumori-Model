import copy
import hashlib
import json

import numpy as np
import pytest
import torch

from koumori.ml import contextual_training as module
from koumori.ml.contextual_dataset import ContextualTimingDataset
from koumori.ml.contextual_model import ContextualTimingModel
from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import make_frontend, save_json
from koumori.ml.selection import refinement_is_eligible, refinement_summary


def report(f1=0.5, candidates=10, matches=8):
    return {"macro_f1_50ms": f1, "recordings": [{"metrics": {"mean_iou": 0.8}, "raw_snap": {
        edge: {"reference_count": 10, "candidate_count": candidates, "matches_50ms": matches}
        for edge in ("start", "end")}}]}


def setup_corpus(tmp_path):
    prepared, context = tmp_path / "prepared", tmp_path / "context"
    prepared.mkdir()
    (context / "encoder-package").mkdir(parents=True)
    encoder = context / "encoder-package"
    (encoder / "encoder.onnx").write_bytes(b"encoder payload")
    save_json(encoder / "encoder-frontend.json", {"example": True})
    frontend = make_frontend()
    save_json(prepared / "frontend.json", frontend)
    records = []
    augmented = []
    for split in ("train", "validation", "test"):
        features = prepared / (split + ".npy")
        path = context / (split + "-context.npy")
        if split != "test":
            np.save(features, np.zeros((200, 82), dtype=np.float32))
            np.save(path, np.zeros((1, 768, 512), dtype=np.float32))
        original = {"id": split, "split": split, "source_group_id": split, "frame_count": 200,
                    "features_path": str(features), "duration_seconds": 2, "capacity": 1, "domain": "speech",
                    "audio_frame_count": 32000, "audio_sha256": "a" * 64,
                    "known_ranges": [{"start": 0, "end": 2}],
                    "segments": [{"id": "sentence", "start": 0.1, "end": 1.8, "slot": 0,
                                  "label_quality": "checked_gold", "domain": "speech"}]}
        records.append(original)
        if split == "test":
            continue
        key, identity = module.cache_identity(original, module.file_hash(encoder / "encoder.onnx"),
                                               module.file_hash(encoder / "encoder-frontend.json"))
        augmented.append({**original, "context_features_path": str(path), "context_features_sha256": module.file_hash(path),
                          "context_shape": [1, 768, 512], "context_dtype": "float32",
                          "context_cache_key": key, "context_identity": identity})
    save_json(prepared / "corpus.json", {"recordings": records})
    cached = {"complete": True, "context_contract": module.CONTEXT_CONTRACT,
              "prepared_corpus_sha256": module.file_hash(prepared / "corpus.json"),
              "frontend_sha256": module.file_hash(prepared / "frontend.json"),
              "encoder_sha256": module.file_hash(encoder / "encoder.onnx"),
              "encoder_frontend_sha256": module.file_hash(encoder / "encoder-frontend.json"), "recordings": augmented}
    save_json(context / "corpus.json", cached)
    return prepared, context, cached


def setup_run(tmp_path, monkeypatch, reports, feedback_passed=True):
    prepared, context, _ = setup_corpus(tmp_path)
    events = {"epochs": 0, "overfits": 0, "exports": 0, "prediction_splits": []}
    inherited = make_decoder()
    selected = copy.deepcopy(inherited)
    selected["profiles"]["default"].update(startThreshold=0.4, endThreshold=0.25)
    monkeypatch.setattr(module, "ContextualTimingModel", lambda slots, context_width=64:
                        ContextualTimingModel(slots, width=2, context_width=2))

    def initialize(package, model, *args):
        return {key: torch.zeros_like(value) for key, value in model.state_dict().items()}, {
            "modelId": "parent", "modelFile": "model.onnx", "modelSha256": "parent-sha", "decoder": inherited}

    def overfit(*args, **kwargs):
        events["overfits"] += 1
        return {"passed": True}

    def run(model, loader, device, optimizer=None, **kwargs):
        if optimizer is not None:
            events["epochs"] += 1
            with torch.no_grad():
                model.correction.bias.fill_(events["epochs"])
        return 1 / (events["epochs"] + 1)

    def predict(model, recording, frontend, device):
        events["prediction_splits"].append(recording["split"])
        return np.zeros((200, 3, 3), dtype=np.float32)

    def calibrate(outputs, decoder, baseline, *, candidate_gate):
        measured = reports[events["epochs"]]
        feedback = candidate_gate(selected) if candidate_gate else {"passed": True}
        eligible = refinement_is_eligible(refinement_summary(measured), baseline) and feedback["passed"]
        return selected, measured, {"selected_eligible": eligible, "candidates": []}

    def export(model, frontend, decoder, encoder, destination, model_id, training, **kwargs):
        events["exports"] += 1
        events["exported_bias"] = model.correction.bias.detach().clone()
        events["exported_decoder"] = copy.deepcopy(decoder)
        assert training["qualityAcceptance"]["status"] == "not_met"

    monkeypatch.setattr(module, "load_initial_weights", initialize)
    monkeypatch.setattr(module, "verify_parent_inference", lambda *args: {})
    monkeypatch.setattr(module, "contextual_overfit", overfit)
    monkeypatch.setattr(module, "source_hash", lambda: "frozen-test-source")
    monkeypatch.setattr(module, "run_contextual_epoch", run)
    monkeypatch.setattr(module, "predict_contextual_recording", predict)
    monkeypatch.setattr(module, "generation_report", lambda *args: reports[events["epochs"]])
    monkeypatch.setattr(module, "calibrate_generation_outputs", calibrate)
    monkeypatch.setattr(module, "export_contextual_package", export)
    monkeypatch.setattr(module, "load_feedback_spec", lambda *args:
                        ({"acceptance": {"whole_sentence_segments": [{"recording_id": "train", "segment_id": "sentence"}]}},
                         {"manifest_sha256": hashlib.sha256(args[0].read_bytes()).hexdigest()}))
    monkeypatch.setattr(module, "feedback_report", lambda *args: {"passed": feedback_passed})
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text("reviewed training acceptance")
    return prepared, context, tmp_path / "parent", tmp_path / "run", acceptance, selected, events


@pytest.mark.parametrize("fault", ["corpus_hash", "label", "held_out", "missing_record", "context_identity"])
def test_context_corpus_rejects_changed_supervision_encoder_or_split_membership(tmp_path, fault):
    prepared, context, cached = setup_corpus(tmp_path)
    if fault == "corpus_hash":
        cached["prepared_corpus_sha256"] = "0" * 64
    elif fault == "label":
        cached["recordings"][0]["segments"] = []
    elif fault == "held_out":
        cached["recordings"][0]["split"] = "test"
    elif fault == "missing_record":
        cached["recordings"].pop()
    else:
        cached["recordings"][0]["context_identity"]["encoder_sha256"] = "0" * 64
    save_json(context / "corpus.json", cached)
    with pytest.raises(ValueError):
        module.load_contextual_corpus(prepared, context)


def test_context_corpus_accepts_exact_original_labels_with_complete_new_feature_identity(tmp_path):
    prepared, context, _ = setup_corpus(tmp_path)
    corpus, records, frontend, identity = module.load_contextual_corpus(prepared, context)
    assert len(corpus["recordings"]) == 3
    assert {record["split"] for record in records} == {"train", "validation"}
    assert frontend["featureCount"] == 82
    assert identity["context_corpus_sha256"] == module.file_hash(context / "corpus.json")


def test_validation_improvement_cannot_bypass_failed_training_feedback_gate(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, _, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8)], feedback_passed=False)
    result = module.train_contextual(prepared, context, parent, run, version="context-test", epochs=1,
                                     device="cpu", acceptance_manifest=acceptance)
    assert result["status"] == "parent_retained"
    assert result["selected_epoch"] == 0
    assert events["exports"] == 0
    assert events["prediction_splits"] == ["validation", "validation", "train"]
    epoch = torch.load(run / "epochs/epoch-1.pt", weights_only=True)
    assert epoch["feedback"] == {"passed": False}
    assert epoch["eligible"] is False
    assert not (run / "package").exists()


def test_selected_fusion_weights_and_decoder_resume_as_one_pair_without_repeating_overfit(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, decoder, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8), report(0.3, 8)])
    result = module.train_contextual(prepared, context, parent, run, version="context-test", epochs=2,
                                     device="cpu", acceptance_manifest=acceptance)
    assert result["selected_epoch"] == 1
    assert torch.all(events["exported_bias"] == 1)
    assert events["exported_decoder"] == decoder
    assert events["overfits"] == 1
    (run / "best.pt").unlink()
    (run / "selected-decoder.json").unlink()
    resumed = module.train_contextual(prepared, context, parent, run, version="context-test", epochs=2,
                                      device="cpu", acceptance_manifest=acceptance)
    assert resumed == result
    assert events["epochs"] == 2
    assert events["overfits"] == 1
    assert torch.all(events["exported_bias"] == 1)
    assert torch.all(torch.load(run / "best.pt", weights_only=True)["correction.bias"] == 1)
    assert json.loads((run / "selected-decoder.json").read_text()) == decoder


def test_changed_acceptance_policy_or_learning_rate_requires_a_distinct_run(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, _, _ = setup_run(tmp_path, monkeypatch, [report(), report()])
    module.train_contextual(prepared, context, parent, run, version="context-test", epochs=1,
                            device="cpu", acceptance_manifest=acceptance)
    with pytest.raises(ValueError, match="identity"):
        module.train_contextual(prepared, context, parent, run, version="context-test", epochs=1,
                                device="cpu", acceptance_manifest=acceptance, learning_rate=2e-3)
    acceptance.write_text("changed reviewed acceptance")
    with pytest.raises(ValueError, match="identity"):
        module.train_contextual(prepared, context, parent, run, version="context-test", epochs=1,
                                device="cpu", acceptance_manifest=acceptance)


def test_contextual_overfit_failure_leaves_the_main_model_unchanged(tmp_path):
    prepared, context, _ = setup_corpus(tmp_path)
    _, records, frontend, _ = module.load_contextual_corpus(prepared, context)
    dataset = ContextualTimingDataset(records, frontend, 3, "train")
    model = ContextualTimingModel(3, width=2, context_width=2)
    state = {key: value.clone() for key, value in model.state_dict().items()}
    with pytest.raises(ValueError, match="30%"):
        module.contextual_overfit(model, dataset, "cpu", tmp_path, steps=1)
    assert all(torch.equal(value, state[key]) for key, value in model.state_dict().items())


def test_joint_snap_failure_retains_parent_and_never_runs_generation_grid(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, _, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8)])
    monkeypatch.setattr(module, "calibrate_snap_outputs", lambda *args: (None, {"eligible": False}))
    monkeypatch.setattr(module, "calibrate_generation_outputs", lambda *args, **kwargs:
                        pytest.fail("An infeasible snap grid must not run generation selection."))
    result = module.train_contextual(prepared, context, parent, run, version="joint-test", epochs=1,
                                     device="cpu", acceptance_manifest=acceptance, calibrate_snap=True)
    assert result["status"] == "parent_retained"
    assert events["exports"] == 0
    checkpoint = torch.load(run / "epochs/epoch-1.pt", weights_only=True)
    assert checkpoint["eligible"] is False
    assert checkpoint["decoder"] is not None
    assert json.loads((run / "snap-calibration/epoch-1.json").read_text()) == {"eligible": False}


def test_contextual_warm_start_uses_complete_weights_and_decoder_as_the_comparison_parent(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, _, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8)])
    contextual_parent = tmp_path / "contextual-parent"
    expected_decoder = make_decoder()
    expected_decoder["profiles"]["default"]["snapEndThreshold"] = 0.3
    checked = []

    def restore(package, model, *args):
        assert package == contextual_parent.resolve()
        state = {key: value.clone() for key, value in model.state_dict().items()}
        state["correction.bias"].fill_(0.25)
        return state, {"modelId": "current-contextual-parent", "packageDirectory": str(package),
                       "decoder": expected_decoder}

    def parity(model, package, identity, *args):
        checked.append(identity["modelId"])
        assert torch.all(model.correction.bias == 0.25)
        return {"passed": True}

    def snap(outputs, feedback, decoder, baseline, spec):
        assert decoder == expected_decoder
        return decoder, {"eligible": True}

    monkeypatch.setattr(module, "load_contextual_initial_weights", restore)
    monkeypatch.setattr(module, "verify_contextual_parent_inference", parity)
    monkeypatch.setattr(module, "calibrate_snap_outputs", snap)
    result = module.train_contextual(prepared, context, parent, run, version="warm-start", epochs=1,
                                     device="cpu", acceptance_manifest=acceptance,
                                     initial_context_package=contextual_parent, calibrate_snap=True)
    assert result["selected_epoch"] == 1
    assert checked == ["current-contextual-parent"]
    configuration = json.loads((run / "configuration.json").read_text())
    assert configuration["context_initialization"]["modelId"] == "current-contextual-parent"
    assert configuration["decoder_policy"] == "validation_joint_snap_generation_grid"
    assert events["exports"] == 1


def test_actual_quality_guards_require_a_contextual_baseline_before_reading_data(tmp_path):
    with pytest.raises(ValueError, match="contextual parent baseline"):
        module.train_contextual(tmp_path, tmp_path, tmp_path, tmp_path, version="invalid", guard_actual_quality=True)


def test_actual_quality_failure_blocks_export_even_when_all_old_guards_pass(tmp_path, monkeypatch):
    prepared, context, parent, run, acceptance, _, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8)])

    def restore(package, model, *args):
        return model.state_dict(), {"modelId": "contextual", "decoder": make_decoder()}

    def compare(first, second, first_decoder, second_decoder, **kwargs):
        assert [record["split"] for record, _ in first] == ["validation"]
        assert [record["split"] for record, _ in kwargs["baseline_feedback_outputs"]] == ["train"]
        assert [record["split"] for record, _ in kwargs["candidate_feedback_outputs"]] == ["train"]
        return {"eligible": False, "failures": [{"gate": "actual_snap"}]}

    monkeypatch.setattr(module, "load_contextual_initial_weights", restore)
    monkeypatch.setattr(module, "verify_contextual_parent_inference", lambda *args: {"passed": True})
    monkeypatch.setattr("koumori.ml.candidate_comparison.compare_candidate_outputs", compare)
    result = module.train_contextual(prepared, context, parent, run, version="actual-quality", epochs=1,
                                     device="cpu", acceptance_manifest=acceptance,
                                     initial_context_package=tmp_path / "contextual-parent", guard_actual_quality=True)
    assert result["status"] == "parent_retained"
    assert events["exports"] == 0
    comparison = json.loads((run / "comparisons/epoch-1.json").read_text())
    assert comparison["failures"] == [{"gate": "actual_snap"}]


def test_actual_quality_without_optional_feedback_passes_no_unrequested_feedback_outputs(tmp_path, monkeypatch):
    prepared, context, parent, run, _, _, events = setup_run(
        tmp_path, monkeypatch, [report(), report(0.6, 8)])

    def restore(package, model, *args):
        return model.state_dict(), {"modelId": "contextual", "decoder": make_decoder()}

    def compare(first, second, first_decoder, second_decoder, **kwargs):
        assert kwargs["feedback_spec"] is None
        assert kwargs["baseline_feedback_outputs"] is None
        assert kwargs["candidate_feedback_outputs"] is None
        return {"eligible": True}

    monkeypatch.setattr(module, "load_contextual_initial_weights", restore)
    monkeypatch.setattr(module, "verify_contextual_parent_inference", lambda *args: {"passed": True})
    monkeypatch.setattr("koumori.ml.candidate_comparison.compare_candidate_outputs", compare)
    result = module.train_contextual(prepared, context, parent, run, version="no-optional-feedback", epochs=1,
                                     device="cpu", initial_context_package=tmp_path / "contextual-parent",
                                     guard_actual_quality=True)
    assert result["status"] == "validation_improved"
    assert events["exports"] == 1
