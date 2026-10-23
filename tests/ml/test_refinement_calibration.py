import copy

import numpy as np
import pytest

from koumori.ml import refinement_calibration as module
from koumori.ml.decoder import make_decoder
from koumori.ml.selection import refinement_is_eligible, refinement_summary


def fixture_output():
    recording = {"id": "validation", "split": "validation", "source_group_id": "held-out",
                 "duration_seconds": 4, "domain": "speech", "known_ranges": [{"start": 0, "end": 4}],
                 "segments": [{"start": 1, "end": 3, "slot": 0, "domain": "speech"}]}
    probabilities = np.zeros((400, 1, 3), dtype=np.float32)
    probabilities[100:301, 0, 0] = 0.9
    probabilities[100, 0, 1] = 0.4
    probabilities[300, 0, 2] = 0.3
    probabilities[250, 0, 2] = 0.5
    decoder = make_decoder()
    decoder["profiles"]["default"].pop("snapStartThreshold")
    decoder["profiles"]["default"].pop("snapEndThreshold")
    return recording, probabilities, decoder


def test_generation_calibration_reuses_probabilities_keeps_snap_thresholds_and_reports_all_candidates(monkeypatch):
    recording, probabilities, decoder = fixture_output()
    before = copy.deepcopy(decoder)
    baseline = refinement_summary(module.generation_report([(recording, probabilities)], decoder))
    calls = []

    def predict(model, record, frontend, device):
        calls.append(record["id"])
        return probabilities

    monkeypatch.setattr(module, "predict_recording", predict)
    chosen, report, audit = module.calibrate_generation(None, [recording], {}, decoder, "cpu", baseline)
    assert calls == ["validation"]
    assert decoder == before
    assert refinement_is_eligible(refinement_summary(report), baseline)
    assert chosen["profiles"]["default"]["snapStartThreshold"] == 0.5
    assert chosen["profiles"]["default"]["snapEndThreshold"] == 0.5
    assert chosen["profiles"]["speech"] == before["profiles"]["speech"]
    assert audit["evaluated_split"] == "validation"
    assert len(audit["candidates"]) == 76
    assert audit["snap_thresholds_changed"] is False
    assert audit["source_groups"] == ["held-out"]


@pytest.mark.parametrize("split", ["train", "test"])
def test_generation_calibration_rejects_training_or_test_features_before_inference(monkeypatch, split):
    recording, _, decoder = fixture_output()
    recording["split"] = split
    monkeypatch.setattr(module, "predict_recording", lambda *args: pytest.fail("held-out guard must precede inference"))
    with pytest.raises(ValueError, match="validation"):
        module.calibrate_generation(None, [recording], {}, decoder, "cpu", {})


def test_domain_regression_cannot_be_hidden_by_global_improvement():
    recording, probabilities, decoder = fixture_output()
    report = module.generation_report([(recording, probabilities)], decoder)
    baseline = refinement_summary(report)
    changed = copy.deepcopy(baseline)
    changed["segment_f1_50ms"] += 0.1
    changed["domains"]["speech"]["mean_iou"] -= 0.1
    assert not refinement_is_eligible(changed, baseline)
    changed["domains"] = {}
    assert not refinement_is_eligible(changed, baseline)


def test_feedback_gate_prevents_selection_even_when_validation_is_eligible():
    recording, probabilities, decoder = fixture_output()
    outputs = [(recording, probabilities)]
    baseline = refinement_summary(module.generation_report(outputs, decoder))
    _, _, audit = module.calibrate_generation_outputs(outputs, decoder, baseline,
                                                     candidate_gate=lambda candidate: {"passed": False})
    assert not audit["selected_eligible"]
    assert any(candidate["validation_eligible"] for candidate in audit["candidates"])
    assert not any(candidate["eligible"] for candidate in audit["candidates"])


def test_null_snap_thresholds_inherit_generation_threshold_before_calibration():
    recording, probabilities, decoder = fixture_output()
    decoder["profiles"]["default"].update(snapStartThreshold=None, snapEndThreshold=None)
    baseline = refinement_summary(module.generation_report([(recording, probabilities)], decoder))
    selected, _, _ = module.calibrate_generation_outputs([(recording, probabilities)], decoder, baseline)
    assert selected["profiles"]["default"]["snapStartThreshold"] == 0.5
    assert selected["profiles"]["default"]["snapEndThreshold"] == 0.5
