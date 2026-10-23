import copy

import numpy as np
import pytest

from koumori.ml import end_head_selection as module
from koumori.ml.decoder import make_decoder


def inputs():
    validation = {"id": "validation", "split": "validation", "source_group_id": "validation"}
    train = {"id": "reviewed-training", "split": "train", "source_group_id": "train"}
    first = np.full((10, 3, 3), 0.1, dtype=np.float32)
    second = first.copy()
    second[:, :, 2] = 0.2
    return [(validation, first)], [(copy.deepcopy(validation), second)], [(train, first)], [(copy.deepcopy(train), second)]


def summary(segment=0.5, iou=0.8):
    return {"segment_f1_50ms": segment, "mean_iou": iou,
            **{edge + "_" + metric: 0.5 for edge in ("start", "end") for metric in ("precision", "recall", "f1")},
            "domains": {domain: {"segment_f1_50ms": 0.5, "mean_iou": 0.8} for domain in ("speech", "singing")}}


def install_metrics(monkeypatch, *, actual_change=None, raw_eligible=True, feedback=True, complete_eligible=True):
    calls = []

    def generation(outputs, decoder):
        if outputs[0][1][0, 0, 2] < 0.15:
            return {"summary": summary()}
        coverage = decoder["profiles"]["default"]["coverageThreshold"]
        return {"summary": summary(segment=0.4 + coverage * 0.5, iou=0.7 if coverage == 0.3 else 0.8)}

    def snaps(outputs, decoder):
        result = {domain: {edge: {"eligible": 80, "precision": 0.9, "coverage": 0.75, "worsened_rate": 0.02}
                           for edge in ("start", "end")} for domain in ("all", "speech", "singing")}
        if actual_change and outputs[0][1][0, 0, 2] > 0.15:
            domain, metric, value = actual_change
            result[domain]["end"][metric] = value
        return result

    def raw(outputs, decoder, edge):
        value = 0.6 + decoder["profiles"]["default"]["snapEndThreshold"] * 0.1 if raw_eligible else 0.4
        return dict.fromkeys(("precision", "recall", "f1"), value)

    def compare(baseline, candidate, original, decoder, **options):
        calls.append(copy.deepcopy(decoder))
        coverage = decoder["profiles"]["default"]["coverageThreshold"]
        passed = complete_eligible and coverage == 0.5
        return {"eligible": passed, "failures": [] if passed else [{"gate": "micro", "metric": "matches_50ms"}]}

    monkeypatch.setattr(module, "generation_report", generation)
    monkeypatch.setattr(module, "refinement_summary", lambda report: report["summary"])
    monkeypatch.setattr(module, "_snap_summary", snaps)
    monkeypatch.setattr(module, "_edge_summary", raw)
    monkeypatch.setattr(module, "feedback_report", lambda *args: {"snaps": [{"end": {"passed": feedback}}]})
    monkeypatch.setattr(module, "compare_candidate_outputs", compare)
    return calls


def select(values, decoder, output):
    baseline, candidate, baseline_feedback, feedback = values
    return module.select_end_head_candidate(baseline, candidate, decoder, baseline_feedback=baseline_feedback,
                                             feedback_outputs=feedback, spec={"reviewed": True}, directory=output)


def test_selects_only_a_fully_guarded_generation_candidate_without_changing_start_or_input_decoder(tmp_path, monkeypatch):
    values, decoder = inputs(), make_decoder()
    decoder["profiles"]["default"].update(snapStartThreshold=0.45, snapEndThreshold=0.65)
    before = copy.deepcopy(decoder)
    calls = install_metrics(monkeypatch)
    selected, report, audit = select(values, decoder, tmp_path)
    assert selected is not None and report is not None
    assert selected["profiles"]["default"]["snapEndThreshold"] == 0.65
    assert selected["profiles"]["default"]["snapStartThreshold"] == 0.45
    assert selected["profiles"]["default"]["coverageThreshold"] == 0.5
    assert selected["profiles"]["speech"] == before["profiles"]["speech"]
    assert selected["profiles"]["singing"] == before["profiles"]["singing"]
    assert decoder == before
    assert audit["selected_eligible"] and audit["start_snap_unchanged"]
    assert not audit["independent_quality_acceptance"]
    assert len(audit["generation_candidates"]) == 76
    assert {row["threshold"] for row in audit["end_thresholds"]} == {*module.SNAP_GRID["end"], 0.65}
    assert len(calls) == 51
    assert all(call["profiles"]["default"]["snapStartThreshold"] == 0.45 for call in calls)
    assert (tmp_path / "selected-comparison.json").is_file()
    assert len(list((tmp_path / "comparisons").glob("*.json"))) == 51


def test_raw_end_failure_prunes_every_generation_combination(tmp_path, monkeypatch):
    calls = install_metrics(monkeypatch, raw_eligible=False)
    selected, report, audit = select(inputs(), make_decoder(), tmp_path)
    assert selected is None and report is None
    assert audit["generation_pruned_by_necessary_end_guards"] == 76
    assert not audit["generation_candidates"] and not calls
    assert all(any(failure["gate"] == "raw_end" for failure in row["failures"]) for row in audit["end_thresholds"])
    assert (tmp_path / "selection.json").is_file()


@pytest.mark.parametrize("domain", ["all", "speech", "singing"])
@pytest.mark.parametrize("metric,value", [("precision", 0.89), ("coverage", 0.74), ("worsened_rate", 0.03)])
def test_actual_capture_regression_cannot_be_hidden_by_better_raw_peaks(tmp_path, monkeypatch, domain, metric, value):
    calls = install_metrics(monkeypatch, actual_change=(domain, metric, value))
    selected, report, audit = select(inputs(), make_decoder(), tmp_path)
    assert selected is None and report is None and not calls
    assert audit["generation_pruned_by_necessary_end_guards"] == 76
    assert all(any(item["gate"] == "actual_end" and item["domain"] == domain and item["metric"] == metric
                   for item in row["failures"]) for row in audit["end_thresholds"])


def test_reviewed_end_feedback_is_a_necessary_gate_even_when_validation_is_better(tmp_path, monkeypatch):
    calls = install_metrics(monkeypatch, feedback=False)
    selected, report, audit = select(inputs(), make_decoder(), tmp_path)
    assert selected is None and report is None and not calls
    assert all({"gate": "reviewed_end"} in row["failures"] for row in audit["end_thresholds"])


def test_full_micro_and_per_source_comparison_cannot_be_bypassed_after_all_end_gates_pass(tmp_path, monkeypatch):
    calls = install_metrics(monkeypatch, complete_eligible=False)
    selected, report, audit = select(inputs(), make_decoder(), tmp_path)
    assert selected is None and report is None
    assert calls and not audit["selected_eligible"]
    assert len(audit["generation_candidates"]) == 76
    assert not any(row["eligible"] for row in audit["generation_candidates"])
    assert all(row["failures"][0]["gate"] == "micro" for row in audit["generation_candidates"] if row["raw_eligible"])


@pytest.mark.parametrize("population", ["validation", "feedback"])
@pytest.mark.parametrize("channel", [0, 1])
def test_even_one_ulp_of_nonend_change_is_rejected_before_scoring(tmp_path, monkeypatch, population, channel):
    values = inputs()
    candidate = values[1 if population == "validation" else 3][0][1]
    candidate[0, 0, channel] = np.nextafter(candidate[0, 0, channel], np.float32(1))
    monkeypatch.setattr(module, "generation_report", lambda *args: pytest.fail("must check nonend invariance first"))
    with pytest.raises(ValueError, match="exactly unchanged"):
        select(values, make_decoder(), tmp_path)


@pytest.mark.parametrize("population,split", [("validation", "test"), ("validation", "train"),
                                              ("feedback", "test"), ("feedback", "validation")])
def test_heldout_and_training_roles_cannot_be_mixed(tmp_path, monkeypatch, population, split):
    values = inputs()
    values[1 if population == "validation" else 3][0][0]["split"] = split
    monkeypatch.setattr(module, "generation_report", lambda *args: pytest.fail("must reject split before scoring"))
    with pytest.raises(ValueError, match="split"):
        select(values, make_decoder(), tmp_path)


@pytest.mark.parametrize("invalid", ["shape", "channels", "object", "complex", "nan", "range", "metadata", "empty"])
def test_invalid_probabilities_and_identity_are_rejected_before_selection(tmp_path, monkeypatch, invalid):
    values = list(inputs())
    record, probabilities = values[1][0]
    if invalid == "shape":
        probabilities = probabilities[:-1]
    elif invalid == "channels":
        probabilities = probabilities[:, :, :2]
    elif invalid == "object":
        probabilities = probabilities.astype(object)
    elif invalid == "complex":
        probabilities = probabilities.astype(np.complex64)
    elif invalid == "nan":
        probabilities[0, 0, 2] = np.nan
    elif invalid == "range":
        probabilities[0, 0, 2] = 1.1
    elif invalid == "metadata":
        record["source_group_id"] = "other-group"
    else:
        values[1] = []
    if invalid != "empty":
        values[1][0] = record, probabilities
    monkeypatch.setattr(module, "generation_report", lambda *args: pytest.fail("must reject invalid inputs before scoring"))
    with pytest.raises(ValueError):
        select(values, make_decoder(), tmp_path)
