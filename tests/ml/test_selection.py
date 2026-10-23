import copy

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.evaluate import raw_snap_metrics
from koumori.ml.selection import refinement_is_eligible, refinement_rank, refinement_summary


def test_raw_snap_precision_counts_false_peaks_inside_an_otherwise_correct_sentence():
    values = np.zeros((400, 1, 3), dtype=np.float32)
    values[100, 0, 1] = 0.9
    values[300, 0, 2] = 0.9
    values[150, 0, 1:] = 0.9
    values[220, 0, 1:] = 0.9
    measured = raw_snap_metrics([{"start": 1.0, "end": 3.0}], values, make_decoder(), [{"start": 0, "end": 4}])
    for edge in ("start", "end"):
        assert measured[edge]["matches_50ms"] == 1
        assert measured[edge]["candidate_count"] == 3
        assert measured[edge]["precision_50ms"] == pytest.approx(1 / 3)
        assert measured[edge]["recall_50ms"] == 1


def test_raw_snap_metrics_ignore_unknown_ranges_and_do_not_double_count_overlapping_slots():
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[100, :, 1] = 0.9
    values[300, :, 2] = 0.9
    values[50, :, 1:] = 0.99
    reference = [{"start": 1.0, "end": 3.0}, {"start": 1.0, "end": 3.0}]
    measured = raw_snap_metrics(reference, values, make_decoder(), [{"start": 0.9, "end": 3.1}])
    assert measured["start"]["candidate_count"] == 1
    assert measured["end"]["candidate_count"] == 1
    assert measured["start"]["reference_count"] == 1
    assert measured["end"]["f1_50ms"] == 1


def report():
    return {"macro_f1_50ms": 0.5, "recordings": [{"metrics": {"mean_iou": 0.8}, "raw_snap": {
        edge: {"reference_count": 10, "candidate_count": 10, "matches_50ms": 8} for edge in ("start", "end")}}]}


def test_lower_training_loss_cannot_compensate_for_extra_false_snap_candidates():
    baseline = refinement_summary(report())
    changed = copy.deepcopy(report())
    changed["macro_f1_50ms"] = 0.9
    changed["recordings"][0]["raw_snap"]["start"]["candidate_count"] = 20
    candidate = refinement_summary(changed)
    assert not refinement_is_eligible(candidate, baseline)


def test_improved_segments_and_snap_peaks_can_replace_the_parent():
    baseline = refinement_summary(report())
    changed = copy.deepcopy(report())
    changed["macro_f1_50ms"] = 0.6
    for edge in ("start", "end"):
        changed["recordings"][0]["raw_snap"][edge]["candidate_count"] = 8
    candidate = refinement_summary(changed)
    assert refinement_is_eligible(candidate, baseline)
    assert refinement_rank(candidate) > refinement_rank(baseline)


def test_empty_or_nonfinite_validation_cannot_select_a_model():
    with pytest.raises(ValueError, match="validation"):
        refinement_summary({"recordings": []})
    changed = report()
    changed["macro_f1_50ms"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        refinement_summary(changed)


def test_precision_or_f1_improvement_cannot_hide_real_edge_recall_loss():
    baseline = refinement_summary(report())
    changed = copy.deepcopy(report())
    changed["macro_f1_50ms"] = 0.6
    for edge in ("start", "end"):
        changed["recordings"][0]["raw_snap"][edge].update(candidate_count=7, matches_50ms=7)
    candidate = refinement_summary(changed)
    assert candidate["start_precision"] > baseline["start_precision"]
    assert candidate["start_f1"] > baseline["start_f1"]
    assert not refinement_is_eligible(candidate, baseline)
