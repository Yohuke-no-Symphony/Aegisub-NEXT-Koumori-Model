"""Evaluation keeps overlap multiplicity and uses actual tolerance matchings."""

import numpy as np

from koumori.ml.diagnostics import distribution, matched_edge_errors
from koumori.ml.metrics import boundary_metrics, interval_metrics, overlap_edges, tolerance_match_count


def test_tolerance_matching_accepts_short_disjoint_intervals_with_correct_endpoints():
    measured = interval_metrics([{"start": 1, "end": 1.01}], [{"start": 1.03, "end": 1.04}])
    assert measured["matches_50ms"] == 1
    assert measured["matches_20ms"] == 0
    assert measured["matched_count"] == 0


def test_one_prediction_cannot_explain_two_simultaneous_gold_intervals():
    measured = interval_metrics([{"start": 1, "end": 2}, {"start": 1, "end": 2}], [{"start": 1, "end": 2}])
    assert measured["matches_50ms"] == 1
    assert measured["recall_50ms"] == 0.5
    assert measured["precision_50ms"] == 1


def test_tolerance_assignment_maximizes_correct_pairs_before_other_similarity():
    gold = np.asarray([[1, 2], [1.04, 2.04]])
    predicted = np.asarray([[1.03, 2.03], [0.97, 1.97]])
    assert tolerance_match_count(gold, predicted, 0.05) == 2


def test_overlap_sweep_preserves_touching_and_nested_interval_semantics():
    rows, columns = overlap_edges([{"start": 0, "end": 1}, {"start": 1, "end": 2}],
                                  [{"start": 0.5, "end": 1.5}, {"start": 2, "end": 3}])
    assert set(zip(rows, columns)) == {(0, 0), (1, 0)}


def test_boundary_matching_is_one_to_one_and_empty_reports_have_all_tolerances():
    result = boundary_metrics([{"start": 1, "end": 2}, {"start": 1, "end": 3}], [{"start": 1, "end": 3}])
    assert result["start"]["matches_50ms"] == 1
    empty = interval_metrics([], [])
    assert all(empty[f"matches_{tolerance}ms"] == 0 for tolerance in (20, 50, 100))


def test_validation_diagnostics_keep_sign_and_report_unmatched_boundaries():
    errors = matched_edge_errors([1, 2, 8], [0.9, 2.2, 10], 0.5)
    np.testing.assert_allclose(errors, [-100, 200])
    assert len(matched_edge_errors([1, 1], [1], 0.5)) == 1
    assert len(matched_edge_errors([1], [10], 0.5)) == 0
    measured = distribution(errors.tolist())
    np.testing.assert_allclose(measured["mean_signed_ms"], 50, atol=1e-9)
    assert measured["early_over_50ms"] == 1
    assert measured["late_over_50ms"] == 1
