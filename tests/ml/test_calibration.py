"""A precise but almost never active snap threshold is not usable."""

import pytest

from koumori.ml.calibration import select_snap_threshold


@pytest.mark.parametrize("accepted,correct", [(0, 0), (7, 7), (80, 60)])
def test_inadequate_precision_or_coverage_is_not_reported_as_usable(accepted, correct):
    result = select_snap_threshold([{"threshold": 0.9, "eligible": 100, "accepted": accepted, "correct": correct}])
    assert result["status"] == "insufficient_quality"


def test_feasible_threshold_is_preferred_and_both_requirements_are_reported():
    result = select_snap_threshold([
        {"threshold": 0.9, "eligible": 100, "accepted": 7, "correct": 7},
        {"threshold": 0.6, "eligible": 100, "accepted": 60, "correct": 57},
        {"threshold": 0.3, "eligible": 100, "accepted": 90, "correct": 70},
    ])
    assert result["threshold"] == 0.6
    assert result["status"] == "passed"
    assert result["precision"] == 0.95
    assert result["coverage"] == 0.6


def test_infeasible_candidates_keep_a_useful_diagnostic_without_claiming_acceptance():
    result = select_snap_threshold([
        {"threshold": 0.9, "eligible": 1000, "accepted": 7, "correct": 7},
        {"threshold": 0.5, "eligible": 1000, "accepted": 700, "correct": 560},
    ])
    assert result["threshold"] == 0.5
    assert result["status"] == "insufficient_quality"
    assert len(result["candidates"]) == 2


def test_default_profile_cannot_hide_an_unsupported_domain_behind_aggregate_counts():
    result = select_snap_threshold([{
        "threshold": 0.5, "eligible": 1000, "accepted": 800, "correct": 780,
        "domains": {"speech": {"eligible": 900, "accepted": 790, "correct": 775},
                    "singing": {"eligible": 100, "accepted": 10, "correct": 5}},
    }])
    assert result["status"] == "insufficient_quality"
