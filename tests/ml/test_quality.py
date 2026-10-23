from koumori.ml.quality import assess_quality


def make_recording(domain):
    return {"domain": domain, "metrics": {"reference_count": 100, "predicted_count": 100,
            "matched_count": 95, "matches_50ms": 80},
            "snap": {"acceptance": {edge: {"eligible": 100, "accepted": 60, "correct": 57}
                                    for edge in ("start", "end")}}}


def test_exact_agreed_thresholds_pass_without_claiming_human_acceptance():
    result = assess_quality({"recordings": [make_recording("speech"), make_recording("singing")]})
    assert result["status"] == "passed"
    assert result["humanVisualAcceptanceClaimed"] is False
    assert len(result["criteria"]) == 10


def test_missing_domain_cannot_be_claimed_supported():
    result = assess_quality({"recordings": [make_recording("speech")]})
    assert result["status"] == "not_met"
    assert any(item["actual"] is None for item in result["criteria"])


def test_low_acceptance_cannot_hide_behind_high_precision():
    speech, singing = make_recording("speech"), make_recording("singing")
    speech["snap"]["acceptance"]["start"].update(accepted=10, correct=10)
    result = assess_quality({"recordings": [speech, singing]})
    assert result["status"] == "not_met"
    failed = [item["name"] for item in result["criteria"] if not item["passed"]]
    assert failed == ["speech.start.eligibleSnapCoverage"]


def test_historical_test_sources_cannot_pass_production_acceptance_even_if_metrics_pass():
    result = assess_quality({"recordings": [make_recording("speech"), make_recording("singing")],
                             "independent_test_verified": False})
    assert result["status"] == "not_met"
    assert result["metricTargetsMet"] is True
    assert result["independentTestVerified"] is False
    assert result["evaluationPurpose"] == "historical_source_regression"
