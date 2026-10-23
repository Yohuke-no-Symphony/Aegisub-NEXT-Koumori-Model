"""Machine-readable production gates, using only the agreed assistance targets."""


def assess_quality(test_report: dict) -> dict:
    criteria = []
    diagnostics = {}
    for domain in ("speech", "singing"):
        recordings = [item for item in test_report.get("domain_recordings", test_report["recordings"]) if item["domain"] == domain]
        predicted = sum(item["metrics"]["predicted_count"] for item in recordings)
        references = sum(item["metrics"]["reference_count"] for item in recordings)
        matched = sum(item["metrics"]["matched_count"] for item in recordings)
        correct_segments = sum(item["metrics"].get("matches_50ms", 0) for item in recordings)
        ratio = correct_segments / predicted if predicted else None
        criteria.append({"name": f"{domain}.generationGoldConsistencyProxy", "threshold": 0.8,
                         "actual": ratio, "passed": ratio is not None and ratio >= 0.8,
                         "predictedCount": predicted, "correctCount": correct_segments})
        for edge in ("start", "end"):
            observations = [item.get("snap", {}).get("acceptance", {}).get(edge, {}) for item in recordings]
            eligible = sum(item.get("eligible", 0) for item in observations)
            accepted = sum(item.get("accepted", 0) for item in observations)
            correct = sum(item.get("correct", 0) for item in observations)
            precision = correct / accepted if accepted else None
            coverage = accepted / eligible if eligible else None
            criteria.extend([
                {"name": f"{domain}.{edge}.snapPrecision50ms", "threshold": 0.95, "actual": precision,
                 "passed": precision is not None and precision >= 0.95, "acceptedCount": accepted},
                {"name": f"{domain}.{edge}.eligibleSnapCoverage", "threshold": 0.6, "actual": coverage,
                 "passed": coverage is not None and coverage >= 0.6, "eligibleCount": eligible},
            ])
        diagnostics[domain] = {"referenceCount": references, "predictedCount": predicted,
                               "unmatchedReferenceRate": (references - matched) / references if references else None,
                               "unmatchedPredictionRate": (predicted - matched) / predicted if predicted else None,
                               "goldConsistentRecall": correct_segments / references if references else None}
    metrics_pass = all(item["passed"] for item in criteria)
    independent = test_report.get("independent_test_verified", True)
    result = {"status": "passed" if metrics_pass and independent else "not_met",
            "metricTargetsMet": metrics_pass, "independentTestVerified": independent,
            "evaluatedSplit": test_report.get("evaluated_split", "test"), "criteria": criteria, "diagnostics": diagnostics,
            "generationMetric": "one_to_one_gold_start_and_end_within_50ms_per_prediction",
            "humanVisualAcceptanceClaimed": False,
            "deploymentProfile": test_report.get("deployment_profile", "default"),
            "domainProtocol": test_report.get("domain_protocol"),
            "snapProtocol": "fixed_250ms_radius_offsets_50_100_150_250ms_each_sign_known_ranges_only",
            "uiZoomPixelLimitApplied": False}
    if not independent:
        result.update(evaluationPurpose="historical_source_regression",
                      reason="historical_source_overlap_requires_new_independent_test_for_release")
    return result
