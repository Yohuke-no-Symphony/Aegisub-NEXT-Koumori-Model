"""Explicit precision and usefulness gates for validation-only snap calibration."""

from __future__ import annotations


def select_snap_threshold(observations: list[dict]) -> dict:
    if not observations:
        raise ValueError("Snap calibration requires threshold observations.")
    candidates = []
    for observation in observations:
        eligible, accepted, correct = (observation[name] for name in ("eligible", "accepted", "correct"))
        precision = correct / accepted if accepted else 0.0
        coverage = accepted / eligible if eligible else 0.0
        domains = observation.get("domains", {})
        domains_pass = all(item["accepted"] > 0 and item["eligible"] > 0
                           and item["correct"] / item["accepted"] >= 0.95
                           and item["accepted"] / item["eligible"] >= 0.6 for item in domains.values())
        candidates.append({**observation, "precision": precision, "coverage": coverage,
                           "correct_edge_f1": 2 * correct / (eligible + accepted) if eligible + accepted else 0.0,
                           "status": "passed" if precision >= 0.95 and coverage >= 0.6 and domains_pass
                           else "insufficient_quality"})
    selected = max(candidates, key=lambda item: (
        item["status"] == "passed",
        item["coverage"] if item["status"] == "passed" else item["correct_edge_f1"],
        item["precision"], item["threshold"]))
    return {**selected, "requirements": {"precision": 0.95, "coverage": 0.6},
            "selection": "feasible_coverage_then_precision_else_diagnostic_correct_edge_f1",
            "candidates": candidates}
