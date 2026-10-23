"""Fixed-decoder validation guards for model refinement against an unchanged parent."""

from __future__ import annotations

import math

REFINEMENT_GUARDS = ("segment_f1_50ms", "mean_iou", "start_precision", "start_recall", "start_f1",
                     "end_precision", "end_recall", "end_f1")


def refinement_summary(report: dict) -> dict:
    records = report["recordings"]
    if not records:
        raise ValueError("Refinement selection requires validation recordings.")
    result = {"segment_f1_50ms": report["macro_f1_50ms"],
              "mean_iou": sum(record["metrics"]["mean_iou"] for record in records) / len(records)}
    for edge in ("start", "end"):
        counts = [record["raw_snap"][edge] for record in records]
        gold = sum(item["reference_count"] for item in counts)
        candidates = sum(item["candidate_count"] for item in counts)
        matched = sum(item["matches_50ms"] for item in counts)
        result[edge + "_precision"] = matched / candidates if candidates else 0.0
        result[edge + "_recall"] = matched / gold if gold else 0.0
        result[edge + "_f1"] = 2 * matched / (gold + candidates) if gold + candidates else 0.0
        result[edge + "_candidates"] = candidates
    domains = sorted({row["domain"] for row in report.get("domain_recordings", [])
                      if row["domain"] in ("speech", "singing")})
    if domains:
        result["domains"] = {}
        for domain in domains:
            metrics = [row["metrics"] for row in report["domain_recordings"] if row["domain"] == domain]
            result["domains"][domain] = {
                "segment_f1_50ms": sum(row["f1_50ms"] for row in metrics) / len(metrics),
                "mean_iou": sum(row["mean_iou"] for row in metrics) / len(metrics)}
    if any(not math.isfinite(result[key]) for key in REFINEMENT_GUARDS):
        raise ValueError("Refinement validation metrics must be finite.")
    if any(not math.isfinite(value) for summary in result.get("domains", {}).values() for value in summary.values()):
        raise ValueError("Refinement domain validation metrics must be finite.")
    return result


def refinement_rank(summary: dict) -> tuple[float, float, float]:
    benefit = (summary["segment_f1_50ms"] + summary["start_f1"] + summary["end_f1"]) / 3
    return benefit, summary["segment_f1_50ms"], summary["mean_iou"]


def refinement_is_eligible(candidate: dict, baseline: dict) -> bool:
    if not all(math.isfinite(candidate[key]) and candidate[key] >= baseline[key] - 1e-8 for key in REFINEMENT_GUARDS):
        return False
    for domain, reference in baseline.get("domains", {}).items():
        measured = candidate.get("domains", {}).get(domain, {})
        if any(key not in measured or not math.isfinite(measured[key]) or measured[key] < value - 1e-8
               for key, value in reference.items()):
            return False
    return True
