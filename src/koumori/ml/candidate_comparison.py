"""Compare completed validation candidates without model inference or independent-test claims."""

from __future__ import annotations

import math

from .domains import evaluation_views, known_intervals
from .evaluate import raw_snap_metrics, snap_metrics
from .feedback import feedback_report
from .prediction_outputs import validate_paired_outputs, validate_prediction_outputs
from .refinement_calibration import generation_report
from .selection import REFINEMENT_GUARDS, refinement_is_eligible, refinement_rank, refinement_summary

MAXIMUM_RECORDING_IOU_DROP = 0.03
COMPARISON_TOLERANCE = 1e-8
DOMAINS = ("all", "speech", "singing")
SNAP_COUNTS = ("eligible", "accepted", "correct", "worsened", "unique_reference_edges",
               "accepted_unique_reference_edges", "candidate_count")


def _validate_pair(baseline_outputs: list, candidate_outputs: list, split: str) -> None:
    validate_paired_outputs(baseline_outputs, candidate_outputs, split)


def generation_snap_report(generation_outputs: list, snap_outputs: list | None,
                            decoder: dict, *, split: str = "validation") -> dict:
    """Decode generation outputs and independently score snap outputs, with unchanged single-head fallback."""
    if snap_outputs is None:
        validate_prediction_outputs(generation_outputs, split)
        report = generation_report(generation_outputs, decoder)
    else:
        validate_paired_outputs(generation_outputs, snap_outputs, split)
        raw = {record["id"]: raw_snap_metrics(known_intervals(record, record["segments"]), values,
                                             decoder, record["known_ranges"])
               for record, values in snap_outputs}
        report = generation_report(generation_outputs, decoder, raw_snap=raw)
    if split != "validation":
        report = {**report, "evaluated_split": split}
    return report


def _differences(baseline: dict, candidate: dict) -> dict:
    result = {}
    for key in baseline.keys() & candidate.keys():
        first, second = baseline[key], candidate[key]
        if isinstance(first, dict) and isinstance(second, dict):
            result[key] = _differences(first, second)
        elif (isinstance(first, (int, float)) and not isinstance(first, bool)
              and isinstance(second, (int, float)) and not isinstance(second, bool)):
            result[key] = second - first
    return result


def _failure(failures: list, gate: str, scope: str, metric: str, baseline, candidate, rule: str) -> None:
    failures.append({"gate": gate, "scope": scope, "metric": metric,
                     "baseline": baseline, "candidate": candidate,
                     "difference": candidate - baseline if baseline is not None and candidate is not None else None,
                     "rule": rule})


def _micro_summary(report: dict, domain: str) -> dict:
    rows = report["recordings"] if domain == "all" else [
        row for row in report.get("domain_recordings", []) if row["domain"] == domain]
    counts = {key: sum(row["metrics"][key] for row in rows)
              for key in ("reference_count", "predicted_count", "matches_50ms", "matched_count")}
    references, predictions = counts["reference_count"], counts["predicted_count"]
    return {**counts, "gold_consistent_recall": counts["matches_50ms"] / references if references else None,
            "gold_consistency_proxy": counts["matches_50ms"] / predictions if predictions else None,
            "iou_matched_recall": counts["matched_count"] / references if references else None}


def _snap_summary(outputs: list, decoder: dict) -> dict:
    totals = {domain: {edge: dict.fromkeys(SNAP_COUNTS, 0) for edge in ("start", "end")} for domain in DOMAINS}
    for record, probabilities in outputs:
        views = {"all": (known_intervals(record, record["segments"]), []), **evaluation_views(record, [])}
        for domain in DOMAINS:
            references = views[domain][0]
            if not references:
                continue
            measured = snap_metrics(references, probabilities, decoder, record["known_ranges"], "default")["acceptance"]
            for edge in ("start", "end"):
                for key in SNAP_COUNTS:
                    totals[domain][edge][key] += measured[edge][key]
    for edges in totals.values():
        for counts in edges.values():
            accepted, eligible = counts["accepted"], counts["eligible"]
            counts.update(precision=counts["correct"] / accepted if accepted else None,
                          coverage=accepted / eligible if eligible else None,
                          worsened_rate=counts["worsened"] / accepted if accepted else None)
    return totals


def compare_candidate_outputs(baseline_outputs, candidate_outputs, baseline_decoder, candidate_decoder, *,
                              feedback_spec=None, baseline_feedback_outputs=None,
                              candidate_feedback_outputs=None, baseline_snap_outputs=None,
                              candidate_snap_outputs=None, baseline_feedback_snap_outputs=None,
                              candidate_feedback_snap_outputs=None) -> dict:
    """Apply unchanged upgrade gates to generation outputs and optional separately validated snap-task outputs."""
    _validate_pair(baseline_outputs, candidate_outputs, "validation")
    if baseline_snap_outputs is not None:
        validate_paired_outputs(baseline_outputs, baseline_snap_outputs, "validation")
    if candidate_snap_outputs is not None:
        validate_paired_outputs(candidate_outputs, candidate_snap_outputs, "validation")
    if feedback_spec is not None:
        if baseline_feedback_outputs is None or candidate_feedback_outputs is None:
            raise ValueError("Reviewed feedback requires both baseline and candidate training outputs.")
        _validate_pair(baseline_feedback_outputs, candidate_feedback_outputs, "train")
        if baseline_feedback_snap_outputs is not None:
            validate_paired_outputs(baseline_feedback_outputs, baseline_feedback_snap_outputs, "train")
        if candidate_feedback_snap_outputs is not None:
            validate_paired_outputs(candidate_feedback_outputs, candidate_feedback_snap_outputs, "train")
    elif any(outputs is not None for outputs in (baseline_feedback_outputs, candidate_feedback_outputs,
                                                baseline_feedback_snap_outputs, candidate_feedback_snap_outputs)):
        raise ValueError("Feedback outputs require an explicit reviewed feedback specification.")

    baseline_report = generation_snap_report(baseline_outputs, baseline_snap_outputs, baseline_decoder)
    candidate_report = generation_snap_report(candidate_outputs, candidate_snap_outputs, candidate_decoder)
    baseline = refinement_summary(baseline_report)
    candidate = refinement_summary(candidate_report)
    failures = []
    raw_eligible = refinement_is_eligible(candidate, baseline)
    for metric in REFINEMENT_GUARDS:
        if candidate[metric] < baseline[metric] - COMPARISON_TOLERANCE:
            _failure(failures, "raw_refinement", "all", metric, baseline[metric], candidate[metric], "nondecreasing")
    for domain, reference in baseline.get("domains", {}).items():
        measured = candidate.get("domains", {}).get(domain, {})
        for metric, value in reference.items():
            current = measured.get(metric)
            if current is None or current < value - COMPARISON_TOLERANCE:
                _failure(failures, "raw_refinement", domain, metric, value, current, "nondecreasing")

    micro = {}
    for domain in DOMAINS:
        first, second = _micro_summary(baseline_report, domain), _micro_summary(candidate_report, domain)
        domain_failures = len(failures)
        if first["reference_count"] != second["reference_count"]:
            _failure(failures, "micro", domain, "reference_count", first["reference_count"], second["reference_count"],
                     "identical_gold")
        for metric in ("matches_50ms", "gold_consistent_recall", "matched_count"):
            if first[metric] is not None and (second[metric] is None
                                              or second[metric] < first[metric] - COMPARISON_TOLERANCE):
                _failure(failures, "micro", domain, metric, first[metric], second[metric], "nondecreasing")
        micro[domain] = {"available": first["reference_count"] > 0, "baseline": first, "candidate": second,
                         "differences": _differences(first, second), "passed": len(failures) == domain_failures}

    baseline_snap = _snap_summary(baseline_outputs if baseline_snap_outputs is None else baseline_snap_outputs,
                                  baseline_decoder)
    candidate_snap = _snap_summary(candidate_outputs if candidate_snap_outputs is None else candidate_snap_outputs,
                                   candidate_decoder)
    actual_snap = {}
    for domain in DOMAINS:
        actual_snap[domain] = {}
        for edge in ("start", "end"):
            first, second = baseline_snap[domain][edge], candidate_snap[domain][edge]
            edge_failures = len(failures)
            if first["eligible"] != second["eligible"]:
                _failure(failures, "actual_snap", f"{domain}.{edge}", "eligible", first["eligible"], second["eligible"],
                         "identical_probe_population")
            for metric in ("precision", "coverage", "worsened_rate"):
                previous, current = first[metric], second[metric]
                increases = metric != "worsened_rate"
                regresses = (current is None or not math.isfinite(current)
                             or (current < previous - COMPARISON_TOLERANCE if increases
                                 else current > previous + COMPARISON_TOLERANCE)) if previous is not None else False
                if regresses:
                    _failure(failures, "actual_snap", f"{domain}.{edge}", metric, previous, current,
                             "nondecreasing" if increases else "nonincreasing")
            actual_snap[domain][edge] = {
                "available": first["eligible"] > 0, "baseline": first, "candidate": second,
                "differences": _differences(first, second), "passed": len(failures) == edge_failures}

    per_recording = []
    for first, second in zip(baseline_report["recordings"], candidate_report["recordings"], strict=True):
        change = second["metrics"]["mean_iou"] - first["metrics"]["mean_iou"]
        passed = change >= -MAXIMUM_RECORDING_IOU_DROP - COMPARISON_TOLERANCE
        if not passed:
            _failure(failures, "per_recording", first["recording_id"], "mean_iou", first["metrics"]["mean_iou"],
                     second["metrics"]["mean_iou"], "maximum_absolute_drop_0.03")
        per_recording.append({"recording_id": first["recording_id"], "source_group_id": first["source_group_id"],
                              "baseline": first["metrics"], "candidate": second["metrics"],
                              "differences": _differences(first["metrics"], second["metrics"]),
                              "raw_snap_differences": _differences(first["raw_snap"], second["raw_snap"]),
                              "maximum_iou_drop": MAXIMUM_RECORDING_IOU_DROP, "passed": passed})

    feedback = {"required": feedback_spec is not None, "baseline": None, "candidate": None, "passed": True}
    if feedback_spec is not None:
        baseline_options = {} if baseline_feedback_snap_outputs is None else {"snap_outputs": baseline_feedback_snap_outputs}
        candidate_options = {} if candidate_feedback_snap_outputs is None else {"snap_outputs": candidate_feedback_snap_outputs}
        feedback["baseline"] = feedback_report(baseline_feedback_outputs, baseline_decoder, feedback_spec, **baseline_options)
        feedback["candidate"] = feedback_report(candidate_feedback_outputs, candidate_decoder, feedback_spec, **candidate_options)
        feedback["passed"] = feedback["candidate"]["passed"]
        if not feedback["passed"]:
            _failure(failures, "feedback", "reviewed_training", "passed", feedback["baseline"]["passed"],
                     feedback["candidate"]["passed"], "all_reviewed_checks_pass")
    rank_improved = refinement_rank(candidate) > refinement_rank(baseline)
    if not rank_improved:
        failures.append({"gate": "strict_rank", "scope": "all", "metric": "refinement_rank",
                         "baseline": list(refinement_rank(baseline)), "candidate": list(refinement_rank(candidate)),
                         "difference": None, "rule": "strictly_increasing"})
    gates = {"raw_refinement": raw_eligible,
             "micro": all(row["passed"] for row in micro.values()),
             "actual_snap": all(row["passed"] for edges in actual_snap.values() for row in edges.values()),
             "per_recording": all(row["passed"] for row in per_recording),
             "feedback": feedback["passed"], "strict_rank": rank_improved}
    result = {"schema_version": 1, "purpose": "validation_only_candidate_comparison", "evaluated_split": "validation",
            "deployment_profile": "default", "independent_quality_acceptance": False,
            "recording_ids": [record["id"] for record, _ in baseline_outputs],
            "source_groups": sorted({record["source_group_id"] for record, _ in baseline_outputs}),
            "policy": {"maximum_recording_iou_drop": MAXIMUM_RECORDING_IOU_DROP,
                       "comparison_tolerance": COMPARISON_TOLERANCE,
                       "micro_nondecreasing": ["matches_50ms", "gold_consistent_recall", "matched_count"],
                       "domains": list(DOMAINS), "strict_refinement_rank_improvement": True},
            "baseline": baseline, "candidate": candidate,
            "raw": {"baseline": baseline, "candidate": candidate, "differences": _differences(baseline, candidate),
                    "passed": raw_eligible},
            "micro": micro, "actual_snap": actual_snap, "per_recording": per_recording, "feedback": feedback,
            "snap_protocol": {"offsets_ms": [-250, -150, -100, -50, 50, 100, 150, 250],
                              "profile": "default", "ui_zoom_pixel_limit_applied": False,
                              "baseline_radius_ms": min(250, baseline_decoder["profiles"]["default"].get(
                                  "snapRadiusFrames", 25) * baseline_decoder["frameSeconds"] * 1000),
                              "candidate_radius_ms": min(250, candidate_decoder["profiles"]["default"].get(
                                  "snapRadiusFrames", 25) * candidate_decoder["frameSeconds"] * 1000),
                              "correct_within_ms": 50, "worsening_over_ms": 10,
                              "precision_and_worsening_denominator": "accepted_nonzero_offset_probes",
                              "coverage_denominator": "eligible_nonzero_offset_probes",
                              "zero_offset_excluded_from_benefit": True,
                              "unavailable_rates": "null_no_baseline_observations_no_rate_comparison"},
            "gates": gates, "failures": failures, "eligible": all(gates.values()) and not failures}
    if any(outputs is not None for outputs in (baseline_snap_outputs, candidate_snap_outputs,
                                               baseline_feedback_snap_outputs, candidate_feedback_snap_outputs)):
        result["output_protocol"] = {
            "generation": "primary_baseline_and_candidate_outputs",
            "baseline_snap": "baseline_outputs" if baseline_snap_outputs is None else "baseline_snap_outputs",
            "candidate_snap": "candidate_outputs" if candidate_snap_outputs is None else "candidate_snap_outputs",
            "baseline_feedback_snap": "baseline_feedback_outputs" if baseline_feedback_snap_outputs is None
            else "baseline_feedback_snap_outputs",
            "candidate_feedback_snap": "candidate_feedback_outputs" if candidate_feedback_snap_outputs is None
            else "candidate_feedback_snap_outputs",
            "generation_metrics_include_micro_domains_and_per_recording": True,
            "raw_and_actual_snap_use_snap_outputs": True,
            "feedback_whole_and_distinct_use_generation": True,
            "probability_channels_combined": False,
        }
    return result
