"""Select terminal-only updates with unchanged start snapping and all existing upgrade guards."""

from __future__ import annotations

import copy
from itertools import product
from pathlib import Path

import numpy as np

from .candidate_comparison import _snap_summary, _validate_pair, compare_candidate_outputs
from .contextual_snap import SNAP_GRID, _edge_summary
from .decoder import snap_threshold
from .feedback import feedback_report
from .frontend import save_json
from .refinement_calibration import GENERATION_GRID, generation_report
from .selection import refinement_is_eligible, refinement_rank, refinement_summary


def select_end_head_candidate(baseline_outputs: list, outputs: list, decoder: dict, *,
                              baseline_feedback: list, feedback_outputs: list, spec: dict,
                              directory: Path) -> tuple[dict | None, dict | None, dict]:
    """Screen independent end snap guards before the finite generation grid."""
    _validate_pair(baseline_outputs, outputs, "validation")
    _validate_pair(baseline_feedback, feedback_outputs, "train")
    for first, second in ((baseline_outputs, outputs), (baseline_feedback, feedback_outputs)):
        if any(not np.array_equal(parent[:, :, :2], candidate[:, :, :2])
               for (_, parent), (_, candidate) in zip(first, second, strict=True)):
            raise ValueError("Terminal-only selection requires exactly unchanged coverage and start probabilities.")
    baseline_report = generation_report(baseline_outputs, decoder)
    baseline = refinement_summary(baseline_report)
    baseline_snap = _snap_summary(baseline_outputs, decoder)
    edge_rows = []
    for threshold in sorted({*SNAP_GRID["end"], snap_threshold(decoder["profiles"]["default"], "end")}):
        candidate = copy.deepcopy(decoder)
        candidate["profiles"]["default"]["snapEndThreshold"] = threshold
        raw = _edge_summary(outputs, candidate, "end")
        actual = _snap_summary(outputs, candidate)
        checked = feedback_report(feedback_outputs, candidate, spec)
        failures = []
        for metric in ("precision", "recall", "f1"):
            if raw[metric] < baseline["end_" + metric] - 1e-8:
                failures.append({"gate": "raw_end", "metric": metric,
                                 "baseline": baseline["end_" + metric], "candidate": raw[metric]})
        for domain in ("all", "speech", "singing"):
            reference, measured = baseline_snap[domain]["end"], actual[domain]["end"]
            if reference["eligible"] != measured["eligible"]:
                raise ValueError("Actual terminal probe population changed.")
            for metric in ("precision", "coverage", "worsened_rate"):
                first, second = reference[metric], measured[metric]
                if first is not None and (second is None or
                        (second > first + 1e-8 if metric == "worsened_rate" else second < first - 1e-8)):
                    failures.append({"gate": "actual_end", "domain": domain, "metric": metric,
                                     "baseline": first, "candidate": second})
        if not all(item["end"]["passed"] for item in checked["snaps"]):
            failures.append({"gate": "reviewed_end"})
        edge_rows.append({"threshold": threshold, "raw": raw,
                          "actual": {domain: actual[domain]["end"] for domain in actual},
                          "eligible": not failures, "failures": failures})
    feasible = [row for row in edge_rows if row["eligible"]]
    audit = {"purpose": "validation_only_terminal_output_selection", "start_snap_unchanged": True,
             "end_thresholds": edge_rows, "generation_candidates": [], "selected_eligible": False,
             "independent_quality_acceptance": False}
    if not feasible:
        audit["generation_pruned_by_necessary_end_guards"] = 76
        save_json(directory / "selection.json", audit)
        return None, None, audit
    selected = max(feasible, key=lambda row: (row["raw"]["f1"], row["raw"]["precision"], row["raw"]["recall"]))
    inherited = copy.deepcopy(decoder)
    inherited["profiles"]["default"]["snapEndThreshold"] = selected["threshold"]
    audit["selected_end_threshold"] = selected["threshold"]
    audit["snap_separability"] = "explicit_snap_thresholds_do_not_change_generation_and_raw_end_f1_is_additive_in_rank"
    configurations = [{key: inherited["profiles"]["default"][key] for key in GENERATION_GRID}]
    configurations += [dict(zip(GENERATION_GRID, values)) for values in product(*GENERATION_GRID.values())]
    best = None
    for index, thresholds in enumerate(configurations):
        candidate = copy.deepcopy(inherited)
        candidate["profiles"]["default"].update(thresholds)
        report = generation_report(outputs, candidate)
        summary = refinement_summary(report)
        eligible = refinement_is_eligible(summary, baseline)
        row = {"index": index, "thresholds": thresholds, "summary": summary,
               "raw_eligible": eligible, "eligible": False}
        if eligible:
            comparison = compare_candidate_outputs(baseline_outputs, outputs, decoder, candidate,
                                                    feedback_spec=spec, baseline_feedback_outputs=baseline_feedback,
                                                    candidate_feedback_outputs=feedback_outputs)
            row.update(eligible=comparison["eligible"], failures=comparison["failures"])
            save_json(directory / "comparisons" / f"generation-{index}.json", comparison)
            if comparison["eligible"] and (best is None or refinement_rank(summary) > refinement_rank(best["summary"])):
                best = {"decoder": candidate, "report": report, "summary": summary, "comparison": comparison}
        audit["generation_candidates"].append(row)
    audit["selected_eligible"] = best is not None
    if best is not None:
        audit["selected_summary"] = best["summary"]
        save_json(directory / "selected-comparison.json", best["comparison"])
    save_json(directory / "selection.json", audit)
    return best["decoder"] if best else None, best["report"] if best else None, audit
