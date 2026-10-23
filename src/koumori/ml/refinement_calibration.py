"""Bounded validation-only generation calibration with inherited snap thresholds."""

from __future__ import annotations

import copy
from collections.abc import Callable
from itertools import product

import numpy as np

from .decoder import decode, snap_threshold
from .domains import evaluation_views, known_intervals
from .evaluate import predict_recording, raw_snap_metrics
from .metrics import interval_metrics
from .selection import refinement_is_eligible, refinement_rank, refinement_summary

GENERATION_GRID = {"coverageThreshold": [0.3, 0.5, 0.7],
                   "startThreshold": [0.25, 0.4, 0.5, 0.6, 0.75],
                   "endThreshold": [0.25, 0.4, 0.5, 0.6, 0.75]}


def generation_report(outputs: list[tuple[dict, np.ndarray]], decoder: dict, raw_snap: dict | None = None) -> dict:
    results, domain_results = [], []
    for recording, probabilities in outputs:
        predictions = known_intervals(recording, decode(probabilities, decoder, recording["duration_seconds"]))
        references = known_intervals(recording, recording["segments"])
        raw = (raw_snap[recording["id"]] if raw_snap is not None else
               raw_snap_metrics(references, probabilities, decoder, recording["known_ranges"]))
        results.append({"recording_id": recording["id"], "source_group_id": recording["source_group_id"],
                        "metrics": interval_metrics(references, predictions), "raw_snap": raw})
        for domain, (reference, prediction) in evaluation_views(recording, predictions).items():
            if reference or prediction:
                domain_results.append({"recording_id": recording["id"], "domain": domain,
                                       "metrics": interval_metrics(reference, prediction)})
    return {"evaluated_split": "validation", "deployment_profile": "default", "recordings": results,
            "domain_recordings": domain_results,
            "macro_f1_50ms": float(np.mean([item["metrics"]["f1_50ms"] for item in results])) if results else 0.0}


def calibrate_generation(model, recordings: list[dict], frontend: dict, decoder: dict, device: str,
                         baseline: dict) -> tuple[dict, dict, dict]:
    if not recordings or any(record.get("split") != "validation" for record in recordings):
        raise ValueError("Generation calibration requires exclusively validation recordings.")
    outputs = [(record, predict_recording(model, record, frontend, device)) for record in recordings]
    return calibrate_generation_outputs(outputs, decoder, baseline)


def calibrate_generation_outputs(outputs: list[tuple[dict, np.ndarray]], decoder: dict, baseline: dict, *,
                                 candidate_gate: Callable[[dict], dict] | None = None) -> tuple[dict, dict, dict]:
    if not outputs or any(record.get("split") != "validation" for record, _ in outputs):
        raise ValueError("Generation calibration requires exclusively validation outputs.")
    inherited = copy.deepcopy(decoder)
    profile = inherited["profiles"]["default"]
    for edge in ("Start", "End"):
        profile["snap" + edge + "Threshold"] = snap_threshold(profile, edge.lower())
    report = generation_report(outputs, inherited)
    raw_snap = {row["recording_id"]: row["raw_snap"] for row in report["recordings"]}
    chosen, selected_report = inherited, report
    selected_summary = refinement_summary(report)
    validation_eligible = refinement_is_eligible(selected_summary, baseline)
    feedback = candidate_gate(inherited) if candidate_gate is not None else None
    selected_eligible = validation_eligible and (feedback is None or feedback["passed"])
    observations = [{"thresholds": {key: profile[key] for key in GENERATION_GRID},
                     "summary": selected_summary, "validation_eligible": validation_eligible,
                     "eligible": selected_eligible, "feedback": feedback, "inherited": True}]
    for values in product(*GENERATION_GRID.values()):
        thresholds = dict(zip(GENERATION_GRID, values))
        candidate = copy.deepcopy(inherited)
        candidate["profiles"]["default"].update(thresholds)
        measured = generation_report(outputs, candidate, raw_snap)
        summary = refinement_summary(measured)
        validation_eligible = refinement_is_eligible(summary, baseline)
        feedback = candidate_gate(candidate) if candidate_gate is not None and validation_eligible else None
        eligible = validation_eligible and (feedback is None or feedback["passed"])
        observations.append({"thresholds": thresholds, "summary": summary, "validation_eligible": validation_eligible,
                             "eligible": eligible, "feedback": feedback})
        if eligible and (not selected_eligible or refinement_rank(summary) > refinement_rank(selected_summary)):
            chosen, selected_report, selected_summary, selected_eligible = candidate, measured, summary, True
    audit = {"evaluated_split": "validation", "deployment_profile": "default", "generation_grid": GENERATION_GRID,
             "source_groups": sorted({record["source_group_id"] for record, _ in outputs}),
             "snap_thresholds_changed": False, "candidates": observations,
             "selected_thresholds": {key: chosen["profiles"]["default"][key] for key in GENERATION_GRID},
             "selected_eligible": selected_eligible, "selected_summary": selected_summary}
    return chosen, selected_report, audit
