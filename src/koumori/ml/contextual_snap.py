"""Finite validation-only snap calibration shared by training and frozen calibration."""

from __future__ import annotations

import copy
import math

import numpy as np

from .decoder import snap_threshold
from .domains import known_intervals
from .evaluate import raw_snap_metrics
from .feedback import feedback_report

SNAP_GRID = {"start": [0.4, 0.45, 0.5, 0.55, 0.6], "end": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]}


def _edge_summary(outputs: list[tuple[dict, np.ndarray]], decoder: dict, edge: str) -> dict:
    counts = [raw_snap_metrics(known_intervals(record, record["segments"]), values, decoder,
                              record["known_ranges"])[edge] for record, values in outputs]
    references = sum(row["reference_count"] for row in counts)
    candidates = sum(row["candidate_count"] for row in counts)
    matches = sum(row["matches_50ms"] for row in counts)
    return {"reference_count": references, "candidate_count": candidates, "matches_50ms": matches,
            "precision": matches / candidates if candidates else 0.0,
            "recall": matches / references if references else 0.0,
            "f1": 2 * matches / (references + candidates) if references + candidates else 0.0}


def calibrate_snap_outputs(outputs: list[tuple[dict, np.ndarray]], feedback_outputs: list[tuple[dict, np.ndarray]],
                            decoder: dict, baseline: dict, spec: dict | None) -> tuple[dict | None, dict]:
    if not outputs or any(record.get("split") != "validation" for record, _ in outputs):
        raise ValueError("Joint snap calibration requires exclusively validation outputs.")
    if any(record.get("split") != "train" for record, _ in feedback_outputs):
        raise ValueError("Feedback outputs must remain reviewed training evidence.")
    chosen = copy.deepcopy(decoder)
    audits = {}
    for edge, thresholds in SNAP_GRID.items():
        observations = []
        for threshold in sorted({*thresholds, snap_threshold(decoder["profiles"]["default"], edge)}):
            candidate = copy.deepcopy(decoder)
            candidate["profiles"]["default"]["snap" + edge.title() + "Threshold"] = threshold
            measured = _edge_summary(outputs, candidate, edge)
            feedback = feedback_report(feedback_outputs, candidate, spec) if spec is not None else None
            edge_passed = feedback is None or all(item[edge]["passed"] for item in feedback["snaps"])
            eligible = edge_passed and all(math.isfinite(measured[metric]) and
                                           measured[metric] >= baseline[edge + "_" + metric] - 1e-8
                                           for metric in ("precision", "recall", "f1"))
            observations.append({"threshold": threshold, **measured, "feedback_edge_passed": edge_passed,
                                 "feedback_snaps": feedback["snaps"] if feedback is not None else [],
                                 "eligible": eligible})
        feasible = [row for row in observations if row["eligible"]]
        selected = max(feasible, key=lambda row: (row["f1"], row["precision"], row["recall"], row["threshold"])) if feasible else None
        audits[edge] = {"candidates": observations, "selected": selected}
        if selected is not None:
            chosen["profiles"]["default"]["snap" + edge.title() + "Threshold"] = selected["threshold"]
    feasible = all(audits[edge]["selected"] is not None for edge in SNAP_GRID)
    return chosen if feasible else None, {"evaluated_split": "validation", "snap_grid": SNAP_GRID,
                                         "inherited_thresholds_included": True,
                                         "selection": "independent_edge_f1_with_parent_precision_recall_and_training_snap_guards",
                                         "eligible": feasible, "edges": audits}
