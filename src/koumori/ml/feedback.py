"""Explicit reviewed training regressions, never independent generalization evidence."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .decoder import decode, peaks, snap_threshold
from .prediction_outputs import validate_paired_outputs, validate_prediction_outputs
from .replay import reviewed_training_segments

WHOLE_TOLERANCE_SECONDS = 0.1
SNAP_TOLERANCE_SECONDS = 0.05


def load_feedback_spec(path: Path, corpus: dict, corpus_sha256: str) -> tuple[dict, dict]:
    payload = path.read_bytes()
    spec = json.loads(payload)
    selected = reviewed_training_segments(spec, corpus["recordings"], corpus_sha256)
    reviewed = {(recording_id, segment["id"]) for recording_id, segments in selected.items() for segment in segments}
    acceptance = spec.get("acceptance")
    fields = {"whole_sentence_segments", "snap_segments", "distinct_sentence_pairs"}
    if (not isinstance(acceptance, dict) or set(acceptance) != fields
            or any(not isinstance(acceptance[field], list) for field in fields) or not any(acceptance.values())):
        raise ValueError("Feedback acceptance requires explicit reviewed whole, snap or distinct-pair checks.")
    for field in ("whole_sentence_segments", "snap_segments"):
        for request in acceptance[field]:
            if (not isinstance(request, dict) or set(request) != {"recording_id", "segment_id"}
                    or (request["recording_id"], request["segment_id"]) not in reviewed):
                raise ValueError("Feedback acceptance may only reference reviewed training segments.")
    for request in acceptance["distinct_sentence_pairs"]:
        if (not isinstance(request, dict)
                or set(request) != {"recording_id", "first_segment_id", "second_segment_id"}
                or request["first_segment_id"] == request["second_segment_id"]
                or any((request["recording_id"], request[field]) not in reviewed
                       for field in ("first_segment_id", "second_segment_id"))):
            raise ValueError("Feedback pairs require two different reviewed training segments.")
        first, second = (next(segment for segment in selected[request["recording_id"]]
                              if segment["id"] == request[field])
                         for field in ("first_segment_id", "second_segment_id"))
        if first["end"] > second["start"] + 1e-8:
            raise ValueError("Distinct-pair checks require ordered nonoverlapping trusted sentences.")
    identity = {"manifest_path": str(path.resolve()), "manifest_sha256": hashlib.sha256(payload).hexdigest(),
                "corpus_sha256": corpus_sha256, "recording_ids": sorted(selected), "acceptance": acceptance,
                "policy": {"whole_tolerance_milliseconds": 100, "snap_tolerance_milliseconds": 50,
                           "maximum_false_internal_snap_candidates": 0},
                "independent_generalization_evidence": False}
    return spec, identity


def feedback_report(outputs: list[tuple[dict, np.ndarray]], decoder: dict, spec: dict, *,
                     snap_outputs: list[tuple[dict, np.ndarray]] | None = None,
                     segment_decoder: Callable = decode) -> dict:
    """Check reviewed training generation intervals and independently validated snap peaks when supplied."""
    if snap_outputs is None:
        validate_prediction_outputs(outputs, "train")
    else:
        validate_paired_outputs(outputs, snap_outputs, "train")
    available = {record["id"]: (record, probabilities) for record, probabilities in outputs}
    snap_available = available if snap_outputs is None else {
        record["id"]: (record, probabilities) for record, probabilities in snap_outputs}
    required = {request["recording_id"] for request in spec["segments"]}
    if not required.issubset(available):
        raise ValueError("Missing reviewed training feedback output.")
    if any(available[recording_id][0].get("split") != "train" for recording_id in required):
        raise ValueError("Feedback acceptance is exclusively reviewed training evidence.")
    predictions = {key: segment_decoder(available[key][1], decoder, available[key][0]["duration_seconds"])
                   for key in required}

    def segment(recording_id, segment_id):
        return next(item for item in available[recording_id][0]["segments"] if item["id"] == segment_id)

    def matches(prediction, reference):
        return (abs(prediction["start"] - reference["start"]) <= WHOLE_TOLERANCE_SECONDS + 1e-8
                and abs(prediction["end"] - reference["end"]) <= WHOLE_TOLERANCE_SECONDS + 1e-8)

    def overlaps(prediction, reference):
        return (prediction["end"] > reference["start"] + WHOLE_TOLERANCE_SECONDS
                and prediction["start"] < reference["end"] - WHOLE_TOLERANCE_SECONDS)

    def bounds(interval):
        return [interval["start"], interval["end"]]

    whole, distinct, snaps = [], [], []
    acceptance = spec["acceptance"]
    for request in acceptance["whole_sentence_segments"]:
        recording_id = request["recording_id"]
        reference = segment(recording_id, request["segment_id"])
        actual = [item for item in predictions[recording_id] if overlaps(item, reference)]
        matched = next((item for item in actual if matches(item, reference)), None)
        unexplained = [item for item in actual if not any(matches(item, gold)
                                                         for gold in available[recording_id][0]["segments"])]
        whole.append({**request, "gold": bounds(reference), "predictions": [bounds(item) for item in actual],
                      "matched": bounds(matched) if matched is not None else None,
                      "unexplained_predictions": [bounds(item) for item in unexplained],
                      "passed": matched is not None and not unexplained})
    for request in acceptance["distinct_sentence_pairs"]:
        recording_id = request["recording_id"]
        first = segment(recording_id, request["first_segment_id"])
        second = segment(recording_id, request["second_segment_id"])
        others = [item for item in available[recording_id][0]["segments"]
                  if item["id"] not in (first["id"], second["id"])]
        actual = [item for item in predictions[recording_id] if not any(matches(item, gold) for gold in others)]
        bridging = [item for item in actual if item["start"] < first["end"] - WHOLE_TOLERANCE_SECONDS
                    and item["end"] > second["start"] + WHOLE_TOLERANCE_SECONDS]
        separated = any(left is not right and overlaps(left, first) and overlaps(right, second)
                        for left in actual for right in actual)
        distinct.append({**request, "bridging_predictions": [bounds(item) for item in bridging],
                         "passed": separated and not bridging})
    candidates = {}
    profile = decoder["profiles"]["default"]
    for request in acceptance["snap_segments"]:
        recording_id = request["recording_id"]
        recording, probabilities = snap_available[recording_id]
        reference = segment(recording_id, request["segment_id"])
        item = {**request}
        for channel, edge in ((1, "start"), (2, "end")):
            if (recording_id, edge) not in candidates:
                candidates[recording_id, edge] = sorted({frame * decoder["frameSeconds"]
                    for slot in range(probabilities.shape[1])
                    for frame in peaks(probabilities[:, slot, channel], snap_threshold(profile, edge),
                                       profile["peakRadiusFrames"])})
            gold = [interval[edge] for interval in recording["segments"]]
            false_internal = [value for value in candidates[recording_id, edge]
                              if reference["start"] + SNAP_TOLERANCE_SECONDS < value
                              < reference["end"] - SNAP_TOLERANCE_SECONDS
                              and all(abs(value - boundary) > SNAP_TOLERANCE_SECONDS + 1e-8 for boundary in gold)]
            detected = any(abs(value - reference[edge]) <= SNAP_TOLERANCE_SECONDS + 1e-8
                           for value in candidates[recording_id, edge])
            item[edge] = {"true_edge_detected": detected, "false_internal_candidates": false_internal,
                          "passed": detected and not false_internal}
        item["passed"] = item["start"]["passed"] and item["end"]["passed"]
        snaps.append(item)
    result = {"purpose": "reviewed_training_feedback", "independent_generalization_evidence": False,
            "whole_sentences": whole, "distinct_pairs": distinct, "snaps": snaps,
            "passed": all(item["passed"] for item in [*whole, *distinct, *snaps])}
    if snap_outputs is not None:
        result["output_protocol"] = {"whole_and_distinct": "generation_outputs", "snaps": "snap_outputs",
                                      "probability_channels_combined": False}
    return result
