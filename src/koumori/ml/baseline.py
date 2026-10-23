"""A calibrated waveform-energy baseline evaluated against the same ASS truth."""

from __future__ import annotations

import numpy as np

from .decoder import decode, make_decoder
from .domains import evaluation_views, known_intervals, view_protocol
from .evaluate import interval_metrics, snap_metrics


def energy_probabilities(features: np.ndarray, threshold: float) -> np.ndarray:
    active = np.asarray(features[:, 80] >= threshold)
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for previous_end, next_start in zip(ends[:-1], starts[1:]):
        if next_start - previous_end <= 15:
            active[previous_end:next_start] = True
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for start, end in zip(starts, ends):
        if end - start < 5:
            active[start:end] = False
    output = np.zeros((len(features), 1, 3), dtype=np.float32)
    output[:, 0, 0] = active
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    output[starts, 0, 1] = 1
    output[ends[ends < len(features)], 0, 2] = 1
    return output


def evaluate_energy_baseline(recordings: list[dict]) -> dict:
    decoder = make_decoder()
    selected = {}
    for domain in ("default", "speech", "singing"):
        validation = [item for item in recordings if item["split"] == "validation"]
        best = (-1.0, -1.0)
        selected[domain] = -5.0
        for threshold in (-8.0, -7.0, -6.0, -5.0, -4.0, -3.0):
            measurements = []
            for recording in validation:
                features = np.load(recording["features_path"], mmap_mode="r")
                probabilities = energy_probabilities(features, threshold)
                predictions = decode(probabilities, decoder, recording["duration_seconds"])
                if domain == "default":
                    references = known_intervals(recording, recording["segments"])
                    predictions = known_intervals(recording, predictions)
                else:
                    references, predictions = evaluation_views(recording, predictions)[domain]
                if not references:
                    continue
                measurements.append(interval_metrics(references, predictions))
            score = (float(np.mean([m["f1_50ms"] for m in measurements])),
                     float(np.mean([m["mean_iou"] for m in measurements]))) if measurements else (0.0, 0.0)
            if score > best:
                selected[domain], best = threshold, score
    result = {"name": "log_rms_energy_baseline", "selection_split": "validation",
              "thresholds": selected, "deployed_threshold": selected["default"], "deployment_profile": "default",
              "domain_protocol": view_protocol(), "domain_recordings": [],
              "bridge_gap_ms": 150, "minimum_duration_ms": 50, "recordings": []}
    for recording in recordings:
        if recording["split"] != "test":
            continue
        probabilities = energy_probabilities(np.load(recording["features_path"], mmap_mode="r"),
                                             selected["default"])
        predictions = decode(probabilities, decoder, recording["duration_seconds"])
        references = known_intervals(recording, recording["segments"])
        predictions = known_intervals(recording, predictions)
        result["recordings"].append({"recording_id": recording["id"], "domain": "all",
                                     "metrics": interval_metrics(references, predictions),
                                     "snap": snap_metrics(references, probabilities, decoder, recording["known_ranges"])})
        for domain, (domain_reference, domain_prediction) in evaluation_views(recording, predictions).items():
            if domain_reference or domain_prediction:
                result["domain_recordings"].append({"recording_id": recording["id"], "domain": domain,
                    "metrics": interval_metrics(domain_reference, domain_prediction),
                    "snap": snap_metrics(domain_reference, probabilities, decoder, recording["known_ranges"])})
    return result
