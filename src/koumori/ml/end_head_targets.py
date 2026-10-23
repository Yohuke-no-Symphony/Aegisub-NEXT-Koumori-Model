"""Training-only capture failures mined from fixed parent endpoints and original ASS labels."""

from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.special import expit

from .decoder import peaks, snap_threshold
from .domains import known_intervals

PROBE_OFFSETS_SECONDS = (-0.25, -0.15, -0.10, -0.05, 0.05, 0.10, 0.15, 0.25)
CORRECT_SECONDS = 0.05
NUMERICAL_TOLERANCE = 1e-8


def _inside(values: np.ndarray, ranges: list[dict], *, include_end: bool) -> np.ndarray:
    result = np.zeros(values.shape, dtype=bool)
    for region in ranges:
        right = values <= region["end"] if include_end else values < region["end"]
        result |= (values >= region["start"]) & right
    return result


def _validate(recording: dict, logits: np.ndarray, decoder: dict) -> tuple[list[dict], list[dict], dict]:
    if recording.get("split") != "train":
        raise ValueError("Capture negatives may only be mined from the train split.")
    if (not isinstance(logits, np.ndarray) or logits.ndim != 3 or logits.shape[2] != 3
            or not logits.shape[0] or not logits.shape[1] or not np.issubdtype(logits.dtype, np.floating)
            or not np.isfinite(logits).all()):
        raise ValueError("Parent logits must be a nonempty, finite floating frame/slot/three-channel array.")
    if "frame_count" in recording and recording["frame_count"] != len(logits):
        raise ValueError("Parent logits must cover the exact recording frame count.")
    ranges, segments = recording.get("known_ranges"), recording.get("segments")
    if not isinstance(ranges, list) or not ranges or not isinstance(segments, list) or not segments:
        raise ValueError("Capture mining requires original gold labels and nonempty known ranges.")
    for collection in (ranges, segments):
        for item in collection:
            if (not isinstance(item, dict) or not all(key in item for key in ("start", "end"))
                    or not all(isinstance(item[key], (int, float)) and np.isfinite(item[key]) for key in ("start", "end"))
                    or not 0 <= item["start"] < item["end"]):
                raise ValueError("Original labels and known ranges must contain finite ordered nonnegative intervals.")
    if any(item.get("label_quality", "checked_gold") != "checked_gold" for item in segments):
        raise ValueError("Capture mining requires checked_gold subtitle labels.")
    frame_seconds = decoder.get("frameSeconds")
    profile = decoder.get("profiles", {}).get("default")
    if (not isinstance(frame_seconds, (int, float)) or not np.isfinite(frame_seconds) or frame_seconds <= 0
            or not isinstance(profile, dict)):
        raise ValueError("Capture mining requires a finite default decoder time grid.")
    threshold = snap_threshold(profile, "end")
    radius, peak_radius = profile.get("snapRadiusFrames", 25), profile.get("peakRadiusFrames")
    if (not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1
            or type(radius) is not int or radius < 0 or type(peak_radius) is not int or peak_radius < 0):
        raise ValueError("Capture mining requires valid end threshold and nonnegative integer radii.")
    trusted = known_intervals(recording, segments)
    if not trusted:
        raise ValueError("Capture mining requires at least one complete known gold interval.")
    if any(item["end"] > len(logits) * frame_seconds + NUMERICAL_TOLERANCE for item in trusted):
        raise ValueError("Gold endpoints lie outside the supplied recording logits.")
    return ranges, trusted, {"frame_seconds": frame_seconds, "threshold": threshold,
                              "radius_seconds": min(radius * frame_seconds, 0.25), "peak_radius_frames": peak_radius}


def make_capture_negative_mask(recording: dict, parent_logits: np.ndarray, decoder: dict) -> tuple[np.ndarray, dict]:
    """Return known false-peak basins that steal fixed parent snap probes, protecting every true end."""
    ranges, trusted, config = _validate(recording, parent_logits, decoder)
    frame_seconds, peak_radius = config["frame_seconds"], config["peak_radius_frames"]
    gold = np.asarray(sorted({item["end"] for item in trusted}), dtype=np.float64)
    times = np.arange(len(parent_logits), dtype=np.float64) * frame_seconds
    frame_known = _inside(times, ranges, include_end=False)
    protected = np.zeros(len(parent_logits), dtype=bool)
    for endpoint in gold:
        protected |= np.abs(times - endpoint) <= CORRECT_SECONDS + NUMERICAL_TOLERANCE
    probabilities = expit(parent_logits[:, :, 2])
    origin_slots = {}
    for slot in range(parent_logits.shape[1]):
        for frame in peaks(probabilities[:, slot], config["threshold"], peak_radius):
            origin_slots.setdefault(frame, []).append(slot)
    frames = np.asarray(sorted(origin_slots), dtype=np.int64)
    candidates = frames * frame_seconds
    counts = {"eligible_probes": 0, "unknown_initial_probes": 0, "abstained_probes": 0,
              "accepted_probes": 0, "accepted_known_probes": 0, "unknown_selected_probes": 0,
              "error_probes": 0, "protected_other_gold_error_probes": 0, "false_peak_error_probes": 0,
              "worsened_known_probes": 0}
    stealing = {}
    for endpoint in gold:
        for offset in PROBE_OFFSETS_SECONDS:
            initial = endpoint + offset
            if not _inside(np.asarray(initial), ranges, include_end=True).item():
                counts["unknown_initial_probes"] += 1
                continue
            counts["eligible_probes"] += 1
            if not len(candidates):
                counts["abstained_probes"] += 1
                continue
            insertion = int(np.searchsorted(candidates, initial))
            left = min(max(insertion - 1, 0), len(candidates) - 1)
            right = min(insertion, len(candidates) - 1)
            chosen = left if abs(candidates[left] - initial) <= abs(candidates[right] - initial) else right
            candidate = candidates[chosen]
            if abs(candidate - initial) > config["radius_seconds"] + NUMERICAL_TOLERANCE:
                counts["abstained_probes"] += 1
                continue
            counts["accepted_probes"] += 1
            if not _inside(np.asarray(candidate), ranges, include_end=True).item():
                counts["unknown_selected_probes"] += 1
                continue
            counts["accepted_known_probes"] += 1
            error = abs(candidate - endpoint)
            if error > abs(offset) + 0.010001:
                counts["worsened_known_probes"] += 1
            if error <= CORRECT_SECONDS + NUMERICAL_TOLERANCE:
                continue
            counts["error_probes"] += 1
            if np.min(np.abs(gold - candidate)) <= CORRECT_SECONDS + NUMERICAL_TOLERANCE:
                counts["protected_other_gold_error_probes"] += 1
                continue
            counts["false_peak_error_probes"] += 1
            frame = int(frames[chosen])
            item = stealing.setdefault(frame, {"frame": frame, "seconds": float(candidate),
                                               "origin_slots": origin_slots[frame], "probe_count": 0,
                                               "maximum_distance_from_target_ms": 0.0})
            item["probe_count"] += 1
            item["maximum_distance_from_target_ms"] = max(item["maximum_distance_from_target_ms"], float(error * 1000))
    mask = np.zeros(parent_logits.shape[:2], dtype=np.float32)
    allowed = frame_known & ~protected
    for frame in stealing:
        basin = np.arange(max(0, frame - peak_radius), min(len(mask), frame + peak_radius + 1))
        mask[basin[allowed[basin]], :] = 1
    canonical_decoder = json.dumps(decoder, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    report = {"schema_version": 1, "purpose": "training_only_frozen_parent_capture_negatives",
              "recording_id": recording.get("id"), "split": "train", "labels_modified": False,
              "parent_logits_shape": list(parent_logits.shape), "parent_logits_dtype": str(parent_logits.dtype),
              "unique_gold_end_count": len(gold), "gold_interval_count": len(trusted),
              "total_nonzero_probes": len(gold) * len(PROBE_OFFSETS_SECONDS), **counts,
              "published_unique_end_peaks": len(frames), "unique_stealing_peaks": len(stealing),
              "stealing_peaks": [stealing[frame] for frame in sorted(stealing)],
              "marked_frame_count": int(np.any(mask > 0, axis=1).sum()), "marked_frame_slot_count": int(mask.sum()),
              "known_frame_count": int(frame_known.sum()), "protected_true_end_frame_count": int(protected.sum()),
              "decoder_identity_sha256": hashlib.sha256(canonical_decoder.encode()).hexdigest(),
              "decoder_identity_encoding": "sorted_compact_utf8_json_values",
              "protocol": {"edge": "end", "profile": "default", "frame_seconds": frame_seconds,
                           "snap_end_threshold": config["threshold"], "snap_radius_ms": config["radius_seconds"] * 1000,
                           "peak_radius_frames": peak_radius,
                           "probe_offsets_ms": [round(value * 1000) for value in PROBE_OFFSETS_SECONDS],
                           "probes_are_independent_examples": False, "zero_offset_included": False,
                           "nearest_tie_policy": "earlier_published_peak_like_snap_metrics",
                           "unknown_candidate_policy": "choose_actual_nearest_then_skip_unknown_without_fallback",
                           "point_known_ranges": "start_and_end_inclusive_like_snap_metrics",
                           "negative_frame_known_ranges": "start_inclusive_end_exclusive_like_make_targets",
                           "true_end_protection_ms": CORRECT_SECONDS * 1000,
                           "true_end_protection_scope": "all_slots_all_complete_known_gold_intervals",
                           "maximum_stealing_peak_distance_from_gold_ms": 250 + config["radius_seconds"] * 1000,
                           "negative_basin": "selected_false_peak_plus_minus_peak_radius_across_all_slots",
                           "supervision_source": "train_parent_logits_and_original_known_ASS_endpoints"}}
    return mask, report
