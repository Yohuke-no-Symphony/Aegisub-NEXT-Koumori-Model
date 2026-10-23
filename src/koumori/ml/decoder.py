"""Deterministic anonymous-slot decoding; parity contract for the C# runtime."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np


def make_decoder() -> dict:
    profile = {
        "coverageThreshold": 0.5,
        "startThreshold": 0.5,
        "endThreshold": 0.5,
        "snapStartThreshold": 0.5,
        "snapEndThreshold": 0.5,
        "snapRadiusFrames": 25,
        "peakRadiusFrames": 3,
        "edgeRefinementFrames": 20,
        "minDurationFrames": 10,
        "dedupToleranceFrames": 1,
        "requirePairedInternalBoundary": True,
        "maxCoverageGapFrames": 5,
    }
    return {"schemaVersion": 1, "algorithm": "coverage-boundary-slots-v1",
            "frameSeconds": 0.01, "profiles": {name: dict(profile) for name in ("default", "speech", "singing")}}


def peaks(values: np.ndarray, threshold: float, radius: int) -> list[int]:
    left = np.full(len(values), -np.inf)
    right = np.full(len(values), -np.inf)
    for offset in range(1, radius + 1):
        left[offset:] = np.maximum(left[offset:], values[:-offset])
        right[:-offset] = np.maximum(right[:-offset], values[offset:])
    return np.flatnonzero((values >= threshold) & (values > left) & (values >= right)).tolist()


def snap_threshold(profile: dict, edge: str) -> float:
    threshold = profile.get("snap" + edge.title() + "Threshold")
    return profile[edge + "Threshold"] if threshold is None else threshold


def decode(probabilities: np.ndarray, decoder: dict, duration: float, profile: str = "default") -> list[dict]:
    """Input [time, anonymous slot, coverage/start/end]; output half-open seconds."""
    config = decoder["profiles"].get(profile, decoder["profiles"]["default"])
    validate_continuation(config, decoder["algorithm"])
    frame_seconds = decoder["frameSeconds"]
    refinement = config["edgeRefinementFrames"]
    minimum = config["minDurationFrames"]
    candidates = []
    for slot in range(probabilities.shape[1]):
        values = probabilities[:, slot]
        active = values[:, 0] >= config["coverageThreshold"]
        start_peaks = peaks(values[:, 1], config["startThreshold"], config["peakRadiusFrames"])
        end_peaks = peaks(values[:, 2], config["endThreshold"], config["peakRadiusFrames"])
        active = bridge_coverage_gaps(active, start_peaks, end_peaks, config.get("maxCoverageGapFrames", 0), refinement)
        edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
        begins = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        ranges, connected_gaps = continue_sentences(values, list(zip(begins, ends)), start_peaks, end_peaks, config)
        gap_starts = [item[0] for item in connected_gaps]
        gap_ends = [item[1] for item in connected_gaps]
        previous_end = 0
        for coarse_start, coarse_end in ranges:
            nearby_start = start_peaks[bisect_left(start_peaks, coarse_start - refinement):bisect_right(start_peaks, coarse_start + refinement)]
            nearby_end = end_peaks[bisect_left(end_peaks, coarse_end - refinement):bisect_right(end_peaks, coarse_end + refinement)]
            first = min(nearby_start, key=lambda p: (abs(p - coarse_start), -values[p, 1], p)) if nearby_start else int(coarse_start)
            last = min(nearby_end, key=lambda p: (abs(p - coarse_end), -values[p, 2], p)) if nearby_end else int(coarse_end)
            first = max(first, previous_end)
            if last - first < minimum:
                continue
            internal = start_peaks[bisect_left(start_peaks, first + minimum):bisect_right(start_peaks, last - minimum)]
            segment_start = first
            for next_start in internal + [last]:
                if next_start == last:
                    segment_end = last
                else:
                    nearby = end_peaks[bisect_left(end_peaks, max(segment_start + minimum, next_start - refinement)):bisect_right(end_peaks, next_start)]
                    if not nearby and config.get("requirePairedInternalBoundary", False):
                        continue
                    segment_end = max(nearby) if nearby else next_start
                    in_continuation = bisect_left(gap_ends, next_start - refinement) < bisect_right(gap_starts, next_start + refinement)
                    if in_continuation and (not nearby
                            or values[next_start, 1] < internal_threshold(config, "start")
                            or values[segment_end, 2] < internal_threshold(config, "end")):
                        continue
                if segment_end - segment_start < minimum:
                    continue
                start_seconds = segment_start * frame_seconds
                end_seconds = min(segment_end * frame_seconds, duration)
                if end_seconds - start_seconds + 1e-9 < minimum * frame_seconds:
                    continue
                confidence = float(np.mean(values[segment_start:min(segment_end, len(values)), 0]))
                candidates.append({"start": start_seconds, "end": end_seconds,
                                   "confidence": confidence, "slot": slot})
                segment_start = next_start
            previous_end = last
    tolerance = config["dedupToleranceFrames"] * frame_seconds
    unique = deduplicate(candidates, tolerance)
    unique.sort(key=lambda item: (item["start"], item["end"]))
    lane_ends = []
    for candidate in unique:
        lane = next((index for index, end in enumerate(lane_ends) if end <= candidate["start"] + 1e-9), len(lane_ends))
        if lane == len(lane_ends):
            lane_ends.append(candidate["end"])
        else:
            lane_ends[lane] = candidate["end"]
        candidate["lane"] = lane
    return unique


def validate_continuation(config: dict, algorithm: str) -> None:
    gap, span = config.get("maxContinuationGapFrames", 0), config.get("maxContinuationSpanFrames", 0)
    fragment_gap = config.get("maxFragmentContinuationGapFrames", 0)
    fragment = config.get("maxContinuationFragmentFrames", 0)
    if (type(gap) is not int or not 0 <= gap <= 1000 or type(span) is not int or not 0 <= span <= 10000
            or gap > 0 and (span < config["minDurationFrames"] or span <= gap)):
        raise ValueError("Invalid continuation gap or span limits.")
    if (type(fragment_gap) is not int or not 0 <= fragment_gap <= 1000
            or type(fragment) is not int or not 0 <= fragment <= 10000
            or bool(fragment_gap) != bool(fragment)
            or fragment_gap > 0 and (gap <= 0 or fragment_gap <= gap or span <= fragment_gap
                                     or not config["minDurationFrames"] <= fragment <= span)):
        raise ValueError("Invalid continuation fragment limits.")
    for key in ("internalStartThreshold", "internalEndThreshold"):
        value = config.get(key)
        if value is not None and (not np.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("Invalid continuation internal boundary threshold.")
    if (gap or span or fragment_gap or fragment or any(config.get(key) is not None for key in ("internalStartThreshold", "internalEndThreshold"))) and algorithm != "coverage-boundary-slots-v2":
        raise ValueError("Sentence continuation requires the v2 decoder algorithm.")


def continue_sentences(values: np.ndarray, ranges: list[tuple[int, int]], starts: list[int], ends: list[int],
                       config: dict) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    maximum_gap = config.get("maxContinuationGapFrames", 0)
    if maximum_gap == 0 or len(ranges) < 2:
        return ranges, []
    refinement, minimum = config["edgeRefinementFrames"], config["minDurationFrames"]
    strong_starts = peaks(values[:, 1], internal_threshold(config, "start"), config["peakRadiusFrames"])
    strong_ends = peaks(values[:, 2], internal_threshold(config, "end"), config["peakRadiusFrames"])
    current, result, connected = ranges[-1], [], []
    leading_frames, has_short_join = current[1] - current[0], False
    for left in reversed(ranges[:-1]):
        gap = current[0] - left[1]
        short_join = config.get("maxCoverageGapFrames", 0) < gap <= maximum_gap
        fragment_join = (maximum_gap < gap <= config.get("maxFragmentContinuationGapFrames", 0)
                         and has_short_join and leading_frames <= config.get("maxContinuationFragmentFrames", 0))
        outer_starts = starts[bisect_left(starts, left[0] - refinement):bisect_right(starts, left[0] + refinement)]
        outer_ends = ends[bisect_left(ends, current[1] - refinement):bisect_right(ends, current[1] + refinement)]
        nearby_end = strong_ends[bisect_left(strong_ends, left[1] - refinement):bisect_right(strong_ends, left[1] + refinement)]
        nearby_start = strong_starts[bisect_left(strong_starts, current[0] - refinement):bisect_right(strong_starts, current[0] + refinement)]
        fragment_join = fragment_join and bool(nearby_start) and not nearby_end
        protected = bool(nearby_end and nearby_start and nearby_end[0] <= nearby_start[-1])
        anchored = False
        if outer_starts and outer_ends:
            first = min(outer_starts, key=lambda frame: (abs(frame - left[0]), -values[frame, 1], frame))
            last = min(outer_ends, key=lambda frame: (abs(frame - current[1]), -values[frame, 2], frame))
            anchored = minimum <= last - first <= config["maxContinuationSpanFrames"]
        if ((short_join or fragment_join)
                and left[1] - left[0] >= minimum and current[1] - current[0] >= minimum
                and anchored and not protected):
            connected.append((int(left[1]), int(current[0])))
            current = (left[0], current[1])
            has_short_join |= short_join
        else:
            result.append(current)
            current = left
            has_short_join = False
        leading_frames = left[1] - left[0]
    result.append(current)
    return list(reversed(result)), sorted(connected)


def internal_threshold(config: dict, edge: str) -> float:
    value = config.get("internal" + edge.title() + "Threshold")
    return config[edge + "Threshold"] if value is None else value


def bridge_coverage_gaps(active: np.ndarray, start_peaks: list[int], end_peaks: list[int],
                         maximum_gap: int, refinement: int) -> np.ndarray:
    if maximum_gap <= 0:
        return active
    result = active.copy()
    edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    begins, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    for gap_start, gap_end in zip(ends[:-1], begins[1:]):
        if gap_end - gap_start > maximum_gap:
            continue
        nearby_end = end_peaks[bisect_left(end_peaks, gap_start - refinement):bisect_right(end_peaks, gap_start + refinement)]
        nearby_start = start_peaks[bisect_left(start_peaks, gap_end - refinement):bisect_right(start_peaks, gap_end + refinement)]
        protected = bool(nearby_end and nearby_start and nearby_end[0] <= nearby_start[-1])
        if not protected:
            result[gap_start:gap_end] = True
    return result


def deduplicate(candidates: list[dict], tolerance: float) -> list[dict]:
    candidates.sort(key=lambda item: (item["start"], item["end"], -item["confidence"], item["slot"]))
    unique = []
    recent_indices = []
    for candidate in candidates:
        recent_indices = [index for index in recent_indices if candidate["start"] - unique[index]["start"] <= tolerance + 1e-9]
        duplicate = None
        for index in reversed(recent_indices):
            item = unique[index]
            if item["slot"] == candidate["slot"] and abs(candidate["end"] - item["end"]) <= tolerance + 1e-9:
                duplicate = item
                break
        if duplicate is None:
            recent_indices.append(len(unique))
            unique.append(candidate)
        elif candidate["confidence"] > duplicate["confidence"]:
            duplicate.update(candidate)
    return unique
