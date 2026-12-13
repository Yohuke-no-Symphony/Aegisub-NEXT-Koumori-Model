"""Offline local timing experiment. All decisions use frozen 10 ms probabilities only."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np

from .decoder import decode, internal_threshold, peaks

MIN_GAP = 20
MAX_GAP = 60
MAX_TAIL = 25
SUPPORT_FLOOR = .40
MEAN_SUPPORT = .55


def _between(points: list[int], first: int, last: int) -> list[int]:
    return points[bisect_left(points, first):bisect_right(points, last)]


def _supported(coverage: np.ndarray, threshold: float) -> bool:
    return bool(coverage.size and np.min(coverage) >= threshold * SUPPORT_FLOOR
                and np.mean(coverage) >= threshold * MEAN_SUPPORT)


def _frames(item: dict) -> tuple[int, int]:
    return round(item["start"] * 100), round(item["end"] * 100)


def _slice(item: dict, coverage: np.ndarray, first: int, last: int) -> dict:
    return {**item, "start": first * .01, "end": last * .01, "confidence": float(coverage[first:last].mean())}


def _internal_break(starts, ends, first, last, config):
    """The deployed decoder already handles pairs separated by at most edgeRefinementFrames."""
    minimum = max(15, config["minDurationFrames"])
    for start in _between(starts, first + minimum, last - minimum):
        candidates = _between(ends, max(first + minimum, start - MAX_GAP), start)
        if candidates and start - candidates[-1] > config["edgeRefinementFrames"]:
            return candidates[-1], start
    return None


def refine_local(probabilities: np.ndarray, decoder: dict, segments: list[dict]) -> tuple[list[dict], list[dict]]:
    """Compare one conservative, non-cascading edit per original segment with the unmodified default."""
    if decoder["frameSeconds"] != .01:
        raise ValueError("Local decoding requires the 10 ms probability grid.")
    config = decoder["profiles"]["default"]
    threshold = config["coverageThreshold"]
    radius, margin = config["peakRadiusFrames"], config["edgeRefinementFrames"]
    evidence = []
    for slot in range(probabilities.shape[1]):
        values = probabilities[:, slot]
        starts, ends = (peaks(values[:, channel], max(.55, internal_threshold(config, edge)), radius)
                        for channel, edge in ((1, "start"), (2, "end")))
        competing = np.any(np.delete(probabilities[:, :, 0], slot, axis=1) >= threshold, axis=1)
        evidence.append((values, starts, ends, competing))

    result, changes = [], []
    index = 0
    while index < len(segments):
        item = segments[index]
        slot = item["slot"]
        values, starts, ends, competing = evidence[slot]
        first, last = _frames(item)
        following = segments[index + 1] if index + 1 < len(segments) else None
        next_start = _frames(following)[0] if following else len(values)
        index += 1
        if np.any(competing[first:last]) or last - first < max(15, config["minDurationFrames"]):
            result.append(item)
            continue

        pair = _internal_break(starts, ends, first, last, config)
        if pair:
            end, restart = pair
            result.extend((_slice(item, values[:, 0], first, end), _slice(item, values[:, 0], restart, last)))
            changes.append({"reason": "paired_internal_boundary", "slot": slot, "frames": [end, restart]})
            continue

        if following and following["slot"] == slot and MIN_GAP <= next_start - last <= MAX_GAP:
            _, outer_end = _frames(following)
            maximum = config.get("maxContinuationSpanFrames") or 2101
            if (outer_end - next_start >= max(15, config["minDurationFrames"]) and outer_end - first <= maximum
                    and _between(starts, first, first) and _between(ends, outer_end, outer_end)
                    and not np.any(competing[last:outer_end])
                    and not np.any(values[max(0, last - margin):next_start + margin + 1, 1:]
                                   >= [config["startThreshold"], config["endThreshold"]])
                    and _supported(values[last:next_start, 0], threshold)):
                result.append(_slice(item, values[:, 0], first, outer_end))
                changes.append({"reason": "anchored_dropout", "slot": slot, "frames": [last, next_start]})
                index += 1
                continue

        later = _between(ends, last + 1, min(last + MAX_TAIL, next_start - 1))
        if later:
            end = later[0]
            if (not np.any(values[max(0, last - radius):last + 1, 2] >= config["endThreshold"])
                    and not np.any(competing[last:end + 1])
                    and not np.any(values[last:end + 1, 1] >= config["startThreshold"])
                    and _supported(values[last:end, 0], threshold)):
                item = _slice(item, values[:, 0], first, end)
                changes.append({"reason": "supported_weak_tail", "slot": slot, "frames": [last, end]})
        result.append(item)
    return result, changes


def local_decode(probabilities: np.ndarray, decoder: dict, duration: float) -> list[dict]:
    """Apply the offline experiment to the default profile, without altering the production decoder."""
    return refine_local(probabilities, decoder, decode(probabilities, decoder, duration))[0]
