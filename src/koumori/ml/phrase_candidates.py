"""Generate reversible, non-overlapping alternatives from the frozen 10 ms output grid."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from .decoder import decode, peaks

FRAMES_PER_SECOND = 100
MINIMUM_SIDE = 15
SHORT_REPLY = 50
MAX_PAUSE = 80
LOCATION_RADIUS = 10
CONTEXT_SIZE = 6


@dataclass(frozen=True)
class Alternative:
    """One existing or proposed internal boundary. Times are integer frames, right endpoints exclusive."""

    index: int
    slot: int
    first: int
    left: int
    right: int
    last: int
    split: bool
    protected: bool = False

    @property
    def seconds(self) -> tuple[float, float, float, float]:
        return tuple(v / FRAMES_PER_SECOND for v in (self.first, self.left, self.right, self.last))


def _peak(values, frame, head, radius):
    return float(values[max(0, frame - radius):frame + radius + 1, head].max(initial=0.))


def _internal(item, starts, ends, minimum):
    """Offer the nearest preceding offset for each strong or subthreshold paired onset."""
    first, last = item
    for right in starts[bisect_left(starts, first + minimum):bisect_right(starts, last - minimum)]:
        previous = bisect_right(ends, right) - 1
        if previous >= 0 and ends[previous] >= max(first + minimum, right - MAX_PAUSE):
            yield ends[previous], right


def _features(v: np.ndarray, row: Alternative, radius: int) -> list[float]:
    first, left, right, last = row.first, row.left, row.right, row.last
    gap = v[left:max(right, left + 1), 0]
    features = [(left - first) / (left - first + 100), (last - right) / (last - right + 100),
                (right - left) / MAX_PAUSE, float(gap.mean()), float(gap.min()), float(gap.max()),
                _peak(v, first, 1, radius), _peak(v, last, 2, radius), _peak(v, left, 2, radius),
                _peak(v, right, 1, radius), _peak(v, left, 1, radius), _peak(v, right, 2, radius)]
    for width in (10, 50):
        for window in (v[max(0, left - width):left], v[right:right + width]):
            features.extend((float(window[:, 0].mean()), float(window[:, 0].min()),
                             float(window[:, 1].max()), float(window[:, 2].max())))
    context = v[max(0, left - 300):right + 300]
    features.extend(context.mean(axis=0).tolist())
    features.extend(context.std(axis=0).tolist())
    return features


def alternatives(probabilities: np.ndarray, decoder: dict, duration: float) -> tuple[list, list, list]:
    """Never use reference boundaries, speaker names, domains or review data to propose an edit."""
    if (decoder["frameSeconds"] != .01 or not np.isfinite(duration) or duration <= 0
            or not isinstance(probabilities, np.ndarray) or probabilities.ndim != 3 or probabilities.shape[2] != 3
            or not probabilities.shape[1] or not probabilities.shape[0] or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or np.any(probabilities > 1)
            or abs(len(probabilities) - duration * FRAMES_PER_SECOND) > 1.01):
        raise ValueError("Phrase decisions require finite 10 ms coverage/start/end probabilities for this audio.")
    profile = decoder["profiles"]["default"]
    baseline = decode(probabilities, decoder, duration)
    if not baseline:
        return [], [], []
    minimum = max(MINIMUM_SIDE, profile["minDurationFrames"])
    radius = profile["peakRadiusFrames"]
    max_span = profile.get("maxContinuationSpanFrames") or 2101
    frames = [(round(item["start"] * FRAMES_PER_SECOND), round(item["end"] * FRAMES_PER_SECOND))
              for item in baseline]
    activity = probabilities[:, :, 0] >= profile["coverageThreshold"]
    for item, (first, last) in zip(baseline, frames, strict=True):
        activity[first:last, item["slot"]] = True
    active_count = activity.sum(1)
    proposals, features = [], []
    for slot in range(probabilities.shape[1]):
        v = probabilities[:, slot]
        competing = active_count > activity[:, slot]
        starts = peaks(v[:, 1], profile["startThreshold"] / 2, radius)
        ends = peaks(v[:, 2], profile["endThreshold"] / 2, radius)
        for i, item in enumerate(baseline):
            if item["slot"] != slot:
                continue
            first, last = frames[i]
            if np.any(competing[first:last]) or last - first < minimum:
                continue
            for left, right in _internal((first, last), starts, ends, minimum):
                if v[left, 2] < profile["endThreshold"] and v[right, 1] < profile["startThreshold"]:
                    continue
                proposals.append(Alternative(i, slot, first, left, right, last, False))
            if i + 1 == len(baseline) or baseline[i + 1]["slot"] != slot:
                continue
            next_start, stop = frames[i + 1]
            if (not 0 <= next_start - last <= MAX_PAUSE or stop - first > max_span
                    or stop - next_start < minimum or np.any(competing[last:stop])):
                continue
            protected = (min(last - first, stop - next_start) < SHORT_REPLY
                         or min(_peak(v, last, 2, radius), _peak(v, next_start, 1, radius)) >= .8
                         or (next_start > last and float(v[last:next_start, 0].mean()) < .1))
            proposals.append(Alternative(i, slot, first, last, next_start, stop, True, protected))
    for row in proposals:
        features.append(_features(probabilities[:, row.slot], row, radius))
    return baseline, proposals, features


def _actions(proposals, scores, threshold):
    # Resolve structural changes first. Timing alone must not suppress a high-confidence split or join.
    margins = np.where([p.split for p in proposals], 1 - scores[:, 0], scores[:, 0])
    for position in np.argsort(-margins, kind="stable"):
        score = float(margins[position])
        if score < threshold:
            break
        yield position, "join" if proposals[position].split else "split", score
    if np.any(scores[:, 1:]):
        for position in np.argsort(-scores[:, 0], kind="stable"):
            score = float(scores[position, 0])
            if score < threshold:
                break
            if proposals[position].split:
                yield position, "calibrate", score


def apply_decisions(baseline, proposals, scores, probabilities, decoder, threshold):
    """At most one edit can touch each original phrase. Edits are never fed into another inference pass."""
    if (scores.shape != (len(proposals), 3) or not np.isfinite(scores).all()
            or np.any(np.abs(scores) > 1) or np.any(scores[:, 0] < 0)):
        raise ValueError("Expected finite split probabilities and normalized timing adjustments.")
    minimum = max(MINIMUM_SIDE, decoder["profiles"]["default"]["minDurationFrames"])
    edited = {}
    changes = []
    for position, decision, score in _actions(proposals, scores, threshold):
        row = proposals[position]
        i = row.index
        if row.protected or i in edited or (row.split and i + 1 in edited):
            continue
        item = baseline[i]
        coverage = probabilities[:, row.slot, 0]
        left, right = row.left, row.right
        final = baseline[i + int(row.split)]
        if decision == "join":
            edited[i] = [{**item, "end": baseline[i + 1]["end"],
                          "confidence": float(coverage[row.first:row.last].mean())}]
            edited[i + 1] = []
        else:
            left += round(float(scores[position, 1]) * LOCATION_RADIUS)
            right += round(float(scores[position, 2]) * LOCATION_RADIUS)
            limit = max(SHORT_REPLY, minimum) if row.split else minimum
            if (left > right or left - row.first < limit
                    or final["end"] * FRAMES_PER_SECOND - right < limit - 1e-8):
                continue
            if row.split:
                if ((left, right) == (row.left, row.right) or np.any(coverage[row.left:left] < .1)
                        or np.any(coverage[right:row.right] < .1)):
                    continue
                edited[i + 1] = []
            edited[i] = [
                item if row.split and left == row.left else
                {**item, "end": left / FRAMES_PER_SECOND, "confidence": float(coverage[row.first:left].mean())},
                final if row.split and right == row.right else
                {**final, "start": right / FRAMES_PER_SECOND, "confidence": float(coverage[right:row.last].mean())},
            ]
        changes.append({"slot": row.slot, "frames": [left, right], "decision": decision,
                        "confidence": score, "start": item["start"], "end": final["end"]})
    return ([part for i, item in enumerate(baseline) for part in edited.get(i, [item])],
            sorted(changes, key=lambda x: x["frames"]))
