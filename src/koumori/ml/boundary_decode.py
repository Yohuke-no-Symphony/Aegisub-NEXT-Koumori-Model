"""Conservative interval selection on the common sample grid; no training or reference data here."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass

import numpy as np

from .boundary_candidates import SEARCH_FRAMES, acoustic_evidence, boundary_votes
from .decoder import decode, peaks
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MAX_PAUSE, MINIMUM_SIDE, SHORT_REPLY


@dataclass(frozen=True)
class BoundaryResult:
    segments: list[dict]
    changes: list[dict]
    available: list[dict]


@dataclass(frozen=True)
class _Path:
    index: int
    score: float
    spans: tuple[tuple[int, int], ...]
    decision: str


def select_breaks(pairs, minimum):
    """Weighted interval scheduling with a complete voiced phrase required between adjacent gaps."""
    candidates = sorted((p for p in pairs if p[2] > 0), key=lambda p: (p[1], p[0]))
    stops = [pair[1] for pair in candidates]
    scores, previous = [0.], []
    for i, (start, _, gain) in enumerate(candidates):
        j = bisect_right(stops, start - minimum, 0, i)
        previous.append(j)
        scores.append(max(scores[i], scores[j] + gain))
    selected, i = [], len(candidates)
    while i:
        if scores[i] > scores[i - 1]:
            selected.append(candidates[i - 1])
            i = previous[i - 1]
        else:
            i -= 1
    return selected[::-1]


def _points(points, start, stop):
    return points[bisect_left(points, start):bisect_right(points, stop)]


def _around(values, index):
    return float(values[max(0, index - 3):index + 4].max(initial=0))


def _edge(votes, values, evidence, competing, points, edge, head, first, last):
    options = [(edge, 0.)]
    anchor = _around(votes[:, head], edge)
    if anchor >= .8:
        return options
    lo, hi = max(first, edge - SEARCH_FRAMES), min(last, edge + SEARCH_FRAMES)
    for position in _points(points, lo, hi):
        distance = abs(position - edge)
        if distance <= 3:
            continue
        a, b = sorted((position, edge))
        support = values[a:b, 0]
        extending = (position < edge) == (head == 0)
        if np.any(competing[a:b]) or (extending and (support.min() < .1 or support.mean() < .27)):
            continue
        if not extending and _around(votes[:, 1 - head], position) > .75:
            continue
        # A weak peak may explain a review case without overriding a stronger existing anchor.
        penalty = .12 * distance / SEARCH_FRAMES + .08 * float(support.mean() if not extending else 1 - support.mean())
        gain = float(votes[position, head]) - max(.64, anchor + .12) - penalty
        # A peak on a sustained note and a dip in the accompaniment can each occur without a vocal boundary.
        model = _around(values[:, head + 1], position)
        change = _around(evidence[:, head], position)
        if model < .5 or change < .5 or (not extending and support.mean() >= .7 and min(model, change) < .75):
            gain = min(gain, 0.)
        options.append((position, gain))
    return options


def _breaks(first, last, votes, points, values, min_frames):
    starts = _points(points[0], first + min_frames, last - min_frames)
    ends = _points(points[1], first + min_frames, last - min_frames)
    for right in starts:
        for left in _points(ends, right - 100, right):
            end, start = float(votes[left, 1]), float(votes[right, 0])
            strength = min(end, start)
            if strength < .4:
                continue
            anchor = max(float(values[left, 2]), float(values[right, 1]))
            gap = float(values[left:max(left + 1, right), 0].mean())
            # Continuous accompaniment alone must not trigger a new phrase.
            gain = .6 * strength + .4 * anchor - .72 - .27 * max(0., gap - .75)
            if anchor < .45 or (gap > .9 and strength < .85):
                gain = min(gain, 0.)
            yield left, right, gain


def _separate(bounds, lo, hi, votes, points, values, evidence, competing, minimum, available):
    first, last = bounds
    onset = _edge(votes, values, evidence, competing, points[0], first, 0, lo, last - SHORT_REPLY)
    offset = _edge(votes, values, evidence, competing, points[1], last, 1, first + SHORT_REPLY, hi)
    pairs = list(_breaks(first, last, votes, points, values, minimum))
    # Availability is an optimistic diagnostic. No reference is consulted to choose a path.
    for left, _ in onset:
        for right, _ in offset:
            if right - left >= SHORT_REPLY:
                available.add((left, right))
    for left, right, _ in pairs:
        available.add((first, left))
        available.add((right, last))
    selected = select_breaks(pairs, minimum)
    low = selected[0][0] if selected else last
    high = selected[-1][1] if selected else first
    begin, a = max((x for x in onset if x[0] <= low - minimum), key=lambda x: x[1])
    end, b = max((x for x in offset if x[0] >= high + minimum), key=lambda x: x[1])
    if not selected and end - begin < SHORT_REPLY:
        if a >= b:
            end, b = last, 0.
        else:
            begin, a = first, 0.
    spans = tuple(zip([begin, *[x[1] for x in selected]], [*[x[0] for x in selected], end], strict=True))
    available.update(spans)
    return spans, a + b + sum(x[2] for x in selected), "split" if selected else "adjust"


def _gap_score(left, right, votes, activity, competing, profile):
    if not 0 <= right - left <= MAX_PAUSE or np.any(competing[left:right]):
        return None
    gap = activity[left:max(left + 1, right)]
    anchors = max(_around(votes[:, 1], left), _around(votes[:, 0], right))
    if not len(gap) or gap.min() < .1 or gap.mean() < .22 or anchors >= .75:
        return None
    radius = profile["edgeRefinementFrames"]
    middle = (left + right) // 2
    release = votes[max(0, left - radius):middle, 1]
    attack = votes[middle:right + radius + 1, 0]
    if release.max(initial=0.) >= .5 and attack.max(initial=0.) >= .5:
        return 0.
    # Both spans are complete. The base decoder owns the exception for leading fragments.
    limit = profile.get("maxContinuationGapFrames")
    if limit is not None:
        if not limit or right - left > limit:
            return 0.
    elif right > left and (threshold := profile["coverageThreshold"]) > 0:
        # Older profiles have no continuation limit. Count equivalent silent frames.
        silence = np.maximum(0., 1 - gap / threshold).sum()
        if silence > radius:
            return 0.
    return .65 * float(gap.mean()) + .1 - anchors - .17 * (right - left) / MAX_PAUSE


def _voice(bounds, values, evidence, competing, profile, available):
    minimum = max(profile["minDurationFrames"], MINIMUM_SIDE)
    maximum = profile.get("maxContinuationSpanFrames") or 2101
    votes = boundary_votes(values, evidence)
    points = [peaks(votes[:, side], .34, 8) for side in (0, 1)]
    protected = [last - first < max(SHORT_REPLY, minimum) or np.any(competing[first:last])
                 for first, last in bounds]
    paths, scores = [], [0.]
    for i, (first, last) in enumerate(bounds):
        options = [_Path(i, scores[i], ((first, last),), "keep")]
        available.add((first, last))
        if not protected[i]:
            # Adjacent phrases own half the free space. Retiming cannot consume another phrase.
            lo = (bounds[i - 1][1] + first + 1) // 2 if i else 0
            hi = (bounds[i + 1][0] + last) // 2 if i + 1 < len(bounds) else len(values)
            spans, gain, kind = _separate((first, last), lo, hi, votes, points, values, evidence,
                                          competing, minimum, available)
            if gain > 0 and min(b - a for a, b in spans) >= minimum:
                options.append(_Path(i, scores[i] + gain, spans, kind))
            joined = 0.
            for j in range(i - 1, max(-1, i - 3), -1):
                begin, stop = bounds[j]
                if protected[j] or last - begin > maximum:
                    break
                score = _gap_score(stop, bounds[j + 1][0], votes, values[:, 0], competing, profile)
                if score is None:
                    break
                available.add((begin, last))
                if score <= 0.:
                    break
                joined += score
                options.append(_Path(j, scores[j] + joined, ((begin, last),), "join"))
        best = max(options, key=lambda x: x.score)
        paths.append(best)
        scores.append(best.score)
    i = len(paths)
    chosen = []
    while i:
        path = paths[i - 1]
        chosen.append((path, i))
        i = path.index
    return chosen[::-1]


def validate_grid(values, raw, decoder, duration):
    if (values.ndim != 3 or values.shape[2] != 3 or not values.shape[1] or not np.isfinite(values).all()
            or np.any(values < 0) or np.any(values > 1) or not np.isfinite(duration) or duration <= 0
            or decoder["frameSeconds"] != .01 or abs(len(values) - duration * FPS) > 1.01
            or raw.shape != (len(values), 82)):
        raise ValueError("Invalid 10 ms acoustic grid or model scores.")


def decode_boundaries(values, raw, decoder, duration, *, evidence=None):
    """B0 or B3. Preserve original endpoints, voices and confidence on every unchanged path."""
    validate_grid(values, raw, decoder, duration)
    baseline = decode(values, decoder, duration)
    if not baseline:
        return BoundaryResult([], [], [])
    evidence = acoustic_evidence(raw) if evidence is None else evidence
    if evidence.shape != (len(values), 2) or not np.isfinite(evidence).all():
        raise ValueError("Invalid candidate evidence grid.")
    profile = decoder["profiles"]["default"]
    active = values[:, :, 0] >= profile["coverageThreshold"]
    for s in baseline:
        active[round(s["start"] * FPS):round(s["end"] * FPS), s["slot"]] = True
    population = active.sum(1)
    output, changes, proposals = [], [], []
    for slot in sorted({s["slot"] for s in baseline}):
        rows = [s for s in baseline if s["slot"] == slot]
        bounds = [(round(s["start"] * FPS), round(s["end"] * FPS)) for s in rows]
        available = set()
        decisions = _voice(bounds, values[:, slot], evidence, population > active[:, slot], profile, available)
        for path, stop in decisions:
            if path.decision == "keep":
                output.append(dict(rows[path.index]))
                continue
            segments = [{"start": a / FPS, "end": min(b / FPS, duration), "slot": slot,
                         "confidence": float(values[a:b, slot, 0].mean())} for a, b in path.spans]
            if any(row["end"] - row["start"] < MINIMUM_SIDE / FPS - 1e-8 for row in segments):
                output.extend(dict(s) for s in rows[path.index:stop])
                continue
            changes.append({"slot": slot, "decision": path.decision,
                            "original": [list(x) for x in bounds[path.index:stop]],
                            "frames": [list(x) for x in path.spans]})
            output.extend(segments)
        proposals.extend({"start": a / FPS, "end": min(b / FPS, duration), "slot": slot}
                         for a, b in sorted(available) if b - a >= MINIMUM_SIDE)
    if not changes:
        return BoundaryResult(baseline, [], proposals)
    return BoundaryResult(assign_lanes(output), changes, proposals)


def assign_lanes(output):
    output.sort(key=lambda s: (s["start"], s["end"], s["slot"]))
    lanes = []
    for item in output:
        lane = next((i for i, end in enumerate(lanes) if end <= item["start"]), len(lanes))
        if lane == len(lanes):
            lanes.append(0.)
        item["lane"] = lane
        lanes[lane] = item["end"]
    return output
