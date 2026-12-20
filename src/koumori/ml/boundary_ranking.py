"""Candidate generation and global ranking on frozen audio, without labels or recording IDs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from .boundary_candidates import acoustic_evidence, boundary_votes
from .boundary_decode import (
    BoundaryResult,
    _breaks,
    _edge,
    _gap_score,
    _points,
    assign_lanes,
    select_breaks,
    validate_grid,
)
from .decoder import decode, peaks
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE, SHORT_REPLY

KINDS = ("split", "join", "start", "end")
FEATURES = 40
THRESHOLD = .90
LOG_ODDS = float(np.log(THRESHOLD / (1 - THRESHOLD)))


@dataclass(frozen=True)
class Option:
    index: int
    slot: int
    kind: str
    first: int
    last: int
    left: int
    right: int
    extra: bool = False

    @property
    def seconds(self):
        return self.first / FPS, self.left / FPS, self.right / FPS, self.last / FPS

    @property
    def occupied(self):
        if self.kind == "start":
            return self.first, max(self.first, self.left)
        if self.kind == "end":
            return min(self.last, self.right), self.last
        return self.left, self.right

    @property
    def proposal(self):
        if self.kind == "start":
            return [(self.left, self.last)]
        if self.kind == "end":
            return [(self.first, self.right)]
        if self.kind == "join":
            return [(self.first, self.last)]
        return [(self.first, self.left), (self.right, self.last)]


@dataclass(frozen=True)
class Candidates:
    baseline: list[dict]
    options: list[Option]
    features: np.ndarray
    supported: np.ndarray
    activity: np.ndarray
    duration: float
    minimum: int


def _splits(first, last, votes, points, values, evidence, minimum, weak):
    standard = {(a, b) for a, b, _ in _breaks(first, last, votes, points, values, minimum)}
    for a, b in sorted(standard):
        yield a, b, False
    # Search paired local changes even when one side was too weak for the original peak filter.
    for b in _points(weak[0], first + minimum, last - minimum):
        for a in _points(weak[1], max(first + minimum, b - FPS), b - MINIMUM_SIDE):
            if (a, b) in standard or min(evidence[a, 1], evidence[b, 0]) < .3:
                continue
            if (min(values[a, 2], values[b, 1]) >= .18
                    or values[a:b, 0].mean() + .08 < min(values[a - 15:a, 0].mean(), values[b:b + 15, 0].mean())):
                yield a, b, True


def _enumerate(indexed, values, evidence, competing, profile, minimum):
    votes = boundary_votes(values, evidence)
    points = [peaks(votes[:, side], .34, 8) for side in (0, 1)]
    weak = [peaks(evidence[:, side], .3, 10) for side in (0, 1)]
    bounds = [(round(s["start"] * FPS), round(s["end"] * FPS)) for _, s in indexed]
    protected = [b - a < minimum or competing[a:b].any() for a, b in bounds]
    for i, (index, item) in enumerate(indexed):
        if protected[i]:
            continue
        slot = item["slot"]
        first, last = bounds[i]
        lo = (bounds[i - 1][1] + first + 1) // 2 if i else 0
        hi = (bounds[i + 1][0] + last) // 2 if i + 1 < len(bounds) else len(values)
        for t, _ in _edge(votes, values, evidence, competing, points[0], first, 0, lo, last - minimum):
            if t != first:
                yield Option(index, slot, "start", first, last, t, first)
        for t, _ in _edge(votes, values, evidence, competing, points[1], last, 1, first + minimum, hi):
            if t != last:
                yield Option(index, slot, "end", first, last, last, t)
        for a, b, extra in _splits(first, last, votes, points, values, evidence, minimum, weak):
            yield Option(index, slot, "split", first, last, a, b, extra)
        if i + 1 < len(bounds) and not protected[i + 1] and indexed[i + 1][0] == index + 1:
            nxt, finish = bounds[i + 1]
            if finish - first > (profile.get("maxContinuationSpanFrames") or 2101):
                continue
            score = _gap_score(last, nxt, votes, values[:, 0], competing, profile)
            if score is not None and score > 0:
                yield Option(index, slot, "join", first, finish, last, nxt)


def _mean(values, a, b):
    integral = np.concatenate(([0.], np.cumsum(values, dtype=np.float64)))
    start = np.clip(a, 0, len(values) - 1)
    end = np.maximum(start + 1, np.minimum(b, len(values)))
    return (integral[end] - integral[start]) / (end - start)


def _features(options, values, evidence, raw):
    left, right, first, last, kinds = np.array([
        (x.left, x.right, x.first, x.last, KINDS.index(x.kind)) for x in options], dtype=np.int64).T
    a, b = np.minimum(left, right), np.maximum(left, right)
    activity = values[:, 0]
    before = _mean(activity, a - 25, a)
    after = _mean(activity, b, b + 25)
    gap = _mean(activity, a, b)
    level = raw[:, 80]
    decay = _mean(level, a - 16, a) - _mean(level, a, b)
    attack = _mean(level, b, b + 16) - _mean(level, a, b)
    features = [*(kinds == j for j in range(len(KINDS))), (b - a) / FPS, (right - left) / FPS,
                (a - first) / 400, (last - b) / 400, (last - first) / 800,
                before, after, gap, np.minimum(before, after) - gap,
                np.tanh(decay), np.tanh(attack), np.tanh(np.minimum(decay, attack))]
    support = []
    for source in (values[:, 1:], evidence):
        local = maximum_filter1d(source, 7, axis=0, mode="nearest")
        l, r = np.minimum(left, len(values) - 1), np.minimum(right, len(values) - 1)
        # New and old edges share the same grid. Interior breaks are release followed by attack.
        left_head = (kinds != KINDS.index("start")).astype(int)
        right_head = (kinds == KINDS.index("end")).astype(int)
        u, v = local[l, left_head], local[r, right_head]
        support.append((u, v))
        features.extend([u, v, np.minimum(u, v), u * v, u - v, local[l, 1 - left_head], local[r, 1 - right_head]])
    center = np.minimum((a + b) // 2, len(values) - 1)
    broad = maximum_filter1d(values[:, 1:], 31, axis=0, mode="nearest")
    broad_left, broad_right = broad[l, left_head], broad[r, right_head]
    valley = minimum_filter1d(activity, 21, mode="nearest")[center]
    floor = minimum_filter1d(level, 11, mode="nearest")[center]
    features.extend([broad_left, broad_right, np.minimum(broad_left, broad_right), broad_left * broad_right, valley,
                     np.minimum(before, after) - valley, np.tanh(_mean(level, a - 20, a) - floor),
                     np.tanh(_mean(level, b, b + 20) - floor), _mean(activity, a - 45, a - 15),
                     _mean(activity, b + 15, b + 45)])
    (model_left, model_right), (change_left, change_right) = support
    # Never let a relative ranking alone carve up a sustained note or shorten it on an accent.
    pause = (np.minimum(before, after) - gap >= .08) & (np.minimum(decay, attack) >= .25)
    paired = (np.minimum(broad_left, broad_right) >= .35) & (np.minimum(change_left, change_right) >= .3)
    admissible = (kinds == KINDS.index("join")) | ((kinds == KINDS.index("split")) & (pause | paired))
    for kind, model, change in (("start", model_left, change_left), ("end", model_right, change_right)):
        threshold = np.where((right < left) & (gap >= .7), .75, .5)
        admissible |= (kinds == KINDS.index(kind)) & (np.minimum(model, change) >= threshold)
    return np.clip(np.column_stack(features), -2., 2.).astype(np.float32), admissible


def propose(values, raw, decoder, duration, *, evidence=None, events=None):
    """Offer reversible single-voice edits. Keep competing speech and short replies intact."""
    validate_grid(values, raw, decoder, duration)
    if evidence is None:
        evidence = acoustic_evidence(raw)
    if evidence.shape != (len(values), 2) or not np.isfinite(evidence).all():
        raise ValueError("Invalid acoustic evidence for ranking.")
    if events is not None and (events.shape != values[:, :, 1:].shape or not np.isfinite(events).all()
                               or np.any(events < 0) or np.any(events > 1)):
        raise ValueError("Invalid per-voice event scores.")
    baseline = decode(values, decoder, duration)
    profile = decoder["profiles"]["default"]
    minimum = max(SHORT_REPLY, profile["minDurationFrames"])
    active = values[:, :, 0] >= .5
    for s in baseline:
        active[round(s["start"] * FPS):round(s["end"] * FPS), s["slot"]] = True
    population = active.sum(1)
    options, features, supported = [], [], []
    for slot in sorted({s["slot"] for s in baseline}):
        rows = [(i, s) for i, s in enumerate(baseline) if s["slot"] == slot]
        data = values[:, slot]
        if events is not None:
            data = data.copy()
            np.maximum(data[:, 1:], events[:, slot], out=data[:, 1:])
        candidates = list(_enumerate(rows, data, evidence, population > active[:, slot], profile, minimum))
        if candidates:
            matrix, eligible = _features(candidates, data, evidence, raw)
            features.append(matrix)
            supported.append(eligible)
            options.extend(candidates)
    matrix = np.concatenate(features) if features else np.empty((0, FEATURES), np.float32)
    mask = np.concatenate(supported) if supported else np.empty(0, bool)
    return Candidates(baseline, options, matrix, mask, values[:, :, 0], duration, minimum)


def _spans(chosen):
    first, last = chosen[0].first, chosen[0].last
    pairs = []
    for op in chosen:
        if op.kind == "start":
            first = op.left
        elif op.kind == "end":
            last = op.right
        elif op.kind == "split":
            pairs.append((first, op.left))
            first = op.right
    return [*pairs, (first, last)]


def select(table, scores, *, expanded=True):
    """Compete against keeping the original phrase. Apply only compatible, well-supported edits."""
    if scores.shape != (len(table.options),) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite rank score per option.")
    changes, output, proposals = [], [], set()
    rows = table.baseline
    groups = [{} for _ in rows]
    joins = {}
    for option, score, supported in zip(table.options, scores, table.supported, strict=True):
        if option.extra and not expanded:
            continue
        proposals.update((a, b, option.slot) for a, b in option.proposal)
        gain = float(score) - LOG_ODDS
        if gain <= 0. or not supported:
            continue
        if option.kind == "join":
            joins[option.index] = (gain, option)
        else:
            group = groups[option.index]
            if option.occupied not in group or gain > group[option.occupied][0]:
                group[option.occupied] = (gain, option)
    paths, best = [], [0.]
    for i, group in enumerate(groups):
        edits = select_breaks([(a, b, v[0]) for (a, b), v in group.items()], table.minimum)
        selected = [group[a, b][1] for a, b, _ in edits]
        score = best[-1] + sum(v for _, _, v in edits)
        if i - 1 in joins and best[i - 1] + joins[i - 1][0] > score:
            gain, op = joins[i - 1]
            score, selected = best[i - 1] + gain, [op]
        best.append(score)
        paths.append(selected)
    stop = len(paths)
    while stop:
        chosen = paths[stop - 1]
        if not chosen:
            output.append(dict(rows[stop - 1]))
            stop -= 1
            continue
        op = chosen[0]
        spans = _spans(chosen)
        for a, b in spans:
            output.append({"start": a / FPS, "end": min(b / FPS, table.duration), "slot": op.slot,
                           "confidence": float(table.activity[a:b, op.slot].mean())})
        changes.append({"index": op.index, "slot": op.slot, "decisions": [x.kind for x in chosen],
                        "extra": any(x.extra for x in chosen), "frames": [list(x) for x in spans]})
        stop = op.index
    available = [{"start": a / FPS, "end": min(b / FPS, table.duration), "slot": s} for a, b, s in sorted(proposals)]
    return BoundaryResult(assign_lanes(output) if changes else rows, changes[::-1], available)
