"""Three cumulative offline repairs to the original default decoder, independent of the references."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.special import logit

from .boundary_candidates import SEARCH_FRAMES
from .boundary_decode import assign_lanes, validate_grid
from .boundary_ranking import LOG_ODDS, THRESHOLD
from .decoder import decode
from .pair_pauses import apply_breaks, candidates
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS, MAX_PAUSE, MINIMUM_SIDE, SHORT_REPLY
from .vocal_proposals import _event_peaks, _sustained_change, _valley

ARMS = ("J1", "J2", "J3")
MIN_MARGIN = .25


def _bounds(spans):
    return [(round(s["start"] * FPS), round(s["end"] * FPS), s["slot"]) for s in spans]


def _competition(values, bounds):
    active = values[:, :, 0] >= .5
    for a, b, slot in bounds:
        active[a:b, slot] = True
    return active.sum(1, keepdims=True) > active.astype(np.int8)


def _peak(scores, t, side):
    return float(scores[max(t - LOCATION_RADIUS, 0):t + LOCATION_RADIUS + 1, side].max(initial=0.))


def _join(values, raw, original, scores, limit):
    bounds = _bounds(original)
    other = _competition(values, bounds)
    accepted, result = [], []
    i = 0
    while i < len(original):
        span = dict(original[i])
        if i + 1 < len(original):
            first, a, slot = bounds[i]
            b, last, right = bounds[i + 1]
            if (slot == right and 0 <= b - a <= MAX_PAUSE and last - first <= limit
                    and min(a - first, last - b) >= SHORT_REPLY and not other[first:last, slot].any()
                    and max(_peak(scores, a, 1), _peak(scores, b, 0)) < .35
                    and (a == b or (scores[a:b].max() < THRESHOLD and not _valley(raw, a, b)
                                    and values[a:b, slot, 0].mean() >= .15))):
                span.update(end=original[i + 1]["end"], confidence=float(values[first:last, slot, 0].mean()))
                accepted.append([i, a, b])
                i += 1
        result.append(span)
        i += 1
    return (assign_lanes(result) if accepted else result), accepted


def score_options(scores, options):
    """Both edges must qualify. Compare different re-entries for one release, and vice versa."""
    logits = logit(np.clip(scores.astype(np.float64), 1e-6, 1 - 1e-6))
    result = np.zeros(len(options), np.float64)
    eligible = np.zeros(len(options), bool)
    by_edge = defaultdict(list)
    for i, (parent, a, b) in enumerate(options):
        release, entry = logits[a, 1], logits[b, 0]
        eligible[i] = min(release, entry) > LOG_ODDS
        result[i] = .5 * min(release, entry) + .25 * (release + entry)
        by_edge[parent, 1, a].append(i)
        by_edge[parent, 0, b].append(i)
    ranked = np.where(eligible, result, 0.)
    for indices in by_edge.values():
        if len(indices) > 1:
            first, second = sorted(indices, key=result.__getitem__, reverse=True)[:2]
            for i in indices:
                if i != first or result[first] - result[second] < MIN_MARGIN:
                    ranked[i] = 0.
    return ranked


def _tails(values, raw, scores, spans, original):
    bounds = _bounds(spans)
    other = _competition(values, bounds)
    peaks = _event_peaks(scores[:, 1])
    changes = _sustained_change(raw, peaks, 1) if len(peaks) else []
    eligible = {(end, slot) for _, end, slot in _bounds(original)}
    result, edits = [], []
    for i, (first, last, slot) in enumerate(bounds):
        span = dict(spans[i])
        result.append(span)
        if ((last, slot) not in eligible or last - first < SHORT_REPLY or other[first:last, slot].any()
                or _peak(scores, last, 1) >= .5):
            continue
        limit = bounds[i + 1][0] if i + 1 < len(bounds) else len(values)
        lo = max(last - SEARCH_FRAMES, first + SHORT_REPLY)
        hi = min(last + SEARCH_FRAMES, limit - MINIMUM_SIDE, len(values) - 16)
        alternatives = []
        for j in range(peaks.searchsorted(lo), peaks.searchsorted(hi, "right")):
            t = int(peaks[j])
            if (abs(t - last) < MINIMUM_SIDE or scores[t, 1] <= THRESHOLD or changes[j] < .15
                    or other[first:t + MINIMUM_SIDE, slot].any()
                    or (t > last and values[last:t, slot, 0].mean() < .15)
                    or scores[min(last, t):max(last, t), 0].max() >= THRESHOLD):
                continue
            alternatives.append((float(scores[t, 1]), t))
        if not alternatives:
            continue
        alternatives.sort(reverse=True)
        if len(alternatives) > 1 and alternatives[0][0] - alternatives[1][0] < .05:
            continue
        t = alternatives[0][1]
        span.update(end=t / FPS, confidence=float(values[first:t, slot, 0].mean()))
        edits.append([i, last, t])
    return (assign_lanes(result) if edits else result), edits


def repair(values, raw, decoder, duration, scores):
    """Keep A0 intact, never reopen a repaired join and never move a newly selected internal release."""
    validate_grid(values, raw, decoder, duration)
    if (scores.shape != (len(values), 2) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1) or not np.isfinite(raw).all()):
        raise ValueError("Invalid repair feature grid or directional scores.")
    original = decode(values, decoder, duration)
    limit = decoder["profiles"]["default"].get("maxContinuationSpanFrames") or 2101
    joined, joins = _join(values, raw, original, scores, limit)
    frozen = set(_bounds(original))
    kept = [bound in frozen for bound in _bounds(joined)]
    options = [op for op in candidates(values, raw, scores, joined) if kept[op[0]]]
    logits = score_options(scores, options)
    divided = apply_breaks(values, joined, options, logits)
    final, tails = _tails(values, raw, scores, divided, original)
    trace = {"joins": joins, "tails": tails, "pairs": [[i, a, b, float(scores[a, 1]), float(scores[b, 0]), float(z)]
                                                      for (i, a, b), z in zip(options, logits, strict=True)]}
    return {"A0": original, "J1": joined, "J2": divided, "J3": final}, trace
