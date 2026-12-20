"""Paired release and re-entry inside an existing single-voice interval."""

from __future__ import annotations

import numpy as np

from .boundary_decode import assign_lanes, select_breaks
from .boundary_ranking import LOG_ODDS
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE, SHORT_REPLY
from .vocal_proposals import _isolated_peaks, _valley

CONTEXT = 25
MAX_GAP = FPS
BANDS = 8
FEATURES = 4 * BANDS + 8


def describe(raw, intervals):
    """Measure sustained drop, drift and spectral motion against both shoulders of a possible pause."""
    features = np.empty((len(intervals), FEATURES), np.float32)
    for i, (a, b) in enumerate(intervals):
        if not (CONTEXT <= a < b <= len(raw) - CONTEXT and MINIMUM_SIDE <= b - a <= MAX_GAP):
            raise ValueError("Invalid pause or missing acoustic context.")
        section = raw[a - CONTEXT:b + CONTEXT]
        mel = section[:, :80].reshape(-1, BANDS, 80 // BANDS).mean(2)
        left, gap, right = mel[:CONTEXT], mel[CONTEXT:-CONTEXT], mel[-CONTEXT:]
        before, after = left.mean(0), right.mean(0)
        low, high = np.minimum(before, after), np.maximum(before, after)
        center = gap.mean(0)
        deviation = gap.std(0)
        rms = section[:, 80]
        level = rms[CONTEXT:-CONTEXT]
        quiet = min(rms[:CONTEXT].mean(), rms[-CONTEXT:].mean())
        flux = section[:, 81]
        motion = flux[CONTEXT:-CONTEXT]
        # Absolute loudness varies with mixing. Contrast and persistence distinguish a dip from a new note.
        features[i] = np.concatenate((low - center, high - center, low - center - deviation,
                                      (left.std(0) + right.std(0)) / 2 - deviation,
                                      [quiet - level.mean(), quiet - level.max(), quiet - level.min(),
                                       (level < quiet).mean(), motion.mean(), motion.max(),
                                       (flux[:CONTEXT].mean() + flux[-CONTEXT:].mean()) / 2 - motion.mean(),
                                       (gap < low).mean()]))
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite pause features.")
    return features


def candidates(values, raw, scores, spans):
    """Never split a short reply, a simultaneous voice or a contested parent interval."""
    events = _isolated_peaks(values, scores)
    active = values[:, :, 0] >= .5
    bounds = [(round(s["start"] * FPS), round(s["end"] * FPS), s["slot"]) for s in spans]
    for first, last, slot in bounds:
        active[first:last, slot] = True
    competing = active.sum(1) > 1
    options = []
    for index, (first, last, slot) in enumerate(bounds):
        if last - first < 2 * SHORT_REPLY + MINIMUM_SIDE or competing[first:last].any():
            continue
        lo, hi = first + SHORT_REPLY, last - SHORT_REPLY
        starts = np.flatnonzero(events[lo:hi + 1, slot, 0]) + lo
        for a in np.flatnonzero(events[lo:hi + 1, slot, 1]) + lo:
            for b in starts[starts.searchsorted(a + MINIMUM_SIDE):starts.searchsorted(a + MAX_GAP, "right")]:
                if _valley(raw, a, b):
                    options.append((index, int(a), int(b)))
    return options


def apply_breaks(values, spans, options, logits, *, cutoff=LOG_ODDS):
    """Compete only within each parent, keeping its outer times and speaker assignment intact."""
    if (logits.shape != (len(options),) or not np.isfinite(logits).all()
            or not np.isfinite(cutoff) or cutoff < LOG_ODDS):
        raise ValueError("Expected one finite score per pause option.")
    groups = [[] for _ in spans]
    for (index, a, b), logit in zip(options, logits, strict=True):
        groups[index].append((a, b, float(logit) - cutoff))
    output = []
    for span, group in zip(spans, groups, strict=True):
        cuts = select_breaks(group, SHORT_REPLY)
        if not cuts:
            output.append(dict(span))
            continue
        starts = [span["start"], *(b / FPS for _, b, _ in cuts)]
        ends = [*(a / FPS for a, _, _ in cuts), span["end"]]
        for start, end in zip(starts, ends, strict=True):
            active = values[round(start * FPS):round(end * FPS), span["slot"], 0]
            output.append({**span, "start": start, "end": end, "confidence": float(active.mean())})
    return assign_lanes(output) if len(output) != len(spans) else output
