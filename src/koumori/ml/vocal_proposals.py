"""Optionally add vocal peaks while preserving the original intervals and all ranking thresholds."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.ndimage import maximum_filter1d

from .boundary_candidates import _change, acoustic_evidence
from .boundary_ranking import propose
from .boundary_samples import edit_mask
from .phrase_candidates import MINIMUM_SIDE
from .vocal_samples import BANDS, SCALES

PEAK_THRESHOLD = .8
PEAK_RADIUS = 12
SCORE_TOLERANCE = 1e-5
ARMS = ("V1", "V2", "V3")


def _event_peaks(scores):
    # Treat indistinguishable maxima as one plateau and anchor it to its first frame on every backend.
    maxima = maximum_filter1d(scores, 2 * PEAK_RADIUS + 1, mode="nearest")
    candidates = np.flatnonzero((scores >= PEAK_THRESHOLD) & (scores >= maxima - SCORE_TOLERANCE))
    return candidates[np.diff(candidates, prepend=-PEAK_RADIUS - 1) > PEAK_RADIUS]


def _isolated_peaks(values, scores):
    if (scores.shape != (len(values), 2) or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)):
        raise ValueError("Expected finite onset and release scores on the parent grid.")
    mask = edit_mask(values)
    events = np.zeros_like(values[:, :, 1:])
    for side in (0, 1):
        for t in _event_peaks(scores[:, side]):
            start, end = (t, min(len(values), t + 25)) if side == 0 else (max(0, t - 25), t)
            if end - start < 15:
                continue
            active = values[start:end, :, 0] >= .5
            owners = np.flatnonzero(active.any(axis=0))
            if len(owners) == 1 and active[:, owners[0]].mean() >= .5 and mask[t, owners[0]]:
                events[t, owners[0], side] = scores[t, side]
    return events


def _sustained_change(raw, frames, side):
    # A band-limited vocal transition can persist above a steady accompaniment with little change in total RMS.
    sign = 1 if side == 0 else -1
    bands = raw[:, :80].reshape(-1, BANDS, 80 // BANDS).mean(-1)
    changes = [sign * _change(bands, frames, w) for w in SCALES[1:]]
    sustained = np.minimum(*changes)
    # Require the same direction in at least a quarter of the bands at both time scales.
    index = BANDS - BANDS // 4
    strength = np.partition(sustained, index, axis=1)[:, index]
    return np.tanh(np.maximum(strength - .1, 0.) * .28)


def _valley(raw, a, b):
    def level(start, end):
        bands = raw[start:end, :80].reshape(-1, BANDS, 80 // BANDS).mean(-1)
        return np.median(bands, axis=0)

    before, after = level(a - 25, a), level(b, b + 25)
    drop = np.minimum(before, after) - level(a, b)
    # Median band power must fall by at least half between two voiced regions.
    return np.count_nonzero(drop >= np.log(2.)) >= BANDS // 4


def _paired(control, reinforced, events, raw):
    """Keep control options and scores intact. Only additional verified breaks compete with them."""
    known = {(o.index, o.left, o.right) for o, ok in zip(control.options, control.supported, strict=True)
             if ok and o.kind == "split"}
    extra = []
    for i, op in enumerate(reinforced.options):
        a, b, slot = op.left, op.right, op.slot
        if (op.kind != "split" or not reinforced.supported[i] or b - a < MINIMUM_SIDE
                or (op.index, a, b) in known):
            continue
        if (events[a - 3:a + 4, slot, 1].any() and events[b - 3:b + 4, slot, 0].any()
                and _valley(raw, a, b)):
            extra.append(i)
    if not extra:
        return control
    return replace(control, options=control.options + [reinforced.options[i] for i in extra],
                   features=np.concatenate((control.features, reinforced.features[extra])),
                   supported=np.concatenate((control.supported, reinforced.supported[extra])))


def event_tables(values, raw, decoder, duration, scores, *, evidence=None, control=None):
    """Compare single peaks, sustained spectral support and corroborated pairs on the same baseline."""
    if evidence is None:
        evidence = acoustic_evidence(raw)
    events = _isolated_peaks(values, scores)
    reinforced = evidence.copy()
    for side in (0, 1):
        frames = np.flatnonzero(events[:, :, side].any(axis=1))
        if len(frames):
            change = _sustained_change(raw, frames, side)
            reinforced[frames, side] = np.maximum(evidence[frames, side], change)
    if control is None:
        control = propose(values, raw, decoder, duration, evidence=evidence)
    single = propose(values, raw, decoder, duration, evidence=evidence, events=events)
    sustained = propose(values, raw, decoder, duration, evidence=reinforced, events=events)
    return {"V1": single, "V2": sustained, "V3": _paired(control, sustained, events, raw)}
