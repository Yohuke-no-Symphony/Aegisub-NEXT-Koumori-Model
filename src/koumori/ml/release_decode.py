"""One local distribution per original phrase. Keep every start, slot, lane and overlap intact."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax

from .boundary_candidates import SEARCH_FRAMES
from .boundary_decode import validate_grid
from .boundary_samples import validate_features
from .decoder import decode
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS, MINIMUM_SIDE, SHORT_REPLY
from .repair_decode import _bounds, _competition
from .vocal_proposals import _sustained_change
from .vocal_samples import FEATURES, SCALES, directional_features

ARMS = ("E1", "E2")
THRESHOLDS = (.50, .75)
MINIMUM_SUPPORT = .08
DIMENSION = FEATURES + 9


@dataclass(frozen=True)
class Region:
    index: int
    slot: int
    start: int
    original: int
    left: int
    right: int


@dataclass(frozen=True)
class ReleaseTable:
    baseline: list
    regions: list[Region]
    frames: np.ndarray
    features: np.ndarray
    support: np.ndarray
    values: np.ndarray


def regions(values, baseline):
    bounds = _bounds(baseline)
    other = _competition(values, bounds)
    for i, (start, end, slot) in enumerate(bounds):
        if (end - start < SHORT_REPLY or end > len(values) - MINIMUM_SIDE
                or other[start:end, slot].any()):
            continue
        left = max(start + SHORT_REPLY, end - SEARCH_FRAMES)
        following = bounds[i + 1][0] if i + 1 < len(bounds) else len(values)
        right = min(end + SEARCH_FRAMES, following - MINIMUM_SIDE)
        conflicts = np.flatnonzero(other[end:right + MINIMUM_SIDE, slot])
        if len(conflicts):
            right = min(right, end + int(conflicts[0]) - MINIMUM_SIDE)
        # A previous release may move earlier even when the next phrase starts immediately.
        right = max(right, end)
        if right - left >= MINIMUM_SIDE:
            yield Region(i, slot, start, end, left, right)


def _mean(values, frames, width):
    starts = np.maximum(0, frames - width)
    stops = np.minimum(len(values), frames + width)
    sums = np.r_[0., values.cumsum(dtype=np.float64)]
    return (sums[frames] - sums[starts]) / (frames - starts), (sums[stops] - sums[frames]) / (stops - frames)


def local_features(raw, values, frontend, region):
    """Directional spectral changes and local frozen predictions. No domain ID or subtitle timestamps."""
    r = region
    frames = np.arange(r.left, r.right + 1)
    first, last = r.left - SCALES[-1], r.right + SCALES[-1]
    local = frames - first
    speech = values[first:last, r.slot]
    x = directional_features(raw[first:last], local, frontend)[:, 1]
    before, after = _mean(speech[:, 0], local, 15)
    wide_before, wide_after = _mean(speech[:, 0], local, SCALES[-1])
    ending = _mean(speech[:, 2], local, 5)
    distance = np.abs(frames - r.original)
    features = np.column_stack((x, before, after, wide_before, wide_after, speech[local, 1],
                                speech[local, 2], (ending[0] + ending[1]) / 2, distance / SEARCH_FRAMES,
                                np.exp(-.5 * (distance / LOCATION_RADIUS) ** 2)))
    return frames, features.astype(np.float32)


def proposals(values, raw, frontend, decoder, duration):
    validate_grid(values, raw, decoder, duration)
    validate_features(raw, values, frontend)
    baseline = decode(values, decoder, duration)
    windows = list(regions(values, baseline))
    positions, features, changes = [], [], []
    for r in windows:
        points, x = local_features(raw, values, frontend, r)
        positions.append(points)
        features.append(x)
        origin = r.left - SCALES[-1]
        changes.append(_sustained_change(raw[origin:r.right + SCALES[-1]], points - origin, 1))
    return ReleaseTable(baseline, windows, np.concatenate(positions) if windows else np.empty(0, int),
                        np.concatenate(features) if windows else np.empty((0, DIMENSION), np.float32),
                        np.concatenate(changes) if windows else np.empty(0), values)


def _decision(table, region, section, logits):
    """Require a concentrated mode, a sustained drop and a clear advantage over retaining A0."""
    t = table.frames[section]
    probabilities = softmax(logits[section].astype(np.float64))
    integral = np.r_[0., probabilities.cumsum()]
    last = np.searchsorted(t, t + LOCATION_RADIUS, "right")
    mass = integral[last] - integral[np.searchsorted(t, t - LOCATION_RADIUS)]
    # Resolve numerical ties in favor of the original time.
    modes = mass + probabilities * .01
    best = np.flatnonzero(modes >= modes.max() - 1e-6)
    i = best[np.abs(t[best] - region.original).argmin()]
    end = int(t[i])
    old = region.original
    strength = float(table.support[section][i])
    confidence = float(mass[i])
    advantage = confidence - float(mass[old - region.left])
    if (abs(end - old) < LOCATION_RADIUS or confidence < THRESHOLDS[0]
            or advantage < .20 or strength < MINIMUM_SUPPORT):
        return None
    voice = table.values[:, region.slot]
    if (voice[end - MINIMUM_SIDE:end, 0].mean() < .35
            or voice[min(old, end):max(old, end), 1].max() >= .80):
        return None
    # For the conservative arm, preserve a well-supported original end and reject competing releases.
    competing = float(mass[np.abs(t - end) > 2 * LOCATION_RADIUS].max(initial=0.))
    reliable = (confidence >= THRESHOLDS[1] and strength >= .15 and competing < .15
                and (end >= old or voice[old - 5:old + 6, 2].max() < .9
                     or table.support[section][old - region.left] < MINIMUM_SUPPORT))
    return end, confidence, strength, bool(reliable)


def verify_intervals(original, candidate):
    """Reject any edit to topology or a new overlap, including in an archived replay."""
    if len(original) != len(candidate):
        raise ValueError("Release edit changed the number of phrases.")
    occupied_until = 0.
    for i, (a, b) in enumerate(zip(original, candidate, strict=True)):
        before = occupied_until
        occupied_until = max(before, a["end"], b["end"])
        if a == b:
            continue
        delta = abs(b["end"] - a["end"])
        after = candidate[i + 1]["start"] if i + 1 < len(candidate) else float("inf")
        if (b != {**a, "end": b["end"], "confidence": b["confidence"]}
                or not np.isfinite(delta) or not 0 <= b["confidence"] <= 1
                or delta * FPS > SEARCH_FRAMES + 1e-6 or delta * FPS < LOCATION_RADIUS - 1e-6
                or (min(a["end"], b["end"]) - a["start"]) * FPS < SHORT_REPLY - 1e-6
                or before > a["start"] or max(a["end"], b["end"]) > after):
            raise ValueError("Release edit changed a protected interval.")


def release_sections(table):
    """Map original phrase indices to their variable-width slices in the flattened score vector."""
    offset = 0
    for region in table.regions:
        section = slice(offset, offset + region.right - region.left + 1)
        yield region, section
        offset = section.stop


def apply_releases(table, logits):
    if logits.shape != table.frames.shape or not np.isfinite(logits).all():
        raise ValueError("Expected one finite score per release candidate.")
    output = {"A0": table.baseline, **{k: [dict(s) for s in table.baseline] for k in ARMS}}
    trace = []
    for region, section in release_sections(table):
        decision = _decision(table, region, section, logits)
        if decision is None:
            continue
        end, confidence, strength, reliable = decision
        trace.append([region.index, region.original, end, confidence, strength, reliable])
        for k in ARMS if reliable else ARMS[:1]:
            output[k][region.index].update(
                end=end / FPS, confidence=float(table.values[region.start:end, region.slot, 0].mean()))
    for k in ARMS:
        verify_intervals(table.baseline, output[k])
    return output, trace
