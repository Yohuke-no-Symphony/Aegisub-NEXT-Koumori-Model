"""Directional changes on the original 10 ms grid, independent of subtitle boundaries."""

from __future__ import annotations

import numpy as np

from .phrase_candidates import FRAMES_PER_SECOND, MINIMUM_SIDE

SEARCH_FRAMES = 80
_CONTEXT = 16


def _change(raw, positions, width):
    """Compare two adjacent windows at a frame boundary without padding the signal with silence."""
    radius = np.minimum(width, np.minimum(positions, len(raw) - positions))
    denominator = np.maximum(radius, 1)[:, None]
    sums = np.vstack((np.zeros((1, raw.shape[1])), np.cumsum(raw, axis=0, dtype=np.float64)))
    return (sums[positions + radius] + sums[positions - radius] - 2 * sums[positions]) / denominator


def acoustic_evidence(raw: np.ndarray) -> np.ndarray:
    """Return onset and offset evidence, never a calibrated probability or an annotation."""
    if raw.ndim != 2 or raw.shape[1] != 82 or len(raw) == 0:
        raise ValueError("Expected unnormalized 80 Mel bands, log RMS and flux.")
    scores = np.zeros((len(raw), 2), np.float32)
    block = 16384
    for start in range(0, len(raw), block):
        stop = min(start + block, len(raw))
        origin = max(0, start - _CONTEXT)
        source = raw[origin:stop + _CONTEXT]
        if not np.isfinite(source).all():
            raise ValueError("Nonfinite acoustic evidence.")
        positions = np.arange(start, stop) - origin
        bands = source[:, :80].reshape(-1, 8, 10).mean(axis=-1)
        features = np.column_stack((bands, source[:, 80:82]))
        for width, weight in ((5, .45), (_CONTEXT, .55)):
            delta = _change(features, positions, width)
            spectral = delta[:, :8]
            level = delta[:, 8]
            flux = delta[:, 9]
            for i, sign in enumerate((1, -1)):
                energy = np.maximum(0., sign * level)
                tilt = np.maximum(0., sign * spectral).mean(axis=1)
                attack = np.maximum(0., sign * flux)
                response = .6 * energy + .28 * tilt + .18 * attack
                scores[start:stop, i] += weight * np.tanh(np.maximum(response - .1, 0.))
    return scores


def boundary_votes(values, evidence):
    """Retain model peaks and add local evidence only in the vicinity of vocal activity."""
    if values.shape != (len(evidence), 3) or evidence.ndim != 2 or evidence.shape[1] != 2:
        raise ValueError("Acoustic and model frame grids differ.")
    from scipy.ndimage import maximum_filter1d

    supported = maximum_filter1d(values[:, 0], size=31, mode="nearest")
    model = values[:, 1:]
    return model + (1 - model) * evidence * np.minimum(1., supported / .7)[:, None] * .8


def suggest_boundaries(record, values, decoder, frontend, cases):
    """Attach review hints to training examples, retaining the original times and case IDs."""
    if record["split"] != "train":
        raise ValueError("Model-assisted suggestions are restricted to training cases.")
    if decoder["frameSeconds"] != .01 or frontend.get("hopSamples", 160) != 160:
        raise ValueError("The boundary experiment needs a 10 ms grid.")
    raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
    if len(raw) != len(values):
        raise ValueError("Acoustic and model frame grids differ.")
    evidence = acoustic_evidence(raw)
    for slot in range(values.shape[1]):
        items = [case for case in cases if case["slot"] == slot]
        if not items:
            continue
        votes = boundary_votes(values[:, slot], evidence)
        for case in items:
            if case["kind"] in ("control", "range_uncertain", "overlap", "reviewed"):
                continue
            spans = case["predicted"]
            reasons = []
            times = []
            for side, key in enumerate(("start", "end")):
                original = (spans[0 if side == 0 else -1] if spans else case)[key]
                center = round(original * FRAMES_PER_SECOND)
                first, stop = max(0, center - SEARCH_FRAMES), min(len(raw), center + SEARCH_FRAMES + 1)
                if first >= stop:
                    times.append(original)
                    continue
                section = votes[first:stop, side]
                best = first + int(np.argmax(section - .18 * np.abs(np.arange(first, stop) - center) / SEARCH_FRAMES))
                if votes[best, side] >= .32:
                    times.append(best / FRAMES_PER_SECOND)
                    cause = "acoustic" if evidence[best, side] > values[best, slot, side + 1] else "model"
                    reasons.append(f"{cause}_{key}")
                else:
                    times.append(original)
            if reasons and (times[1] - times[0]) * FRAMES_PER_SECOND >= MINIMUM_SIDE - 1e-8:
                case.update(suggested_start=times[0], suggested_end=times[1], evidence=reasons)
            else:
                case["evidence"] = ["insufficient_support"]
