"""Find interruptions inside an isolated speaker turn while preserving the original outer boundaries."""

from __future__ import annotations

from itertools import batched

import numpy as np

from .boundary_decode import select_breaks, validate_grid
from .boundary_ranking import LOG_ODDS
from .boundary_samples import validate_features
from .decoder import decode
from .internal_context import describe_context
from .internal_features import STRIDE, describe_grid, grid
from .pair_pauses import CONTEXT, MAX_GAP
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE
from .repair_decode import _bounds, _competition
from .vocal_model import _logits

ARMS = ("I1", "I2", "I3")


def candidates(values, base):
    bounds = _bounds(base)
    competing = _competition(values, bounds)
    for i, (start, end, slot) in enumerate(bounds):
        if competing[start:end, slot].any():
            continue
        for a, b in grid(start, end):
            yield i, a, b


def split_parent(parent, values, cuts):
    """Keep the original outer boundaries and recompute confidence on each retained voice."""
    if not cuts:
        return [dict(parent)]
    start = parent["start"]
    pieces = []
    for a, b, _ in cuts:
        pieces.append(dict(parent, start=start, end=a / FPS))
        start = b / FPS
    pieces.append(dict(parent, start=start))
    for piece in pieces:
        lo, hi = round(piece["start"] * FPS), round(piece["end"] * FPS)
        if hi - lo < CONTEXT or lo < 0 or hi > len(values):
            raise ValueError("Invalid split or missing context.")
        piece["confidence"] = float(values[lo:hi, parent["slot"], 0].mean())
    return pieces


def reconstruct(base, values, options, scores):
    """Select non-intersecting gaps separately for each checkpoint on the same input grid."""
    if scores.shape != (len(options), len(ARMS)) or not np.isfinite(scores).all():
        raise ValueError("Invalid internal scores.")
    spans, trace = {"A0": base}, {}
    for arm, column in zip(ARMS, scores.T, strict=True):
        groups = [[] for _ in base]
        for j in np.flatnonzero(column > LOG_ODDS):
            i, a, b = options[j]
            groups[i].append((a, b, float(column[j]) - LOG_ODDS))
        output, accepted = [], []
        for i, (s, proposals) in enumerate(zip(base, groups, strict=True)):
            cuts = select_breaks(proposals, CONTEXT)
            output.extend(split_parent(s, values, cuts))
            accepted.extend([i, a, b, gain + LOG_ODDS] for a, b, gain in cuts)
        spans[arm], trace[arm] = output, accepted
    verify_trace(spans, trace)
    return spans, trace


def _edits(base, result):
    index, previous, edits = 0, 0., []
    for i, parent in enumerate(base):
        if index >= len(result):
            raise ValueError("Internal prediction removed a voice.")
        first = result[index]
        index += 1
        after = base[i + 1]["start"] if i + 1 < len(base) else float("inf")
        overlaps = previous > parent["start"] or after < parent["end"]
        previous = max(previous, parent["end"])
        if first == parent:
            continue
        if overlaps or first["start"] != parent["start"]:
            raise ValueError("Internal edit changed an onset or a protected overlap.")
        part = first
        while True:
            if (part != dict(parent, start=part["start"], end=part["end"], confidence=part["confidence"])
                    or not 0 <= part["confidence"] <= 1
                    or part["end"] - part["start"] < CONTEXT / FPS - 1e-8):
                raise ValueError("Internal edit changed a voice or introduced a fragment.")
            if part["end"] == parent["end"]:
                if part is first:
                    raise ValueError("Internal edit changed a retained phrase.")
                break
            if index >= len(result) or not part["end"] < parent["end"]:
                raise ValueError("Internal edit changed a release.")
            following = result[index]
            a, b = round(part["end"] * FPS), round(following["start"] * FPS)
            if (a / FPS != part["end"] or b / FPS != following["start"]
                    or (a - round(parent["start"] * FPS) - CONTEXT) % STRIDE
                    or (b - a - MINIMUM_SIDE) % STRIDE or not MINIMUM_SIDE <= b - a <= MAX_GAP):
                raise ValueError("Internal edit outside the candidate grid.")
            edits.append([i, a, b])
            index += 1
            part = following
    if index != len(result):
        raise ValueError("Extra internal predictions.")
    return edits


def verify_internal(spans):
    if set(spans) != {"A0", *ARMS}:
        raise ValueError("Internal arms changed.")
    for arm in ARMS:
        _edits(spans["A0"], spans[arm])


def verify_trace(spans, trace):
    if set(trace) != set(ARMS) or set(spans) != {"A0", *ARMS}:
        raise ValueError("Internal trace coverage changed.")
    for arm, entries in trace.items():
        if (any(not isinstance(e, list) or len(e) != 4 or any(type(t) is not int for t in e[:3])
                or type(e[3]) not in (int, float) or not np.isfinite(e[3]) or e[3] <= LOG_ODDS for e in entries)
                or [e[:3] for e in entries] != _edits(spans["A0"], spans[arm])):
            raise ValueError("Internal trace does not match the selected cuts.")


def predict_internal(inputs, model, values, raw, duration, reference=None, *, context=None):
    validate_grid(values, raw, inputs.decoder, duration)
    validate_features(raw, values, inputs.frontend)
    if context is not None and (context.shape != (len(values),) or not np.isfinite(context).all()):
        raise ValueError("Invalid encoder context for recording.")
    base = decode(values, inputs.decoder, duration)
    options, scores, expected, worst = [], [], [], 0.
    for block in batched(candidates(values, base), 8192):
        points = [(a, b) for _, a, b in block]
        x = describe_grid(raw, points)
        if context is not None:
            x = np.column_stack((x, describe_context(context, points)))
        z = _logits(model, x, columns=len(ARMS))
        keep = (z > LOG_ODDS).any(1)
        if reference is not None:
            ref = _logits(reference, x, columns=len(ARMS))
            if not np.allclose(z, ref, rtol=1e-5, atol=1e-5):
                raise ValueError("Export changed internal scores.")
            worst = max(worst, float(np.max(np.abs(z - ref))))
            keep |= (ref > LOG_ODDS).any(1)
            expected.extend(ref[keep])
        options.extend(block[i] for i in np.flatnonzero(keep))
        scores.extend(z[keep])

    def evaluate(rows):
        return reconstruct(base, values, options, np.asarray(rows).reshape(-1, len(ARMS)))

    spans, trace = evaluate(scores)
    if reference is not None and spans != evaluate(expected)[0]:
        raise ValueError("Export changed selected internal boundaries.")
    return spans, trace, worst
