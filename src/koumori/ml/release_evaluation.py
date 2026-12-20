"""Post-selection release diagnostics anchored to the unedited control."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter

import numpy as np

from .boundary_candidates import SEARCH_FRAMES
from .phrase_candidates import FRAMES_PER_SECOND

_RADIUS = SEARCH_FRAMES / FRAMES_PER_SECOND + 1e-8
_ONSET_RADIUS = .25 + 1e-8


def _overlaps(spans):
    blocked = set()
    occupied_until = 0.
    for i, span in enumerate(spans):
        if (occupied_until > span["start"]
                or i + 1 < len(spans) and spans[i + 1]["start"] < span["end"]):
            blocked.add(i)
        occupied_until = max(occupied_until, span["end"])
    return blocked


def _pairs(references, original, excluded, *, by_start=False):
    edge, radius = ("start", _ONSET_RADIUS) if by_start else ("end", _RADIUS)
    gold = sorted(references, key=lambda x: x[edge]) if by_start else [{"end": t} for t in sorted(references)]
    anchors = [item[edge] for item in gold]
    order = sorted(range(len(original)), key=lambda i: original[i][edge])
    times = [original[i][edge] for i in order]
    blocked = _overlaps(original)
    conflicts = _overlaps(gold) if by_start else set()
    for j, t in enumerate(anchors):
        lo = bisect_left(times, t - radius)
        hi = bisect_right(times, t + radius)
        if lo == hi:
            excluded["missing"] += 1
        elif hi - lo != 1:
            excluded["ambiguous_prediction"] += 1
        elif bisect_right(anchors, times[lo] + radius) - bisect_left(anchors, times[lo] - radius) != 1:
            excluded["ambiguous_reference"] += 1
        elif order[lo] in blocked or j in conflicts:
            excluded["overlap"] += 1
        elif by_start and (original[order[lo]]["end"] <= t or times[lo] >= gold[j]["end"]):
            excluded["disjoint"] += 1
        else:
            yield order[lo], gold[j]["end"]


def _summary(errors, original):
    delta = np.round(np.asarray(errors) * 1000, 3)
    baseline = np.round(np.asarray(original) * 1000, 3)
    absolute = np.abs(delta)
    return {"within_100ms": int((absolute <= 100).sum()), "within_250ms": int((absolute <= 250).sum()),
            "early": int((delta < -100).sum()), "late": int((delta > 100).sum()),
            "new_cuts": int(((baseline >= -100) & (delta < -100)).sum()),
            "better": int((absolute < np.abs(baseline)).sum()), "worse": int((absolute > np.abs(baseline)).sum()),
            "median_ms": round(float(np.median(absolute)), 2) if errors else None,
            "p95_ms": round(float(np.quantile(absolute, .95)), 2) if errors else None}


def release_errors(references, predictions, *, by_start=False):
    """Lock each pair to A0. For complete phrases, optionally anchor by onset regardless of release error."""
    excluded = Counter()
    errors = {arm: [] for arm in next(iter(predictions.values()), {})}
    total = 0
    for key, observed in references.items():
        spans = predictions[key]
        anchors = observed["phrases" if by_start else "end"]
        total += len(anchors)
        for i, t in _pairs(anchors, spans["A0"], excluded, by_start=by_start):
            for arm, values in errors.items():
                values.append(spans[arm][i]["end"] - t)
    original = errors.get("A0", [])
    return {"used_for_selection": False, "references": total, "paired": len(original), "excluded": dict(excluded),
            "arms": {k: _summary(v, original) for k, v in errors.items()}}
