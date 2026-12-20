"""Learn which isolated acoustic breaks warrant a new subtitle using only verified training layouts."""

from __future__ import annotations

from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.ndimage import maximum_filter1d

from .boundary_decode import select_breaks
from .boundary_ranking import LOG_ODDS, THRESHOLD
from .decoder import decode
from .domains import known_intervals
from .internal_features import STRIDE
from .internal_logistic import fit_logistic
from .pair_pauses import CONTEXT, MAX_GAP
from .pair_samples import training_evidence
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS, MINIMUM_SIDE, SHORT_REPLY
from .phrase_supervision import _Intervals
from .prediction_outputs import validate_prediction_outputs
from .repair_decode import _bounds, _competition

REVIEW_THRESHOLD = .70
REVIEW_LOG_ODDS = float(np.log(REVIEW_THRESHOLD / (1. - REVIEW_THRESHOLD)))


def _channels(values):
    integral = np.pad(values[:, :, 0].cumsum(axis=0, dtype=np.float64), ((1, 0), (0, 0)))
    peaks = maximum_filter1d(values[:, :, 1:], 2 * STRIDE + 1, axis=0)
    return integral, peaks


def _features(channels, bounds, points):
    first, last, slot = bounds
    a, b = np.asarray(points).T
    sums, peaks = channels

    def mean(i, j):
        return (sums[j, slot] - sums[i, slot]) / (j - i)

    left, right = a - first, last - b
    off, on = peaks[a, slot, 1], peaks[b, slot, 0]
    gap = mean(a, b)
    return np.column_stack((np.log1p(left / FPS), np.log1p(right / FPS), np.minimum(left, right) / (last - first),
                            (b - a) / FPS, gap, mean(a - CONTEXT, a) - gap, mean(b, b + CONTEXT) - gap,
                            off, on, np.minimum(off, on), peaks[a, slot, 0], peaks[b, slot, 1]))


def _probes(channels, bounds):
    """Select the strongest frozen-model break at each scale before inspecting any display references."""
    first, last, slot = bounds
    sums, peaks = channels
    for width in (MINIMUM_SIDE, CONTEXT, SHORT_REPLY, SHORT_REPLY + CONTEXT, MAX_GAP):
        starts = np.arange(first + SHORT_REPLY, last - SHORT_REPLY - width + 1, STRIDE)
        if not len(starts):
            break
        stops = starts + width
        strength = peaks[starts, slot, 1] + peaks[stops, slot, 0] - (sums[stops, slot] - sums[starts, slot]) / width
        i = int(strength.argmax())
        yield int(starts[i]), int(stops[i])


def _decision(lines, a, b):
    # The reference gap can be zero when neighboring subtitles touch.
    if any(abs(x["end"] * FPS - a) <= CONTEXT and abs(y["start"] * FPS - b) <= CONTEXT
           and x["start"] * FPS <= a - LOCATION_RADIUS and y["end"] * FPS >= b + LOCATION_RADIUS
           for x, y in pairwise(lines)):
        return 1
    if any(s["start"] * FPS <= a - LOCATION_RADIUS and s["end"] * FPS >= b + LOCATION_RADIUS for s in lines):
        return 0
    return None


def _isolated(values, bounds):
    if any(not (0 <= a < b <= len(values) and 0 <= slot < values.shape[1]) for a, b, slot in bounds):
        raise ValueError("Invalid display parent interval.")
    if any(a[0] > b[0] for a, b in pairwise(bounds)):
        raise ValueError("Expected A0 intervals ordered by onset.")
    other = _competition(values, bounds)
    isolated, previous = [], 0
    for i, (first, last, slot) in enumerate(bounds):
        after = bounds[i + 1][0] if i + 1 < len(bounds) else len(values)
        isolated.append(previous <= first and last <= after and not other[first:last, slot].any())
        previous = max(previous, last)
    return isolated


def _examples(record, values, decoder, excluded=()):
    labels = record.get("annotations", {})
    blocked = [*labels.get("unresolved_blind_ranges", []),
               *(r for r in labels.get("reviews", []) if r["decision"] == "ignore")]
    overlaps = [e["time"] for e in labels.get("boundaries", []) if e["decision"] == "overlap"]
    baseline = decode(values, decoder, record["duration_seconds"])
    bounds = _bounds(baseline)
    isolated = _isolated(values, bounds)
    channels = _channels(values)
    references = _Intervals(known_intervals(record, record["segments"]))
    for s, edges, allowed in zip(baseline, bounds, isolated, strict=True):
        first, last, _ = edges
        if (last - first < 2 * SHORT_REPLY + MINIMUM_SIDE or not allowed
                or any(first < b and a < last for a, b in excluded)
                or not known_intervals(record, [s]) or any(s["start"] <= t <= s["end"] for t in overlaps)
                or any(r["start"] < s["end"] and s["start"] < r["end"] for r in blocked)):
            continue
        lines = references.overlapping(s["start"], s["end"])
        if not lines or any(x["end"] > y["start"] for x, y in pairwise(lines)):
            continue
        examples = [(p, y) for p in _probes(channels, edges) if (y := _decision(lines, *p)) is not None]
        if examples:
            points, targets = zip(*examples, strict=True)
            yield _features(channels, edges, points), targets


def fit_display(outputs, decoder, *, windows=()):
    """Fit a CPU logistic classifier from the checked train split with equal total weight per class."""
    if decoder["frameSeconds"] != .01:
        raise ValueError("Display policy requires the 10 ms output grid.")
    seen, used = set(), set()
    exclusions = {k: v.shared_audio for k, v in training_evidence(windows).items() if v.shared_audio}
    features, groups, labels = [], [], []
    for row, values in outputs:
        validate_prediction_outputs([(row, values)], "train")
        key = row["id"]
        if (key in seen or not row.get("source_group_id") or row["frame_count"] != len(values)
                or abs(row["duration_seconds"] * FPS - len(values)) > 1.01
                or any(s.get("label_quality") != "checked_gold" for s in row["segments"])):
            raise ValueError("Display policy requires distinct checked training recordings.")
        seen.add(key)
        for observations, targets in _examples(row, values, decoder, exclusions.get(key, ())):
            used.add(key)
            features.append(observations)
            groups.extend([row["source_group_id"]] * len(targets))
            labels.extend(targets)
    if set(exclusions) - seen or not any(labels) or all(labels):
        raise ValueError("Need both verified subtitle breaks and continuous display lines.")

    breaks = sum(labels)
    continuations = len(labels) - breaks
    summary = {"recordings": len(used), "source_groups": len(set(groups)), "parents": len(features),
               "breaks": breaks, "continuations": continuations, "threshold": THRESHOLD,
               "review_threshold": REVIEW_THRESHOLD}
    return fit_logistic(features, labels, groups, summary, regularization=.01, restore_prior=True)


def predict_display(model, values, base, cuts):
    """Select only from supplied acoustic cuts. Never change a timestamp, slot or acoustic score."""
    return display_tiers(model, values, base, cuts)[0]


def display_tiers(model, values, base, cuts):
    """Keep conservative decisions fixed while identifying compatible alternatives for review."""
    if not cuts:
        return [], []
    if (values.ndim != 3 or values.shape[2] != 3 or not np.isfinite(values).all()
            or np.any(values < 0.) or np.any(values > 1.)):
        raise ValueError("Invalid display probabilities.")
    bounds = _bounds(base)
    isolated = _isolated(values, bounds)
    channels = _channels(values)
    groups = defaultdict(dict)
    for cut in cuts:
        i, a, b, score = cut
        if (any(type(x) is not int for x in (i, a, b)) or not 0 <= i < len(bounds)
                or not MINIMUM_SIDE <= b - a <= MAX_GAP or not np.isfinite(score)
                or (a, b) in groups[i]):
            raise ValueError("Invalid display candidate.")
        first, last, _ = bounds[i]
        if not 0 <= first < a < b < last <= len(values):
            raise ValueError("Display candidate outside original interval.")
        groups[i][a, b] = cut
    accepted, suggested = set(), set()
    for i, group in groups.items():
        first, last, _ = bounds[i]
        if not isolated[i]:
            continue
        points = [(a, b) for a, b in group if min(a - first, last - b) >= SHORT_REPLY]
        if not points:
            continue
        scores = model.scores(_features(channels, bounds[i], points))
        if scores.shape != (len(points),) or not np.isfinite(scores).all():
            raise ValueError("Invalid subtitle break scores.")
        options = [(a, b, s - LOG_ODDS) for (a, b), s in zip(points, scores, strict=True)]
        fixed = select_breaks(options, SHORT_REPLY)
        accepted.update((i, a, b) for a, b, _ in fixed)
        alternatives = [(a, b, s - REVIEW_LOG_ODDS) for (a, b), s in zip(points, scores, strict=True)
                        if all(b + SHORT_REPLY <= x or a >= y + SHORT_REPLY for x, y, _ in fixed)]
        suggested.update((i, a, b) for a, b, _ in select_breaks(alternatives, SHORT_REPLY))
    return ([cut for cut in cuts if tuple(cut[:3]) in accepted],
            [cut for cut in cuts if tuple(cut[:3]) in suggested])
