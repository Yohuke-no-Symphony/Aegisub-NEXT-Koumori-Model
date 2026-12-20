"""Restore supported voice inside an I5 gap or a D2 release, without changing subtitle layout."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .boundary_ranking import LOG_ODDS
from .internal_context import project
from .internal_decode import split_parent
from .internal_logistic import fit_logistic
from .internal_review import split_track
from .internal_short import verified_examples
from .phrase_candidates import FRAMES_PER_SECOND as FPS

RADII = (3, 10)
REGULARIZATION = .005


def _union(options):
    merged = []
    for a, b in options:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _frame_labels(examples):
    labels = {}
    for (_, pause, _, alternatives, span), _ in examples:
        for a, b in ([span] if pause else _union(alternatives)):
            margin = min(3, (b - a) // 4)
            for t in range(a + margin, b - margin, 2):
                previous = labels.get(t, int(pause))
                labels[t] = previous if previous == int(pause) else -1
    return {t: y for t, y in labels.items() if y >= 0}


def _features(raw, curve, frames):
    if (curve.shape != (len(raw),) or frames.min() < RADII[-1] or frames.max() + RADII[-1] >= len(raw)):
        raise ValueError("Missing context for voice protection.")
    bands = raw[frames, :80].reshape(-1, 10, 8).mean(2)
    current = np.column_stack((bands, raw[frames, 80:], curve[frames]))
    features = [current]

    def side(index):
        mel = raw[index, :80].reshape(len(index), index.shape[1], 10, 8).mean((1, 3))
        return np.column_stack((mel, raw[index, 80:].mean(1), curve[index].mean(1)))

    for radius in RADII:
        past = side(frames[:, None] + np.arange(-radius, 0))
        future = side(frames[:, None] + np.arange(1, radius + 1))
        features.extend((current - (past + future) / 2, np.abs(past - future)))
    return np.column_stack(features)


def fit_voice(outputs, frontend, windows, supplement, context):
    """Learn pause versus voice from the interiors of checked observations, excluding the source projection."""
    features, labels, groups = [], [], []
    for row, raw, examples in verified_examples(outputs, frontend, windows, supplement):
        known = _frame_labels(examples)
        frames = np.asarray(sorted(known))
        if not len(frames):
            continue
        group = row["source_group_id"]
        curve = project(row, context.excluding(group))
        features.append(_features(raw, curve, frames))
        labels.extend(known[t] for t in frames)
        groups.extend([group] * len(frames))
    summary = {"frames": len(labels), "source_groups": len(set(groups)), "pause": sum(labels),
               "voice": len(labels) - sum(labels)}
    return fit_logistic(features, labels, groups, summary, regularization=REGULARIZATION, restore_prior=False)


def _pause(logits, first, last):
    """Find the most supported contiguous pause. Charge for restoring any originally removed frame."""
    scores = logits[first:last] + LOG_ODDS
    if not len(scores) or not np.isfinite(scores).all():
        raise ValueError("Missing frame scores.")
    if scores.max() <= 0.:
        return last, last
    prefix = np.r_[0., scores.cumsum()]
    gain = prefix - np.minimum.accumulate(prefix)
    stop = int(gain.argmax())
    start = int(prefix[:stop].argmin())
    return first + start, first + stop


def preserve_voice(model, values, raw, curve, base, cuts, releases):
    """Only restore frames previously removed by the validated I5 and D2 combination."""
    original = split_track(base, values, cuts, releases)
    used = np.zeros(len(values), bool)
    counts = np.zeros(len(base), dtype=int)
    for i, a, b, _ in cuts:
        used[a:b] = True
        counts[i] += 1
    tails = [original[i + n]["end"] for i, n in enumerate(counts.cumsum())]
    for parent, stop in zip(base, tails, strict=True):
        used[round(stop * FPS):round(parent["end"] * FPS)] = True
    frames = np.flatnonzero(used)
    trace = {"pause": [], "release": []}
    if not len(frames):
        return original, trace
    scores = model.scores(_features(raw, curve, frames))
    if scores.shape != frames.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid voice protection scores.")
    logits = np.full(len(values), np.nan)
    logits[frames] = scores
    kept = defaultdict(list)
    for i, a, b, score in cuts:
        start, stop = _pause(logits, a, b)
        if (start, stop) != (a, b):
            trace["pause"].append([i, a, b, start, stop])
        if start < stop:
            kept[i].append((start, stop, score))
    output = []
    for i, (parent, end) in enumerate(zip(base, tails, strict=True)):
        spans = split_parent(parent, values, kept[i])
        early, last = round(end * FPS), round(parent["end"] * FPS)
        if early < last:
            restored, _ = _pause(logits, early, last)
            if restored > early:
                trace["release"].append([i, early, last, restored])
                end = min(parent["end"], restored / FPS)
        spans[-1]["end"] = end
        output.extend(spans)
    return output, trace
