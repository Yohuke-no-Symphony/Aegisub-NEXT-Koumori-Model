"""Directional vocal transitions on the original 10 ms grid. Subtitle display edges are never targets."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import torch

from .boundary_samples import (
    _listening_samples,
    _protect_reviewed,
    _reviewed,
    edit_mask,
    validate_features,
)
from .domains import domain_at, domain_regions
from .frontend import normalize
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .prediction_outputs import validate_prediction_outputs

SCALES = (5, 16, 50)
BANDS = 20
FEATURES = (BANDS + 1) * 2 * len(SCALES)
RADIUS = 5


@dataclass(frozen=True)
class VocalEvents:
    features: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    summary: dict


def directional_features(raw, frames, frontend):
    """Compare past and future Mel energy at three scales, sharing weights by reversing direction."""
    radius = SCALES[-1]
    lo = max(0, int(frames.min()) - radius)
    hi = min(len(raw), int(frames.max()) + radius)
    x = normalize(raw[lo:hi], frontend)
    band = x[:, :80].reshape(-1, BANDS, 80 // BANDS).mean(2)
    values = np.column_stack((band, x[:, 80]))
    integral = np.vstack((np.zeros((1, BANDS + 1)), np.cumsum(values, axis=0, dtype=np.float64)))
    t = frames - lo
    features = []
    for width in SCALES:
        a, b = np.maximum(0, t - width), np.minimum(len(values), t + width)
        before = (integral[t] - integral[a]) / np.maximum(1, t - a)[:, None]
        after = (integral[b] - integral[t]) / np.maximum(1, b - t)[:, None]
        difference = after - before
        # The common level retains the distinction between a note and a silent gap.
        level = (before + after) / 2
        features.extend((np.stack((difference, -difference), axis=1), np.stack((level, level), axis=1)))
    return np.clip(np.concatenate(features, axis=2), -5., 5.).astype(np.float32)


def _windows(raw, frames, frontend):
    positions = np.asarray(frames)[:, None] + np.arange(-RADIUS, RADIUS + 1)
    points, inverse = np.unique(positions.ravel(), return_inverse=True)
    offsets = np.searchsorted(points, np.arange(0, len(raw) + 8192, 8192))
    blocks = [directional_features(raw, points[i:j], frontend)
              for i, j in pairwise(offsets) if j > i]
    return np.concatenate(blocks)[inverse].reshape(len(frames), -1, 2, FEATURES)


def _examples(row, values, evidence, counts):
    labels = row.get("annotations", {})
    n, slots, _ = values.shape
    reviewed = _reviewed(labels, n, slots)
    spans, masks, edges = reviewed
    editable = edit_mask(values)
    _protect_reviewed(labels, reviewed, editable, counts)
    blocked = np.zeros(n, bool)
    for r in labels.get("unresolved_blind_ranges", []):
        blocked[round(r["start"] * FPS):round(r["end"] * FPS)] = True
    for m in labels.get("boundaries", []):
        t = round(m["time"] * FPS)
        blocked[max(0, t - 10):t + 11] = True
    for t, slot, side in edges:
        if RADIUS <= t < n - RADIUS and editable[t, slot] and not blocked[t]:
            yield t, side - 1, True, "manual"
    # Weak supervision must never replace a human decision or infer silence from missing labels.
    conflicts = blocked.copy()
    for a, b in masks:
        blocked[a:b] = True
    for s in _listening_samples(row, evidence, values, editable, reviewed, counts):
        if RADIUS <= s.frame < n - RADIUS and not blocked[s.begin:s.end].any():
            yield s.frame, int(s.kind == "listening_end"), True, "listening"

    manual = [(a, b, slot, "manual") for a, b, slot in spans]
    weak = [(round(s["start"] * FPS), round(s["end"] * FPS), None, "listening")
            for s in evidence.get("phrases", [])]
    manual_edges = {t for t, _, _ in edges}
    weak_edges = {round(s * FPS) for side in ("start", "end") for s in evidence.get(side, [])}
    for a, b, owner, source in manual + weak:
        if b - a < 60 or a < 0 or b > n or conflicts[a:b].any():
            continue
        interior = slice(a + 20, b - 20)
        if source == "listening":
            if (blocked[a:b].any() or any(a < stop and start < b for start, stop, _ in spans)
                    or any(a + 10 < t < b - 10 for t in manual_edges | weak_edges)):
                continue
        elif any(a + 10 < t < b - 10 for t in manual_edges):
            continue
        activity = values[interior, :, 0] >= .5
        active = np.flatnonzero(activity.any(0))
        if (len(active) != 1 or owner is not None and owner != active[0]
                or activity[:, active[0]].mean() < .5 or not editable[interior, active[0]].all()):
            continue
        # Train on the interior of a single agreed phrase, including its strongest apparent accent.
        for first in range(a + 25, b - 24, 80):
            last = min(first + 80, b - 24)
            for side in (0, 1):
                peaks = values[first:last, active[0], side + 1]
                t = first + int(peaks.argmax()) if peaks.max() > .1 else (first + last) // 2
                yield t, side, False, source


def prepare_events(outputs, frontend, listening):
    """Build source-balanced positive and continuity bags from verified training sources only."""
    features, targets, groups, domains, reliability = [], [], [], [], []
    counts, seen = Counter(), set()
    for row, values in outputs:
        validate_prediction_outputs([(row, values)], "train")
        key = row["id"]
        if (key in seen or len(values) != row["frame_count"]
                or any(s["label_quality"] != "checked_gold" for s in row["segments"])):
            raise ValueError("Expected distinct checked training recordings.")
        seen.add(key)
        evidence = listening.get(key, {})
        if not evidence and not any(row.get("annotations", {}).get(k) for k in ("edges", "acoustic")):
            continue
        raw = np.load(row["features_path"], mmap_mode="r", allow_pickle=False)
        validate_features(raw, values, frontend)
        events = sorted(set(_examples(row, values, evidence, counts)))
        if not events:
            continue
        regions = domain_regions(row)
        windows = _windows(raw, [e[0] for e in events], frontend)
        for sample, (t, side, positive, source) in zip(windows, events, strict=True):
            features.append(sample[:, side])
            targets.append(float(positive))
            groups.append(row["source_group_id"])
            domains.append(domain_at(regions, t / FPS))
            reliability.append(1. if source == "manual" else .4)
            if positive:
                counts[source + ("_end" if side else "_start")] += 1
            else:
                counts["continuity"] += 1
    if set(listening) - seen:
        raise ValueError("Listening evidence outside the training split.")
    if not any(targets) or not counts["continuity"]:
        raise ValueError("Require vocal edge evidence and continuity examples inside phrases.")
    volumes = Counter(zip(groups, domains, targets, strict=True))
    weights = np.array([w / volumes[k] ** .5 for k, w in zip(zip(groups, domains, targets, strict=True),
                                                             reliability, strict=True)], np.float32)
    classes = np.array(targets, np.float32)
    for cls in (0., 1.):
        weights[classes == cls] /= weights[classes == cls].sum()
    stats = {k: counts[k] for k in ("manual_start", "manual_end", "listening_start", "listening_end",
                                    "continuity", "listening_skipped")}
    stats.update(windows=len(features), source_groups=len(set(groups)), domains=dict(Counter(domains)),
                 weak_only=not (counts["manual_start"] and counts["manual_end"]))
    if not listening:
        for key in ("listening_start", "listening_end", "listening_skipped"):
            del stats[key]
    return VocalEvents(torch.from_numpy(np.stack(features)), torch.from_numpy(classes),
                       torch.from_numpy(weights / weights.mean()), stats)
