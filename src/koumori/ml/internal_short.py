"""Verify the shortest grid proposals against continuous voice in the same recording."""

from __future__ import annotations

import math
from collections import Counter
from itertools import chain

import numpy as np
import torch

from .boundary_ranking import LOG_ODDS
from .boundary_samples import validate_features
from .domains import domain_at, domain_regions
from .internal_features import STRIDE, describe_grid
from .internal_listening import additional_evidence
from .internal_training import InternalData, _samples
from .pair_pauses import BANDS, CONTEXT
from .pair_samples import Evidence, review_masks, training_evidence
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE
from .prediction_outputs import validate_prediction_outputs

ARMS = ("I7", "I8", "I9")
SUPPLEMENT_ARMS = ("I10", "I11", "I12")


def short_features(raw, points):
    """Measure changes within the center and on both sides at a fixed width for both classes."""
    if any(b - a != MINIMUM_SIDE for a, b in points):
        raise ValueError("Expected minimum-width candidates.")
    base = describe_grid(raw, points)
    a = np.asarray([i for i, _ in points], np.int64)
    frames = a[:, None] + np.arange(-STRIDE, MINIMUM_SIDE + STRIDE)
    mel = raw[frames, :80].reshape(len(points), 5, STRIDE, BANDS, 80 // BANDS).mean((2, 4))
    before, left, middle, right, after = mel.transpose(1, 0, 2)
    return np.column_stack((base, left - middle, right - middle, before - left, after - right))


def _fixed_examples(row, values, raw, evidence):
    pauses, voices = [], {}
    for (a, b), positive, source, options in _samples(row, values, raw, evidence):
        if positive:
            pauses.append((a, b, source))
        else:
            points = tuple(t for t in options if t[1] - t[0] == MINIMUM_SIDE)
            if points:
                voices.setdefault((points, source), points[0])
                if b - a == MINIMUM_SIDE:
                    voices[points, source] = (a, b)
    for (points, source), anchor in voices.items():
        yield anchor, False, source, points, None
    for a, b, source in pauses:
        first = (a + b - MINIMUM_SIDE) // 2
        neighbors = [anchor for (points, _), anchor in voices.items()
                     if 0 <= a - points[-1][1] <= 2 * CONTEXT or 0 <= points[0][0] - b <= 2 * CONTEXT]
        yield (first, first + MINIMUM_SIDE), True, source, neighbors, (a, b)


def _examples_with_supplement(row, values, raw, original, additional):
    for example in _fixed_examples(row, values, raw, original):
        yield example, False
    if additional is None:
        return
    observations = Evidence(additional.pauses, additional.phrases, original.shared_audio)
    reserved = review_masks(row, values, observations)[3]
    for example in _fixed_examples(row, values, raw, observations):
        (a, b), positive, source, _, span = example
        if source != "listening":
            continue
        if positive and span[1] - span[0] < MINIMUM_SIDE:
            lo, hi = a - CONTEXT - 2, b + CONTEXT
            if lo < 0 or hi > len(values) or reserved[lo:hi].any():
                continue
            if (values[lo:hi, :, 0] >= .5).any(0).sum() != 1:
                continue
        yield example, True


def verified_examples(outputs, frontend, windows, supplement):
    """Keep pause verification and frame-level training on identical checked observations."""
    evidence = training_evidence(windows)
    additions = additional_evidence(supplement)
    seen = set()
    for row, values in outputs:
        validate_prediction_outputs([(row, values)], "train")
        key = row["id"]
        if (key in seen or len(values) != row["frame_count"]
                or any(s["label_quality"] != "checked_gold" for s in row["segments"])):
            raise ValueError("Expected distinct checked training recordings.")
        seen.add(key)
        if key not in evidence and key not in additions and not row.get("annotations", {}).get("acoustic"):
            continue
        raw = np.load(row["features_path"], mmap_mode="r", allow_pickle=False)
        validate_features(raw, values, frontend)
        yield row, raw, _examples_with_supplement(row, values, raw, evidence.get(key, Evidence()), additions.get(key))
    if (set(evidence) | set(additions)) - seen:
        raise ValueError("Unknown training evidence.")


def prepare_short(outputs, frontend, windows, *, context=None, supplement=()):
    """Center a fixed aperture on verified gaps and mine the same aperture inside verified voices."""
    counts = Counter()
    x, y, reliability, buckets, bags = [], [], [], [], []
    offset = 0
    for row, raw, examples in verified_examples(outputs, frontend, windows, supplement):
        regions = domain_regions(row)
        lookup, pauses = {}, []
        for (point, positive, source, alternatives, span), added in examples:
            indices = [lookup.setdefault(t, offset + len(lookup)) for t in chain([point], alternatives)]
            bags.append(torch.tensor(indices, dtype=torch.long))
            y.append(float(positive))
            domain = domain_at(regions, sum(point) / (2 * FPS))
            buckets.append((row["source_group_id"], domain, positive))
            reliability.append(1. if source == "manual" else .4)
            counts[source + ("_pauses" if positive else "_continuity")] += 1
            if added:
                counts["added_pauses" if positive else "added_continuity"] += 1
            if positive:
                if not added:
                    pauses.append(span)
                width = span[1] - span[0]
                counts["under_minimum"] += int(width < MINIMUM_SIDE)
                reliability[-1] *= min(1., CONTEXT / width)
                counts["short_pauses"] += int(width <= CONTEXT)
                counts["ranked_pauses"] += int(bool(alternatives))
        if lookup:
            points = list(lookup)
            x.append(short_features(raw, points))
            if context is not None:
                context.collect(row, points, pauses)
            offset += len(points)
    if not any(y) or all(y) or not counts["ranked_pauses"]:
        raise ValueError("Require training-only interruptions with neighboring verified voice.")
    volumes = Counter(buckets)
    weights = np.array([w / math.sqrt(volumes[k]) for w, k in zip(reliability, buckets, strict=True)], np.float32)
    labels = np.asarray(y, np.float32)
    for label in (0., 1.):
        weights[labels == label] /= weights[labels == label].sum()
    groups = tuple(t[0] for t in buckets)
    summary = {k: counts[k] for k in ("manual_pauses", "manual_continuity", "listening_pauses",
                                      "listening_continuity", "short_pauses", "ranked_pauses")}
    summary.update(source_groups=len(set(groups)), candidates=offset, continuity=y.count(0.),
                   weak_only=not (counts["manual_pauses"] and counts["manual_continuity"]))
    if supplement:
        summary.update({k: counts[k] for k in ("added_pauses", "added_continuity", "under_minimum")})
    return InternalData(torch.from_numpy(np.concatenate(x)), torch.from_numpy(labels),
                        torch.from_numpy(weights / weights.mean()), groups, tuple(bags), summary)


def review_short(cuts, scores, *, supplemented=False):
    """Defer only weak minimum-width proposals. Preserve the remaining timestamps and original scores."""
    short = [i for i, (_, a, b, _) in enumerate(cuts) if b - a == MINIMUM_SIDE]
    if scores.shape != (len(short), len(ARMS)) or not np.isfinite(scores).all():
        raise ValueError("Invalid short pause scores.")
    results = {}
    labels = SUPPLEMENT_ARMS if supplemented else ARMS
    for name, column in zip(labels, scores.T, strict=True):
        deferred = {i for i, score in zip(short, column, strict=True) if score <= LOG_ODDS}
        results[name] = [row for i, row in enumerate(cuts) if i not in deferred]
    if supplemented:
        rejected = {i for i, logits in zip(short, scores, strict=True) if np.all(logits < -LOG_ODDS)}
        results["guarded"] = [row for i, row in enumerate(cuts) if i not in rejected]
    return results
