"""Learn from two-sided interruptions and the interiors of continuous phrases on training sources only."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from math import ceil, floor

import numpy as np
import torch

from .boundary_listening import agreement
from .boundary_samples import _reviewed, validate_features
from .domains import domain_at, domain_regions
from .pair_pauses import BANDS, CONTEXT, MAX_GAP, describe
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE
from .prediction_outputs import validate_prediction_outputs


@dataclass
class Evidence:
    pauses: list[tuple[int, int]] = field(default_factory=list)
    phrases: list[tuple[int, int]] = field(default_factory=list)
    shared_audio: list[tuple[int, int]] = field(default_factory=list)


@dataclass(frozen=True)
class PauseData:
    features: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    groups: tuple[str, ...]
    summary: dict


def _adjacent(reading, a, b):
    ordered = sorted(reading, key=lambda x: x[0] if x[0] is not None else -1.)
    return any(x is not None and y is not None and x < y and abs(x - a) <= .051 and abs(y - b) <= .051
               for (_, x), (y, _) in pairwise(ordered))


def training_evidence(windows):
    """Both listeners must have paired the same adjacent voices in the same clip."""
    records = defaultdict(Evidence)
    for window in windows:
        if window["split"] != "train":
            continue
        if window.get("reason") == "possible_shared_audio":
            if not window.get("exclude_training"):
                raise ValueError("Shared audio must be excluded from pause training.")
            start = window["origin"]
            records[window["recording_id"]].shared_audio.append(
                (floor(start * FPS), ceil((start + window["duration"]) * FPS)))
            continue
        if window.get("exclude_training") or any(window.get("flags", [])):
            continue
        evidence = records[window["recording_id"]]
        origin = window["origin"]
        known = agreement(window)
        evidence.phrases.extend((round(s["start"] * FPS), round(s["end"] * FPS)) for s in known["phrases"])
        for a in known["end"]:
            for b in known["start"]:
                if (MINIMUM_SIDE <= round(b * FPS) - round(a * FPS) <= MAX_GAP
                        and all(_adjacent(r, a - origin, b - origin) for r in window["readings"])):
                    evidence.pauses.append((round(a * FPS), round(b * FPS)))
    return dict(records)


def _interiors(a, b, raw):
    # Mine an accent with a strong two-sided energy dip at every usable scale in an agreed continuous phrase.
    if b - a < 2 * CONTEXT + MINIMUM_SIDE:
        return
    levels = raw[a:b, :80].reshape(-1, BANDS, 80 // BANDS).mean(2)
    sums = np.vstack((np.zeros((1, BANDS)), levels.cumsum(0, dtype=np.float64)))
    for width in (MINIMUM_SIDE, CONTEXT, 2 * CONTEXT, 3 * CONTEXT, MAX_GAP):
        if b - a < 2 * CONTEXT + width:
            break
        start = np.arange(CONTEXT, b - a - CONTEXT - width + 1)
        end = start + width
        left = (sums[start] - sums[start - CONTEXT]) / CONTEXT
        right = (sums[end + CONTEXT] - sums[end]) / CONTEXT
        dip = np.minimum(left, right) - (sums[end] - sums[start]) / width
        best = int(start[np.maximum(0., dip).mean(1).argmax()])
        yield a + best, a + best + width


def review_masks(row, values, evidence):
    """Block unknown or disputed intervals and reserve human decisions against weak supervision."""
    size, slots, _ = values.shape
    labels = row.get("annotations", {})
    spans, masks, edges = _reviewed(labels, size, slots)
    blocked = np.zeros(size, bool)
    for first, last in evidence.shared_audio:
        blocked[first:last] = True
    for r in labels.get("unresolved_blind_ranges", []):
        blocked[round(r["start"] * FPS):round(r["end"] * FPS)] = True
    for review in labels.get("reviews", []):
        if review["decision"] == "ignore":
            blocked[round(review["start"] * FPS):round(review["end"] * FPS)] = True
    for m in labels.get("boundaries", []):
        t = round(m["time"] * FPS)
        blocked[max(0, t - 10):t + 11] = True
    reserved = blocked.copy()
    for a, b in masks:
        reserved[a:b] = True
    for a, b, _ in spans:
        reserved[a:b] = True
    for t, _, _ in edges:
        reserved[max(0, t - CONTEXT):t + CONTEXT + 1] = True
    return spans, edges, blocked, reserved


def checked_intervals(row, values, evidence, raw, *, interiors=_interiors):
    """Keep the original span for mining alternative gaps inside the same verified continuous voice."""
    size = len(values)
    spans, edges, blocked, reserved = review_masks(row, values, evidence)

    def eligible(a, b, owner):
        lo, hi = a - CONTEXT, b + CONTEXT
        if lo < 0 or hi > size or (reserved if owner is None else blocked)[lo:hi].any():
            return False
        active = values[lo:hi, :, 0] >= .5
        voices = np.flatnonzero(active.any(0))
        if len(voices) != 1 or owner is not None and owner != voices[0]:
            return False
        return min(active[:CONTEXT, voices[0]].mean(), active[-CONTEXT:, voices[0]].mean()) >= .5

    positives = [(a, b, None) for a, b in evidence.pauses]
    for (_, a, first), (b, _, second) in pairwise(sorted(spans)):
        if first == second and MINIMUM_SIDE <= b - a <= MAX_GAP:
            positives.append((a, b, first))
    phrases = [*spans, *((a, b, None) for a, b in evidence.phrases)]
    for a, b, owner in positives:
        if not eligible(a, b, owner):
            continue
        if any(start < b and end > a and (owner is None or slot is not None) for start, end, slot in phrases):
            continue
        yield a, b, True, "manual" if owner is not None else "listening", a, b
    for first, last, owner in phrases:
        if (first < 0 or last > size or (reserved if owner is None else blocked)[first:last].any()
                or any(first < b and a < last and (owner is None or other is not None) for a, b, other in positives)
                or any(first < b and a < last and slot != owner for a, b, slot in spans)
                or any(first < t < last for t, _, _ in edges)):
            continue
        disputed = [(x, y) for x, y in evidence.pauses if first < x and y < last]
        for a, b in interiors(first, last, raw):
            if any(a - CONTEXT < y and b + CONTEXT > x for x, y in disputed):
                continue
            if eligible(a, b, owner):
                yield a, b, False, "manual" if owner is not None else "listening", first, last


def _examples(row, values, evidence, raw):
    for a, b, positive, source, _, _ in checked_intervals(row, values, evidence, raw):
        yield a, b, positive, source


def prepare_pairs(outputs, frontend, evidence):
    """Balance by source group and domain. Never infer a pause from display times or missing annotations."""
    features, targets, groups, domains, reliability = [], [], [], [], []
    seen, counts = set(), Counter()
    for row, values in outputs:
        validate_prediction_outputs([(row, values)], "train")
        key = row["id"]
        if (key in seen or len(values) != row["frame_count"]
                or any(s["label_quality"] != "checked_gold" for s in row["segments"])):
            raise ValueError("Expected distinct checked training recordings.")
        seen.add(key)
        if key not in evidence and not row.get("annotations", {}).get("acoustic"):
            continue
        raw = np.load(row["features_path"], mmap_mode="r", allow_pickle=False)
        validate_features(raw, values, frontend)
        samples = sorted(set(_examples(row, values, evidence.get(key, Evidence()), raw)))
        regions = domain_regions(row)
        features.extend(describe(raw, [(a, b) for a, b, _, _ in samples]))
        for a, b, positive, source in samples:
            targets.append(float(positive))
            groups.append(row["source_group_id"])
            domains.append(domain_at(regions, (a + b) / (2 * FPS)))
            reliability.append(1. if source == "manual" else .4)
            counts[source + ("_pauses" if positive else "_continuity")] += 1
    if set(evidence) - seen:
        raise ValueError("Pause evidence outside the training split.")
    if not any(targets) or all(targets):
        raise ValueError("Require evidence of both pauses and continuous voice.")
    buckets = list(zip(groups, domains, targets, strict=True))
    volumes = Counter(buckets)
    weights = np.array([w / volumes[k] ** .5 for k, w in zip(buckets, reliability, strict=True)], np.float32)
    labels = np.array(targets, np.float32)
    for value in (0., 1.):
        weights[labels == value] /= weights[labels == value].sum()
    summary = {k: counts[k] for k in ("manual_pauses", "manual_continuity", "listening_pauses", "listening_continuity")}
    summary.update(source_groups=len(set(groups)), domains=dict(Counter(domains)),
                   continuity=counts["manual_continuity"] + counts["listening_continuity"],
                   weak_only=not (counts["manual_pauses"] and counts["manual_continuity"]))
    return PauseData(torch.from_numpy(np.stack(features)), torch.from_numpy(labels),
                     torch.from_numpy(weights / weights.mean()), tuple(groups), summary)
