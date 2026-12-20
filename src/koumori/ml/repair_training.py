"""Compare verified vocal transitions with plausible local alternatives, using training audio only."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from .boundary_candidates import SEARCH_FRAMES, acoustic_evidence
from .boundary_samples import validate_features
from .decoder import decode
from .domains import domain_at, domain_regions
from .pair_samples import Evidence, _examples, review_masks
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE
from .prediction_outputs import validate_prediction_outputs
from .vocal_model import VocalDetector
from .vocal_samples import RADIUS, SCALES, _windows


@dataclass(frozen=True)
class RepairData:
    features: torch.Tensor
    weights: torch.Tensor
    summary: dict


def _contrasts(row, values, evidence, raw, decoder):
    spans, edges, blocked, reserved = review_masks(row, values, evidence)
    pauses = [(a, b, source) for a, b, positive, source in _examples(row, values, evidence, raw) if positive]
    baseline = decode(values, decoder, row["duration_seconds"])
    context = SCALES[-1] + RADIUS

    def rival(a, b, side, target, source, kind):
        # A peak competes only within the same annotated phrase or the same pause.
        left = max(a + MINIMUM_SIDE, target - SEARCH_FRAMES)
        right = min(b - MINIMUM_SIDE, target + SEARCH_FRAMES)
        if left > right or not RADIUS <= target < len(values) - RADIUS:
            return
        response = acoustic_evidence(raw[a:b])[left - a:right - a + 1, side]
        other = left + int(response.argmax())
        yield target, other, side, source, kind

    def excluded(a, b, source):
        lo, hi = max(0, a - context), min(len(values), b + context + 1)
        return blocked[lo:hi].any() or source == "listening" and reserved[a:b].any()

    for a, b, source in pauses:
        if not excluded(a, b, source):
            yield from rival(a, b, 1, a, source, "pause")
            yield from rival(a, b, 0, b, source, "pause")

    phrases = [*spans, *((a, b, None) for a, b in evidence.phrases)]
    for a, b, owner in phrases:
        source = "manual" if owner is not None else "listening"
        if (a < 0 or b > len(values) or b - a < 2 * MINIMUM_SIDE or excluded(a, b, source)
                or any(a < x < y < b for x, y in evidence.pauses)
                or any(a < t < b for t, _, _ in edges)
                or any(a < y and b > x and slot != owner for x, y, slot in spans)):
            continue
        voices = np.flatnonzero((values[a:b, :, 0] >= .5).any(0))
        if len(voices) != 1 or owner is not None and voices[0] != owner:
            continue
        for side, target in enumerate((a, b)):
            if not RADIUS <= target < len(values) - RADIUS:
                continue
            yield from rival(a, b, side, target, source, "phrase")
            # False frozen cuts inside a continuous vocal are harder negatives than random frames.
            for s in baseline:
                t = round(s[("start", "end")[side]] * FPS)
                if s["slot"] == voices[0] and a + MINIMUM_SIDE <= t <= b - MINIMUM_SIDE:
                    yield target, t, side, source, "internal"


def prepare_repair(outputs, frontend, decoder, evidence):
    """Match both directions separately. An unknown region is never a negative example."""
    features, buckets, reliability = [], [], []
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
        samples = {}
        for a, b, side, source, kind in _contrasts(row, values, evidence.get(key, Evidence()), raw, decoder):
            samples.setdefault((a, b, side), (source, kind))
        if not samples:
            continue
        positions = np.asarray(list(samples))
        x = _windows(raw, positions[:, :2].ravel(), frontend)
        x = x[np.arange(len(x)), :, positions[:, 2].repeat(2)]
        features.append(x.reshape(len(samples), 2, *x.shape[1:]))
        regions = domain_regions(row)
        for (t, _, side), (source, kind) in samples.items():
            buckets.append((row["source_group_id"], domain_at(regions, t / FPS), side, kind))
            reliability.append(1. if source == "manual" else .4)
            counts[source + "_" + kind] += 1
    if set(evidence) - seen:
        raise ValueError("Repair evidence outside the training split.")
    if not all(any(b[-1] == kind for b in buckets) for kind in ("pause", "phrase")):
        raise ValueError("Require evidence of both pauses and continuous voice.")
    volumes = Counter(buckets)
    weights = np.array([w / volumes[k] ** .5 for k, w in zip(buckets, reliability, strict=True)], np.float32)
    summary = {k + "_" + t: counts[k + "_" + t] for k in ("manual", "listening")
               for t in ("pause", "phrase", "internal")}
    summary.update(source_groups=len({b[0] for b in buckets}), domains=dict(Counter(b[1] for b in buckets)),
                   weak_only=not (counts["manual_pause"] and counts["manual_phrase"]))
    return RepairData(torch.from_numpy(np.concatenate(features)), torch.from_numpy(weights / weights.mean()), summary)


def fit_repair(data, *, seed, epochs, device):
    """Fit the location margin as well as an absolute edge score for keeping or removing a cut."""
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Invalid repair seed or epoch count.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        detector = VocalDetector().to(device)
    rng = torch.Generator().manual_seed(seed)
    x, weights = data.features.to(device), data.weights.to(device)
    optimizer = torch.optim.AdamW(detector.parameters(), lr=.003, weight_decay=.003)

    def loss(index):
        actual, rival = detector(x[index]).amax(-1).unbind(-1)
        objective = F.softplus(1. + rival - actual) + F.softplus(-actual) + F.softplus(rival)
        return (objective * weights[index]).mean()

    with torch.no_grad():
        initial = float(loss(slice(None)))
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss(batch.to(device)).backward()
            optimizer.step()
    with torch.no_grad():
        final = float(loss(slice(None)))
    if not math.isfinite(initial + final):
        raise ValueError("Nonfinite repair loss.")
    return detector.cpu().eval(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": final,
                                   "weak_only": data.summary["weak_only"]}
