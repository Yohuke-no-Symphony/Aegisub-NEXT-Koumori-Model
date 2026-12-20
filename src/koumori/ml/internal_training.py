"""Source-balanced gap classification, hard negative mining, and two-endpoint ranking."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .boundary_samples import validate_features
from .domains import domain_at, domain_regions
from .internal_features import STRIDE, describe_grid, grid
from .pair_pauses import CONTEXT, MAX_GAP
from .pair_samples import Evidence, checked_intervals, review_masks, training_evidence
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS, MINIMUM_SIDE
from .prediction_outputs import validate_prediction_outputs
from .vocal_model import export_logits

ROUNDS = ("classification", "hard_negatives", "localization")


@dataclass(frozen=True)
class InternalData:
    features: torch.Tensor
    labels: torch.Tensor
    weights: torch.Tensor
    groups: tuple[str, ...]
    bags: tuple[torch.Tensor, ...]
    summary: dict


def _neighbors(values, blocked, a, b):
    """Nearby alternatives are compared with the labeled gap, never treated as labeled silence."""
    radius = 2 * LOCATION_RADIUS
    for i in range(a - radius, a + radius + 1, STRIDE):
        for j in range(b - radius, b + radius + 1, STRIDE):
            if (max(abs(i - a), abs(j - b)) <= LOCATION_RADIUS or not MINIMUM_SIDE <= j - i <= MAX_GAP
                    or i < CONTEXT + 2 or j + CONTEXT > len(values)):
                continue
            region = slice(i - CONTEXT - 2, j + CONTEXT)
            if not blocked[region].any() and (values[region, :, 0] >= .5).any(0).sum() == 1:
                yield i, j


def _samples(row, values, raw, evidence):
    _, _, blocked, reserved = review_masks(row, values, evidence)
    negatives = defaultdict(set)
    anchors = sorted(set(checked_intervals(row, values, evidence, raw)))
    if not anchors:
        return
    for a, b, positive, source, first, last in checked_intervals(
            row, values, evidence, raw, interiors=lambda start, stop, _: grid(start, stop)):
        if not positive:
            negatives[first, last, source].add((a, b))
    for a, b, positive, source, first, last in anchors:
        mask = blocked if source == "manual" else reserved
        if mask[max(0, a - CONTEXT - 2):a - CONTEXT].any():
            continue
        if positive:
            alternatives = list(_neighbors(values, mask, a, b))
        else:
            alternatives = sorted((i, j) for i, j in negatives[first, last, source]
                                  if not mask[max(0, i - CONTEXT - 2):i - CONTEXT].any())
        yield (a, b), positive, source, alternatives


def prepare_internal(outputs, frontend, decoder, windows, *, context=None):
    """Restrict learning to explicit interruptions and the interiors of checked continuous phrases."""
    evidence = training_evidence(windows)
    seen, counts = set(), Counter()
    features, labels, groups, domains, reliability, bags = [], [], [], [], [], []
    offset = 0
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
        regions = domain_regions(row)
        lookup = {}
        pauses = []
        for (a, b), positive, source, options in _samples(row, values, raw, evidence.get(key, Evidence())):
            if positive and context is not None:
                pauses.append((a, b))
            indices = [lookup.setdefault(t, offset + len(lookup)) for t in [(a, b), *options]]
            bags.append(torch.tensor(indices, dtype=torch.long))
            labels.append(float(positive))
            groups.append(row["source_group_id"])
            domains.append(domain_at(regions, (a + b) / (2 * FPS)))
            reliability.append(1. if source == "manual" else .4)
            counts[source + ("_pauses" if positive else "_continuity")] += 1
        if lookup:
            points = list(lookup)
            features.append(describe_grid(raw, points))
            if context is not None:
                context.collect(row, points, pauses)
            offset += len(lookup)
    if set(evidence) - seen or not any(labels) or all(labels):
        raise ValueError("Require training-only pauses and continuous voice evidence.")
    buckets = list(zip(groups, domains, labels, strict=True))
    volumes = Counter(buckets)
    weights = np.array([w / math.sqrt(volumes[k]) for w, k in zip(reliability, buckets, strict=True)], np.float32)
    y = np.asarray(labels, np.float32)
    for label in (0., 1.):
        weights[y == label] /= weights[y == label].sum()
    summary = {k: counts[k] for k in ("manual_pauses", "manual_continuity", "listening_pauses", "listening_continuity")}
    summary.update(source_groups=len(set(groups)), domains=dict(Counter(domains)), candidates=offset,
                   continuity=counts["manual_continuity"] + counts["listening_continuity"],
                   weak_only=not (counts["manual_pauses"] and counts["manual_continuity"]))
    return InternalData(torch.from_numpy(np.concatenate(features)), torch.from_numpy(y),
                        torch.from_numpy(weights / weights.mean()), tuple(groups), tuple(bags), summary)


class GapScorer(nn.Module):
    """Center and scale from training anchors only."""

    def __init__(self, examples):
        super().__init__()
        self.register_buffer("center", examples.mean(0))
        self.register_buffer("scale", examples.std(0, unbiased=False).clamp(min=.01))
        self.layers = nn.Sequential(nn.Linear(examples.shape[1], 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, x):
        return self.layers(((x - self.center) / self.scale).clamp(-5., 5.)).squeeze(-1)


class Snapshots(nn.Module):
    """One score column for each successive training round."""

    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        return torch.stack([model(x) for model in self.models], dim=1)


def fit_internal(data, *, seed, epochs=12, device="cpu"):
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Invalid internal training seed or epochs per round.")
    anchor = torch.tensor([int(b[0]) for b in data.bags])
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = GapScorer(data.features[anchor]).to(device)
    rng = torch.Generator().manual_seed(seed)
    x, y, weights, anchors = (t.to(device) for t in (data.features, data.labels, data.weights, anchor))
    positives = data.labels.bool().tolist()
    rounds, models = [], []

    def loss(i, mined, rank):
        targets = y[i]
        original = model(x[anchors[i]])
        objective = F.binary_cross_entropy_with_logits(original, targets, reduction="none")
        if mined is not None:
            challenge = model(x[mined[i]])
            negative = .5 * (objective + F.softplus(challenge))
            if rank:
                objective = objective + .5 * F.softplus(1. + challenge - original) * (mined[i] != anchors[i])
            objective = torch.where(targets.bool(), objective, negative)
        return (weights[i] * objective).mean()

    for stage, name in enumerate(ROUNDS):
        optimizer = torch.optim.AdamW(model.parameters(), lr=.004 / (stage + 1))
        with torch.no_grad():
            initial = float(loss(slice(None), None, False))
        for _ in range(epochs):
            mined = None
            if stage:
                with torch.no_grad():
                    scores = model(x).cpu()
                indices = anchor.clone()
                for j, bag in enumerate(data.bags):
                    if len(bag) > 1 and (not positives[j] or stage == 2):
                        hard = bag[1:]
                        indices[j] = hard[scores[hard].argmax()]
                mined = indices.to(device)
            for batch in torch.randperm(len(y), generator=rng).split(64):
                optimizer.zero_grad(set_to_none=True)
                loss(batch.to(device), mined, stage == 2).backward()
                optimizer.step()
        with torch.no_grad():
            final = float(loss(slice(None), None, False))
        if not math.isfinite(initial + final):
            raise ValueError("Nonfinite internal training loss.")
        rounds.append({"name": name, "initial_anchor_loss": initial, "final_anchor_loss": final})
        models.append(deepcopy(model).cpu().eval())
    return Snapshots(models).eval(), {"seed": seed, "epochs": epochs, "rounds": rounds,
                                      "weak_only": data.summary["weak_only"]}


def export_internal(model, data):
    return export_logits(model, data.features, columns=len(ROUNDS))
