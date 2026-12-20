"""Source-balanced local release ranking with human decisions taking precedence over paired listening."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .boundary_candidates import SEARCH_FRAMES
from .boundary_listening import agreement
from .boundary_samples import validate_features
from .decoder import decode
from .domains import domain_at, domain_regions
from .pair_samples import Evidence, review_masks, training_evidence
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .prediction_outputs import validate_prediction_outputs
from .release_decode import DIMENSION, local_features, regions
from .vocal_samples import SCALES


@dataclass(frozen=True)
class ReleaseData:
    features: torch.Tensor
    mask: torch.Tensor
    targets: torch.Tensor
    weights: torch.Tensor
    groups: tuple[str, ...]
    summary: dict


class ReleaseRanker(nn.Module):
    """Estimate a relative score on each candidate frame. Normalization is local to the same parent."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(DIMENSION, 24), nn.Tanh(), nn.Linear(24, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def _observations(windows):
    releases = defaultdict(set)
    for w in windows:
        if w["split"] != "train" or w.get("exclude_training") or any(w.get("flags", [])):
            continue
        releases[w["recording_id"]].update(round(t * FPS) for t in agreement(w)["end"])
    return releases


def _matches(row, values, decoder, evidence, observed):
    _, edges, blocked, reserved = review_masks(row, values, evidence)
    anchors = [(t, s) for t, s, side in edges if side == 2] + [(t, None) for t in sorted(observed)]
    baseline = decode(values, decoder, row["duration_seconds"])
    for region in regions(values, baseline):
        r = region
        lo, hi = r.left - SCALES[-1], r.right + SCALES[-1] + 1
        if blocked[lo:hi].any():
            continue
        hits = [(t, slot) for t, slot in anchors if r.left <= t <= r.right and slot in (r.slot, None)]
        manual = [t for t, slot in hits if slot is not None]
        if len(manual) == 1:
            yield r, manual[0], "manual"
        elif not manual and len(hits) == 1 and not reserved[lo:hi].any():
            yield r, hits[0][0], "listening"


def prepare_releases(outputs, frontend, decoder, windows):
    """Use a single observed release per window, including unchanged endings. Never label from display times."""
    shared = training_evidence(windows)
    observed = _observations(windows)
    width = 2 * SEARCH_FRAMES + 1
    samples, mask, targets, groups, domains, reliability = [], [], [], [], [], []
    counts, seen = Counter(), set()
    for row, values in outputs:
        validate_prediction_outputs([(row, values)], "train")
        key = row["id"]
        if (key in seen or len(values) != row["frame_count"]
                or any(s["label_quality"] != "checked_gold" for s in row["segments"])):
            raise ValueError("Expected distinct checked training recordings.")
        seen.add(key)
        if key not in observed and not any(row.get("annotations", {}).get(k) for k in ("edges", "acoustic")):
            continue
        raw = np.load(row["features_path"], mmap_mode="r", allow_pickle=False)
        validate_features(raw, values, frontend)
        strata = domain_regions(row)
        matches = _matches(row, values, decoder, shared.get(key, Evidence()), observed.get(key, ()))
        for region, target, source in matches:
            frames, x = local_features(raw, values, frontend, region)
            indices = frames - region.original + SEARCH_FRAMES
            samples.append(np.zeros((width, DIMENSION), np.float32))
            samples[-1][indices] = x
            mask.append(np.zeros(width, bool))
            mask[-1][indices] = True
            groups.append(row["source_group_id"])
            domains.append(domain_at(strata, target / FPS))
            targets.append(target - region.original)
            reliability.append(1. if source == "manual" else .4)
            counts[source] += 1
    if (set(observed) | set(shared)) - seen:
        raise ValueError("Release evidence outside the training split.")
    if not samples:
        raise ValueError("Require observed training release evidence.")
    buckets = list(zip(groups, domains, strict=True))
    volumes = Counter(buckets)
    weights = np.array([w / volumes[k] ** .5 for k, w in zip(buckets, reliability, strict=True)], np.float32)
    summary = {"manual": counts["manual"], "listening": counts["listening"], "source_groups": len(set(groups)),
               "domains": dict(Counter(domains)), "weak_only": not counts["manual"],
               "within_100ms": sum(abs(x) <= 10 for x in targets),
               "original_late": sum(x < -10 for x in targets), "original_early": sum(x > 10 for x in targets)}
    return ReleaseData(torch.from_numpy(np.stack(samples)), torch.from_numpy(np.stack(mask)),
                       torch.tensor(targets), torch.from_numpy(weights / weights.mean()), tuple(groups), summary)


def fit_release(data, *, seed, epochs, device):
    """Penalize early truncation in addition to the local, uncertainty-aware position loss."""
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Invalid release seed or epoch count.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = ReleaseRanker().to(device)
    rng = torch.Generator().manual_seed(seed)
    x, valid, weights = (v.to(device) for v in (data.features, data.mask, data.weights))
    offset = torch.arange(-SEARCH_FRAMES, SEARCH_FRAMES + 1, device=device) - data.targets.to(device)[:, None]
    target = torch.softmax((-.5 * (offset / 4.).square()).masked_fill(~valid, -1e4), dim=1)
    cost = ((offset.abs() - 5).clamp(min=0, max=50) / 25.) * torch.where(offset < 0, 1.5, 1.)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.008, weight_decay=.01)

    def loss(index):
        scores = model(x[index]).masked_fill(~valid[index], -1e4)
        log_probs = torch.log_softmax(scores, dim=1)
        objective = (cost[index] * log_probs.exp() - target[index] * log_probs).sum(1)
        return (objective * weights[index]).mean()

    with torch.no_grad():
        initial = float(loss(slice(None)))
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(24):
            optimizer.zero_grad(set_to_none=True)
            loss(batch.to(device)).backward()
            optimizer.step()
    with torch.no_grad():
        final = float(loss(slice(None)))
    if not math.isfinite(initial + final):
        raise ValueError("Nonfinite release loss.")
    return model.cpu().eval(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": final,
                                "weak_only": data.summary["weak_only"]}
