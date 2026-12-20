"""Learn whether the sound between two detected edges is a pause or continuous phonation."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .boundary_ranking import LOG_ODDS
from .pair_pauses import FEATURES
from .pair_samples import PauseData
from .vocal_model import _logits, export_logits


class PauseClassifier(nn.Module):
    """Normalize on the training pool alone and package the normalization with the weights."""

    def __init__(self, examples):
        super().__init__()
        self.register_buffer("center", examples.mean(0))
        self.register_buffer("scale", examples.std(0, unbiased=False).clamp(min=.01))
        self.network = nn.Sequential(nn.Linear(FEATURES, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features):
        x = ((features - self.center) / self.scale).clamp(-5., 5.)
        return self.network(x).squeeze(-1)


def fit_classifier(data, *, seed, epochs=12, device="cpu"):
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Invalid pause classifier seed or epoch count.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = PauseClassifier(data.features).to(device)
    rng = torch.Generator().manual_seed(seed)
    x, y, weights = (v.to(device) for v in (data.features, data.labels, data.weights))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005)

    def loss(i):
        return F.binary_cross_entropy_with_logits(model(x[i]), y[i], weight=weights[i])

    with torch.no_grad():
        initial = float(loss(slice(None)))
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(32):
            optimizer.zero_grad(set_to_none=True)
            loss(batch.to(device)).backward()
            optimizer.step()
    with torch.no_grad():
        final = float(loss(slice(None)))
    if not math.isfinite(initial + final):
        raise ValueError("Nonfinite pause loss.")
    return model.cpu().eval(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": final,
                               "weak_only": data.summary["weak_only"]}


def score_pairs(model, features):
    if features.ndim != 2 or features.shape[1] != FEATURES or not np.isfinite(features).all():
        raise ValueError("Invalid acoustic pause comparison.")
    return _logits(model, features) if len(features) else np.empty(0, np.float32)


def export_classifier(model, data):
    return export_logits(model, data.features)


def calibrate(data, *, seed, epochs, device):
    """Leave whole training sources out. The conservative arm can only raise the existing cutoff."""
    groups = np.asarray(data.groups)
    estimated = np.empty(len(groups), np.float32)
    labels = data.labels.numpy()
    for group in np.unique(groups):
        held = groups == group
        if len(np.unique(labels[~held])) != 2:
            return {"cutoff": None, "reason": "insufficient_independent_sources"}
        target = data.labels[~held]
        weights = data.weights[~held]
        for value in (0., 1.):
            weights[target == value] /= weights[target == value].sum()
        fold = PauseData(data.features[~held], target, weights / weights.mean(),
                         tuple(groups[~held]), data.summary)
        fitted, _ = fit_classifier(fold, seed=seed, epochs=epochs, device=device)
        estimated[held] = score_pairs(fitted, data.features[held].numpy())
    # At most one percent of these held-out continuity examples may exceed the new operating point.
    cutoff = max(LOG_ODDS, float(np.quantile(estimated[labels == 0], .99, method="higher")))

    def counts(t):
        return {"pauses": int(np.count_nonzero((estimated > t) & (labels == 1))),
                "false_splits": int(np.count_nonzero((estimated > t) & (labels == 0)))}

    return {"cutoff": cutoff, "groups": len(set(data.groups)), "base": counts(LOG_ODDS),
            "conservative": counts(cutoff)}
