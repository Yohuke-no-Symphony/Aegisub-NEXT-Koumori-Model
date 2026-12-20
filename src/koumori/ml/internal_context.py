"""Offline test of frozen encoder features for distinguishing voice breaks from accompaniment."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .export import file_hash
from .pair_pauses import CONTEXT
from .phrase_candidates import MINIMUM_SIDE

HIDDEN = 768
CHUNK = 512


def _encoded(row):
    path = Path(row["context_features_path"])
    if path.is_symlink() or file_hash(path) != row.get("context_features_sha256"):
        raise ValueError("Frozen context cache changed.")
    h = np.load(path, mmap_mode="r", allow_pickle=False)
    chunks = (row["frame_count"] + 2 * CHUNK - 1) // (2 * CHUNK)
    if h.shape != (chunks, HIDDEN, CHUNK) or h.dtype != np.float32:
        raise ValueError("Invalid frozen context shape or dtype.")
    return h


def _frames(h, frames):
    ticks = frames // 2
    x = torch.from_numpy(h[ticks // CHUNK, :, ticks % CHUNK])
    return torch.nn.functional.layer_norm(x, (HIDDEN,)).numpy()


def _fit(anchors):
    """Fit a ridge contrast with total weight proportional to the square root of each source count."""
    counts = Counter(k for k, _, _ in anchors)
    y = torch.tensor([label for _, _, label in anchors], dtype=torch.float64)
    x = torch.from_numpy(np.stack([v for _, v, _ in anchors])).double()
    weights = torch.tensor([1. / np.sqrt(counts[k]) for k, _, _ in anchors], dtype=torch.float64)
    weights /= weights.sum()
    center = (x * weights[:, None]).sum(0)
    x = x - center
    cov = (x * weights[:, None]).T @ x
    ridge = cov.diagonal().mean() * .1
    if not torch.isfinite(ridge) or ridge <= 0:
        raise ValueError("No usable encoder contrast.")
    direction = torch.linalg.solve(cov + ridge * torch.eye(x.shape[1]), x.T @ (weights * y))
    scale = (weights * (x @ direction).square()).sum().sqrt().clamp(min=1e-8)
    return (direction / scale).float().numpy(), float(-center @ direction / scale)


def project(row, coefficients):
    """Return one value per 10 ms frame, repeating each 20 ms encoder observation twice."""
    h, length = _encoded(row), row["frame_count"]
    weights, bias = coefficients
    z = np.empty((length + 1) // 2, np.float32)
    for first in range(0, len(z), 8192):
        last = min(first + 8192, len(z))
        x = _frames(h, np.arange(first, last) * 2)
        z[first:last] = torch.from_numpy(x).mv(torch.from_numpy(weights)).numpy() + bias
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite context projection.")
    return z.repeat(2)[:length]


def describe_context(curve, points):
    a, b = np.asarray(points, dtype=np.int64).T
    first = np.r_[0., curve.cumsum(dtype=np.float64)]
    second = np.r_[0., (curve * curve).cumsum(dtype=np.float64)]

    def mean(i, j):
        return (first[j] - first[i]) / (j - i)

    def dev(i, j):
        return np.sqrt(np.maximum(0., (second[j] - second[i]) / (j - i) - mean(i, j) ** 2))

    m = (a + b) // 2
    short = MINIMUM_SIDE // 2
    left, right, gap = mean(a - CONTEXT, a), mean(b, b + CONTEXT), mean(a, b)
    high = np.maximum(left, right)
    return np.column_stack((gap, left, right, gap - left, gap - right, gap - high,
                            np.minimum(mean(a, m), mean(m, b)) - high,
                            dev(a, b), dev(a - CONTEXT, a), dev(b, b + CONTEXT),
                            mean(a, a + short) - mean(a - short, a),
                            mean(b - short, b) - mean(b, b + short))).astype(np.float32)


class ContextTraining:
    """Collect only approved training points and leave the entire source out of each training projection."""

    def __init__(self):
        self._anchors = []
        self._rows = []

    def collect(self, row, points, pauses):
        if row["split"] != "train":
            raise ValueError("Context fitting requires training data.")
        if pauses:
            h = _encoded(row)
            for a, b in pauses:
                for lo, hi, label in ((a + 2, b - 2, 1.), (a - CONTEXT, a - 3, -1.), (b + 3, b + CONTEXT, -1.)):
                    frames = _frames(h, np.arange(lo, hi, 2))
                    self._anchors.append((row["source_group_id"], frames.mean(0), label))
        self._rows.append((row, points))

    def excluding(self, source_group):
        """Fit a projection without using the recording's own source group."""
        return _fit([a for a in self._anchors if a[0] != source_group])

    def augment(self, data):
        if len({k for k, _, _ in self._anchors}) < 2:
            raise ValueError("Encoder contrast needs independent positive source groups.")
        fits, columns = {}, []
        for row, points in self._rows:
            key = row["source_group_id"]
            if key not in fits:
                fits[key] = self.excluding(key)
            columns.append(describe_context(project(row, fits[key]), points))
        extra = torch.from_numpy(np.concatenate(columns))
        if len(extra) != len(data.features) or not torch.isfinite(extra).all():
            raise ValueError("Invalid context training observations.")
        augmented = replace(data, features=torch.cat([data.features, extra], dim=1))
        return augmented, _fit(self._anchors)
