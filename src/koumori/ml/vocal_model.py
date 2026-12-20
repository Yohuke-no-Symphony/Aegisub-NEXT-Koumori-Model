"""An offline directional detector for vocal release and re-entry with a frozen acoustic frontend."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from .vocal_samples import FEATURES, SCALES, directional_features


class VocalDetector(nn.Module):
    """Use one score for rising voice and the same function in reverse for release."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, 12), nn.Tanh(), nn.Linear(12, 1))

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def fit_detector(data, *, seed, epochs, device):
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Invalid vocal training seed or epoch count.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        detector = VocalDetector().to(device)
    rng = torch.Generator().manual_seed(seed)
    x, y, weight = (a.to(device) for a in (data.features, data.labels, data.weights))
    optimizer = torch.optim.AdamW(detector.parameters(), lr=.003, weight_decay=.003)

    def loss(index):
        # The listener locates an edge within a region. A continuous phrase penalizes its strongest false edge.
        score = detector(x[index]).amax(-1)
        return (F.binary_cross_entropy_with_logits(score, y[index], reduction="none") * weight[index]).mean()

    with torch.no_grad():
        initial = float(loss(slice(None)))
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(64):
            optimizer.zero_grad(set_to_none=True)
            objective = loss(batch.to(device))
            objective.backward()
            optimizer.step()
    with torch.no_grad():
        final = float(loss(slice(None)))
    if not math.isfinite(initial + final):
        raise ValueError("Nonfinite vocal detector loss.")
    return detector.cpu().eval(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": final,
                                   "weak_only": data.summary["weak_only"]}


def _logits(model, features, *, columns=None):
    if isinstance(model, ort.InferenceSession):
        result = model.run(["logits"], {"features": features})[0]
    else:
        with torch.inference_mode():
            result = model(torch.from_numpy(features)).numpy()
    shape = (len(features),) if columns is None else (len(features), columns)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError("Invalid vocal event score.")
    return result


def score_frames(model, raw, frontend, *, block=8192):
    """Predict per-frame onset and offset scores from Mel features alone, including chunk boundaries."""
    from scipy.special import expit

    if block < 1 or raw.ndim != 2 or raw.shape[1] != 82 or not len(raw):
        raise ValueError("Expected 82-channel acoustic features and a positive block size.")
    scores = np.zeros((len(raw), 2), np.float32)
    for start in range(0, len(raw), block):
        frames = np.arange(start, min(len(raw), start + block))
        features = directional_features(raw, frames, frontend)
        scores[frames] = expit(_logits(model, features.reshape(-1, FEATURES))).reshape(-1, 2)
    return scores


def export_detector(model, data):
    network, raw, stats = export_logits(model, data.features.reshape(-1, FEATURES))
    return network, raw, {**stats, "scales": list(SCALES)}


def export_logits(model, features, *, columns=None):
    """Verify the same scalar score for every training input across PyTorch and ONNX."""
    exported = torch.onnx.export(
        model, (features[:8],), dynamo=True, opset_version=18, verbose=False, external_data=False,
        input_names=["features"], output_names=["logits"], dynamic_shapes=({0: torch.export.Dim("rows")},))
    graph = exported.model_proto
    onnx.checker.check_model(graph)
    raw = graph.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    network = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    x = features.numpy()
    reference = _logits(model, x, columns=columns)
    actual = _logits(network, x, columns=columns)
    if not np.allclose(reference, actual, atol=1e-5, rtol=1e-5):
        raise ValueError("Vocal scores changed after ONNX export.")
    return network, raw, {"sha256": hashlib.sha256(raw).hexdigest(),
                          "max_absolute_error": float(np.max(np.abs(actual - reference))),
                          "parameters": sum(p.numel() for p in model.parameters()),
                          "feature_count": features.shape[1]}
