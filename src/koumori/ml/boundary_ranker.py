"""An offline pairwise preference model. The score for keeping the parent is fixed at zero."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from .boundary_ranking import FEATURES, KINDS

BATCH = 256


class PhraseRanker(nn.Module):
    """Produce a relative score for each edit with shared parameters for all speaker slots."""

    def __init__(self, supported):
        super().__init__()
        self.register_buffer("supported", torch.as_tensor(supported, dtype=torch.float32))
        self.network = nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, features):
        enabled = (features[:, :len(KINDS)] * self.supported).sum(dim=1)
        return self.network(features).squeeze(1) * enabled


def fit_ranker(data, *, seed, epochs=12, device="cpu"):
    """Use only the training partition with a fixed horizon, independent of all listening diagnostics."""
    if type(seed) is not int or type(epochs) is not int or not 1 <= epochs <= 12 or not len(data.labels):
        raise ValueError("Expected preference examples, integer seed and 1–12 epochs.")
    # A branch trained with editorial segmentation alone cannot authorize an endpoint move.
    supported = [len(np.unique(data.labels[data.features[:, i] == 1])) == 2 for i in range(len(KINDS))]
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = PhraseRanker(supported).to(device)
    rng = torch.Generator().manual_seed(seed)
    features, labels, weights = [torch.as_tensor(a, device=device) for a in (data.features, data.labels, data.weights)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    # Pair loss for every labeled rival, including multiple losing cuts at the same pause.
    winners, losers = data.pairs.T
    indices = torch.as_tensor(np.concatenate((np.arange(len(labels)), winners)), device=device)
    rivals = torch.as_tensor(np.concatenate((np.arange(len(labels)), losers)), device=device)
    pairs = torch.as_tensor(np.arange(len(indices)) >= len(labels), device=device)
    x = features[indices]
    y = labels[indices]
    w = weights[indices]
    r = features[rivals]

    def objective(i):
        z = model(x[i])
        point = F.binary_cross_entropy_with_logits(z, y[i], reduction="none")
        pairwise = F.softplus(model(r[i]) - z)
        return (torch.where(pairs[i], pairwise, point) * w[i]).mean()

    with torch.no_grad():
        initial = float(objective(slice(None)))
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(batch.to(device))
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        final = float(objective(slice(None)))
    if not math.isfinite(initial + final):
        raise ValueError("Nonfinite phrase ranking loss.")
    return model.eval().cpu(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": final,
                                "weak_only": data.summary["weak_only"]}


def rank_scores(model, features):
    if features.ndim != 2 or features.shape[1] != FEATURES or not np.isfinite(features).all():
        raise ValueError("Invalid candidate feature matrix.")
    if not len(features):
        return np.empty(0, np.float32)
    if isinstance(model, ort.InferenceSession):
        return model.run(["scores"], {"features": features})[0]
    with torch.inference_mode():
        return model(torch.from_numpy(features)).numpy()


def export_ranker(model, data):
    """Return a checked ONNX session and digest. Experimental weights never reach the model store."""
    example = torch.from_numpy(data.features[:8])
    if len(example) == 1:
        example = example.repeat(2, 1)
    exported = torch.onnx.export(
        model, (example,), dynamo=True, opset_version=18, verbose=False, external_data=False,
        input_names=["features"], output_names=["scores"], dynamic_shapes=({0: torch.export.Dim("rows")},))
    graph = exported.model_proto
    onnx.checker.check_model(graph)
    raw = graph.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    expected = rank_scores(model, data.features)
    actual = rank_scores(session, data.features)
    if not np.allclose(expected, actual, atol=1e-5, rtol=1e-5):
        raise ValueError("Ranker changed after ONNX export.")
    return session, raw, {"sha256": hashlib.sha256(raw).hexdigest(),
                          "supported_actions": [k for k, flag in zip(KINDS, model.supported, strict=True) if flag],
                          "max_absolute_error": float(np.max(np.abs(expected - actual))),
                          "parameters": sum(p.numel() for p in model.parameters()), "feature_count": FEATURES}
