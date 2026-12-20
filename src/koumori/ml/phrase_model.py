"""Lightweight, optional phrase correction on frozen generation probabilities."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from .phrase_candidates import CONTEXT_SIZE, alternatives, apply_decisions
from .phrase_supervision import PhraseDataset, prepare_phrase_training

__all__ = [
    "PhraseDataset",
    "export_phrase_model",
    "predict_phrases",
    "prepare_phrase_training",
    "train_phrase_model",
]


class PhraseModel(nn.Module):
    """Learn a soft local scene gate and separate speech/singing estimates on one set of features."""

    def __init__(self, feature_count: int):
        super().__init__()
        self.scene = nn.Sequential(nn.Linear(CONTEXT_SIZE, 12), nn.SiLU(), nn.Linear(12, 1))
        self.encoder = nn.Sequential(nn.Linear(feature_count, 32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU())
        self.experts = nn.Linear(24, 2)
        self.position = nn.Linear(24, 2)
        nn.init.zeros_(self.position.weight)
        nn.init.zeros_(self.position.bias)

    def estimate(self, features):
        scene = self.scene(features[:, -CONTEXT_SIZE:]).squeeze(1)
        state = self.encoder(features)
        speech, singing = self.experts(state).unbind(dim=1)
        split = speech + scene.sigmoid() * (singing - speech)
        return split, self.position(state).tanh(), scene

    def forward(self, features):
        split, position, _ = self.estimate(features)
        return torch.cat((split.sigmoid()[:, None], position), dim=1)


def _loss(model, features, split, utility, location, side_mask, scene, weights):
    logit, offsets, scene_logit = model.estimate(features)
    probability = logit.sigmoid()
    # Expected one-to-one interval IoU under the two alternatives. Extra and missing phrases score zero.
    overlap = (1 - probability) * utility[:, 0] + probability * utility[:, 1]
    target = split.clamp_min(0)
    classification = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    structural = (probability - target).square()
    scene_loss = F.binary_cross_entropy_with_logits(scene_logit, scene.clamp_min(0), reduction="none")
    base = classification + structural + (1 - overlap) + .1 * scene_loss * (scene >= 0)
    # Editorial offsets never become acoustic targets. With no checked offsets, the zero head stays frozen.
    positions = F.smooth_l1_loss(offsets, location, reduction="none")
    return (base * weights * (split >= 0)).mean() + (positions * side_mask).sum() / side_mask.sum().clamp_min(1)


def train_phrase_model(dataset: PhraseDataset, *, seed: int = 17, epochs: int = 12, device: str = "cpu"):
    """Train a seed-local model from the already materialized, training-only examples."""
    if type(epochs) is not int or epochs < 1 or type(seed) is not int or len(dataset) == 0:
        raise ValueError("Require training examples, an integer seed and positive epochs.")
    if not ((dataset.split == 0).any() and (dataset.split == 1).any()):
        raise ValueError("Phrase training needs reviewed examples of both splits and joins.")
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = PhraseModel(dataset.features.shape[1]).to(device)
    side_mask = dataset.side_mask
    if side_mask is None:
        side_mask = dataset.location_mask[:, None].expand_as(dataset.location)
    tensors = tuple(v.to(device) for v in (dataset.features, dataset.split, dataset.utility, dataset.location,
                                           side_mask, dataset.scene, dataset.weights))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.005, weight_decay=.001)
    rng = torch.Generator().manual_seed(seed)
    history = []
    with torch.no_grad():
        initial = float(_loss(model, *tensors))
    for _ in range(epochs):
        for indices in torch.randperm(len(dataset), generator=rng).split(128):
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, *(v.index_select(0, indices) for v in tensors))
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite phrase loss.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            history.append(float(_loss(model, *tensors)))
    if not np.isfinite([initial, *history]).all():
        raise ValueError("Nonfinite phrase training diagnostics.")
    return model.cpu().eval(), {"seed": seed, "epochs": epochs, "initial_loss": initial, "final_loss": history[-1],
                               "epoch_losses": history, "device": str(device)}


def _scores(model, inputs: np.ndarray) -> np.ndarray:
    if isinstance(model, ort.InferenceSession):
        return model.run(["decisions"], {"features": inputs})[0]
    with torch.inference_mode():
        return model(torch.from_numpy(inputs)).cpu().numpy()


def predict_phrases(model, probabilities: np.ndarray, decoder: dict, duration: float, *, threshold: float = .90):
    """Decode without reference labels. Low confidence or an absent sidecar leaves the baseline intact."""
    if not .5 < threshold <= 1:
        raise ValueError("Use a confidence threshold in (0.5, 1].")
    baseline, candidates, features = alternatives(probabilities, decoder, duration)
    if model is None or not candidates:
        return baseline, []
    scores = _scores(model, np.asarray(features, dtype=np.float32))
    return apply_decisions(baseline, candidates, scores, probabilities, decoder, threshold)


def export_phrase_model(model, dataset: PhraseDataset, path: Path) -> dict:
    """Check ONNX parity at varying batch sizes before writing a separate, never-installed head."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    example = dataset.features[:8]
    if len(example) < 2:
        raise ValueError("Need at least two training examples to verify dynamic batch export.")
    exported = torch.onnx.export(
        model, (example,), dynamo=True, opset_version=18, verbose=False, external_data=False,
        input_names=["features"], output_names=["decisions"], dynamic_shapes=({0: torch.export.Dim("rows")},),
    )
    graph = exported.model_proto
    onnx.checker.check_model(graph)
    raw = graph.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    worst = 0.
    for features in (example[:1], *dataset.features.split(512)):
        inputs = features.numpy()
        expected, actual = _scores(model, inputs), _scores(session, inputs)
        if (actual.shape != (len(features), 3) or not np.isfinite(actual).all()
                or not np.allclose(expected, actual, atol=1e-5, rtol=1e-4)):
            raise ValueError("Phrase PyTorch/ONNX parity check failed.")
        worst = max(worst, float(np.max(np.abs(expected - actual))))
    with path.open("xb") as stream:
        stream.write(raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "max_absolute_error": worst,
            "feature_count": int(example.shape[1]), "input_name": "features", "output_name": "decisions"}
