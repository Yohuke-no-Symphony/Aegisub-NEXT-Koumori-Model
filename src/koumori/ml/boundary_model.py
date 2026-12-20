"""Shared-voice acoustic correction on the deployed model's 10 ms temporal grid."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from .boundary_samples import (
    ACOUSTIC,
    CHANNELS,
    CONTEXT,
    CORE,
    WINDOW,
    BoundaryDataset,
    edit_mask,
    input_window,
    prepare_boundary_training,
    validate_features,
)

__all__ = [
    "BoundaryDataset",
    "BoundaryModel",
    "export_boundary_model",
    "predict_boundaries",
    "prepare_boundary_training",
    "train_boundary_model",
]


class BoundaryModel(nn.Module):
    """Estimate a bounded residual for each anonymous voice with a common acoustic encoder."""

    def __init__(self, mode: str):
        super().__init__()
        if mode not in ("end", "both"):
            raise ValueError("Choose end or both for boundary correction.")
        self.mode = mode
        width = 16
        self.extract = nn.Conv1d(CHANNELS - 1, width, 1)
        self.blocks = nn.ModuleList(nn.Conv1d(width, width, 3, padding=d, dilation=d) for d in (1, 4, 12, 23))
        self.output = nn.Conv1d(width, 1 if mode == "end" else 3, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs):
        state = self.extract(inputs[:, :-1]).tanh()
        for block in self.blocks:
            state = (state + block(state)).tanh()
        correction = self.output(state[:, :, CONTEXT:-CONTEXT]).tanh()
        parent = inputs[:, ACOUSTIC:ACOUSTIC + 3, CONTEXT:-CONTEXT]
        delta = .80 * inputs[:, -1:, CONTEXT:-CONTEXT] * correction
        base = parent[:, 2:] if self.mode == "end" else parent
        # Retain a gradient at the exact 0/1 probabilities produced by a confident parent.
        bounded = torch.maximum(torch.minimum(base + delta, torch.ones_like(base)), torch.zeros_like(base))
        return torch.cat((parent[:, :2], bounded), dim=1) if self.mode == "end" else bounded


def train_boundary_model(dataset: BoundaryDataset, *, mode="both", seed=17, epochs=12, device="cpu", validation=None):
    """Fit an in-memory branch, optionally using independent validation losses for early stopping."""
    from .boundary_training import fit

    return fit(BoundaryModel, dataset, mode, seed, epochs, device, validation)


def _predict(model, inputs: np.ndarray) -> np.ndarray:
    if isinstance(model, ort.InferenceSession):
        result = model.run(["probabilities"], {"features": inputs})[0]
    else:
        with torch.inference_mode():
            result = model(torch.from_numpy(inputs)).cpu().numpy()
    if (result.shape != (len(inputs), 3, CORE) or not np.isfinite(result).all()
            or np.any(result < 0) or np.any(result > 1)):
        raise ValueError("Acoustic branch returned invalid probabilities.")
    return result


def predict_boundaries(model, raw_features, probabilities, frontend) -> np.ndarray:
    """Return absolute coverage/start/end probabilities using only raw acoustics and the frozen model."""
    if (not isinstance(probabilities, np.ndarray) or probabilities.dtype != np.float32
            or probabilities.ndim != 3 or probabilities.shape[2] != 3 or not probabilities.shape[1]
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or np.any(probabilities > 1)):
        raise ValueError("Expected finite 10 ms [frame, voice, coverage/start/end] probabilities.")
    validate_features(raw_features, probabilities, frontend)
    result = probabilities.copy()
    if model is None:
        return result
    editable = edit_mask(probabilities)
    windows = [(i, s) for i in range(0, len(result), CORE) for s in np.flatnonzero(editable[i:i + CORE].any(0))]
    for offset in range(0, len(windows), 64):
        batch = windows[offset:offset + 64]
        features = np.stack([input_window(raw_features, probabilities, frontend, editable, start, slot)
                             for start, slot in batch])
        predictions = _predict(model, features)
        for (start, slot), values in zip(batch, predictions, strict=True):
            count = min(CORE, len(result) - start)
            result[start:start + count, slot] = values.T[:count]
    return result


def export_boundary_model(model, dataset: BoundaryDataset, path: Path) -> dict:
    """Check dynamic-batch CPU parity on the training windows before saving one ONNX file."""
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    if not len(dataset) or dataset.split != "train":
        raise ValueError("Expected training evidence for export.")
    example = dataset.features[:8]
    if len(example) == 1:
        example = example.repeat(2, 1, 1)
    exported = torch.onnx.export(
        model, (example,), dynamo=True, opset_version=18, verbose=False, external_data=False,
        input_names=["features"], output_names=["probabilities"], dynamic_shapes=({0: torch.export.Dim("rows")},),
    )
    graph = exported.model_proto
    onnx.checker.check_model(graph)
    raw = graph.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
    worst = 0.
    for features in (example[:1], example, *dataset.features.split(64)):
        inputs = features.numpy()
        expected, actual = _predict(model, inputs), _predict(session, inputs)
        if not np.allclose(expected, actual, atol=1e-5, rtol=1e-5):
            raise ValueError("Acoustic boundary PyTorch/ONNX predictions differ.")
        frozen = inputs[:, ACOUSTIC:ACOUSTIC + 2, CONTEXT:-CONTEXT]
        if model.mode == "end" and not np.array_equal(actual[:, :2], frozen):
            raise ValueError("End-only export changed a frozen channel.")
        worst = max(worst, float(np.max(np.abs(expected - actual))))
    with path.open("xb") as stream:
        stream.write(raw)
    return {"sha256": hashlib.sha256(raw).hexdigest(), "max_absolute_error": worst,
            "mode": model.mode, "feature_count": CHANNELS, "window_frames": WINDOW, "core_frames": CORE,
            "input_name": "features", "output_name": "probabilities",
            "parameters": sum(p.numel() for p in model.parameters())}
