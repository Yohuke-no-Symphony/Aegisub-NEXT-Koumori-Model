"""Shared strict recording and probability contracts for generation and snap tasks."""

from __future__ import annotations

import numpy as np


def validate_prediction_outputs(outputs: list, split: str) -> None:
    """Require unique ordered train/validation recording IDs and finite [frame, slot, three-head] probabilities."""
    if split not in ("train", "validation"):
        raise ValueError("Prediction outputs may only use train or validation evaluation scopes.")
    if not isinstance(outputs, (list, tuple)) or not outputs:
        raise ValueError("Prediction outputs must be a nonempty list of recording/probability pairs.")
    seen = set()
    for item in outputs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("Each prediction output must contain recording metadata and probabilities.")
        record, values = item
        if not isinstance(record, dict):
            raise TypeError("Prediction output recording metadata must be an object.")
        if record.get("split") != split:
            detail = " (reviewed training evidence)" if split == "train" else ""
            raise ValueError(f"Prediction outputs must exclusively use the {split} split{detail}.")
        identity = record.get("id")
        if not isinstance(identity, str) or not identity.strip() or identity in seen:
            raise ValueError("Prediction recording IDs must be nonempty and unique.")
        seen.add(identity)
        if (not isinstance(values, np.ndarray) or values.ndim != 3 or values.shape[2] != 3
                or not values.shape[0] or not values.shape[1]
                or not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values)
                or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
            raise ValueError("Prediction probabilities must be finite frame/slot/three-channel arrays in [0, 1].")


def validate_paired_outputs(first_outputs: list, second_outputs: list, split: str) -> None:
    """Require complete metadata, recording order and probability shapes to match between two task or model outputs."""
    validate_prediction_outputs(first_outputs, split)
    validate_prediction_outputs(second_outputs, split)
    if len(first_outputs) != len(second_outputs):
        raise ValueError("Prediction output lists must contain exactly the same recordings.")
    for (first_record, first), (second_record, second) in zip(first_outputs, second_outputs, strict=True):
        if first_record != second_record:
            raise ValueError("Prediction recording identity, order and complete metadata must match.")
        if first.shape != second.shape:
            raise ValueError("Prediction probability shapes must match for each recording.")
