"""Canonical frozen-encoder features paired with unchanged trusted timing targets."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .dataset import TimingDataset
from .export import file_hash


class ContextualTimingDataset(TimingDataset):
    def __init__(self, recordings: list[dict], frontend: dict, slots: int, split: str):
        if split not in ("train", "validation"):
            raise ValueError("Contextual training datasets support train or validation only.")
        super().__init__(recordings, frontend, slots, split)
        self._contexts = {}
        for index, recording in enumerate(self.recordings):
            expected_shape = ((recording["frame_count"] + 1023) // 1024, 768, 512)
            checksum = recording.get("context_features_sha256")
            filename = recording.get("context_features_path")
            if (not isinstance(filename, str) or not isinstance(checksum, str)
                    or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
                    or recording.get("context_shape") != list(expected_shape)
                    or recording.get("context_dtype") != "float32"
                    or not isinstance(recording.get("context_identity"), dict)):
                raise ValueError("Incomplete contextual cache metadata.")
            path = Path(filename)
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Context cache must be an existing regular file: {path}")
            if file_hash(path) != checksum:
                raise ValueError(f"Context cache checksum differs from its metadata: {path}")
            try:
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                if values.shape != expected_shape or values.dtype != np.dtype("float32"):
                    raise ValueError("Context cache has incompatible shape or dtype.")
                for begin in range(0, len(values), 32):
                    if not np.isfinite(values[begin:begin + 32]).all():
                        raise ValueError("Context cache contains nonfinite values.")
            except (OSError, ValueError) as error:
                raise ValueError(f"Invalid context cache: {path}") from error
            self._contexts[index] = values

    def __getitem__(self, index: int):
        features, targets, mask = super().__getitem__(index)
        recording_index, begin = self.windows[index]
        context = self._contexts[recording_index][begin // 1024].astype(np.float32)
        return features, context, targets, mask
