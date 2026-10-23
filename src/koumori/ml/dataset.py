"""Lazily normalized training windows with trusted interval supervision."""

import numpy as np
from torch.utils.data import Dataset

from .data import make_targets
from .domains import domain_at, domain_regions
from .frontend import context_window, normalize


class TimingDataset(Dataset):
    def __init__(self, recordings: list[dict], frontend: dict, slots: int, split: str):
        self.recordings = [item for item in recordings if item["split"] == split]
        self.frontend = frontend
        self.slots = slots
        self.windows = []
        self.weights = []
        self.domains = []
        self._features = {}
        for index, recording in enumerate(self.recordings):
            regions = domain_regions(recording)
            for begin in range(0, recording["frame_count"], 1024):
                start, end = begin * 0.01, (begin + 1024) * 0.01
                segments = [s for s in recording["segments"] if s["end"] > start and s["start"] < end]
                known = any(r["end"] > start and r["start"] < end for r in recording["known_ranges"])
                if segments or known:
                    self.windows.append((index, begin))
                    self.weights.append(2.0 if any(s["slot"] > 0 for s in segments) else 1.0)
                    domains = {segment.get("domain", "unknown") for segment in segments}
                    self.domains.append(next(iter(domains)) if len(domains) == 1 else
                                        "mixed" if len(domains) > 1 else domain_at(regions, (start + end) / 2))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        recording_index, begin = self.windows[index]
        recording = self.recordings[recording_index]
        if recording_index not in self._features:
            self._features[recording_index] = np.load(recording["features_path"], mmap_mode="r")
        features = self._features[recording_index]
        left = max(0, begin - 512)
        right = min(len(features), begin + 1536)
        local = normalize(features[left:right], self.frontend)
        inputs = context_window(local, begin - left, self.frontend)
        target, mask = make_targets(recording["segments"], recording["known_ranges"], begin, len(features), self.slots)
        return inputs, target, mask
