"""Fixed parent-slot supervision for a frozen-feature terminal output layer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .data import make_targets
from .dataset import TimingDataset
from .end_head_loss import align_end_targets
from .end_head_targets import make_capture_negative_mask
from .export import file_hash
from .frontend import save_json


def atomic_array(path: Path, values: np.ndarray) -> None:
    temporary = path.with_suffix(".partial.npy")
    np.save(temporary, values, allow_pickle=False)
    temporary.replace(path)


def cached_logits(record: dict) -> np.ndarray:
    values = np.load(record["end_cache_parent_path"], mmap_mode="r", allow_pickle=False)
    return values.transpose(0, 3, 1, 2).reshape(-1, values.shape[1], 3)[:record["frame_count"]]


class FrozenEndDataset(TimingDataset):
    """Expose immutable features with targets assigned once by the unchanged parent."""

    def __init__(self, cache: dict, frontend: dict, split: str, decoder: dict, output: Path):
        if split not in ("train", "validation") or cache.get("complete") is not True:
            raise ValueError("Frozen end-head supervision requires complete train/validation features.")
        super().__init__(cache["recordings"], frontend, cache["slots"], split)
        self._fused, self._acoustic, self._parent = {}, {}, {}
        for index, record in enumerate(self.recordings):
            for name, destination in (("fused", self._fused), ("acoustic", self._acoustic), ("parent", self._parent)):
                path = Path(record[f"end_cache_{name}_path"])
                if path.is_symlink() or file_hash(path) != record[f"end_cache_{name}_sha256"]:
                    raise ValueError("Frozen terminal cache payload changed.")
                values = np.load(path, mmap_mode="r", allow_pickle=False)
                if values.dtype != np.float32 or list(values.shape) != record[f"end_cache_{name}_shape"]:
                    raise ValueError("Frozen terminal cache shape or dtype changed.")
                destination[index] = values
        windows = [{"recording_id": self.recordings[index]["id"], "begin_frame": begin}
                   for index, begin in self.windows]
        identity = {"contract": "fixed-parent-full-pit-end-supervision-v1", "split": split,
                    "parent_manifest_sha256": cache["parent_initialization"]["manifestSha256"],
                    "prepared_corpus_sha256": cache["prepared_corpus_sha256"],
                    "decoder": decoder, "windows": windows,
                    "alignment_source_sha256": file_hash(Path(__file__).with_name("end_head_loss.py")),
                    "capture_source_sha256": file_hash(Path(__file__).with_name("end_head_targets.py")),
                    "dataset_source_sha256": file_hash(Path(__file__)),
                    "records": [{"id": record["id"], "parent_sha256": record["end_cache_parent_sha256"],
                                  "segments": record["segments"], "known_ranges": record["known_ranges"],
                                  "frame_count": record["frame_count"]} for record in self.recordings]}
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        metadata_path = output / "supervision.json"
        if metadata_path.exists():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("identity_sha256") != signature or metadata.get("identity") != identity:
                raise ValueError("End-head supervision identity changed; use a new run directory.")
            expected_payloads = {"target.npy", "mask.npy", "capture.npy", "protection.npy", "assignment.npy"}
            if not isinstance(metadata.get("payloads"), dict) or set(metadata["payloads"]) != expected_payloads:
                raise ValueError("Frozen terminal supervision must bind every payload hash.")
            for name, checksum in metadata["payloads"].items():
                path = output / name
                if path.is_symlink() or file_hash(path) != checksum:
                    raise ValueError("Fixed terminal supervision changed after publication.")
        else:
            if output.exists() and any(output.iterdir()):
                raise ValueError("Refusing to replace incomplete or unrelated terminal supervision.")
            output.mkdir(parents=True, exist_ok=True)
            count = len(self.windows)
            target = np.zeros((count, self.slots, 1024), dtype=np.float32)
            mask = np.zeros_like(target)
            capture = np.zeros_like(target)
            protection = np.zeros_like(target)
            assignment = np.zeros((count, self.slots), dtype=np.int64)
            negatives, protections, reports = {}, {}, []
            for index, record in enumerate(self.recordings):
                times = np.arange(record["frame_count"]) * 0.01
                protected = np.zeros(len(times), dtype=bool)
                for segment in record["segments"]:
                    protected |= np.abs(times - segment["end"]) <= 0.05000001
                protections[index] = protected
                if split == "train":
                    negatives[index], report = make_capture_negative_mask(record, cached_logits(record), decoder)
                    reports.append({"recording_id": record["id"], **report})
            for begin_batch in range(0, count, 64):
                current = self.windows[begin_batch:begin_batch + 64]
                raw_targets, raw_masks, parents = [], [], []
                for recording_index, begin in current:
                    record = self.recordings[recording_index]
                    labels, valid = make_targets(record["segments"], record["known_ranges"], begin,
                                                 record["frame_count"], self.slots)
                    raw_targets.append(labels)
                    raw_masks.append(valid)
                    parents.append(np.array(self._parent[recording_index][begin // 1024], copy=True))
                aligned_target, aligned_mask, selected = align_end_targets(
                    torch.from_numpy(np.stack(parents)), torch.from_numpy(np.stack(raw_targets)),
                    torch.from_numpy(np.stack(raw_masks)))
                end_batch = begin_batch + len(current)
                target[begin_batch:end_batch] = aligned_target[:, :, 2].numpy()
                mask[begin_batch:end_batch] = aligned_mask[:, :, 2].numpy()
                assignment[begin_batch:end_batch] = selected.numpy()
                for offset, (recording_index, begin) in enumerate(current):
                    values = protections[recording_index][begin:begin + 1024]
                    protection[begin_batch + offset, :, :len(values)] = values
                if split == "train":
                    for offset, (recording_index, begin) in enumerate(current):
                        values = negatives[recording_index][begin:begin + 1024]
                        capture[begin_batch + offset, :, :len(values)] = values.T
            arrays = {"target.npy": target, "mask.npy": mask, "capture.npy": capture,
                      "protection.npy": protection, "assignment.npy": assignment}
            for name, values in arrays.items():
                atomic_array(output / name, values)
            metadata = {"identity_sha256": signature, "identity": identity,
                        "payloads": {name: file_hash(output / name) for name in arrays},
                        "capture_reports": reports, "windows": count,
                        "known_frame_slots": int(np.count_nonzero(mask)),
                        "true_end_centers": int(np.count_nonzero((target >= 0.999) & (mask > 0))),
                        "capture_negative_frame_slots": int(np.count_nonzero(capture)),
                        "assignment_policy": "unchanged_parent_weighted_full_pit_fixed_before_updates"}
            save_json(metadata_path, metadata)
        self.supervision_identity = {"metadata_path": str(metadata_path), "metadata_sha256": file_hash(metadata_path),
                                     "identity_sha256": signature, "payloads": metadata["payloads"]}
        self.target = np.load(output / "target.npy", mmap_mode="r", allow_pickle=False)
        self.mask = np.load(output / "mask.npy", mmap_mode="r", allow_pickle=False)
        self.capture = np.load(output / "capture.npy", mmap_mode="r", allow_pickle=False)
        self.protection = np.load(output / "protection.npy", mmap_mode="r", allow_pickle=False)
        self.assignment = np.load(output / "assignment.npy", mmap_mode="r", allow_pickle=False)
        expected = (len(self.windows), self.slots, 1024)
        if any(values.shape != expected or values.dtype != np.float32
               for values in (self.target, self.mask, self.capture, self.protection)):
            raise ValueError("Fixed terminal targets have an incompatible shape or dtype.")
        if self.assignment.shape != (len(self.windows), self.slots) or self.assignment.dtype != np.int64:
            raise ValueError("Frozen parent-slot assignments have an incompatible shape or dtype.")
        for values in (self.target, self.mask, self.capture, self.protection):
            for begin in range(0, len(values), 128):
                block = values[begin:begin + 128]
                if not np.isfinite(block).all() or np.any(block < 0) or np.any(block > 1):
                    raise ValueError("Frozen terminal targets and masks must be finite in [0,1].")
        if any(sorted(row.tolist()) != list(range(self.slots)) for row in self.assignment):
            raise ValueError("Frozen parent assignment is not an anonymous-slot permutation.")

    def __getitem__(self, index: int):
        recording, begin = self.windows[index]
        core = begin // 1024
        return (np.array(self._fused[recording][core], copy=True),
                np.array(self._acoustic[recording][core, :, 2], copy=True),
                np.array(self._parent[recording][core, :, 2], copy=True),
                np.array(self.target[index], copy=True), np.array(self.mask[index], copy=True),
                np.array(self.capture[index], copy=True), np.array(self.protection[index], copy=True))
