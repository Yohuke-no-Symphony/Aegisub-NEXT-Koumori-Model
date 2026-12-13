"""Validated corpus loading, feature caches, and overlap-preserving targets."""

from __future__ import annotations

import hashlib
import heapq
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from .frontend import extract_features, frontend_hash, save_json


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def assign_slots(segments: list[dict]) -> tuple[list[dict], int]:
    """Optimal interval coloring; simultaneous end/start may share a slot."""
    occupied = []
    available = []
    capacity = 0
    assigned = []
    for segment in sorted(segments, key=lambda item: (item["start"], item["end"], item.get("id", ""))):
        if not np.isfinite([segment["start"], segment["end"]]).all() or segment["end"] <= segment["start"]:
            raise ValueError(f"Invalid subtitle interval: {segment}")
        while occupied and occupied[0][0] <= segment["start"] + 1e-9:
            _, released = heapq.heappop(occupied)
            heapq.heappush(available, released)
        if available:
            slot = heapq.heappop(available)
        else:
            slot = capacity
            capacity += 1
        heapq.heappush(occupied, (segment["end"], slot))
        assigned.append({**segment, "slot": slot})
    return assigned, capacity


def restrict_supervision(target: np.ndarray, mask: np.ndarray, ranges: list[dict], begin: int):
    """Keep the exact checked closing edge, without extending its Gaussian into unknown audio."""
    times = (begin + np.arange(mask.shape[-1])) * .01
    known, closing = np.zeros_like(times, dtype=bool), np.zeros_like(times, dtype=bool)
    for region in ranges:
        known |= (times >= region["start"] - 1e-9) & (times < region["end"] - 1e-9)
        closing |= np.abs(times - region["end"]) <= 1e-9
    mask[:, :, ~known] = 0
    closed = closing & ~known
    mask[:, 2, closed] = target[:, 2, closed] == 1


def make_targets(segments: list[dict], known_ranges: list[dict], center_start: int,
                 total_frames: int, slots: int) -> tuple[np.ndarray, np.ndarray]:
    frames = center_start + np.arange(1024)
    times = frames * 0.01
    target = np.zeros((slots, 3, 1024), dtype=np.float32)
    mask = np.zeros_like(target)
    valid_media = frames < total_frames
    mapped = False
    for region in known_ranges:
        known = (times >= region["start"]) & (times < region["end"]) & valid_media
        mask[:, :, known] = 1
    for segment in segments:
        if segment["end"] < times[0] - 0.04 or segment["start"] > times[-1] + 0.04:
            continue
        mapped |= segment.get("usage") == "primary"
        slot = segment["slot"]
        if slot >= slots:
            raise ValueError("Output capacity cannot represent the trusted training labels.")
        coverage = (times >= segment["start"] - 1e-9) & (times < segment["end"] - 1e-9) & valid_media
        target[slot, 0, coverage] = 1
        mask[slot, :, coverage] = 1
        for channel, name in ((1, "start"), (2, "end")):
            distance = np.abs(times - segment[name])
            support = (distance <= 0.030001) & valid_media
            soft = np.exp(-0.5 * ((times - segment[name]) / 0.01) ** 2).astype(np.float32)
            target[slot, channel, support] = np.maximum(target[slot, channel, support], soft[support])
            mask[slot, channel, support] = 1
    if mapped:
        restrict_supervision(target, mask, known_ranges, center_start)
    return target, mask


def load_corpus(root: Path, recordings_path: Path, segments_path: Path) -> list[dict]:
    recordings = read_jsonl(recordings_path)
    grouped = defaultdict(list)
    for segment in read_jsonl(segments_path):
        grouped[segment["recording_id"]].append(segment)
    groups = defaultdict(set)
    for recording in recordings:
        groups[recording["source_group_id"]].add(recording["split"])
        if recording.get("sample_rate", 16000) != 16000 or recording.get("audio_origin_seconds", 0) != 0:
            raise ValueError("Corpus audio must be 16 kHz and aligned to media time zero.")
        recording["segments"], recording["capacity"] = assign_slots(grouped[recording["id"]])
        recording["resolved_audio"] = str(root / recording["audio_path"])
        if recording.get("completeness") == "complete" and not recording.get("known_ranges"):
            recording["known_ranges"] = [{"start": 0, "end": recording["duration_seconds"]}]
        recording.setdefault("known_ranges", [])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("Source recording leakage across dataset partitions.")
    if set(grouped) - {item["id"] for item in recordings}:
        raise ValueError("A subtitle references an unknown recording.")
    return recordings


def prepare_features(recordings: list[dict], frontend: dict, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    total_sum = np.zeros(82, dtype=np.float64)
    total_squared = np.zeros(82, dtype=np.float64)
    count = 0
    for index, recording in enumerate(recordings):
        audio_path = Path(recording["resolved_audio"])
        stat = audio_path.stat()
        if recording.get("audio_sample_format") != "float32":
            raise ValueError("Final feature preparation requires the frozen float32 audio manifest.")
        identity = f"float32-v1:{recording.get('audio_sha256')}:{audio_path}:{stat.st_size}:{stat.st_mtime_ns}:{frontend_hash(frontend)}"
        name = hashlib.sha256(identity.encode()).hexdigest()[:24]
        feature_path = cache / f"{name}.npy"
        if not feature_path.exists():
            audio = read_audio(audio_path)
            if len(audio) != recording.get("audio_frame_count", len(audio)):
                raise ValueError(f"Audio frame count differs from the frozen manifest: {audio_path}")
            features = extract_features(audio, frontend)
            temporary = feature_path.with_suffix(".partial.npy")
            np.save(temporary, features)
            temporary.replace(feature_path)
        features = np.load(feature_path, mmap_mode="r")
        recording["features_path"] = str(feature_path)
        recording["frame_count"] = len(features)
        if recording["split"] == "train":
            for begin in range(0, len(features), 16384):
                block = features[begin:begin + 16384].astype(np.float64)
                total_sum += block.sum(axis=0)
                total_squared += (block * block).sum(axis=0)
                count += len(block)
        print(json.dumps({"event": "features", "recording": recording["id"], "index": index + 1,
                          "total": len(recordings), "frames": len(features)}), flush=True)
    if count == 0:
        raise ValueError("No training audio frames.")
    mean = total_sum / count
    std = np.sqrt(np.maximum(total_squared / count - mean ** 2, 1e-8))
    result = {**frontend, "normalizationMean": mean.tolist(), "normalizationStd": std.tolist()}
    save_json(cache / "frontend.json", result)
    return result


def read_audio(path: Path) -> np.ndarray:
    sample_rate, audio = wavfile.read(path, mmap=True)
    if sample_rate != 16000 or audio.ndim != 1 or audio.dtype.kind != "f" or audio.dtype.itemsize != 4:
        raise ValueError(f"Expected the prepared 16 kHz mono float32 WAV contract: {path}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Audio contains non-finite samples: {path}")
    return audio.astype(np.float32, copy=False)
