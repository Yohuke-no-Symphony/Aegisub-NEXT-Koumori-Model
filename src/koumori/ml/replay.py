"""Provenance-bound replay of reviewed training labels without changing supervision."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .dataset import TimingDataset


def reviewed_training_segments(specification: dict, recordings: list[dict], corpus_sha256: str) -> dict:
    if (not isinstance(specification, dict) or specification.get("schema_version") != 1
            or specification.get("purpose") != "reviewed_training_feedback"):
        raise ValueError("Unsupported reviewed training replay manifest.")
    if specification.get("corpus_sha256") != corpus_sha256:
        raise ValueError("Replay manifest belongs to a different prepared corpus.")
    requests = specification.get("segments")
    if not isinstance(requests, list) or not requests:
        raise ValueError("Replay manifest requires existing reviewed training segments.")
    by_id = {record["id"]: record for record in recordings}
    held_out_groups = {record["source_group_id"] for record in recordings if record["split"] != "train"}
    selected_segments = {}
    seen = set()
    for request in requests:
        if not isinstance(request, dict) or set(request) != {"recording_id", "segment_id"}:
            raise ValueError("Replay segments must identify existing recording and segment IDs without label overrides.")
        recording_id, segment_id = request["recording_id"], request["segment_id"]
        if not isinstance(recording_id, str) or not isinstance(segment_id, str):
            raise TypeError("Replay training identifiers must be strings.")
        pair = recording_id, segment_id
        if pair in seen:
            raise ValueError("Duplicate replay segment.")
        seen.add(pair)
        record = by_id.get(recording_id)
        if record is None or record["split"] != "train":
            raise ValueError("Only existing training recordings may be replayed.")
        if record["source_group_id"] in held_out_groups:
            raise ValueError("Replay training source group also appears in a held-out split.")
        matching = [segment for segment in record["segments"] if segment.get("id") == segment_id]
        if len(matching) != 1 or matching[0].get("label_quality") != "checked_gold":
            raise ValueError("Replay requires a unique existing checked_gold segment.")
        segment = matching[0]
        start, end = segment["start"], segment["end"]
        if (not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end
                or end > record["frame_count"] * 0.01 + 0.01
                or not any(region["start"] <= start and end <= region["end"] for region in record["known_ranges"])):
            raise ValueError("Replay segment must be finite and completely covered by trusted labels.")
        selected_segments.setdefault(recording_id, []).append(segment)
    return selected_segments


def replay_sampling(dataset: TimingDataset, recordings: list[dict], manifest: Path | None,
                    corpus_sha256: str, fraction: float) -> tuple[list[float], dict | None]:
    if manifest is None:
        if fraction != 0:
            raise ValueError("A replay manifest is required for a nonzero replay fraction.")
        return list(dataset.weights), None
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("Replay fraction must be finite and strictly between zero and one.")
    manifest = manifest.resolve()
    payload = manifest.read_bytes()
    specification = json.loads(payload)
    selected_segments = reviewed_training_segments(specification, recordings, corpus_sha256)
    requests = specification["segments"]
    seen = {(recording_id, segment["id"]) for recording_id, segments in selected_segments.items() for segment in segments}
    indices = []
    windows = []
    covered = set()
    for index, (recording_index, begin) in enumerate(dataset.windows):
        record = dataset.recordings[recording_index]
        matching = [segment for segment in selected_segments.get(record["id"], [])
                    if segment["end"] > begin * 0.01 and segment["start"] < (begin + 1024) * 0.01]
        if matching:
            indices.append(index)
            windows.append({"recording_id": record["id"], "begin_frame": begin})
            covered.update((record["id"], segment["id"]) for segment in matching)
    if not indices or covered != seen:
        raise ValueError("Every replay segment must intersect supervised training output windows.")
    weights = np.asarray(dataset.weights, dtype=np.float64)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Base training sampler requires finite positive weights.")
    weights = (1 - fraction) * weights / weights.sum()
    weights[indices] += fraction / len(indices)
    identity = {"manifest_path": str(manifest), "manifest_sha256": hashlib.sha256(payload).hexdigest(),
                "corpus_sha256": corpus_sha256, "replay_fraction": fraction,
                "segments": sorted(requests, key=lambda item: (item["recording_id"], item["segment_id"])),
                "selected_windows": windows, "labels_modified": False, "training_only": True}
    return weights.tolist(), identity
