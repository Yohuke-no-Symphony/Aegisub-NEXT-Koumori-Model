"""Independent, project-local acoustic labels and human decisions on the media-zero clock."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from .quarantine import Quarantine
from .registration_transaction import contained_path, registration_lock

if TYPE_CHECKING:
    import numpy as np

_BOUNDARIES = ("split", "join", "overlap")
_DOMAINS = ("speech", "singing", "mixed", "unknown")
_COLLECTIONS = ("acoustic", "known_ranges", "boundaries", "reviews")
_EDGES = ("start", "end")
BLIND_WINDOW_SECONDS = 10


def _hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _identity(record: dict) -> dict:
    if record.get("split") not in ("train", "validation"):
        raise ValueError("Acoustic review requires a training or validation recording.")
    for key in ("media_sha256", "audio_sha256"):
        if not isinstance(record.get(key), str) or not re.fullmatch("[a-f0-9]{64}", record[key]):
            raise ValueError(f"Acoustic annotation requires a complete {key}.")
    for key in ("id", "source_group_id"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing annotation recording identity: {key}")
    duration = record.get("duration_seconds")
    if (type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0
            or record.get("sample_rate", 16000) != 16000 or record.get("audio_origin_seconds", 0) != 0
            or type(record.get("audio_origin_seconds", 0)) not in (int, float)
            or record.get("audio_frame_count", round(duration * 16000)) != round(duration * 16000)):
        raise ValueError("Expected finite 16 kHz media-zero audio for acoustic review.")
    editorial = {
        "domain": record.get("domain"), "known_ranges": record.get("known_ranges", []),
        "mapping": record.get("mapping_profile_sha256"),
        "ass": sorted(item["sha256"] for item in record.get("source_ass", [])),
        "segments": [{k: row.get(k) for k in ("id", "start", "end", "slot", "domain", "label_quality")}
                     for row in record.get("segments", [])],
    }
    return {**{k: record[k] for k in ("id", "source_group_id", "split", "media_sha256", "audio_sha256")},
            "duration_seconds": float(duration), "audio_stream_index": record.get("audio_stream_index"),
            "editorial_sha256": _hash(editorial)}


def _path(root: Path, identity: dict) -> Path:
    path = contained_path(root, root / "data/annotations" / identity["media_sha256"] / "annotations.json")
    if path.resolve() != path or (path.exists() and not path.is_file()):
        raise ValueError(f"Acoustic annotations must be a regular local file: {path}")
    return path


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in acoustic annotation file.")
    return result


def _fields(row: dict, *keys: str, optional: tuple[str, ...] = ()):
    if not isinstance(row, dict) or not set(keys) <= row.keys() <= set(keys + optional):
        raise ValueError(f"Expected annotation fields {keys}.")


def _time(value: float, duration: float):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= duration:
        raise ValueError("Expected a finite annotation time within media duration.")


def _interval(row: dict, duration: float):
    for name in ("start", "end"):
        _time(row[name], duration)
    if row["start"] >= row["end"]:
        raise ValueError("A checked interval must have positive duration.")


def _slot(row: dict):
    if type(row["slot"]) is not int or row["slot"] < 0:
        raise ValueError("Acoustic slots must be nonnegative integers.")


def _domain(record: dict, row: dict) -> str:
    domains = {seg.get("domain", "unknown") for seg in record.get("segments", [])
               if seg["start"] < row["end"] and seg["end"] > row["start"]}
    if len(domains) > 1:
        return "mixed"
    return next(iter(domains), record.get("domain", "unknown"))


def _check_overlaps(rows: list[dict]):
    ends = {}
    for item in sorted(rows, key=lambda x: x["start"]):
        slot = item.get("slot")
        if item["start"] < ends.get(slot, 0):
            raise ValueError("Overlapping checked intervals require different slots.")
        ends[slot] = item["end"]


def _check_blind(row, duration):
    index = row["blind_window"]
    if type(index) is not int or index < 0 or index * BLIND_WINDOW_SECONDS >= duration:
        raise ValueError("Invalid blind review window.")
    if row["decision"] not in (*_EDGES, "acoustic", "overlap", "ignore"):
        raise ValueError("Blind review requires a manual acoustic label.")
    first = index * BLIND_WINDOW_SECONDS
    last = min(first + BLIND_WINDOW_SECONDS, duration)
    if row["start"] >= last or row["end"] <= first:
        raise ValueError("Review does not intersect the blind audio window.")
    point = row[row["decision"]] if row["decision"] in _EDGES else row["time"]
    if row["decision"] in (*_EDGES, "overlap") and not first <= point <= last:
        raise ValueError("Reviewed endpoint outside the blind audio window.")


def _snapshot(data: dict, record: dict) -> dict:
    _fields(data, "schema_version", "identity", *_COLLECTIONS, optional=("edges",))
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Unsupported acoustic annotations schema.")
    if data["identity"] != _identity(record):
        raise ValueError("Stale annotation identity. Check the media, audio, split and editorial version.")
    if not all(isinstance(data.get(key, []), list) for key in (*_COLLECTIONS, "edges")):
        raise ValueError("Expected lists of acoustic labels, checked ranges, boundaries and reviews.")
    duration = record["duration_seconds"]
    for row in data["known_ranges"]:
        _fields(row, "start", "end")
        _interval(row, duration)
    _check_overlaps(data["known_ranges"])
    acoustic, boundaries = list(data["acoustic"]), list(data["boundaries"])
    edges = list(data.get("edges", []))
    cases = set()
    for row in data["reviews"]:
        _fields(row, "case_id", "decision", "start", "end", "time", "slot", optional=("blind_window",))
        if data["identity"]["split"] != "train" and "blind_window" not in row:
            raise ValueError("Model-assisted review is restricted to training recordings.")
        case = row["case_id"]
        if not isinstance(case, str) or not case.strip() or case in cases:
            raise ValueError("Expected unique, nonempty review case IDs.")
        cases.add(case)
        _slot(row)
        _interval(row, duration)
        _time(row["time"], duration)
        if "blind_window" in row:
            _check_blind(row, duration)
        if row["decision"] == "acoustic":
            acoustic.append({k: row[k] for k in ("start", "end", "slot")})
        elif row["decision"] in _EDGES:
            edges.append({"time": row[row["decision"]], "slot": row["slot"], "edge": row["decision"]})
        elif row["decision"] in _BOUNDARIES:
            if not row["start"] <= row["time"] <= row["end"]:
                raise ValueError("Reviewed boundary outside the selected interval.")
            boundaries.append({k: row[k] for k in ("time", "slot", "decision")})
        elif row["decision"] != "ignore":
            raise ValueError("Invalid human review decision.")
    for index, row in enumerate(acoustic):
        _fields(row, "start", "end", "slot", optional=("domain",))
        _slot(row)
        _interval(row, duration)
        domain = row["domain"] if "domain" in row else _domain(record, row)
        if domain not in _DOMAINS:
            raise ValueError("Invalid acoustic domain.")
        acoustic[index] = {**row, "domain": domain}
    _check_overlaps(acoustic)
    edge_keys = set()
    for row in edges:
        _fields(row, "time", "slot", "edge")
        _slot(row)
        _time(row["time"], duration)
        if row["edge"] not in _EDGES:
            raise ValueError("Invalid acoustic endpoint.")
        key = row["slot"], row["edge"], row["time"]
        if key in edge_keys:
            raise ValueError("Duplicate acoustic endpoint.")
        edge_keys.add(key)
    positions = set()
    for row in boundaries:
        _fields(row, "time", "decision", "slot")
        _slot(row)
        _time(row["time"], duration)
        key = row["time"], row["slot"]
        if key in positions or row["decision"] not in _BOUNDARIES:
            raise ValueError("Invalid or conflicting acoustic boundary.")
        positions.add(key)
    return {"acoustic": sorted(acoustic, key=lambda x: (x["start"], x["slot"])),
            "edges": sorted(edges, key=lambda x: (x["time"], x["slot"], x["edge"])),
            "boundaries": sorted(boundaries, key=lambda x: (x["time"], x["slot"])),
            "known_ranges": data["known_ranges"], "reviews": data["reviews"], "revision": _hash(data)}


def _initial(identity: dict) -> dict:
    return {"schema_version": 1, "identity": identity, **{key: [] for key in _COLLECTIONS}}


def original_annotations(record: dict) -> dict:
    """Reconstruct the initial revision for an exact media, audio, split and editorial identity."""
    return _snapshot(_initial(_identity(record)), record)


def _read(path: Path, identity: dict) -> dict:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return _initial(identity)
    return json.loads(raw, object_pairs_hook=_object)


def load_annotations(root: Path, record: dict) -> dict:
    """Load verified labels. Missing files produce no supervision, including for complete ASS recordings."""
    root = root.resolve()
    identity = _identity(record)
    Quarantine.read(root).check_recordings([record])
    return _snapshot(_read(_path(root, identity), identity), record)


def _save(root: Path, record: dict, revision: str, *, review: dict | None = None, **batch) -> dict:
    root = root.resolve()
    identity = _identity(record)
    path = _path(root, identity)
    with registration_lock(root):
        policy = Quarantine.read(root)
        policy.check_recordings([record])
        data = _read(path, identity)
        if _snapshot(data, record)["revision"] != revision:
            raise ValueError("Stale annotation revision. Reload before saving.")
        if review is None:
            data.update(batch)
        else:
            if any(r["case_id"] == review["case_id"] and r.get("blind_window") != review.get("blind_window")
                   for r in data["reviews"]):
                raise ValueError("Cannot replace a review from a different review mode.")
            data["reviews"] = [old for old in data["reviews"] if old["case_id"] != review["case_id"]] + [review]
        result = _snapshot(data, record)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False).encode())
                stream.flush()
                os.fsync(stream.fileno())
            policy.check_current()
            if _hash(_read(_path(root, identity), identity)) != revision:
                raise ValueError("Annotation revision changed during save. Reload before saving.")
            os.replace(name, path)
        finally:
            Path(name).unlink(missing_ok=True)
    return result


def save_annotations(root: Path, record: dict, *, acoustic: list[dict], known_ranges: list[dict],
                     boundaries: list[dict], revision: str, edges: list[dict] | None = None) -> dict:
    """Replace manual labels atomically. Omit edges to keep previous endpoints. Reviews are independent."""
    updates = {} if edges is None else {"edges": edges}
    return _save(root, record, revision, acoustic=acoustic, known_ranges=known_ranges, boundaries=boundaries, **updates)


def save_review(root: Path, record: dict, *, case_id: str, decision: str, start: float, end: float,
                time: float, slot: int, revision: str, blind_window: int | None = None) -> dict:
    """Record a training decision or an unaided manual label from a fixed audio window."""
    if record.get("split") != "train" and blind_window is None:
        raise ValueError("Model-assisted review is restricted to training recordings.")
    review = {"case_id": case_id, "decision": decision, "start": start, "end": end, "time": time, "slot": slot}
    if blind_window is not None:
        review["blind_window"] = blind_window
    return _save(root, record, revision, review=review)


def acoustic_targets(annotations: dict, begin: int, total_frames: int, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """Return acoustic [slot, coverage/start/end, 1024] targets and masks on the 10 ms frame grid."""
    from ..ml.data import make_targets, restrict_supervision

    if type(begin) is not int or begin < 0 or type(total_frames) is not int or total_frames <= 0:
        raise ValueError("Expected a nonnegative frame offset and positive audio frame count.")
    edges = annotations.get("edges", [])
    if (type(slots) is not int or slots <= 0 or any(s["slot"] >= slots for s in annotations["acoustic"])
            or any(s["slot"] >= slots for s in edges)):
        raise ValueError("Insufficient model slots for verified acoustic labels.")
    ranges = annotations["known_ranges"]
    labels = annotations["acoustic"]
    target, mask = make_targets(labels, ranges, begin, total_frames, slots)
    for slot in range(slots):
        local = ranges + [label for label in labels if label["slot"] == slot]
        restrict_supervision(target[slot:slot + 1], mask[slot:slot + 1], local, begin)
    for edge in edges:
        frame = min(total_frames - 1, math.floor(edge["time"] * 100 + .5)) - begin
        if 0 <= frame < mask.shape[-1]:
            channel = 1 if edge["edge"] == "start" else 2
            target[edge["slot"], channel, frame] = mask[edge["slot"], channel, frame] = 1
    target[mask == 0] = 0
    return target, mask

