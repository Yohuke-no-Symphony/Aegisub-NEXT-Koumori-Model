"""Read explicitly paired, checked source archives without depending on their old locations."""

from __future__ import annotations

import json
import math
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath, PureWindowsPath

from .media import sha256_file
from .merge_ass import unknown_ranges
from .splits import merge_ranges

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".m4v"}


def resolve_config_path(config_path: Path, value: str) -> Path:
    """Resolve a configured path against the configuration's directory, regardless of working directory."""
    return (config_path.parent / value).resolve()


def _archive_path(root: Path, value: str) -> Path:
    relative = PurePosixPath(value)
    if (not value or relative.is_absolute() or PureWindowsPath(value).drive
            or "\\" in value or ".." in relative.parts):
        raise ValueError(f"Archive path must be relative and contained: {value}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Archive file is missing or outside its root: {value}")
    return path


def discover_pairs(source_root: Path, workers: int = 4) -> list[dict]:
    """Discover exactly one video and one same-stem ASS per directory, with content identities."""
    grouped = {}
    for path in sorted(source_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS | {".ass"}:
            continue
        relative = path.relative_to(source_root)
        resolved = _archive_path(source_root, relative.as_posix())
        key = unicodedata.normalize("NFC", relative.with_suffix("").as_posix()).casefold()
        field = "ass_path" if path.suffix.lower() == ".ass" else "media_path"
        pair = grouped.setdefault(key, {})
        if field in pair:
            raise ValueError(f"Ambiguous same-name pair: {relative}")
        pair[field] = resolved
    if not grouped:
        raise ValueError("No same-name video/ASS pairs found in source_root")
    for key, pair in grouped.items():
        if set(pair) != {"ass_path", "media_path"}:
            raise ValueError(f"Missing same-name video or ASS: {key}")
        if pair["ass_path"].parent != pair["media_path"].parent:
            raise ValueError(f"Same-name video and ASS must be in the same directory: {key}")

    def identify(pair: dict) -> dict:
        return {**pair, "video_sha256": sha256_file(pair["media_path"]),
                "ass_sha256": sha256_file(pair["ass_path"])}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(identify, grouped.values()))


def load_curated_sources(manifest_path: Path, source_root: Path, provenance_root: Path,
                         workers: int = 4) -> dict[Path, dict]:
    """Validate archived pairs, coverage and merge provenance before producing any training outputs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2 or manifest.get("status") != "complete" or not manifest.get("items"):
        raise ValueError("Curated source manifest must be a completed, nonempty schema version 2 archive")
    pairs = discover_pairs(source_root, workers)
    by_hash = {}
    for pair in pairs:
        digest = pair["video_sha256"]
        if digest in by_hash:
            raise ValueError(f"Duplicate video content in source_root: {pair['media_path']}")
        by_hash[digest] = pair
    expected = [item["video_sha256"] for item in manifest["items"]]
    if len(set(expected)) != len(expected):
        raise ValueError("Duplicate video content in source_manifest")
    if set(by_hash) != set(expected):
        raise ValueError("Source video hash mismatch or unregistered/missing pairs; synchronize source_manifest first")
    entries = []
    for item in manifest["items"]:
        for value in (item["ass_path"], item["video_path"]):
            if PurePosixPath(value).is_absolute() or PureWindowsPath(value).drive or ".." in PurePosixPath(value).parts:
                raise ValueError(f"Manifest source path must be relative and contained: {value}")
        pair = by_hash[item["video_sha256"]]
        ass_path, media_path = pair["ass_path"], pair["media_path"]
        if pair["ass_sha256"] != item["ass_sha256"]:
            raise ValueError(f"Curated source hash mismatch: {ass_path}")
        if item.get("label_quality") != "checked_gold" or not item.get("source_ass_documents"):
            raise ValueError(f"Curated pair lacks checked-source provenance: {item['ass_path']}")
        duration = item["duration_seconds"]
        known = item["known_ranges"]
        if not math.isfinite(duration) or duration <= 0 or not known:
            raise ValueError(f"Curated pair has no valid checked coverage: {item['ass_path']}")
        unknown = unknown_ranges(known, duration)
        if known != merge_ranges(known) or unknown != item["unknown_ranges"]:
            raise ValueError(f"Curated coverage is not canonical or complementary: {item['ass_path']}")
        completeness = "partial" if unknown else "complete"
        if item["completeness"] != completeness:
            raise ValueError(f"Curated completeness disagrees with coverage: {item['ass_path']}")
        provenance_path = None
        if item["merge_method"] == "checked_parts_preserve_original_events":
            provenance_path = _archive_path(provenance_root, item["merge_provenance_path"])
        elif item["merge_method"] != "single_checked_source" or len(item["source_ass_documents"]) != 1:
            raise ValueError(f"Unsupported curated merge method: {item['ass_path']}")
        entries.append({"item": item, "ass_path": ass_path, "media_path": media_path,
                        "provenance_path": provenance_path, "original_lines": {}})

    def verify(entry: dict) -> dict:
        item = entry["item"]
        if entry["provenance_path"] is not None:
            provenance = json.loads(entry["provenance_path"].read_text(encoding="utf-8"))
            if (provenance.get("schema_version") != 1 or provenance["output_sha256"] != item["ass_sha256"]
                    or provenance["ass_path"] != item["ass_path"] or provenance["video_path"] != item["video_path"]):
                raise ValueError(f"Merge provenance does not describe this pair: {item['ass_path']}")
            original_root = PurePosixPath(manifest["source_root"].replace("\\", "/"))
            documents = {str(original_root / document["source_ass"]): document for document in item["source_ass_documents"]}
            reported = {source["path"]: source["sha256"] for source in provenance["sources"]}
            if reported != {path: document["sha256"] for path, document in documents.items()}:
                raise ValueError(f"Merge provenance source hashes disagree: {item['ass_path']}")
            for row in provenance["event_provenance"]:
                document = documents[row["source_path"]]
                if row["output_line"] in entry["original_lines"] or row["source_line"] < 1:
                    raise ValueError(f"Invalid merge provenance line: {item['ass_path']}")
                entry["original_lines"][row["output_line"]] = {
                    "ass_path": document["source_ass"], "ass_sha256": document["sha256"], "line": row["source_line"]}
            entry["provenance"] = provenance
        return entry

    with ThreadPoolExecutor(max_workers=workers) as pool:
        verified = list(pool.map(verify, entries))
    print(f"curated archive: {len(verified)} video/ASS pairs verified", flush=True)
    return {entry["ass_path"]: entry for entry in verified}


def validate_curated_media(entry: dict, recording: dict) -> None:
    """Require the probed media timeline and audio track to agree with the checked archive."""
    item = entry["item"]
    if (not math.isclose(recording["duration_seconds"], item["duration_seconds"], abs_tol=1e-6, rel_tol=0)
            or recording["audio_stream_index"] != item["audio_stream_index"]):
        raise ValueError(f"Curated media timeline or audio stream changed: {item['video_path']}")


def attach_merge_provenance(entry: dict, document: dict, events: list[dict]) -> None:
    """Keep both the organized ASS location and the original part's line on every recovered association."""
    if entry["provenance_path"] is None:
        return
    lines = entry["original_lines"]
    if set(lines) != {event["line"] for event in document["events"]}:
        raise ValueError(f"Merge provenance does not cover every ASS event: {entry['ass_path']}")
    for event in events:
        for source in (event["source"], *event["aliases"]):
            source["original_source"] = lines[source["line"]]
            if "frame_lines" in source:
                source["original_frame_sources"] = [lines[line] for line in source["frame_lines"]]
