"""Validate prepared manifests and local copies without changing source samples."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .media import sha256_file
from .waveform import inspect_wave


def validate_corpus(workspace: str | Path, *, verify_audio: bool = True) -> dict:
    """Check timeline bounds, whole-source isolation, copied labels, and aligned PCM hashes."""
    workspace = Path(workspace).resolve()
    manifest_directory = workspace / "data/manifests"
    read = lambda name: [json.loads(line) for line in (manifest_directory / name).read_text(encoding="utf-8").splitlines()]
    recordings = read("recordings.jsonl")
    segments = read("segments.jsonl")
    by_id = {recording["id"]: recording for recording in recordings}
    problems = []
    for label, items in (("recordings", recordings), ("segments", segments)):
        if len({item["id"] for item in items}) != len(items):
            problems.append({"reason": "duplicate_id", "manifest": label})
    groups = defaultdict(set)
    for recording in recordings:
        identifier = recording["id"]
        groups[recording["source_group_id"]].add(recording["split"])
        duration = recording["duration_seconds"]
        for interval in recording["known_ranges"]:
            if not 0 <= interval["start"] < interval["end"] <= duration:
                problems.append({"reason": "invalid_known_range", "recording_id": identifier, "range": interval})
        if recording["audio_origin_seconds"] != 0:
            problems.append({"reason": "nonzero_audio_origin", "recording_id": identifier})
        if not verify_audio:
            continue
        audio_path = (workspace / recording["audio_path"]).resolve()
        if not audio_path.is_relative_to(workspace):
            problems.append({"reason": "generated_audio_outside_workspace", "recording_id": identifier})
            continue
        expected_frames = round(duration * recording["sample_rate"])
        information = inspect_wave(audio_path)
        if (information["frames"], information["channels"], information["bits"], information["sample_rate"], information["encoding"]) != (expected_frames, 1, 32, recording["sample_rate"], 3):
            problems.append({"reason": "unexpected_audio_format_or_length", "recording_id": identifier})
        if recording.get("audio_sample_format") != "float32" or recording.get("audio_contract") != "pcm-f32le-media-zero-v1":
            problems.append({"reason": "audio_encoding_contract_mismatch", "recording_id": identifier})
        if recording["audio_frame_count"] != expected_frames or sha256_file(audio_path) != recording["audio_sha256"]:
            problems.append({"reason": "audio_manifest_mismatch", "recording_id": identifier})
    for group, splits in groups.items():
        if len(splits) != 1:
            problems.append({"reason": "source_group_crosses_splits", "source_group_id": group})
    for segment in segments:
        recording = by_id.get(segment["recording_id"])
        if recording is None:
            problems.append({"reason": "missing_recording", "segment_id": segment["id"]})
            continue
        if not 0 <= segment["start"] < segment["end"] <= recording["duration_seconds"]:
            problems.append({"reason": "segment_outside_media", "segment_id": segment["id"]})
        if not any(interval["start"] <= segment["start"] and segment["end"] <= interval["end"] for interval in recording["known_ranges"]):
            problems.append({"reason": "segment_outside_known_range", "segment_id": segment["id"]})
        if segment["split"] != recording["split"] or segment["source_group_id"] != recording["source_group_id"]:
            problems.append({"reason": "segment_recording_mapping_mismatch", "segment_id": segment["id"]})
    selected = json.loads((workspace / "data/selected/index.json").read_text(encoding="utf-8"))
    for item in selected:
        path = (workspace / item["selected_path"]).resolve()
        if not path.is_relative_to(workspace):
            problems.append({"reason": "selected_ass_outside_workspace", "path": item["selected_path"]})
            continue
        for candidate in (path, Path(item["source_path"])):
            if sha256_file(candidate) != item["sha256"]:
                problems.append({"reason": "ass_source_or_copy_changed", "path": str(candidate)})
    return {"valid": not problems, "recordings": len(recordings), "segments": len(segments),
            "source_groups": len(groups), "selected_ass_copies": len(selected),
            "verified_audio_pcm_hashes": len(recordings) if verify_audio else 0,
            "manifest_sha256": {name: sha256_file(manifest_directory / name) for name in ("recordings.jsonl", "segments.jsonl")},
            "problems": problems}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate prepared corpus integrity and source-group isolation")
    parser.add_argument("--workspace", default=".")
    parser.add_argument("--skip-audio", action="store_true")
    args = parser.parse_args(argv)
    result = validate_corpus(args.workspace, verify_audio=not args.skip_audio)
    target = Path(args.workspace) / "artifacts/reports/corpus_integrity.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
