"""Read media metadata and produce aligned PCM only inside the corpus workspace."""

from __future__ import annotations

import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .waveform import align_float_wave, inspect_wave

MEDIA_EXTENSIONS = {".mp4", ".mkv", ".mov", ".m4v", ".mp3", ".m4a", ".wav", ".flac"}


def fingerprint_inventory_signature(media: list[dict], *, legacy: bool = False) -> str:
    fields = ("id", "size_bytes", "mtime_ns")
    if not legacy:
        fields += ("audio_stream_index",)
    identity = [{key: item.get(key) for key in fields} for item in media]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def stable_id(prefix: str, value: str) -> str:
    return prefix + "_" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_media(path: Path, root: Path, audio_stream_index: int | None = None) -> dict:
    """Resolve an absolute FFmpeg stream index, or the first audio stream if unspecified."""
    process = subprocess.run([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,start_time:stream=index,codec_type,codec_name,sample_rate,channels,start_time,duration",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    information = json.loads(process.stdout)
    audio = [stream for stream in information.get("streams", []) if stream.get("codec_type") == "audio"]
    if not audio:
        raise ValueError(f"Media has no audio stream: {path}")
    selected = audio[0] if audio_stream_index is None else next(
        (stream for stream in audio if stream["index"] == audio_stream_index), None)
    if selected is None or (audio_stream_index is not None and type(audio_stream_index) is not int):
        raise ValueError(f"Selected index {audio_stream_index} is not an audio stream in {path}")
    relative = path.relative_to(root).as_posix()
    stat = path.stat()
    return {
        "id": stable_id("rec", relative), "media_path": str(path), "relative_path": relative,
        "project": "/".join(path.relative_to(root).parts[:2]),
        "duration_seconds": float(information["format"]["duration"]),
        "source_audio_start_seconds": float(selected.get("start_time", 0)),
        "source_format_start_seconds": float(information["format"].get("start_time", 0)),
        "source_sample_rate": int(selected["sample_rate"]), "source_channels": selected["channels"],
        "source_audio_codec": selected["codec_name"], "audio_stream_index": selected["index"],
        "default_audio_stream_index": audio[0]["index"],
        "video_stream_count": sum(stream.get("codec_type") == "video" for stream in information["streams"]),
        "audio_stream_count": len(audio), "size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
    }


def inventory_media(root: Path, cache_path: Path, workers: int = 4,
                    audio_streams: dict[Path, int] | None = None, excluded: set[Path] | None = None) -> list[dict]:
    cache = {item["media_path"]: item for item in json.loads(cache_path.read_text())} if cache_path.exists() else {}
    paths = sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS
                   and (not excluded or path.resolve() not in excluded))
    def inspect(path: Path) -> dict:
        previous = cache.get(str(path))
        stat = path.stat()
        selected = (audio_streams or {}).get(path)
        if selected is not None and (type(selected) is not int or selected < 0):
            raise ValueError(f"Invalid audio stream index: {selected}")
        if (previous and previous.get("size_bytes") == stat.st_size and previous.get("mtime_ns") == stat.st_mtime_ns
                and previous.get("audio_stream_index") == (selected if selected is not None
                                                          else previous.get("default_audio_stream_index"))):
            return previous
        return probe_media(path, root, selected)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(inspect, paths))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def extract_audio(recording: dict, workspace: Path, sample_rate: int = 16000) -> dict:
    target = workspace / "data" / "processed" / "audio" / (recording["id"] + ".wav")
    stamp = target.with_suffix(".json")
    source_signature = {key: recording[key] for key in ("media_path", "size_bytes", "mtime_ns", "audio_stream_index")}
    source_signature["sample_rate"] = sample_rate
    source_signature["audio_contract"] = "pcm-f32le-media-zero-v1"
    source_signature["duration_seconds"] = recording["duration_seconds"]
    existing = json.loads(stamp.read_text()) if stamp.exists() else {}
    if not target.exists() or existing.get("source") != source_signature:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".partial.wav")
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-copyts", "-start_at_zero",
            "-i", recording["media_path"], "-map", f"0:{recording['audio_stream_index']}",
            "-vn", "-af", f"aresample={sample_rate}:async=1:first_pts=0,apad=whole_dur={recording['duration_seconds']:.6f}",
            "-t", f"{recording['duration_seconds']:.6f}", "-ac", "1",
            "-c:a", "pcm_f32le", str(temporary),
        ], check=True, capture_output=True)
        temporary.replace(target)
        existing = {"source": source_signature, "audio_sha256": sha256_file(target)}
        stamp.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    expected_frames = round(recording["duration_seconds"] * sample_rate)
    information = inspect_wave(target)
    align_float_wave(target, expected_frames, sample_rate)
    if information["frames"] != expected_frames:
        existing["audio_sha256"] = sha256_file(target)
    existing["audio_frame_count"] = expected_frames
    existing["media_duration_seconds"] = recording["duration_seconds"]
    stamp.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n")
    return {"audio_path": target.relative_to(workspace).as_posix(), "sample_rate": sample_rate,
            "audio_origin_seconds": 0.0, "audio_frame_count": expected_frames, "audio_sha256": existing["audio_sha256"],
            "audio_sample_format": "float32", "audio_codec": "pcm_f32le", "audio_contract": "pcm-f32le-media-zero-v1"}
