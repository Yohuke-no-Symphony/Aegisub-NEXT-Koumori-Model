"""Export disposable audition clips from the same verified labels and stream used for training."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from .ass import read_ass
from .curated import curated_events, load_curated_sources, resolve_config_path, validate_curated_media
from .media import extract_audio, probe_media, sha256_file
from .quarantine import Quarantine

_RATE = 16000


def _clips(events: list[dict]):
    """Keep simultaneous turns on a single piece of PCM with separate ASS lines."""
    group, end = [], 0.
    for event in sorted(events, key=lambda row: (row["start"], row["end"])):
        if group and event["start"] >= end:
            yield group
            group = []
        group.append(event)
        end = max(end, event["end"])
    if group:
        yield group


def _category(events: list[dict], multi: bool) -> str:
    if any(row["domain"] == "singing" for row in events):
        return "singing"
    return "multi" if multi or len(events) > 1 else "ordinary"


def _timestamp(centiseconds: int) -> str:
    minutes, cs = divmod(centiseconds, 6000)
    return f"{minutes // 60}:{minutes % 60:02d}:{cs // 100:02d}.{cs % 100:02d}"


def _write_ass(path: Path, events: list[dict], start: float) -> None:
    lines = [
        "[Script Info]", "ScriptType: v4.00+", "PlayResX: 1280", "PlayResY: 720", "",
        "[Aegisub Project Garbage]", f"Audio File: {path.with_suffix('.wav').name}", "",
        "[V4+ Styles]",
        ("Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
         "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
         "MarginL, MarginR, MarginV, Encoding"),
        "Style: Default,Arial,40,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,2,20,20,30,1",
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for row in events:
        role = row.get("role", row["source"]["actor"]).replace(",", "，").replace("\r", " ").replace("\n", " ")
        left = round((row["start"] - start) * 100)
        right = max(left + 1, round((row["end"] - start) * 100))
        lines.append(f"Dialogue: 0,{_timestamp(left)},{_timestamp(right)},Default,{role},0,0,0,,{row['source']['text']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig", newline="\r\n")


def _export_source(entry: dict, source: Path, stage: Path, tolerance: float,
                   category: str | None, filters: dict) -> list[dict]:
    from scipy.io import wavfile

    item, media = entry["item"], entry["media_path"]
    events, _, _ = curated_events(entry, read_ass(entry["ass_path"]), tolerance)
    roles = {row["role"] for row in events if row.get("role")}
    multi = len(roles) > 1 or any(row.get("group") for row in events)
    groups = [rows for rows in _clips(events)
              if (category is None or _category(rows, multi) == category)
              and any(all(row.get(field) == value for field, value in filters.items()) for row in rows)]
    if not groups:
        return []
    recording = probe_media(media, source, item["audio_stream_index"])
    validate_curated_media(entry, recording)
    result = []
    with TemporaryDirectory(dir=stage.parent) as temp:
        audio = extract_audio(recording, Path(temp), _RATE)
        rate, samples = wavfile.read(Path(temp) / audio["audio_path"], mmap=True)
        for rows in groups:
            start, end = rows[0]["start"], max(event["end"] for event in rows)
            begin, stop = round(start * rate), round(end * rate)
            if not 0 <= begin < stop <= len(samples):
                raise ValueError(f"Clip outside decoded PCM: {media}")
            kind = _category(rows, multi)
            clip = stage / kind / f"{item['video_sha256'][:16]}_{begin}_{stop}.wav"
            clip.parent.mkdir(exist_ok=True)
            if clip.exists():
                raise ValueError("Duplicate export clip identity")
            wavfile.write(clip, rate, samples[begin:stop])
            _write_ass(clip.with_suffix(".ass"), rows, start)
            result.append({"category": kind, "media": media.relative_to(source).as_posix(),
                           "media_sha256": item["video_sha256"], "audio_stream_index": item["audio_stream_index"],
                           "mapping_profile_sha256": item.get("mapping_profile_sha256"),
                           "ass_sha256": item["ass_sha256"], "start": start, "end": end,
                           "start_sample": begin, "end_sample": stop,
                           "wav": clip.relative_to(stage).as_posix(), "ass": clip.with_suffix(".ass").relative_to(stage).as_posix(),
                           "labels": [{**{key: row.get(key) for key in ("start", "end", "role", "domain", "language", "group")},
                                       "line": row["source"]["line"]} for row in rows]})
        del samples
    if sha256_file(media) != item["video_sha256"]:
        raise ValueError("Media changed during export")
    return result


def export_segments(config: Path, output: Path, *, media: str | None = None, category: str | None = None,
                    domain: str | None = None, role: str | None = None, language: str | None = None,
                    group: bool = False) -> dict:
    """Publish a new, non-training collection without copying entire source files into it."""
    config = config.resolve()
    root = config.parent.parent
    settings = json.loads(config.read_text(encoding="utf-8"))
    source = resolve_config_path(config, settings["source_root"])
    manifest = resolve_config_path(config, settings["source_manifest"])
    provenance = resolve_config_path(config, settings.get("source_provenance_root", ".."))
    if output.is_symlink() or output.exists():
        raise ValueError("Use a new export directory")
    output = output.resolve()
    protected = [source, root / "data", root / "configs", root / "artifacts/model",
                 root / "artifacts/corpora", root / "artifacts/prepared", root / "artifacts/runs"]
    if any(output.is_relative_to(path) or path.is_relative_to(output) for path in protected):
        raise ValueError("Export directory must be separate from source, training and model directories")
    manifest_hash = sha256_file(manifest)
    quarantine = Quarantine.read(root)
    with redirect_stdout(sys.stderr):
        entries = load_curated_sources(manifest, source, provenance, int(settings.get("workers", 4)), project_root=root)
    entries, excluded = quarantine.select(entries)
    if media is not None and (media in quarantine.items or (source / media).resolve() in excluded):
        raise ValueError("Quarantined media cannot be exported")
    selected = [entry for entry in entries.values() if media is None or media == entry["item"]["video_sha256"]
                or Path(media) in (entry["media_path"].relative_to(source), entry["media_path"])]
    if media is not None and len(selected) != 1:
        raise ValueError("Choose one registered media SHA256 or registered path relative to source_root")
    filters = {field: value for field, value in (("domain", domain), ("role", role), ("language", language),
                                                ("group", True if group else None)) if value is not None}
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent, prefix=".export-") as temp:
        stage = Path(temp) / "clips"
        stage.mkdir()
        segments = []
        for entry in selected:
            segments.extend(_export_source(entry, source, stage, settings.get("bilingual_tolerance_seconds", .1),
                                           category, filters))
        if not segments:
            raise ValueError("No supervised segments matched the selected filters")
        result = {"schema_version": 1, "output": str(output), "count": len(segments), "training_input": False,
                  "sample_rate": _RATE, "categories": dict(Counter(clip["category"] for clip in segments)),
                  "source_manifest_sha256": manifest_hash, "quarantine_sha256": quarantine.sha256, **quarantine.report()}
        (stage / "segments.json").write_text(json.dumps({**result, "segments": segments}, ensure_ascii=False,
                                                        allow_nan=False, indent=2) + "\n", encoding="utf-8")
        quarantine.check_current()
        if output.is_symlink() or output.exists() or sha256_file(manifest) != manifest_hash:
            raise ValueError("Source manifest or destination changed during export")
        stage.rename(output)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export disposable WAV and ASS clips by recording or label")
    parser.add_argument("--config", type=Path, default=Path("configs/corpus.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media", help="Registered SHA256 or path relative to source_root")
    parser.add_argument("--category", choices=("ordinary", "multi", "singing"))
    parser.add_argument("--domain", choices=("speech", "singing", "unknown"))
    parser.add_argument("--role")
    parser.add_argument("--language")
    parser.add_argument("--group", action="store_true")
    try:
        result = export_segments(**vars(parser.parse_args(argv)))
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(2, f"Segment export failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
