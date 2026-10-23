"""Register explicitly checked video/ASS pairs in the active, project-contained source archive."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import unicodedata
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath

from .ass import read_ass, recover_events
from .curated import VIDEO_EXTENSIONS, load_curated_sources
from .media import MEDIA_EXTENSIONS, probe_media, sha256_file
from .merge_ass import unknown_ranges
from .registration_transaction import contained_path, publish_files, registration_lock
from .splits import merge_ranges

DOMAINS = ("speech", "singing", "mixed", "unknown")
_MEDIA_KEYS = {"audio file", "video file"}
_HEADER_SECTIONS = {"[script info]", "[aegisub project garbage]"}


def _json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _fold(value: str) -> str:
    return unicodedata.normalize("NFC", value).casefold()


def _title(value: str) -> str:
    if (not isinstance(value, str) or not value or value != value.strip() or value.endswith(".")
            or value in {".", ".."} or len(value.encode("utf-8")) > 200
            or re.search(r'[<>:"/\\|?*\x00-\x1f\x7f]', value)
            or re.fullmatch(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", value, re.IGNORECASE)):
        raise ValueError("Sample title must be a nonempty, portable Windows/macOS directory name")
    return unicodedata.normalize("NFC", value)


def _configured_paths(config_path: Path, config: dict) -> tuple[Path, Path, Path, Path]:
    project = config_path.parent.parent
    values = [config.get("source_root"), config.get("source_manifest"), config.get("source_provenance_root", "..")]
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Registration needs configured source_root, source_manifest and project provenance paths")
    paths = [contained_path(project, Path(os.path.abspath(config_path.parent / value))) for value in values]
    source, manifest, provenance = paths
    generated = [project / value for value in (
        "artifacts", "data/inventory", "data/selected", "data/manifests", "data/processed",
        "data/source-provenance", "data/.sample-register", "configs",
    )]
    if source == project or any(source.is_relative_to(root) or root.is_relative_to(source) for root in generated):
        raise ValueError("Project source_root must not overlap generated data, provenance, artifacts or configuration")
    if manifest == project or manifest.is_relative_to(source) or any(manifest.is_relative_to(root) for root in generated):
        raise ValueError("Project source_manifest must be separate from source pairs and generated outputs")
    return project, source, manifest, provenance


def _probe_video(path: Path) -> dict:
    try:
        process = subprocess.run([
            "ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=index", "-of", "json", str(path),
        ], check=True, capture_output=True, text=True)
        if not json.loads(process.stdout).get("streams"):
            raise ValueError(f"Media has no video stream: {path}")
        result = probe_media(path, path.parent)
    except (subprocess.CalledProcessError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(f"Cannot probe the supplied video and audio stream: {path}") from error
    if not math.isfinite(result["duration_seconds"]) or result["duration_seconds"] <= 0:
        raise ValueError("Video duration must be positive and finite")
    return result


def _document(path: Path, raw: bytes) -> tuple[dict, list[dict], dict]:
    text = raw.decode("utf-8-sig")
    sections, section, styles, style_fields, event_fields, references = [], "", set(), [], [], {}
    event_rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("["):
            section = line.strip().lower()
            if not section.endswith("]") or section in sections:
                raise ValueError(f"Invalid or repeated ASS section: {path}:{number}")
            sections.append(section)
        elif section in _HEADER_SECTIONS and ":" in line and not line.lstrip().startswith(";"):
            key, value = line.split(":", 1)
            if key.strip().lower() in _MEDIA_KEYS:
                reference_key = (section, key.strip().lower())
                if reference_key in references:
                    raise ValueError(f"Ambiguous ASS media reference: {path}:{number}")
                references[reference_key] = value.strip()
        elif section == "[v4+ styles]":
            if line.startswith("Format:"):
                if style_fields:
                    raise ValueError("ASS style Format must be unambiguous")
                style_fields = [field.strip().lower() for field in line.split(":", 1)[1].split(",")]
                if "name" not in style_fields or len(set(style_fields)) != len(style_fields):
                    raise ValueError("ASS style Format requires a unique Name field")
            elif line.startswith("Style:"):
                fields = line.split(":", 1)[1].strip().split(",", len(style_fields) - 1)
                if not style_fields or len(fields) != len(style_fields):
                    raise ValueError(f"Malformed ASS style: {path}:{number}")
                name = fields[style_fields.index("name")].strip()
                if not name or name in styles:
                    raise ValueError(f"Duplicate or empty ASS style: {path}:{number}")
                styles.add(name)
        elif section == "[events]":
            if line.startswith("Format:"):
                if event_fields:
                    raise ValueError("ASS event Format must be unambiguous")
                event_fields = [field.strip().lower() for field in line.split(":", 1)[1].split(",")]
                if (not {"start", "end", "text", "style", "effect"} <= set(event_fields)
                        or event_fields[-1] != "text" or len(set(event_fields)) != len(event_fields)):
                    raise ValueError("ASS event Format requires unique Start/End/Style/Effect fields and Text last")
            elif line.startswith(("Dialogue:", "Comment:")):
                if not event_fields:
                    raise ValueError("ASS event Format must precede all events")
                values = line.split(":", 1)[1].lstrip().split(",", len(event_fields) - 1)
                if len(values) != len(event_fields):
                    raise ValueError(f"Malformed ASS event: {path}:{number}")
                for key in ("start", "end"):
                    if not re.fullmatch(r"\d+:[0-5]\d:[0-5]\d(?:\.\d{1,3})?", values[event_fields.index(key)].strip()):
                        raise ValueError(f"Invalid ASS timestamp: {path}:{number}")
                event_rows.append((number, line))
    if not {"[script info]", "[v4+ styles]", "[events]"} <= set(sections) or not styles or not event_rows:
        raise ValueError("A checked ASS needs Script Info, styles and authored events")
    document = read_ass(path)
    if document["sha256"] != _sha(raw):
        raise ValueError("ASS input changed while it was being read")
    if len(document["events"]) != len(event_rows):
        raise ValueError("ASS event layout is ambiguous")
    for event in document["events"]:
        if event["kind"] == "Dialogue" and event.get("style", "").strip() not in styles:
            raise ValueError(f"Undefined dialogue style: {path}:{event['line']}")
        if not all(math.isfinite(event[key]) and event[key] >= 0 for key in ("start", "end")):
            raise ValueError(f"Invalid ASS interval: {path}:{event['line']}")
    recovered, _ = recover_events(document)
    if not recovered:
        raise ValueError("ASS has no recoverable authored vocal intervals")
    return document, recovered, {f"{section}:{key}": value for (section, key), value in references.items()}


def _pairing_evidence(video: Path, ass: Path, digest: str, references: dict, existing: dict | None) -> dict:
    accepted = {_fold(video.name)}
    if existing:
        accepted.add(_fold(Path(existing["video_path"]).name))
    declared = [value for value in references.values() if value and value != "?video"]
    for reference in declared:
        basename = reference.replace("\\", "/").rsplit("/", 1)[-1]
        if _fold(basename) not in accepted:
            raise ValueError(f"ASS references a different video: {reference}")
        local = Path(reference) if Path(reference).is_absolute() else ass.parent / reference.replace("\\", "/")
        if (os.name == "nt" or not PureWindowsPath(reference).drive) and local.is_file() and sha256_file(local) != digest:
            raise ValueError("ASS media reference resolves to different video content")
    if not declared and _fold(video.stem) != _fold(ass.stem):
        raise ValueError("ASS without a media reference must have exactly the same stem as the supplied video")
    return {"method": "explicit_inputs_reference_and_sha256" if declared else "explicit_inputs_same_stem_and_sha256",
            "references": references, "video_sha256": digest,
            "acoustic_alignment_verified": False}


def _rewrite_headers(raw: bytes, video_name: str) -> tuple[bytes, list[dict]]:
    lines = raw.decode("utf-8-sig").splitlines(keepends=True)
    newline = "\r\n" if b"\r\n" in raw else "\r" if b"\r" in raw and b"\n" not in raw else "\n"
    output, section, present = [], "", set()
    garbage = any(line.strip().lower() == "[aegisub project garbage]" for line in lines)

    def complete_header() -> None:
        if section == "[aegisub project garbage]":
            for key in ("Audio File", "Video File"):
                if key.lower() not in present:
                    if output and not output[-1].endswith(("\n", "\r")):
                        output[-1] += newline
                    output.append(f"{key}: {video_name}{newline}")
        elif section == "[script info]" and not garbage:
            if output and not output[-1].endswith(("\n", "\r")):
                output[-1] += newline
            output.extend([f"[Aegisub Project Garbage]{newline}", f"Audio File: {video_name}{newline}",
                           f"Video File: {video_name}{newline}"])

    for line in lines:
        if line.strip().startswith("["):
            complete_header()
            section = line.strip().lower()
            present = set()
        if section in _HEADER_SECTIONS and ":" in line and not line.lstrip().startswith(";"):
            key = line.split(":", 1)[0].strip().lower()
            if key in _MEDIA_KEYS:
                present.add(key)
                suffix = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else "\r" if line.endswith("\r") else ""
                line = f"{'Audio File' if key == 'audio file' else 'Video File'}: {video_name}{suffix}"
        output.append(line)
    complete_header()
    content = "".join(output).encode("utf-8")
    if raw.startswith(b"\xef\xbb\xbf"):
        content = b"\xef\xbb\xbf" + content
    old_events = [(number, line) for number, line in enumerate(raw.decode("utf-8-sig").splitlines(keepends=True), 1)
                  if line.startswith(("Dialogue:", "Comment:"))]
    new_events = [(number, line) for number, line in enumerate(content.decode("utf-8-sig").splitlines(keepends=True), 1)
                  if line.startswith(("Dialogue:", "Comment:"))]
    if [line for _, line in old_events] != [line for _, line in new_events]:
        raise ValueError("Registration must preserve every authored ASS event record exactly")
    return content, [{"source_line": old[0], "output_line": new[0]} for old, new in zip(old_events, new_events)]


def _coverage(fully_checked: bool, ranges: list[dict] | None, duration: float, events: list[dict]) -> list[dict]:
    if not isinstance(fully_checked, bool) or fully_checked == (ranges is not None):
        raise ValueError("Choose exactly one explicit coverage declaration: fully_checked or checked_ranges")
    if fully_checked:
        return [{"start": 0.0, "end": float(duration)}]
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("checked_ranges must be a nonempty JSON array of {start,end} in media seconds")
    for interval in ranges:
        if not isinstance(interval, dict) or set(interval) != {"start", "end"} or any(
                isinstance(interval[key], bool) or not isinstance(interval[key], (int, float)) for key in ("start", "end")):
            raise ValueError("Each checked range must contain numeric start and end seconds")
    unknown_ranges(ranges, duration)
    known = merge_ranges([{"start": float(interval["start"]), "end": float(interval["end"])} for interval in ranges])
    if not any(interval["start"] <= event["start"] and event["end"] <= interval["end"]
               for interval in known for event in events):
        raise ValueError("Checked ranges contain no complete recoverable vocal interval")
    return known


def _load_archive(manifest_path: Path, source_root: Path, provenance_root: Path, project: Path, workers: int) -> dict:
    if source_root.exists() and any(path.is_file() and path.suffix.lower() in MEDIA_EXTENSIONS - VIDEO_EXTENSIONS
                                    for path in source_root.rglob("*")):
        raise ValueError("The registered source directory contains unsupported unpaired audio files")
    if not manifest_path.exists():
        if source_root.exists() and any(path.is_file() for path in source_root.rglob("*")):
            raise ValueError("Without a source_manifest the source directory must be empty; found unregistered files")
        return {"schema_version": 2, "status": "complete", "source_root": ".", "items": []}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with redirect_stdout(sys.stderr):
        entries = load_curated_sources(manifest_path, source_root, provenance_root, workers)
    for entry in entries.values():
        item = entry["item"]
        for field, actual in (("video_path", entry["media_path"]), ("ass_path", entry["ass_path"])):
            configured = contained_path(project, source_root / item[field])
            if configured != actual:
                raise ValueError("Active manifest paths differ from discovered pairs; synchronize the source layout first")
        if item.get("registration_provenance_path"):
            report_path = contained_path(project, project / item["registration_provenance_path"])
            if sha256_file(report_path) != item.get("registration_provenance_sha256"):
                raise ValueError("Registration provenance hash mismatch")
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if (report.get("status") != "complete" or report.get("schema_version") != 1
                    or any(report.get(field) != item[field] for field in ("video_path", "ass_path", "video_sha256",
                                                                         "known_ranges", "unknown_ranges", "domain"))
                    or report.get("output_ass_sha256") != item["ass_sha256"]
                    or report.get("revision") != item.get("registration_revision")):
                raise ValueError("Registration provenance does not describe the active source pair")
            for relative, digest in report["archived_files"].items():
                path = contained_path(project, project / relative)
                if sha256_file(path) != digest:
                    raise ValueError("Archived registration source hash mismatch")
    return manifest


def _result(status: str, item: dict, manifest_path: Path, project: Path, source_root: Path) -> dict:
    return {"status": status, "manifest": manifest_path.relative_to(project).as_posix(),
            "source_root": source_root.relative_to(project).as_posix(),
            **{key: item[key] for key in ("file_key", "video_sha256", "ass_sha256",
                                         "known_ranges", "unknown_ranges", "completeness", "domain")},
            "video_path": (source_root / item["video_path"]).relative_to(project).as_posix(),
            "ass_path": (source_root / item["ass_path"]).relative_to(project).as_posix(),
            "registration_provenance_path": item.get("registration_provenance_path"),
            "prepared_data_updated": False, "training_started": False}


def register_sample(config_path: str | Path = "configs/corpus.json", *, video: str | Path, ass: str | Path,
                    title: str, domain: str, fully_checked: bool = False, checked_ranges: list[dict] | None = None,
                    replace_ass: bool = False) -> dict:
    """Copy one checked pair into the active archive, or explicitly revise its ASS without retiming.

    Coverage is an explicit editorial declaration, not acoustic acceptance. ``speech``/``singing``
    apply to every recovered interval during preparation; ``mixed``/``unknown`` retain style-derived
    interval domains. Existing videos keep their title directory. Revisions archive the old ASS,
    old item and complete prior active manifest under ``data/source-provenance``. Historical runs
    and prepared datasets are never rewritten. All paths in the returned result are project-relative.
    """
    config_path = Path(config_path).resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes)
    project, source_root, manifest_path, provenance_root = _configured_paths(config_path, config)
    title = _title(title)
    if domain not in DOMAINS:
        raise ValueError(f"domain must be one of {DOMAINS}")
    if not isinstance(replace_ass, bool):
        raise TypeError("replace_ass must be an explicit boolean")
    video, ass = Path(video).resolve(), Path(ass).resolve()
    if not video.is_file() or video.suffix.lower() not in VIDEO_EXTENSIONS or not ass.is_file() or ass.suffix.lower() != ".ass":
        raise ValueError("Registration requires one existing supported video and one ASS file")
    with registration_lock(project):
        manifest = _load_archive(manifest_path, source_root, provenance_root, project, int(config.get("workers", 4)))
        before_manifest = manifest_path.read_bytes() if manifest_path.exists() else None
        video_sha = sha256_file(video)
        original = ass.read_bytes()
        document, events, references = _document(ass, original)
        existing = next((item for item in manifest["items"] if item["video_sha256"] == video_sha), None)
        key = "nano_" + video_sha[:12]
        for item in manifest["items"]:
            if item["video_sha256"] != video_sha and item["video_sha256"][:12] == video_sha[:12]:
                raise ValueError("Video SHA-256 short-ID collision; refusing an ambiguous nano filename")
        if existing:
            video_path = contained_path(project, source_root / existing["video_path"])
            ass_path = contained_path(project, source_root / existing["ass_path"])
            if _fold(video_path.parent.name) != _fold(title):
                raise ValueError(f"Registered video keeps its existing title directory: {video_path.parent.name}")
        else:
            nano = contained_path(project, source_root / "nano")
            if nano.exists():
                for child in nano.iterdir():
                    if _fold(child.name) == _fold(title) and child.name != title:
                        raise ValueError("Sample title collides with an existing directory after case/Unicode normalization")
            video_path = contained_path(project, nano / title / (key + video.suffix.lower()))
            ass_path = contained_path(project, video_path.with_suffix(".ass"))
            if video_path.exists() or ass_path.exists():
                raise ValueError("Canonical pair path already exists without this content identity")
        evidence = _pairing_evidence(video, ass, video_sha, references, existing)
        media = _probe_video(video)
        duration = media["duration_seconds"]
        if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError("Video duration must be positive and finite")
        if any(event["start"] < 0 or event["end"] > duration for event in events):
            raise ValueError("Recoverable ASS intervals lie outside the supplied video timeline")
        known = _coverage(fully_checked, checked_ranges, duration, events)
        unknown = unknown_ranges(known, duration)
        content, event_provenance = _rewrite_headers(original, video_path.name)
        ass_sha = _sha(content)
        if existing:
            if (not math.isclose(existing["duration_seconds"], duration, rel_tol=0, abs_tol=1e-6)
                    or existing["audio_stream_index"] != media["audio_stream_index"]):
                raise ValueError("Registered media duration/audio stream disagrees with this video")
            if existing["ass_sha256"] == ass_sha and existing["known_ranges"] == known and existing.get("domain") == domain:
                return _result("unchanged", existing, manifest_path, project, source_root)
            if not replace_ass:
                raise ValueError("This video is registered; use --replace-ass to explicitly revise its ASS/coverage/domain")
        elif replace_ass:
            raise ValueError("--replace-ass requires an already registered video")
        before_sha = _sha(before_manifest) if before_manifest is not None else None
        revision_id = _sha(_json_bytes({"video_sha256": video_sha, "original_ass_sha256": _sha(original),
                                       "ass_sha256": ass_sha, "known_ranges": known, "domain": domain,
                                       "previous_manifest_sha256": before_sha}))
        revision = contained_path(project, project / "data/source-provenance" / video_sha / revision_id)
        if revision.exists():
            raise ValueError("Registration provenance already exists but the active item differs; refusing to overwrite")
        relative_revision = revision.relative_to(project)
        original_path = (relative_revision / "original.ass").as_posix()
        report_path = (relative_revision / "registration.json").as_posix()
        now = datetime.now(UTC).isoformat()
        source_document = {
            "source_ass": str(ass), "sha256": _sha(original), "archived_original_ass": original_path,
            "mtime_ns": ass.stat().st_mtime_ns, "known_ranges": known, "declared_range": None,
            "original_event_count": len(document["events"]), "recovered_event_count": len(events),
            "original_references": references,
        }
        retained = [event for event in events if any(interval["start"] <= event["start"] and event["end"] <= interval["end"]
                                                    for interval in known)]
        warnings = []
        if domain == "mixed" and "singing" not in {event["domain"] for event in events}:
            warnings.append("mixed_domain_without_style_derived_singing; review ASS style labels before training")
        item = {
            "file_key": key, "display_title": title, "project": existing.get("project", video_path.parent.relative_to(source_root).as_posix()) if existing else video_path.parent.relative_to(source_root).as_posix(),
            "video_path": video_path.relative_to(source_root).as_posix(), "ass_path": ass_path.relative_to(source_root).as_posix(),
            "video_sha256": video_sha, "ass_sha256": ass_sha, "duration_seconds": duration,
            "audio_stream_index": media["audio_stream_index"], "domain": domain, "known_ranges": known,
            "unknown_ranges": unknown, "completeness": "partial" if unknown else "complete",
            "coverage_declaration": "fully_checked" if fully_checked else "explicit_checked_ranges",
            "label_quality": "checked_gold", "content_review_status": "not_performed",
            "merge_method": "single_checked_source", "source_ass_documents": [source_document],
            "source_ass": str(ass), "source_ass_sha256": _sha(original), "source_video": str(video),
            "source_video_sha256": video_sha, "source_video_size_bytes": video.stat().st_size,
            "source_video_mtime_ns": video.stat().st_mtime_ns, "source_ass_mtime_ns": ass.stat().st_mtime_ns,
            "original_ass_events": len(document["events"]), "output_ass_events": len(event_provenance),
            "recovered_event_count": len(events), "supervised_recovered_event_count": len(retained),
            "pairing_method": evidence["method"], "reference_evidence": evidence,
            "selection_reason": "explicit_checked_registration", "copy_method": "independent_byte_copy",
            "registration_provenance_path": report_path, "registration_revision": revision_id,
            "registered_at": now, "warnings": warnings,
        }
        if existing:
            item.update({key: value for key, value in existing.items() if key.startswith("previous_")})
        report = {
            "schema_version": 1, "status": "complete", "registered_at": now, "revision": revision_id,
            "operation": "replace_ass" if existing else "add_pair", "video_path": item["video_path"],
            "ass_path": item["ass_path"], "video_sha256": video_sha, "original_ass_path": str(ass),
            "original_video_path": str(video), "original_ass_sha256": _sha(original), "output_ass_sha256": ass_sha,
            "archived_original_ass": original_path, "pairing_evidence": evidence,
            "known_ranges": known, "unknown_ranges": unknown, "coverage_declaration": item["coverage_declaration"],
            "domain": domain, "domain_policy": "explicit_uniform_override" if domain in ("speech", "singing") else "ASS_style_per_interval",
            "event_policy": "original_records_no_retiming_no_deduplication", "event_provenance": event_provenance,
            "media": media, "source_config_sha256": _sha(config_bytes), "previous_manifest_sha256": before_sha,
            "supervised_recovered_event_count": len(retained), "unknown_recovered_event_count": len(events) - len(retained),
            "warnings": warnings,
        }
        contents = [(revision / "original.ass", original)]
        if before_manifest is not None:
            report["previous_manifest_path"] = (relative_revision / "previous-manifest.json").as_posix()
            contents.append((revision / "previous-manifest.json", before_manifest))
        if existing:
            report["previous_ass_path"] = (relative_revision / "previous.ass").as_posix()
            report["previous_item_path"] = (relative_revision / "previous-item.json").as_posix()
            contents.extend([(revision / "previous.ass", ass_path.read_bytes()),
                             (revision / "previous-item.json", _json_bytes(existing))])
        report["archived_files"] = {path.relative_to(project).as_posix(): _sha(value) for path, value in contents}
        report_bytes = _json_bytes(report)
        item["registration_provenance_sha256"] = _sha(report_bytes)
        contents.append((revision / "registration.json", report_bytes))
        updated = copy.deepcopy(manifest)
        updated["items"] = sorted([old for old in updated["items"] if old["video_sha256"] != video_sha] + [item],
                                  key=lambda row: row["video_path"])
        updated.update(generated_at=now, output_root=source_root.relative_to(project).as_posix(),
                       filename_policy="nano_<first 12 hex digits of video SHA-256>; title directory retained")
        updated.setdefault("registration_history", []).append({"revision": revision_id, "operation": report["operation"],
                                                               "video_sha256": video_sha, "provenance_path": report_path})
        summary = updated.setdefault("summary", {})
        summary.update(pairs=len(updated["items"]), complete_coverage_pairs=sum(not row["unknown_ranges"] for row in updated["items"]),
                       partial_coverage_pairs=sum(bool(row["unknown_ranges"]) for row in updated["items"]),
                       selected_checked_ass=sum(len(row["source_ass_documents"]) for row in updated["items"]))
        files = [(path, value, _sha(value)) for path, value in contents]
        if existing is None:
            files.append((video_path, video, video_sha))
        files.extend([(ass_path, content, ass_sha), (manifest_path, _json_bytes(updated), _sha(_json_bytes(updated)))])
        expected_old = {path: None for path, _, _ in files}
        expected_old[manifest_path] = before_sha
        if existing:
            expected_old[ass_path] = existing["ass_sha256"]
        if config_path.read_bytes() != config_bytes or sha256_file(ass) != _sha(original) or sha256_file(video) != video_sha:
            raise ValueError("Registration input or configuration changed during validation")
        publish_files(project, files, manifest_path=manifest_path, expected_old=expected_old)
        return _result("revised" if existing else "registered", item, manifest_path, project, source_root)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Register checked video/ASS sources without retiming or changing originals")
    parser.add_argument("--config", default="configs/corpus.json")
    parser.add_argument("--video", required=True)
    parser.add_argument("--ass", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--domain", choices=DOMAINS, required=True,
                        help="speech/singing override every recovered interval; mixed/unknown retain ASS style domains")
    coverage = parser.add_mutually_exclusive_group(required=True)
    coverage.add_argument("--fully-checked", action="store_true", help="Explicitly declare the entire media timeline checked")
    coverage.add_argument("--checked-ranges", help='JSON [{"start":0,"end":30}] in media seconds, or @path/to/ranges.json')
    parser.add_argument("--replace-ass", action="store_true", help="Explicitly revise this video's active ASS/coverage/domain")
    args = parser.parse_args(argv)
    try:
        ranges = None
        if args.checked_ranges is not None:
            value = args.checked_ranges
            ranges = json.loads(Path(value[1:]).read_text(encoding="utf-8-sig") if value.startswith("@") else value)
        result = register_sample(args.config, video=args.video, ass=args.ass, title=args.title, domain=args.domain,
                                 fully_checked=args.fully_checked, checked_ranges=ranges, replace_ass=args.replace_ass)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Sample registration failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
