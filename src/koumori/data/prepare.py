"""Corpus preparation entry point. Source samples are always read-only."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .ass import read_ass, recover_events
from .curated import attach_merge_provenance, load_curated_sources, resolve_config_path, validate_curated_media
from .media import extract_audio, inventory_media, sha256_file, stable_id
from .pairing import declared_range, pair_document, select_gold_documents
from .splits import merge_ranges, source_groups, split_groups


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, values: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def prepare_corpus(config_path: str | Path = "configs/corpus.json", *, workspace: str | Path | None = None,
                   extract: bool = True, fingerprints: bool = True) -> dict:
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    workspace = Path(workspace).resolve() if workspace else config_path.parent.parent
    source_root = resolve_config_path(config_path, config["source_root"])
    if not source_root.is_dir():
        raise ValueError(f"Source corpus directory does not exist: {source_root}")
    generated_roots = [workspace / name for name in (
        "data/inventory", "data/selected", "data/manifests", "data/processed", "artifacts")]
    if (workspace.is_relative_to(source_root) or any(
            source_root.is_relative_to(root.resolve()) or root.resolve().is_relative_to(source_root)
            for root in generated_roots)):
        raise ValueError("Read-only source corpus must not overlap generated output directories")
    workers = int(config.get("workers", 4))
    manifest_path = resolve_config_path(config_path, config["source_manifest"]) if config.get("source_manifest") else None
    curated = load_curated_sources(
        manifest_path, source_root, resolve_config_path(config_path, config.get("source_provenance_root", "..")),
        workers) if manifest_path else None
    ass_paths = sorted(curated) if curated is not None else sorted(source_root.rglob("*.ass"))
    media = inventory_media(source_root, workspace / "data/inventory/media.json", workers)
    media_lookup = {Path(item["media_path"]): item for item in media}
    if curated is not None:
        if set(media_lookup) != {entry["media_path"] for entry in curated.values()}:
            raise ValueError("Curated media inventory differs from source_manifest; update the archive manifest first")
        for entry in curated.values():
            recording = media_lookup[entry["media_path"]]
            validate_curated_media(entry, recording)
            recording["id"] = stable_id("rec", f"video-sha256:{entry['item']['video_sha256']}:stream:{recording['audio_stream_index']}")
            recording["project"] = entry["item"].get("project") or Path(entry["item"]["video_path"]).parent.as_posix()
            recording["media_sha256"] = entry["item"]["video_sha256"]
        write_json(workspace / "data/inventory/media.json", media)
        selected, superseded = sorted(curated), []
    else:
        selected, superseded = select_gold_documents(ass_paths, source_root)
    print(f"inventory: {len(ass_paths)} ASS; {len(media)} media; {len(selected)} selected checked sources", flush=True)
    recordings: dict[str, dict] = {}
    per_recording: dict[str, dict[tuple[float, float], dict]] = defaultdict(dict)
    document_inventory, pairing_evidence, issues, excluded_events = [], [], [], []
    selected_copies = []
    for path in ass_paths:
        document = read_ass(path)
        document_inventory.append({"path": str(path), "relative_path": path.relative_to(source_root).as_posix(),
                                   "sha256": document["sha256"], "event_count": len(document["events"]),
                                   "metadata": document["metadata"], "selected": path in selected})
        if path not in selected:
            continue
        entry = curated[path] if curated is not None else None
        if entry is not None and document["sha256"] != entry["item"]["ass_sha256"]:
            raise ValueError(f"Curated ASS changed during preparation: {path}")
        local_copy = workspace / "data/selected/ass" / path.relative_to(source_root)
        local_copy.parent.mkdir(parents=True, exist_ok=True)
        if not local_copy.exists() or hashlib.sha256(local_copy.read_bytes()).hexdigest() != document["sha256"]:
            shutil.copyfile(path, local_copy)
        selected_copies.append({"source_path": str(path), "selected_path": local_copy.relative_to(workspace).as_posix(),
                                "sha256": document["sha256"], "label_quality": "checked_gold"})
        events, exclusions = recover_events(document, config.get("bilingual_tolerance_seconds", 0.1))
        excluded_events.extend({"ass_path": str(path), **exclusion} for exclusion in exclusions)
        if entry is not None:
            attach_merge_provenance(entry, document, events)
            recording = media_lookup[entry["media_path"]]
            evidence = {"ass_path": path.relative_to(source_root).as_posix(),
                        "media_path": entry["media_path"].relative_to(source_root).as_posix(),
                        "method": "same_name_pair_verified_by_content", "source_manifest": str(manifest_path),
                        "original_pairing_method": entry["item"].get("pairing_method")}
            retained = []
            for event in events:
                if any(interval["start"] <= event["start"] and event["end"] <= interval["end"]
                       for interval in entry["item"]["known_ranges"]):
                    retained.append(event)
                else:
                    excluded_events.append({"ass_path": str(path), "reason": "outside_curated_known_range",
                                            "start": event["start"], "end": event["end"], "source": event["source"]})
            events = retained
            domain = entry["item"].get("domain")
            if domain in ("speech", "singing"):
                for event in events:
                    event["domain"] = domain
            elif domain == "mixed" and not any(event["domain"] == "singing" for event in events):
                issues.append({"ass_path": str(path), "reason": "mixed_domain_without_style_derived_singing",
                               "status": "review_required"})
        else:
            recording, evidence = pair_document(document, media, source_root, config.get("pairing_overrides", {}))
        pairing_evidence.append(evidence)
        if recording is None:
            issues.append(evidence)
            continue
        duration = recording["duration_seconds"]
        outside = [event for event in events if event["start"] < 0 or event["end"] > duration]
        available_end = duration
        if outside:
            recoverable_tail = (len(outside) == 1 and 0 <= outside[0]["start"] < duration
                                and outside[0]["end"] - duration <= config.get("terminal_media_overrun_tolerance_seconds", 3.0))
            issues.append({"ass_path": str(path), "media_path": recording["media_path"], "reason": "subtitle_outside_media",
                           "status": "available_prefix_retained" if recoverable_tail else "unresolved_media_version",
                           "duration_seconds": duration, "events": [{"start": event["start"], "end": event["end"], "line": event["source"]["line"]} for event in outside]})
            if not recoverable_tail:
                continue
            available_end = outside[0]["start"]
            events = [event for event in events if event["end"] <= available_end]
        if not events:
            issues.append({"ass_path": str(path), "reason": "no_original_events_after_structural_cleanup"})
            continue
        identifier = recording["id"]
        if identifier not in recordings:
            recordings[identifier] = {**recording, "schema_version": 1, "known_ranges": [], "source_ass": [], "profiles": [],
                                     "label_policy": config["label_policy"], "audio_origin_seconds": 0.0}
        target = recordings[identifier]
        target["source_ass"].append({"path": str(path), "sha256": document["sha256"]})
        scope = declared_range(path, duration)
        if entry is not None:
            target["known_ranges"] = entry["item"]["known_ranges"]
            target["unknown_ranges"] = entry["item"]["unknown_ranges"]
            target["source_ass_documents"] = entry["item"]["source_ass_documents"]
            target["source_manifest"] = str(manifest_path)
            target["content_review_status"] = entry["item"].get("content_review_status", "not_performed")
            if entry["provenance_path"] is not None:
                provenance_copy = workspace / "data/selected/provenance" / f"{identifier}.json"
                write_json(provenance_copy, entry["provenance"])
                target["merge_provenance_path"] = provenance_copy.relative_to(workspace).as_posix()
        elif scope is None:
            target["known_ranges"].append({"start": 0.0, "end": available_end})
        else:
            # Explicitly checked parts are complete only within their declared media-time range.
            begin = min(scope[0], min(event["start"] for event in events))
            end = max(scope[1], max(event["end"] for event in events))
            target["known_ranges"].append({"start": max(0.0, begin), "end": min(available_end, end)})
        profile_id = "checked-editorial-v1"
        target["profiles"] = [profile_id]
        for event in events:
            key = (event["start"], event["end"])
            existing = per_recording[identifier].get(key)
            if existing is not None:
                existing["aliases"].append({**event["source"], "association": "duplicate_checked_source"})
                existing["aliases"].extend(event["aliases"])
                continue
            event.update(id=stable_id("seg", f"{identifier}:{event['start']:.3f}:{event['end']:.3f}"),
                         recording_id=identifier, schema_version=1, profile_id=profile_id, label_quality="checked_gold")
            per_recording[identifier][key] = event
    for recording in recordings.values():
        recording["known_ranges"] = merge_ranges(recording["known_ranges"])
        if curated is not None:
            recording["completeness"] = "partial" if recording["unknown_ranges"] else "complete"
        else:
            recording["completeness"] = "complete" if len(recording["known_ranges"]) == 1 and recording["known_ranges"][0]["start"] == 0 and recording["known_ranges"][0]["end"] >= recording["duration_seconds"] - 0.001 else "partial"
    write_json(workspace / "data/inventory/ass.json", document_inventory)
    write_json(workspace / "data/selected/index.json", selected_copies)
    write_json(workspace / "data/inventory/pairings.json", pairing_evidence)
    write_json(workspace / "data/inventory/superseded.json", superseded)
    write_jsonl(workspace / "data/inventory/excluded_events.jsonl", excluded_events)
    write_json(workspace / "artifacts/reports/corpus_issues.json", issues)
    print(f"paired: {len(recordings)} recordings; issues: {len(issues)}", flush=True)
    link_cache = workspace / "data/inventory/audio_overlap_links.json"
    fingerprint_signature = hashlib.sha256(json.dumps([{key: item[key] for key in ("id", "size_bytes", "mtime_ns")} for item in media], sort_keys=True).encode()).hexdigest()
    cached = json.loads(link_cache.read_text()) if link_cache.exists() else {}
    audio_links = []
    if fingerprints:
        from .fingerprints import discover_audio_links, verify_audio_links

        minimum_match_seconds = config.get("fingerprint_minimum_match_seconds", 20.0)
        if (cached.get("inventory_signature") == fingerprint_signature and cached.get("algorithm") == "spectral-overlap-v1"
                and cached.get("minimum_match_seconds", 20.0) == minimum_match_seconds):
            audio_links = cached["links"]
        else:
            audio_links = discover_audio_links(media, workspace, workers, minimum_match_seconds)
            write_json(link_cache, {"algorithm": "spectral-overlap-v1", "inventory_signature": fingerprint_signature,
                                   "minimum_match_seconds": minimum_match_seconds, "links": audio_links})
        project_labels = defaultdict(list)
        for identifier, spans in per_recording.items():
            project_labels[recordings[identifier]["project"]].extend(spans.values())
        audio_links, rejected_links = verify_audio_links(audio_links, media, project_labels, workers)
        write_json(workspace / "data/inventory/verified_audio_overlap_links.json", audio_links)
        write_json(workspace / "data/inventory/rejected_audio_overlap_links.json", rejected_links)
        print(f"source verification: {len(audio_links)} accepted; {len(rejected_links)} packaging/backing similarities rejected", flush=True)
    group_overrides = list(config.get("source_group_overrides", []))
    if curated is not None:
        previous_groups = defaultdict(set)
        for entry in curated.values():
            previous_group = entry["item"].get("previous_source_group_id")
            if previous_group:
                previous_groups[previous_group].add(media_lookup[entry["media_path"]]["project"])
        group_overrides.extend(sorted(projects) for projects in previous_groups.values() if len(projects) > 1)
    groups = source_groups(media, audio_links, group_overrides)
    active_recordings = sorted(recordings.values(), key=lambda item: item["id"])
    segments = sorted((segment for spans in per_recording.values() for segment in spans.values()), key=lambda item: (item["recording_id"], item["start"], item["end"]))
    for recording in active_recordings:
        recording["source_group_id"] = groups[recording["id"]]
        domains = {segment["domain"] for segment in per_recording[recording["id"]].values()}
        recording["domain"] = next(iter(domains)) if len(domains) == 1 else "unknown"
        recording["source_group_evidence"] = "project_and_verified_audio_overlap" if fingerprints else "project_only_incomplete_audit"
        if curated is not None:
            recording["source_group_evidence"] = ("curated_previous_groups_and_verified_audio_overlap" if fingerprints
                                                  else "curated_previous_groups_incomplete_new_audit")
    assignments = split_groups(active_recordings, segments, config["split_ratios"], int(config["seed"]),
                               minimum_holdout_groups=int(config.get("minimum_holdout_groups", 1)),
                               minimum_train_singing_fraction=float(config.get("minimum_train_singing_fraction", 0)))
    for recording in active_recordings:
        recording["split"] = assignments[recording["source_group_id"]]
    recording_lookup = {recording["id"]: recording for recording in active_recordings}
    for segment in segments:
        recording = recording_lookup[segment["recording_id"]]
        segment["split"] = recording["split"]
        segment["source_group_id"] = recording["source_group_id"]
    if extract:
        def extract_one(recording: dict):
            return recording["id"], extract_audio(recording, workspace, config["sample_rate"])
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, (identifier, fields) in enumerate(pool.map(extract_one, active_recordings), 1):
                recording_lookup[identifier].update(fields)
                if index % 5 == 0:
                    print(f"PCM extraction {index}/{len(active_recordings)}", flush=True)
    source_members: dict[str, list[dict]] = defaultdict(list)
    for item in media:
        source_members[groups[item["id"]]].append({"recording_id": item["id"], "media_path": item["media_path"], "project": item["project"]})
    write_jsonl(workspace / "data/manifests/recordings.jsonl", active_recordings)
    write_jsonl(workspace / "data/manifests/segments.jsonl", segments)
    write_json(workspace / "data/manifests/source_groups.json", [{"id": key, "split": assignments.get(key), "members": values} for key, values in sorted(source_members.items())])
    write_json(workspace / "data/manifests/profiles.json", [{"id": "checked-editorial-v1", "label": "人工校对的制作时间轴", "preserve_leading_trailing_space": True, "preserve_continuous_speech_splits": True, "preserve_overlaps": True}])
    split_summary = {}
    for split in config["split_ratios"]:
        records = [recording for recording in active_recordings if recording["split"] == split]
        rows = [segment for segment in segments if segment["split"] == split]
        split_summary[split] = {"recordings": len(records), "source_groups": len({item["source_group_id"] for item in records}),
                                "known_seconds": round(sum(interval["end"] - interval["start"] for item in records for interval in item["known_ranges"]), 3),
                                "segments": len(rows), "domains": dict(Counter(item["domain"] for item in rows)),
                                "domain_segment_seconds": {domain: round(sum(item["end"] - item["start"] for item in rows if item["domain"] == domain), 3) for domain in ("speech", "singing")}}
    max_concurrency = 0
    overlap_pairs = 0
    for spans in per_recording.values():
        active = []
        for item in sorted(spans.values(), key=lambda value: (value["start"], value["end"])):
            active = [end for end in active if end > item["start"]]
            overlap_pairs += len(active)
            active.append(item["end"])
            max_concurrency = max(max_concurrency, len(active))
    summary = {"schema_version": 1, "source_root": str(source_root), "seed": config["seed"], "ass_files": len(ass_paths),
               "media_files": len(media), "selected_checked_ass": len(selected), "superseded_checked_ass": len(superseded),
               "recordings": len(active_recordings), "segments": len(segments), "source_groups": len(assignments),
               "audio_overlap_links": len(audio_links), "audio_overlap_audit_complete": fingerprints,
               "extracted_audio": extract, "issues": len(issues), "excluded_event_reasons": dict(Counter(item["reason"] for item in excluded_events)),
               "max_concurrency": max_concurrency, "overlap_pairs": overlap_pairs, "splits": split_summary,
               "requested_split_ratios": config["split_ratios"], "gold_policy": config["label_policy"],
               "split_policy": {"method": "deterministic_group_multitarget_local_search", "features": ["known_seconds", "speech_seconds", "singing_seconds", "speech_segments", "singing_segments", "source_groups"],
                                "minimum_holdout_groups": config.get("minimum_holdout_groups", 1),
                                "minimum_train_singing_fraction": config.get("minimum_train_singing_fraction", 0),
                                "model_performance_used": False},
               "achieved_known_seconds_ratios": {split: round(value["known_seconds"] / max(sum(item["known_seconds"] for item in split_summary.values()), 1), 6) for split, value in split_summary.items()}}
    if manifest_path:
        summary.update(source_manifest=str(manifest_path), source_manifest_sha256=sha256_file(manifest_path))
    write_json(workspace / "artifacts/reports/corpus_summary.json", summary)
    from .validate import validate_corpus

    integrity = validate_corpus(workspace, verify_audio=extract)
    write_json(workspace / "artifacts/reports/corpus_integrity.json", integrity)
    if not integrity["valid"]:
        raise ValueError("Prepared corpus failed integrity checks; see artifacts/reports/corpus_integrity.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepare checked ASS/audio corpus without changing source samples")
    parser.add_argument("--config", default="configs/corpus.json")
    parser.add_argument("--workspace")
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-fingerprints", action="store_true", help="Provisional pairing inspection only; not a finalized leakage audit")
    args = parser.parse_args(argv)
    prepare_corpus(args.config, workspace=args.workspace, extract=not args.skip_audio, fingerprints=not args.skip_fingerprints)


if __name__ == "__main__":
    main()
