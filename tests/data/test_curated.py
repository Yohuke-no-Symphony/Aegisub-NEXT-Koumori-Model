import hashlib
import json
import shutil
from pathlib import Path

import pytest

from koumori.data import curated, prepare
from koumori.data.curated import discover_pairs, load_curated_sources
from koumori.data.media import sha256_file, stable_id


@pytest.fixture
def archive(tmp_path, monkeypatch):
    project = tmp_path / "project"
    source = project / "data/source"
    items = []
    text = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:02.00,Speech,,0,0,0,,first\n"
        "Dialogue: 0,0:00:03.50,0:00:04.00,Speech,,0,0,0,,unchecked\n"
        "Dialogue: 0,0:00:06.00,0:00:07.00,Speech,,0,0,0,,second\n"
    )
    for index in range(4):
        directory = source / f"published/item{index}"
        directory.mkdir(parents=True)
        ass, video = directory / "clip.ass", directory / "clip.mp4"
        ass.write_text(text, encoding="utf-8")
        video.write_bytes(f"synthetic-video-{index}".encode())
        documents = [{"source_ass": f"item{index}/part{part}.ass",
                      "sha256": hashlib.sha256(f"{index}:{part}".encode()).hexdigest()}
                     for part in range(2 if index == 0 else 1)]
        item = {"ass_path": ass.relative_to(source).as_posix(), "video_path": video.relative_to(source).as_posix(),
                "ass_sha256": sha256_file(ass), "video_sha256": sha256_file(video), "label_quality": "checked_gold",
                "duration_seconds": 10.0, "audio_stream_index": 1, "completeness": "partial",
                "known_ranges": [{"start": 0.0, "end": 3.0}, {"start": 5.0, "end": 10.0}],
                "unknown_ranges": [{"start": 3.0, "end": 5.0}], "source_ass_documents": documents,
                "merge_method": "checked_parts_preserve_original_events" if index == 0 else "single_checked_source",
                "previous_source_group_id": f"old-group-{max(0, index - 1)}"}
        if index == 0:
            item["merge_provenance_path"] = "artifacts/provenance/merged.json"
            report = {"schema_version": 1, "output_sha256": item["ass_sha256"],
                      "ass_path": item["ass_path"], "video_path": item["video_path"],
                      "sources": [{"path": "/missing/原件/" + doc["source_ass"], "sha256": doc["sha256"]}
                                  for doc in documents],
                      "event_provenance": [{"output_line": line, "source_line": 10 + (line == 4),
                                            "source_path": "/missing/原件/" + documents[line == 5]["source_ass"]}
                                           for line in (3, 4, 5)]}
            path = project / item["merge_provenance_path"]
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(report), encoding="utf-8")
        items.append(item)
    manifest = project / "data/source-manifest.json"
    manifest.write_text(json.dumps({"schema_version": 2, "status": "complete", "source_root": "/missing/原件",
                                    "items": items}), encoding="utf-8")
    config = project / "configs/corpus.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"source_root": "../data/source", "source_manifest": "../data/source-manifest.json",
                                  "source_provenance_root": "..", "label_policy": "checked_gold", "seed": 1,
                                  "split_ratios": {"train": .8, "validation": .1, "test": .1}}), encoding="utf-8")

    def inventory(root, cache, workers, streams, excluded):
        return [{"id": stable_id("rec", path.relative_to(root).as_posix()), "media_path": str(path),
                 "relative_path": path.relative_to(root).as_posix(), "project": path.parent.relative_to(root).as_posix(),
                 "duration_seconds": 10.0, "audio_stream_index": 1, "size_bytes": path.stat().st_size, "mtime_ns": 1}
                for path in root.rglob("*.mp4") if path not in excluded]
    monkeypatch.setattr(prepare, "inventory_media", inventory)
    return project, config, manifest, items


def test_quarantine_omits_media_labels_and_split_members_without_editing_archive(archive):
    project, config, manifest, items = archive
    before = manifest.read_bytes()
    quarantine = project / "data/quarantine.json"
    held = {"video_sha256": items[0]["video_sha256"], "reason": "wrong cut"}
    quarantine.write_text(json.dumps({"schema_version": 1, "items": [held]}))
    output = project / "artifacts/corpora/filtered"
    summary = prepare.prepare_corpus(config, workspace=output, extract=False, fingerprints=False)
    assert (summary["recordings"], summary["segments"], summary["source_groups"]) == (3, 6, 3)
    assert summary["input_identity"]["quarantine_sha256"] == sha256_file(quarantine)
    assert summary["quarantined"] == [held]
    assert manifest.read_bytes() == before
    assert len(load_curated_sources(manifest, project / "data/source", project)) == 4
    for path in ("inventory/media.json", "inventory/ass.json", "manifests/source_groups.json",
                 "manifests/recordings.jsonl", "manifests/segments.jsonl"):
        assert "published/item0" not in (output / "data" / path).read_text()
    assert not (output / "data/selected/ass" / items[0]["ass_path"]).exists()
    quarantine.unlink()
    with pytest.raises(ValueError, match="Quarantine changed"):
        prepare.prepare_corpus(config, workspace=output, extract=False, fingerprints=False)


def test_relative_curated_source_survives_move_cwd_and_separate_output(archive, tmp_path, monkeypatch):
    project, _, _, items = archive
    moved = tmp_path / "relocated"
    shutil.move(project, moved)
    monkeypatch.chdir(tmp_path)
    output = moved / "artifacts/isolated-validation"
    summary = prepare.prepare_corpus(moved / "configs/corpus.json", workspace=output, extract=False, fingerprints=False)
    assert summary["source_root"] == str(moved / "data/source")
    assert (summary["recordings"], summary["segments"], summary["source_groups"]) == (4, 8, 3)
    assert summary["excluded_event_reasons"]["outside_curated_known_range"] == 4
    records = [json.loads(line) for line in (output / "data/manifests/recordings.jsonl").read_text().splitlines()]
    by_path = {record["relative_path"]: record for record in records}
    first, second = [by_path[item["video_path"]] for item in items[:2]]
    assert first["source_group_id"] == second["source_group_id"]
    assert first["split"] == second["split"]
    assert all(record["known_ranges"] == items[0]["known_ranges"] for record in records)
    assert all(record["unknown_ranges"] == items[0]["unknown_ranges"] for record in records)
    assert first["source_ass_documents"] == items[0]["source_ass_documents"]
    assert (output / first["merge_provenance_path"]).is_file()
    segments = [json.loads(line) for line in (output / "data/manifests/segments.jsonl").read_text().splitlines()]
    merged = [segment for segment in segments if segment["recording_id"] == first["id"]]
    assert [(segment["start"], segment["end"]) for segment in merged] == [(1, 2), (6, 7)]
    assert [segment["source"]["original_source"]["ass_path"] for segment in merged] == [
        "item0/part0.ass", "item0/part1.ass"]
    assert all(segment["source"]["original_source"]["line"] == 10 for segment in merged)
    assert not (moved / "data/manifests").exists()


@pytest.mark.parametrize("field", ["ass_path", "video_path"])
def test_curated_hash_mismatch_fails_before_writing_outputs(archive, field):
    project, config, _, items = archive
    (project / "data/source" / items[0][field]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        prepare.prepare_corpus(config, extract=False, fingerprints=False)
    assert not (project / "data/inventory").exists()
    assert not (project / "data/manifests").exists()


@pytest.mark.parametrize("change", ["escape", "unknown", "duplicate", "empty", "invalid_range", "provenance"])
def test_curated_manifest_rejects_inconsistent_evidence(archive, change):
    project, _, manifest, _ = archive
    contents = json.loads(manifest.read_text())
    item = contents["items"][0]
    if change == "escape":
        item["ass_path"] = "../source-manifest.json"
    elif change == "unknown":
        item["unknown_ranges"] = []
    elif change == "duplicate":
        contents["items"].append(item)
    elif change == "empty":
        contents["items"] = []
    elif change == "invalid_range":
        item["known_ranges"][0]["start"] = -1
    else:
        item["source_ass_documents"][0]["sha256"] = "wrong"
    manifest.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError):
        load_curated_sources(manifest, project / "data/source", project)


def test_source_cannot_overlap_generated_output(archive):
    project, config, _, _ = archive
    contents = json.loads(config.read_text())
    contents["source_root"] = "../data"
    config.write_text(json.dumps(contents), encoding="utf-8")
    with pytest.raises(ValueError, match="overlap generated"):
        prepare.prepare_corpus(config, extract=False, fingerprints=False)
    assert not (project / "data/inventory").exists()


def test_pair_and_recording_identity_survive_directory_and_filename_changes(archive):
    project, config, _, items = archive
    before, after = project / "before", project / "after"
    prepare.prepare_corpus(config, workspace=before, extract=False, fingerprints=False)
    root = project / "data/source"
    destination = root / "renamed"
    destination.mkdir()
    for index, item in enumerate(items):
        for field in ("ass_path", "video_path"):
            path = root / item[field]
            path.rename(destination / f"sample_{index:04}{path.suffix}")
    prepare.prepare_corpus(config, workspace=after, extract=False, fingerprints=False)
    def read(output):
        return [json.loads(line) for line in (output / "data/manifests/recordings.jsonl").read_text().splitlines()]
    original, relocated = read(before), read(after)
    assert [(r["id"], r["project"], r["source_group_id"], r["split"], r["known_ranges"]) for r in original] == [
        (r["id"], r["project"], r["source_group_id"], r["split"], r["known_ranges"]) for r in relocated]
    assert all(record["relative_path"].startswith("renamed/sample_") for record in relocated)


@pytest.mark.parametrize("problem", ["orphan", "ambiguous", "wrong_pair", "duplicate_content", "unregistered"])
def test_auto_discovery_rejects_ambiguous_or_unverified_pairs(archive, problem):
    project, _, manifest, items = archive
    root = project / "data/source"
    first, second = root / items[0]["video_path"], root / items[1]["video_path"]
    if problem == "orphan":
        first.unlink()
    elif problem == "ambiguous":
        first.with_suffix(".mkv").write_bytes(b"other video")
    elif problem == "wrong_pair":
        original = first.read_bytes()
        first.write_bytes(second.read_bytes())
        second.write_bytes(original)
        (root / items[0]["ass_path"]).write_text("different subtitles")
    elif problem == "duplicate_content":
        first.write_bytes(second.read_bytes())
    else:
        (root / "new.mp4").write_bytes(b"new video")
        (root / "new.ass").write_bytes(b"new subtitles")
    with pytest.raises(ValueError):
        load_curated_sources(manifest, root, project)


def test_pair_discovery_accepts_uppercase_extensions(archive):
    project, _, _, items = archive
    root = project / "data/source"
    path = root / items[0]["ass_path"]
    path.rename(path.with_suffix(".ASS"))
    assert len(discover_pairs(root)) == 4


def test_pair_discovery_does_not_join_casefolded_different_directories(tmp_path, monkeypatch):
    paths = [tmp_path / "Title/clip.mp4", tmp_path / "title/clip.ass"]
    monkeypatch.setattr(Path, "rglob", lambda *_: iter(paths))
    monkeypatch.setattr(Path, "is_file", lambda path: path in paths)
    monkeypatch.setattr(curated, "_archive_path", lambda root, value: root / value)
    with pytest.raises(ValueError, match="same directory"):
        discover_pairs(tmp_path)
