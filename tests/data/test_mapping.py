import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from koumori import workflow
from koumori.data import mapping
from koumori.data.ass import read_ass
from koumori.data.curated import load_curated_sources
from koumori.data.media import inventory_media, probe_media
from koumori.data.prepare import prepare_corpus
from koumori.data.register import register_sample
from koumori.data.waveform import inspect_wave


def create_ass(path):
    path.write_text(
        "[Script Info]\nAudio File: cut.mp4\nVideo File: cut.mp4\n[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize\nStyle: JP,A,12\nStyle: CN,A,12\nStyle: Unknown,A,12\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:00.11,0:00:00.66,CN,甲,0,0,0,,翻译\n"
        "Dialogue: 0,0:00:00.10,0:00:00.60,JP,甲,0,0,0,,{\\i1}原文\n"
        "Dialogue: 0,0:00:00.10,0:00:00.60,JP,乙,0,0,0,,伴唱\n"
        "Dialogue: 0,0:00:00.80,0:00:01.20,Unknown,,0,0,0,,待定\n"
        "Dialogue: 0,0:00:01.40,0:00:01.60,JP,甲,0,0,0,,对白\n"
        "Comment: 0,0:00:00.10,0:00:00.60,JP,甲,0,0,0,,注释\n", encoding="utf-8")
    return path


def rule(style, actor=None, role="", *, usage="primary", domain="speech", effect=None, group=False):
    return {"style": style, "actor": actor, "effect": effect, "role": role, "usage": usage, "group": group,
            "domain": domain, "language": ""}


@pytest.fixture
def profile():
    return {"schema_version": 1, "name": "中日双语", "rules": [
        rule("JP", "甲", "A"), rule("JP", "乙", "B", domain="singing", group=True),
        rule("CN", "甲", "A", usage="translation")]}


def test_read_only_scan_reports_specificity_pending_and_conflicting_assignments(tmp_path, profile):
    ass = create_ass(tmp_path / "字幕.ass")
    profile["rules"].extend([rule("*", usage="pending"), rule("Unknown", actor="错"), rule("JP", actor="甲", role="C")])
    command = [sys.executable, "-m", "koumori.data.mapping", "--ass", str(ass)]
    empty = json.loads(subprocess.check_output(command))
    assert all(row["status"] == "unmapped" for row in empty["rows"])
    result = json.loads(subprocess.check_output(command + ["--profile", json.dumps(profile)]))
    by_key = {(row["style"], row["actor"]): row for row in result["rows"]}
    assert len(by_key) == 4
    assert by_key["JP", "甲"]["status"] == "conflict"
    assert by_key["CN", "甲"]["unpaired_translations"] == 1
    assert by_key["JP", "甲"]["count"] == 2 and by_key["JP", "甲"]["example"] == "原文"
    assert by_key["JP", "乙"]["status"] == "mapped"
    assert by_key["JP", "乙"]["suggestion"]["role"] == "B"
    assert by_key["Unknown", ""]["status"] == "pending"
    assert list(tmp_path.iterdir()) == [ass]


@pytest.mark.parametrize("change", [{"style": ""}, {"usage": "main"}, {"actor": False}, {"effect": 1},
                                     {"group": "false"}, {"domain": "mixed"}, {"role": None}, {"language": None},
                                     {"unknown_selector": "ignored"}])
def test_invalid_profile_rule_fails_closed(profile, change):
    profile["rules"][0].update(change)
    with pytest.raises(ValueError, match="mapping rule"):
        mapping.load_profile(profile)


def test_selectors_distinguish_empty_missing_and_literal_metacharacters(tmp_path, profile):
    ass = create_ass(tmp_path / "source.ass")
    fallback = rule("*", usage="pending")
    fallback.pop("effect")
    fallback.pop("actor")
    profile["rules"] = [fallback, rule("JP", "", "N"), rule("JP", ".*", "R"),
                        rule("Unknown", "", "Q", effect=""), rule("CN", usage="ignore")]
    rows = mapping.inspect_ass(ass, mapping.load_profile(profile))["rows"]
    assert [row["status"] for row in rows] == ["mapped", "pending", "pending", "mapped"]
    assert rows[-1]["suggestion"]["role"] == "Q"
    events, exclusions = mapping.recover_mapped(read_ass(ass), profile)
    assert len(events) == 1 and events[0]["role"] == "Q"
    assert len([row for row in exclusions if row.get("status") == "review_required"]) == 3


def test_unlabelled_roles_preserve_distinct_authored_actors(tmp_path, profile):
    profile["rules"] = [rule("JP"), rule("CN", usage="translation")]
    events, _ = mapping.recover_mapped(read_ass(create_ass(tmp_path / "source.ass")), profile)
    assert [row["role"] for row in events] == ["", "", ""]
    assert [row["source"]["actor"] for row in events] == ["甲", "乙", "甲"]
    assert [len(row["aliases"]) for row in events] == [1, 0, 0]


def test_profile_replacement_requires_explicit_revision_and_keeps_old_evidence(tmp_path, project, profile):
    root, config, ass = project
    media = generate(tmp_path / "sample.flac", 550)
    args = {"ass": ass, "video": media, "title": "素材", "domain": "speech", "fully_checked": True,
            "use_selected_media": True}
    original = register_sample(config, **args, mapping_profile=profile)
    first = root / original["mapping_profile_path"]
    assert first.with_name("registration.json").exists()
    before = first.read_bytes()
    assert register_sample(config, **args)["status"] == "unchanged"
    profile["rules"].append(rule("Unknown", role="C"))
    with pytest.raises(ValueError, match="replace-ass"):
        register_sample(config, **args, mapping_profile=profile)
    revised = register_sample(config, **args, mapping_profile=profile, replace_ass=True)
    assert revised["status"] == "revised" and revised["pending_events"] == 0
    assert revised["mapping_profile_path"] != original["mapping_profile_path"]
    assert len(list((root / "data/source").rglob("*.flac"))) == 1 and first.read_bytes() == before
    manifest_path = root / "data/source-manifest.json"
    archive = json.loads(manifest_path.read_text())
    del archive["items"][0]["mapping_profile_path"]
    manifest_path.write_text(json.dumps(archive), encoding="utf-8")
    with pytest.raises(ValueError, match="mapping evidence"):
        workflow.analyze_corpus(root, config, root / "artifacts/invalid")


def test_pending_intervals_exclude_overlapping_targets_with_no_false_silence(tmp_path, profile):
    doc = read_ass(create_ass(tmp_path / "sample.ass"))
    profile["rules"] = [rule("JP", "甲", "A"), rule("CN", role="A", usage="translation")]
    events, exclusions = mapping.recover_mapped(doc, profile)
    assert len(events) == 2 and len(events[0]["aliases"]) == 1
    known = mapping.supervised_ranges([{"start": 0., "end": 2.}], 2., events, exclusions)
    assert known == [{"start": 0., "end": .1}, {"start": .6, "end": .8}, {"start": 1.2, "end": 2.}]
    assert mapping.supervised_ranges([{"start": 0., "end": 2.}], 2., [], exclusions) == []


def test_mapped_boundaries_cannot_restore_gaussian_supervision_on_pending_frames():
    from koumori.ml.data import assign_slots, make_targets

    segments, capacity = assign_slots([{"start": .1, "end": .6, "usage": "primary", "role": role}
                                       for role in ("A", "B")])
    assert capacity == 2 and {segment["slot"] for segment in segments} == {0, 1}
    _, mask = make_targets(segments, [{"start": .1, "end": .6}], 0, 100, capacity)
    assert mask[:, :, 10:60].all() and mask[:, 2, 60].all()
    assert not mask[:, :, :10].any() and not mask[:, :, 61:].any()


@pytest.fixture
def project(tmp_path):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe required")
    root = tmp_path / "repo"
    config = root / "configs/corpus.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        "source_root": "../data/source", "source_manifest": "../data/source-manifest.json", "workers": 2,
        "label_policy": "checked_gold", "seed": 1, "sample_rate": 16000,
        "split_ratios": {"train": .8, "validation": .1, "test": .1}}), encoding="utf-8")
    return root, config, create_ass(tmp_path / "字幕.ass")


def generate(path, frequency):
    source = ["-f", "lavfi", "-i", f"sine=frequency={frequency}:duration=2"]
    if path.suffix == ".mkv":
        source = (["-f", "lavfi", "-i", "color=black:s=32x32:d=2"] + source
                  + ["-f", "lavfi", "-i", "sine=frequency=850:sample_rate=32000:duration=2",
                     "-map", "0:v", "-map", "1:a", "-map", "2:a", "-c:v", "mpeg4", "-c:a", "pcm_s16le"])
    subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *source, str(path)], check=True)
    return path


def test_absolute_audio_index_probed_in_cached_media_and_explicit_revisions(tmp_path, project):
    root, config, ass = project
    video = generate(tmp_path / "mixed.mkv", 500)
    args = {"video": video, "ass": ass, "title": "混音", "domain": "speech", "fully_checked": True}
    with pytest.raises(ValueError, match="different video"):
        register_sample(config, **args)
    with pytest.raises(ValueError, match="audio stream"):
        probe_media(video, tmp_path, 0)
    args["use_selected_media"] = True
    result = register_sample(config, **args, audio_stream_index=2)
    assert result["audio_stream_index"] == 2
    source = root / "data/source"
    target = root / result["video_path"]
    cache = tmp_path / "cache.json"
    assert inventory_media(source, cache, 1, {target: 2})[0]["source_sample_rate"] == 32000
    assert inventory_media(source, cache, 1, {target: 1})[0]["source_sample_rate"] == 44100
    assert inventory_media(source, cache, 1, {target: 2})[0]["source_sample_rate"] == 32000
    assert inventory_media(source, cache, 1)[0]["audio_stream_index"] == 1
    analysis = workflow.analyze_corpus(root, config, root / "artifacts/analysis")
    assert analysis["recordings"][0]["audio_stream_index"] == 2
    assert register_sample(config, **args)["status"] == "unchanged"
    with pytest.raises(ValueError, match="replace-ass"):
        register_sample(config, **args, audio_stream_index=1)
    assert register_sample(config, **args, audio_stream_index=1, replace_ass=True)["status"] == "revised"


def test_audio_archive_profile_snapshot_and_training_consistency(tmp_path, project, profile):
    root, config, ass = project
    rules = tmp_path / "映射.json"
    rules.write_text(json.dumps(profile), encoding="utf-8-sig")
    for index, suffix in enumerate([".wav", ".m4a", ".mp3", ".flac", ".mkv"]):
        source = generate(tmp_path / ("chosen" + suffix), 390 + index * 75)
        item = register_sample(config, video=source, ass=ass, title=f"素材{index}", domain="singing",
                               fully_checked=True, mapping_profile=rules if index < 4 else {**profile, "rules": []},
                               use_selected_media=True, audio_stream_index=2 if index == 4 else 0)
        assert item["pending_events"] == (5 if index == 4 else 1)
        metadata = read_ass(root / item["ass_path"])["metadata"]
        if index < 4:
            assert "Video File" not in metadata and metadata["Audio File"].endswith(suffix)
    rules.write_text("{}", encoding="utf-8")
    analysis = workflow.analyze_corpus(root, config, root / "artifacts/analysis")
    assert analysis["domain_event_counts"] == {"speech": 8, "singing": 4}
    for row in analysis["recordings"]:
        if row["title"] == "素材4":
            assert row["pending_events"] == 5 and not row["known_ranges"]
        else:
            assert row["within_checked_coverage"] == 3 and row["pending_events"] == 1
            assert row["overlap_events"] == 2 and row["singing_events"] == 1 and row["speech_events"] == 2
            assert row["unknown_ranges"] == [{"start": .8, "end": 1.2}]
    target = root / "artifacts/stage"
    summary = prepare_corpus(config, workspace=target, fingerprints=False)
    assert (summary["recordings"], summary["segments"], summary["overlap_pairs"]) == (4, 12, 4)
    segments = [json.loads(row) for row in (target / "data/manifests/segments.jsonl").read_text().splitlines()]
    assert len({segment["id"] for segment in segments}) == 12
    assert all(seg["role"] == "B" and seg["group"] for seg in segments if seg["domain"] == "singing")
    assert sum(len(seg["aliases"]) for seg in segments) == 4
    manifest_path = root / "data/source-manifest.json"
    stored = json.loads(manifest_path.read_text())["items"][0]
    (root / stored["mapping_profile_path"]).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_curated_sources(manifest_path, root / "data/source", root)


def test_export_clips_by_tag_retains_overlapping_roles_and_never_reregisters(tmp_path, project, profile):
    root, config, ass = project
    media = generate(tmp_path / "source.mkv", 320)
    item = register_sample(config, video=media, ass=ass, title="演唱", domain="speech",
                           fully_checked=True, mapping_profile=profile, use_selected_media=True, audio_stream_index=2)
    manifest_path = root / "data/source-manifest.json"
    original = manifest_path.read_bytes()
    media_key = json.loads(original)["items"][0]["video_path"]
    output = root / "artifacts/derived"
    args = [sys.executable, "-m", "koumori.data.export_segments", "--config", str(config), "--media", media_key]
    result = json.loads(subprocess.check_output([*args, "--output", str(output)]))
    assert result["count"] == 2 and result["categories"] == {"multi": 1, "singing": 1}
    clips = json.loads((output / "segments.json").read_text())["segments"]
    first = clips[0]
    assert first["audio_stream_index"] == 2 and first["start"] == .1 and first["end"] == .6
    waveform = inspect_wave(output / first["wav"])
    assert waveform["frames"] == 8000
    pcm = np.fromfile(output / first["wav"], dtype="<f4", offset=waveform["data_offset"], count=waveform["frames"])
    peak = np.argmax(abs(np.fft.rfft(pcm))) * waveform["sample_rate"] / len(pcm)
    assert peak == pytest.approx(850, abs=2)
    subset = read_ass(output / first["ass"])
    assert [(event["name"], event["start"], event["end"]) for event in subset["events"]] == [
        ("A", 0., .5), ("B", 0., .5)]
    assert subset["metadata"]["Audio File"].endswith(".wav")
    assert len(list(output.rglob("*.wav"))) == 2
    selected = subprocess.check_output([*args, "--output", str(output.parent / "solo"), "--role", "B", "--group"])
    assert json.loads(selected)["categories"] == {"singing": 1}
    for rejected in (output, root / item["video_path"] / "tmp", root / "data/source/derived"):
        assert subprocess.run([*args, "--output", str(rejected)], check=False, capture_output=True).returncode != 0
    assert original == manifest_path.read_bytes()
    assert not list((root / "data/source").rglob("*.wav"))


@pytest.mark.parametrize("role,group,category", [("B", False, "multi"), ("A", True, "multi"), ("A", False, "ordinary")])
def test_export_classifies_alternating_speakers_before_applying_role_filters(tmp_path, project, role, group, category):
    from koumori.data.export_segments import export_segments

    root, config, ass = project
    content = [line for line in ass.read_text().splitlines() if ",CN,甲," not in line and ",Unknown,," not in line
               and ",JP,乙," not in line]
    ass.write_text("\n".join(content).replace("1.60,JP,甲", "1.60,JP,乙"), encoding="utf-8")
    media = generate(tmp_path / "source.wav", 400)
    profile = {"schema_version": 1, "name": "联动", "rules": [rule("JP", "甲", "A"), rule("JP", "乙", role, group=group)]}
    register_sample(config, video=media, ass=ass, title="联动", domain="speech",
                    fully_checked=True, mapping_profile=profile, use_selected_media=True)
    result = export_segments(config, root / "artifacts/clips", role="A")
    assert result["categories"] == {category: 1 if role == "B" else 2}


def save_profile(path, profile):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, ensure_ascii=False), encoding="utf-8-sig")
    return path


def catalog(root, ass=None, profile=None):
    args = [sys.executable, "-B", "-m", "koumori.data.mapping", "--root", str(root)]
    if ass:
        args.extend(["--ass", str(ass)])
    if profile:
        args.extend(["--profile", str(profile)])
    result = json.loads(subprocess.check_output(args))
    assert set(result) == {"rows", "profiles", "selection", "selected_path", "warnings"}
    return result


def test_catalog_discovers_only_local_regular_files_and_ignores_temporary_paths(tmp_path, profile):
    root = tmp_path / "工程"
    local = save_profile(root / "data/mappings/角色/模板.json", profile)
    shared = save_profile(root / "configs/mappings/共用.JSON", profile)
    for path in (".partial.json", ".private/profile.json", "other.tmp.json", "~backup.json", "temp.json.partial"):
        save_profile(root / "data/mappings" / path, profile)
    save_profile(root / "data/mappings/invalid.json", {"name": "损坏"})
    save_profile(tmp_path / "outside/foreign.json", profile)
    try:
        (root / "data/mappings/escape").symlink_to(tmp_path / "outside", target_is_directory=True)
        (root / "data/mappings/link.json").symlink_to(tmp_path / "outside/foreign.json")
    except OSError:
        pass
    result = catalog(root)
    assert result["rows"] == [] and result["selection"] == "none" and result["selected_path"] is None
    assert {(item["source"], item["path"], item["matched"], item["total"]) for item in result["profiles"]} == {
        ("local", str(local), 0, 0), ("project", str(shared), 0, 0)}
    assert any("invalid.json" in warning for warning in result["warnings"])
    selected = catalog(root, profile=local)
    assert selected["profiles"] == result["profiles"] and selected["rows"] == []
    assert selected["selection"] == "manual" and selected["selected_path"] == str(local)
    outside = save_profile(tmp_path / "external.json", profile)
    external = catalog(root, profile=outside)
    assert external["selection"] == "manual" and external["selected_path"] == str(outside)
    assert external["profiles"][-1] == {"name": profile["name"], "source": "manual",
                                        "path": str(outside), "matched": 0, "total": 0}


def test_catalog_prefers_specific_coverage_counts_authored_lines_and_honors_manual_selection(tmp_path, profile):
    ass = create_ass(tmp_path / "source.ass")
    root = tmp_path / "工程"
    specific = save_profile(root / "data/mappings/specific.json", profile)
    generic = save_profile(root / "configs/mappings/generic.json", {
        **profile, "name": "泛用", "rules": [rule("JP", role="other"), rule("CN", role="other")]})
    result = catalog(root, ass)
    assert result["selection"] == "auto" and result["selected_path"] == str(specific)
    assert [(row["matched"], row["total"]) for row in result["profiles"]] == [(4, 5), (4, 5)]
    assert result["rows"][1]["suggestion"]["role"] == "A" and result["rows"][-1]["status"] == "unmapped"
    result = catalog(root, ass, generic)
    assert result["selection"] == "manual" and result["selected_path"] == str(generic)
    assert result["rows"][1]["suggestion"]["role"] == "other"
    outside = save_profile(tmp_path / "手动.json", profile)
    result = catalog(root, ass, outside)
    assert result["selection"] == "manual" and any(
        row["path"] == str(outside) and row["source"] == "manual" for row in result["profiles"])


@pytest.mark.parametrize("issue", ["tie", "conflict", "weak", "wildcard", "unrelated", "pending"])
def test_catalog_cannot_guess_or_silently_change_training_policy(tmp_path, project, profile, issue):
    root, config, ass = project
    media = generate(tmp_path / "audio.wav", 480)
    args = {"ass": ass, "video": media, "title": "素材", "domain": "speech", "fully_checked": True,
            "use_selected_media": True}
    if issue == "tie":
        extra = {**profile, "name": "另一个", "rules": [{**row, "role": "C"} for row in profile["rules"]]}
        save_profile(root / "configs/mappings/same.json", extra)
    elif issue == "conflict":
        profile["rules"].append(rule("JP", "甲", "C"))
    elif issue == "pending":
        profile["rules"] = [rule("JP", usage="pending")]
    else:
        profile["rules"] = [{"weak": rule("Unknown"), "wildcard": rule("*"), "unrelated": rule("Other")}[issue]]
    save_profile(root / "data/mappings/one.json", profile)
    result = catalog(root, ass)
    assert result["selected_path"] is None and all(row["status"] == "unmapped" for row in result["rows"])
    if issue in {"unrelated", "wildcard"}:
        assert result["selection"] == "none"
        assert register_sample(config, **args)["mapping_profile_path"] is None
    else:
        assert result["selection"] == "ambiguous" and result["warnings"]
        with pytest.raises(ValueError, match="mapping-profile"):
            register_sample(config, **args)
        assert not (root / "data/source-manifest.json").exists()
        assert register_sample(config, **args, mapping_profile=profile)["status"] == "registered"


def test_catalog_prefers_verified_snapshot_for_archived_and_original_ass(tmp_path, project, profile):
    root, config, ass = project
    media = generate(tmp_path / "audio.wav", 360)
    args = {"ass": ass, "video": media, "title": "素材", "domain": "speech", "fully_checked": True,
            "use_selected_media": True}
    template = save_profile(root / "data/mappings/profile.json", profile)
    item = register_sample(config, **args)
    snapshot = root / item["mapping_profile_path"]
    assert snapshot.is_file() and item["pending_events"] == 1
    save_profile(template, {**profile, "rules": [rule("JP", role="other"), rule("CN", role="other"), rule("Unknown")]})
    for path in (ass, root / item["ass_path"]):
        result = catalog(root, path)
        assert result["selection"] == "snapshot" and result["selected_path"] == str(snapshot)
        assert result["rows"][1]["suggestion"]["role"] == "A"
        assert {candidate["source"] for candidate in result["profiles"]} == {"local", "snapshot"}
        assert catalog(root, path, template)["selection"] == "manual"
    assert register_sample(config, **args)["status"] == "unchanged"
    snapshot.write_text("{}", encoding="utf-8")
    damaged = catalog(root, ass)
    assert damaged["selection"] == "ambiguous" and damaged["warnings"] and damaged["selected_path"] is None


def test_catalog_never_changes_existing_legacy_registration_implicitly(tmp_path, project, profile):
    root, config, ass = project
    media = generate(tmp_path / "audio.wav", 400)
    args = {"ass": ass, "video": media, "title": "素材", "domain": "speech", "fully_checked": True,
            "use_selected_media": True}
    original = register_sample(config, **args)
    manifest = root / original["manifest"]
    before = manifest.read_bytes()
    save_profile(root / "data/mappings/first.json", profile)
    assert catalog(root, ass)["selection"] == "auto"
    assert register_sample(config, **args)["status"] == "unchanged"
    save_profile(root / "data/mappings/other.json", {**profile, "name": "同分"})
    assert register_sample(config, **args)["status"] == "unchanged"
    assert manifest.read_bytes() == before
