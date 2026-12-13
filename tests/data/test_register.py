import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from koumori.data import prepare, register
from koumori.data.ass import read_ass, recover_events
from koumori.data.curated import load_curated_sources
from koumori.data.media import sha256_file


def make_ass(path, *, reference="clip.mp4", second_end="0:00:07.00", style="Voice", headers=True):
    project = f"[Aegisub Project Garbage]\r\nVideo File: {reference}\r\nAudio File: {reference}\r\n" if headers else ""
    content = (
        "[Script Info]\r\nScriptType: v4.00+\r\nPlayResX: 1920\r\nPlayResY: 1080\r\n"
        + project
        + f"[V4+ Styles]\r\nFormat: Name, Fontname, Fontsize\r\nStyle: {style},Arial,40\r\n"
        "[Events]\r\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
        f"Dialogue: 0,0:00:01.00,0:00:02.00,{style},,0,0,0,,first, comma\r\n"
        f"Dialogue: 0,0:00:06.00,{second_end},{style},,0,0,0,,第二句\r\n"
        f"Comment: 0,0:00:00.00,0:00:00.00,{style},,0,0,0,,note\r\n"
    )
    path.write_bytes(content.encode("utf-8-sig"))
    return path


@pytest.fixture
def case(tmp_path, monkeypatch):
    project = tmp_path / "project"
    config = project / "configs/corpus.json"
    config.parent.mkdir(parents=True)
    config.write_text(json.dumps({
        "source_root": "../data/source", "source_manifest": "../data/source-manifest.json",
        "source_provenance_root": "..", "workers": 1, "label_policy": "checked_gold", "seed": 1,
        "split_ratios": {"train": .8, "validation": .1, "test": .1},
    }), encoding="utf-8")
    incoming = tmp_path / "原始切片"
    incoming.mkdir()
    video = incoming / "clip.mp4"
    video.write_bytes(b"synthetic video with an audio track")
    ass = make_ass(incoming / "clip.ass")
    monkeypatch.setattr(register, "_probe_video", lambda path: {
        "duration_seconds": 10.0, "audio_stream_index": 1, "audio_stream_count": 1,
        "source_audio_start_seconds": 0.0, "source_format_start_seconds": 0.0,
        "source_sample_rate": 48000, "source_channels": 2, "source_audio_codec": "aac",
    })
    return {"project": project, "config": config, "video": video, "ass": ass,
            "source": project / "data/source", "manifest": project / "data/source-manifest.json"}


def invoke(case, **kwargs):
    return register.register_sample(case["config"], video=case["video"], ass=case["ass"],
                                    title=kwargs.pop("title", "标题目录"), domain=kwargs.pop("domain", "speech"),
                                    **({"fully_checked": True} if "checked_ranges" not in kwargs else {}), **kwargs)


def active(case):
    return json.loads(case["manifest"].read_text(encoding="utf-8"))


def snapshot(root):
    return {path.relative_to(root).as_posix(): (sha256_file(path), path.stat().st_mtime_ns)
            for path in root.rglob("*") if path.is_file() and path.name != "registration.lock"}


def event_lines(path):
    return [line for line in path.read_bytes().splitlines(keepends=True)
            if line.startswith((b"Dialogue:", b"Comment:"))]


def test_register_pairs_by_full_content_and_preserves_authored_events(case):
    original_video, original_ass = case["video"].read_bytes(), case["ass"].read_bytes()
    result = invoke(case)
    assert result["status"] == "registered"
    item = active(case)["items"][0]
    key = "nano_" + sha256_file(case["video"])[:12]
    assert item["video_path"] == f"nano/标题目录/{key}.mp4"
    assert item["ass_path"] == f"nano/标题目录/{key}.ass"
    assert result["source_root"] == "data/source"
    assert result["video_path"] == "data/source/" + item["video_path"]
    assert result["ass_path"] == "data/source/" + item["ass_path"]
    assert item["file_key"] == key
    assert item["known_ranges"] == [{"start": 0.0, "end": 10.0}]
    assert item["unknown_ranges"] == []
    assert item["completeness"] == "complete"
    assert item["content_review_status"] == "not_performed"
    assert item["domain"] == "speech"
    output = case["source"] / item["ass_path"]
    assert event_lines(output) == event_lines(case["ass"])
    assert output.read_bytes().startswith(b"\xef\xbb\xbf")
    assert b"\n" not in output.read_bytes().replace(b"\r\n", b"")
    document = read_ass(output)
    assert document["metadata"]["Audio File"] == document["metadata"]["Video File"] == key + ".mp4"
    assert [(e["start"], e["end"]) for e in document["events"]] == [(1, 2), (6, 7), (0, 0)]
    assert len(load_curated_sources(case["manifest"], case["source"], case["project"], 1)) == 1
    report = json.loads((case["project"] / item["registration_provenance_path"]).read_text())
    archived_original = case["project"] / item["source_ass_documents"][0]["archived_original_ass"]
    assert archived_original.read_bytes() == original_ass
    assert report["original_ass_sha256"] == sha256_file(case["ass"])
    assert report["output_ass_sha256"] == sha256_file(output)
    assert report["event_policy"] == "original_records_no_retiming_no_deduplication"
    for mapping, event in zip(report["event_provenance"], document["events"]):
        assert mapping["output_line"] == event["line"]
        assert case["ass"].read_text("utf-8-sig").splitlines()[mapping["source_line"] - 1].startswith(event["kind"])
    assert (case["video"].read_bytes(), case["ass"].read_bytes()) == (original_video, original_ass)


def test_partial_coverage_is_explicit_canonical_and_does_not_promote_unknown(case):
    result = invoke(case, checked_ranges=[{"start": 6, "end": 8}, {"start": 0, "end": 3}, {"start": 2, "end": 4}])
    assert result["status"] == "registered"
    item = active(case)["items"][0]
    assert item["known_ranges"] == [{"start": 0.0, "end": 4.0}, {"start": 6.0, "end": 8.0}]
    assert item["unknown_ranges"] == [{"start": 4.0, "end": 6.0}, {"start": 8.0, "end": 10.0}]
    assert item["completeness"] == "partial"
    assert item["coverage_declaration"] == "explicit_checked_ranges"


def test_repeated_input_is_noop_without_new_provenance_or_rewritten_manifest(case):
    invoke(case)
    before = snapshot(case["project"])
    assert invoke(case)["status"] == "unchanged"
    assert invoke(case, replace_ass=True)["status"] == "unchanged"
    assert snapshot(case["project"]) == before


def test_ass_revision_requires_explicit_flag_and_archives_previous_bytes_and_manifest(case):
    invoke(case)
    old_manifest = case["manifest"].read_bytes()
    old_item = copy.deepcopy(active(case)["items"][0])
    old_ass = (case["source"] / old_item["ass_path"]).read_bytes()
    make_ass(case["ass"], second_end="0:00:07.50")
    before = snapshot(case["project"])
    with pytest.raises(ValueError, match="replace-ass"):
        invoke(case)
    assert snapshot(case["project"]) == before
    result = invoke(case, replace_ass=True)
    assert result["status"] == "revised"
    item = active(case)["items"][0]
    assert len(active(case)["items"]) == 1
    assert item["video_path"] == old_item["video_path"]
    assert item["ass_sha256"] != old_item["ass_sha256"]
    report = json.loads((case["project"] / item["registration_provenance_path"]).read_text())
    assert (case["project"] / report["previous_ass_path"]).read_bytes() == old_ass
    assert (case["project"] / report["previous_manifest_path"]).read_bytes() == old_manifest
    assert json.loads((case["project"] / report["previous_item_path"]).read_text()) == old_item
    assert (case["project"] / old_item["registration_provenance_path"]).is_file()
    assert invoke(case)["status"] == "unchanged"
    assert len(load_curated_sources(case["manifest"], case["source"], case["project"], 1)) == 1


def test_adding_a_profile_to_a_registered_pair_preserves_media_headers_and_original_sources(case):
    invoke(case)
    before = active(case)["items"][0]
    archived = case["source"] / before["ass_path"]
    stamp = archived.stat().st_mtime_ns
    template = {"schema_version": 1, "name": "live", "rules": [
        {"style": "Voice", "role": "cast", "domain": "speech", "language": "", "usage": "primary", "group": True}]}
    pair = {**case, "ass": archived, "video": case["source"] / before["video_path"]}
    invoke(pair, mapping_profile=template, replace_ass=True)
    revised = active(case)["items"][0]
    assert revised["source_ass_documents"] == before["source_ass_documents"]
    assert revised["source_video"] == before["source_video"]
    assert revised["ass_sha256"] == before["ass_sha256"]
    assert archived.stat().st_mtime_ns == stamp
    assert invoke(pair, mapping_profile=template)["status"] == "unchanged"


def test_coverage_or_domain_revision_also_requires_explicit_flag(case):
    invoke(case)
    with pytest.raises(ValueError, match="replace-ass"):
        invoke(case, checked_ranges=[{"start": 0, "end": 4}])
    with pytest.raises(ValueError, match="replace-ass"):
        invoke(case, domain="singing")
    invoke(case, domain="singing", replace_ass=True)
    assert active(case)["items"][0]["domain"] == "singing"


def test_same_video_different_title_does_not_duplicate_or_relocate(case):
    invoke(case)
    with pytest.raises(ValueError, match="title"):
        invoke(case, title="另一标题", replace_ass=True)
    assert len(active(case)["items"]) == 1


def test_missing_media_headers_are_added_only_with_unambiguous_same_stem(case):
    make_ass(case["ass"], headers=False)
    invoke(case)
    item = active(case)["items"][0]
    output = case["source"] / item["ass_path"]
    assert event_lines(output) == event_lines(case["ass"])
    assert read_ass(output)["metadata"]["Video File"] == Path(item["video_path"]).name


def test_windows_style_reference_and_media_keys_in_script_info_are_rewritten(case):
    make_ass(case["ass"], reference=r"C:\old-machine\切片\clip.mp4")
    raw = case["ass"].read_bytes().replace(b"[Aegisub Project Garbage]\r\n", b"")
    case["ass"].write_bytes(raw)
    invoke(case)
    item = active(case)["items"][0]
    output = case["source"] / item["ass_path"]
    assert read_ass(output)["metadata"]["Audio File"] == Path(item["video_path"]).name
    assert event_lines(output) == event_lines(case["ass"])


@pytest.mark.parametrize("newline", [b"\n", b"\r"])
def test_line_endings_and_event_records_are_preserved(case, newline):
    case["ass"].write_bytes(case["ass"].read_bytes().replace(b"\r\n", newline))
    invoke(case)
    item = active(case)["items"][0]
    output = case["source"] / item["ass_path"]
    assert event_lines(output) == event_lines(case["ass"])
    assert read_ass(output)["metadata"]["Video File"] == Path(item["video_path"]).name


def test_api_cannot_treat_a_string_as_replace_authorization(case):
    with pytest.raises(TypeError, match="explicit boolean"):
        invoke(case, replace_ass="false")
    assert not case["manifest"].exists()


def test_headers_at_eof_without_final_newline_still_get_both_media_keys(case):
    make_ass(case["ass"], headers=False)
    raw = case["ass"].read_bytes()
    marker = raw.index(b"[V4+ Styles]")
    case["ass"].write_bytes(b"\xef\xbb\xbf" + raw[marker:] + raw[3:marker].rstrip(b"\r\n"))
    invoke(case)
    item = active(case)["items"][0]
    output = case["source"] / item["ass_path"]
    assert read_ass(output)["metadata"]["Audio File"] == Path(item["video_path"]).name
    assert event_lines(output) == event_lines(case["ass"])


@pytest.mark.parametrize("problem", ["wrong_reference", "missing_reference_wrong_stem", "undefined_style", "no_events",
                                         "outside_media", "invalid_time", "invalid_utf8", "bad_media"])
def test_corrupt_or_mismatched_inputs_leave_no_registered_files(case, monkeypatch, problem):
    if problem == "wrong_reference":
        make_ass(case["ass"], reference="other-version.mp4")
    elif problem == "missing_reference_wrong_stem":
        make_ass(case["ass"], headers=False)
        renamed = case["ass"].with_name("other.ass")
        case["ass"].rename(renamed)
        case["ass"] = renamed
    elif problem == "undefined_style":
        case["ass"].write_bytes(case["ass"].read_bytes().replace(b",Voice,,", b",Missing,,"))
    elif problem == "no_events":
        case["ass"].write_text("[Script Info]\nScriptType: v4.00+\n", encoding="utf-8")
    elif problem == "outside_media":
        make_ass(case["ass"], second_end="0:00:17.00")
    elif problem == "invalid_time":
        make_ass(case["ass"], second_end="0:99:07.00")
    elif problem == "invalid_utf8":
        case["ass"].write_bytes(b"\xffbroken")
    else:
        monkeypatch.setattr(register, "_probe_video", lambda path: (_ for _ in ()).throw(ValueError("bad video")))
    with pytest.raises((ValueError, UnicodeError)):
        invoke(case)
    assert not case["manifest"].exists()
    assert not list(case["source"].rglob("*.ass"))
    assert not list((case["project"] / "data/source-provenance").rglob("original.ass"))


@pytest.mark.parametrize("ranges", [[], [{"start": -1, "end": 2}], [{"start": 1, "end": 11}],
                                    [{"start": 2, "end": 2}], [{"start": float("nan"), "end": 2}],
                                    [{"start": False, "end": 3}], [{"start": 3, "end": 5}]])
def test_invalid_or_unsupervised_coverage_is_rejected(case, ranges):
    with pytest.raises(ValueError):
        invoke(case, checked_ranges=ranges)
    assert not case["manifest"].exists()


@pytest.mark.parametrize("title", ["../escape", "bad/name", "bad\\name", "CON", "COM1", "trailing.", "trailing ", "a:b", ""])
def test_title_is_portable_and_contained(case, title):
    with pytest.raises(ValueError, match="title"):
        invoke(case, title=title)
    assert not case["manifest"].exists()


@pytest.mark.parametrize("problem", ["orphan", "unregistered_pair", "changed_ass", "changed_video", "duplicate"])
def test_existing_archive_must_be_healthy_before_registering(case, problem):
    invoke(case)
    item = active(case)["items"][0]
    if problem == "orphan":
        (case["source"] / "orphan.ass").write_text("orphan")
    elif problem == "unregistered_pair":
        (case["source"] / "other.ass").write_text("other")
        (case["source"] / "other.mp4").write_bytes(b"other")
    elif problem == "changed_ass":
        (case["source"] / item["ass_path"]).write_text("changed")
    elif problem == "changed_video":
        (case["source"] / item["video_path"]).write_bytes(b"changed")
    else:
        folder = case["source"] / "duplicate"
        folder.mkdir()
        for key in ("ass_path", "video_path"):
            shutil.copyfile(case["source"] / item[key], folder / Path(item[key]).name)
    before = snapshot(case["project"])
    with pytest.raises(ValueError):
        invoke(case)
    assert snapshot(case["project"]) == before


def test_manifest_is_initialized_only_for_empty_source(case):
    case["source"].mkdir(parents=True)
    (case["source"] / "orphan.mp4").write_bytes(b"old")
    with pytest.raises(ValueError, match="unregistered|empty"):
        invoke(case)
    assert not case["manifest"].exists()


@pytest.mark.parametrize("field,value", [("source_root", "../../outside"), ("source_manifest", "../../manifest.json"),
                                          ("source_provenance_root", "../../outside")])
def test_configured_outputs_must_stay_in_project(case, field, value):
    config = json.loads(case["config"].read_text())
    config[field] = value
    case["config"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="project"):
        invoke(case)


@pytest.mark.parametrize("value", ["../artifacts/source", "../data", "../data/processed/source", "../configs/source"])
def test_source_root_cannot_overlap_outputs_or_configuration(case, value):
    config = json.loads(case["config"].read_text())
    config["source_root"] = value
    case["config"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="overlap"):
        invoke(case)


def test_symlink_destination_is_rejected(case, tmp_path):
    case["source"].mkdir(parents=True)
    (case["source"] / "nano").symlink_to(tmp_path / "原始切片", target_is_directory=True)
    with pytest.raises(ValueError, match="symlink|project"):
        invoke(case)
    assert not case["manifest"].exists()


@pytest.mark.parametrize("revising", [False, True])
def test_publish_failure_rolls_back_pair_manifest_and_provenance(case, monkeypatch, revising):
    from koumori.data import registration_transaction

    if revising:
        invoke(case)
        make_ass(case["ass"], second_end="0:00:08.00")
    before = snapshot(case["project"])
    original = registration_transaction.os.replace
    failed = False

    def fail_manifest(source, destination):
        nonlocal failed
        if Path(destination) == case["manifest"] and not failed:
            failed = True
            raise OSError("injected manifest publication failure")
        return original(source, destination)

    monkeypatch.setattr(registration_transaction.os, "replace", fail_manifest)
    with pytest.raises(OSError, match="injected"):
        invoke(case, replace_ass=revising)
    assert snapshot(case["project"]) == before
    monkeypatch.setattr(registration_transaction.os, "replace", original)
    assert invoke(case, replace_ass=revising)["status"] == ("revised" if revising else "registered")


def test_cli_requires_explicit_coverage_and_outputs_machine_readable_result(case, capsys):
    args = ["--config", str(case["config"]), "--video", str(case["video"]), "--ass", str(case["ass"]),
            "--title", "标题目录", "--domain", "speech"]
    with pytest.raises(SystemExit) as missing:
        register.main(args)
    assert missing.value.code == 2
    with pytest.raises(SystemExit) as conflicting:
        register.main(args + ["--fully-checked", "--checked-ranges", "[]"])
    assert conflicting.value.code == 2
    capsys.readouterr()
    register.main(args + ["--checked-ranges", '[{"start":0,"end":3}]'])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "registered"
    assert result["unknown_ranges"] == [{"start": 3.0, "end": 10.0}]


def test_cli_accepts_checked_ranges_json_file_and_does_not_fabricate_coverage(case, capsys):
    ranges = case["config"].parent / "checked.json"
    ranges.write_text('[{"start":0,"end":3}]', encoding="utf-8-sig")
    register.main(["--config", str(case["config"]), "--video", str(case["video"]), "--ass", str(case["ass"]),
                   "--title", "标题目录", "--domain", "mixed", "--checked-ranges", "@" + str(ranges)])
    result = json.loads(capsys.readouterr().out)
    assert result["completeness"] == "partial"
    assert result["domain"] == "mixed"


@pytest.mark.parametrize("domain,expected", [("speech", "speech"), ("singing", "singing"),
                                             ("mixed", "speech"), ("unknown", "speech")])
def test_register_from_different_cwd_and_prepare_domain_override(case, tmp_path, monkeypatch, domain, expected):
    monkeypatch.chdir(tmp_path)
    invoke(case, domain=domain)
    item = active(case)["items"][0]
    video = case["source"] / item["video_path"]
    monkeypatch.setattr(prepare, "inventory_media", lambda *_: [{
        "id": "rec_synthetic", "media_path": str(video), "relative_path": item["video_path"],
        "project": "unused", "duration_seconds": 10.0, "audio_stream_index": 1,
        "size_bytes": video.stat().st_size, "mtime_ns": video.stat().st_mtime_ns,
    }])
    monkeypatch.setattr(prepare, "split_groups", lambda recordings, *_args, **_kwargs: {
        record["source_group_id"]: "train" for record in recordings})
    summary = prepare.prepare_corpus(case["config"], extract=False, fingerprints=False)
    assert summary["segments"] == 2
    segments = [json.loads(line) for line in (case["project"] / "data/manifests/segments.jsonl").read_text().splitlines()]
    assert {segment["domain"] for segment in segments} == {expected}
    assert {event["domain"] for event in recover_events(read_ass(case["source"] / item["ass_path"]))[0]} == {"speech"}
    issues = json.loads((case["project"] / "artifacts/reports/corpus_issues.json").read_text())
    assert any(issue["reason"] == "mixed_domain_without_style_derived_singing" for issue in issues) == (domain == "mixed")


def test_short_id_collision_is_rejected_before_copy(case, monkeypatch):
    invoke(case)
    digest = sha256_file(case["video"])
    case["video"].write_bytes(b"a different full video hash")
    original = register.sha256_file
    monkeypatch.setattr(register, "sha256_file", lambda path: digest[:12] + "0" * 52
                        if Path(path) == case["video"] else original(path))
    before = snapshot(case["project"])
    with pytest.raises(ValueError, match="short-ID collision"):
        invoke(case, title="new")
    assert snapshot(case["project"]) == before


def test_reference_to_existing_different_content_cannot_pass_by_basename(case, tmp_path):
    directory = tmp_path / "other-version"
    directory.mkdir()
    conflicting = directory / case["video"].name
    conflicting.write_bytes(b"not the selected video")
    make_ass(case["ass"], reference=str(conflicting))
    with pytest.raises(ValueError, match="different video content"):
        invoke(case)
    assert not case["manifest"].exists()


@pytest.mark.parametrize("field", ["registration", "original", "previous"])
def test_registration_provenance_is_hashed_and_checked_on_reuse(case, field):
    invoke(case)
    make_ass(case["ass"], second_end="0:00:08.00")
    invoke(case, replace_ass=True)
    item = active(case)["items"][0]
    report_path = case["project"] / item["registration_provenance_path"]
    report = json.loads(report_path.read_text())
    path = report_path if field == "registration" else case["project"] / report[
        "archived_original_ass" if field == "original" else "previous_ass_path"]
    path.write_bytes(b"corrupted archival evidence")
    before = snapshot(case["project"])
    with pytest.raises(ValueError, match="hash mismatch"):
        invoke(case)
    assert snapshot(case["project"]) == before


def test_new_addition_preserves_historical_runs_and_all_old_items(case):
    invoke(case)
    old = copy.deepcopy(active(case)["items"][0])
    history = case["project"] / "artifacts/runs/historical/source-manifest.json"
    history.parent.mkdir(parents=True)
    history.write_bytes(case["manifest"].read_bytes())
    historical_snapshot = snapshot(history.parent)
    case["video"].write_bytes(b"new independent video")
    result = invoke(case, title="new")
    assert result["status"] == "registered"
    assert next(item for item in active(case)["items"] if item["video_sha256"] == old["video_sha256"]) == old
    assert snapshot(history.parent) == historical_snapshot


def test_failed_domain_only_revision_preserves_unchanged_ass_mtime(case, monkeypatch):
    from koumori.data import registration_transaction

    invoke(case)
    before = snapshot(case["project"])
    original = registration_transaction.os.replace

    def fail_manifest(source, destination):
        if Path(destination) == case["manifest"]:
            raise OSError("failed manifest")
        return original(source, destination)

    monkeypatch.setattr(registration_transaction.os, "replace", fail_manifest)
    with pytest.raises(OSError, match="failed manifest"):
        invoke(case, domain="singing", replace_ass=True)
    assert snapshot(case["project"]) == before


def test_corrupted_staged_video_is_not_published(case, monkeypatch):
    from koumori.data import registration_transaction

    original = registration_transaction.shutil.copyfile

    def corrupt_copy(source, destination):
        result = original(source, destination)
        if Path(source) == case["video"]:
            Path(destination).write_bytes(b"corrupted copy")
        return result

    monkeypatch.setattr(registration_transaction.shutil, "copyfile", corrupt_copy)
    with pytest.raises(ValueError, match="changed while being copied"):
        invoke(case)
    assert not case["manifest"].exists()
    assert not list(case["source"].rglob("*.mp4"))
    assert not list((case["project"] / "data/.sample-register").glob("transaction-*"))


@pytest.mark.parametrize("revising,committed", [(False, False), (True, False), (False, True)])
def test_process_termination_recovers_before_manifest_or_keeps_complete_commit(case, revising, committed):
    from koumori.data.registration_transaction import registration_lock

    if revising:
        invoke(case)
        make_ass(case["ass"], second_end="0:00:08.00")
    before = snapshot(case["project"])
    script = '''
import json, os, sys
from pathlib import Path
from koumori.data import register, registration_transaction
config, video, ass, revising, committed = sys.argv[1:]
register._probe_video = lambda path: {"duration_seconds": 10.0, "audio_stream_index": 1}
original = registration_transaction.os.replace
def terminate(source, destination):
    result = original(source, destination)
    name = Path(destination).name
    if (committed == "True" and name == "source-manifest.json") or (committed == "False" and name.endswith(".ass") and name.startswith("nano_")):
        os._exit(91)
    return result
registration_transaction.os.replace = terminate
register.register_sample(config, video=video, ass=ass, title="标题目录", domain="speech", fully_checked=True,
                         replace_ass=revising == "True")
'''
    environment = {**os.environ, "PYTHONPATH": str(Path(register.__file__).parents[2])}
    process = subprocess.run([sys.executable, "-c", script, str(case["config"]), str(case["video"]),
                              str(case["ass"]), str(revising), str(committed)], env=environment, capture_output=True,
                             check=False)
    assert process.returncode == 91, process.stderr.decode()
    assert list((case["project"] / "data/.sample-register").glob("transaction-*/journal.json"))
    with registration_lock(case["project"]):
        if not committed:
            assert snapshot(case["project"]) == before
    assert not list((case["project"] / "data/.sample-register").glob("transaction-*"))
    assert invoke(case, replace_ass=revising)["status"] == ("unchanged" if committed else "revised" if revising else "registered")


def test_concurrent_registration_lock_is_exclusive_and_does_not_change_existing_data(case):
    from koumori.data.registration_transaction import registration_lock

    with registration_lock(case["project"]), pytest.raises(ValueError, match="Another sample registration"):
        invoke(case)
    assert invoke(case)["status"] == "registered"


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg is required")
def test_real_cli_probes_video_and_rejects_audio_only_container(tmp_path):
    project = tmp_path / "project"
    (project / "configs").mkdir(parents=True)
    config = project / "configs/corpus.json"
    config.write_text(json.dumps({"source_root": "../data/source", "source_manifest": "../data/source-manifest.json",
                                  "source_provenance_root": ".."}))
    video = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=black:s=16x16:r=10:d=10", "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(video)], check=True, capture_output=True)
    ass = make_ass(tmp_path / "clip.ass")
    environment = {**os.environ, "PYTHONPATH": str(Path(register.__file__).parents[2])}
    command = [sys.executable, "-m", "koumori.data.register", "--config", str(config), "--video", str(video),
               "--ass", str(ass), "--title", "real", "--domain", "speech", "--fully-checked"]
    result = json.loads(subprocess.run(command, env=environment, check=True, capture_output=True, text=True).stdout)
    assert result["status"] == "registered"
    repeated = subprocess.run(command, env=environment, check=True, capture_output=True, text=True)
    assert json.loads(repeated.stdout)["status"] == "unchanged"
    assert 9.9 <= active({"manifest": project / "data/source-manifest.json"})["items"][0]["duration_seconds"] <= 10.1
    audio = tmp_path / "audio.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=10", "-c:a", "aac", str(audio)], check=True, capture_output=True)
    make_ass(ass, reference="audio.mp4")
    with pytest.raises(ValueError, match="video stream"):
        register.register_sample(config, video=audio, ass=ass, title="audio", domain="speech", fully_checked=True)
