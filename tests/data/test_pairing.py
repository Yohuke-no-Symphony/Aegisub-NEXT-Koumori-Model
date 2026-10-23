from pathlib import Path

from koumori.data.pairing import declared_range, pair_document, select_gold_documents


def test_checked_backup_parts_are_kept_without_promoting_full_translation(tmp_path):
    root = tmp_path
    part = root / "已发布/event/备份/【已校】【0-21】event.ass"
    full = root / "已发布/event/【全熟】event.ass"
    selected, excluded = select_gold_documents([part, full], root)
    assert selected == [part]
    assert not excluded


def test_complete_checked_final_supersedes_its_parts_and_older_version(tmp_path):
    paths = [tmp_path / name for name in [
        "已发布/event/【已校】eventv2@clisleonard.ass", "已发布/event/【已校】eventv3@clisleonard.ass",
        "已发布/event/备份/【已校】【0-21】event.ass",
    ]]
    selected, excluded = select_gold_documents(paths, tmp_path)
    assert selected == [paths[1]]
    assert len(excluded) == 2


def test_windows_ass_reference_matches_same_project_basename(tmp_path):
    source = tmp_path / "已发布/event/【已校】event.ass"
    media = [{"project": "已发布/event", "media_path": str(tmp_path / "已发布/event/video.mp4"), "relative_path": "已发布/event/video.mp4"}]
    chosen, evidence = pair_document({"path": str(source), "metadata": {"Audio File": r"C:\old\video.mp4"}}, media, tmp_path, {})
    assert chosen == media[0]
    assert evidence["method"] == "ass_media_reference"


def test_ambiguous_media_versions_are_not_silently_chosen(tmp_path):
    source = tmp_path / "已发布/event/【已校】event.ass"
    media = [{"project": "已发布/event", "media_path": str(tmp_path / f"已发布/event/{name}"), "relative_path": f"已发布/event/{name}"} for name in ("event v2.mp4", "event v3.mp4")]
    chosen, evidence = pair_document({"path": str(source), "metadata": {}}, media, tmp_path, {})
    assert chosen is None
    assert evidence["reason"] == "ambiguous_media_versions"


def test_part_time_ranges_support_clock_digits_and_explicit_hms():
    assert declared_range(Path("【已校】【110-127】P6.ass"), 10000) == (4200, 5220)
    assert declared_range(Path("【已校】part[0_14_50-0_29_05].ass"), 10000) == (890, 1745)
    assert declared_range(Path("【已校】【200-End】part.ass"), 8000) == (7200, 8000)
