from pathlib import Path

import pytest

from koumori.data.ass import read_ass
from koumori.data.merge_ass import merge_ass_parts, unknown_ranges


def make_part(path, events, *, size=40, matrix="TV.709", video="video.mp4", width=1920, extra=""):
    text = (
        "[Script Info]\r\nScriptType: v4.00+\r\n"
        f"PlayResX: {width}\r\nPlayResY: 1080\r\nYCbCr Matrix: {matrix}\r\n"
        "[Aegisub Project Garbage]\r\n"
        f"Audio File: {video}\r\nVideo File: {video}\r\n"
        "[V4+ Styles]\r\nFormat: Name, Fontname, Fontsize\r\n"
        f"Style: Voice,Arial,{size}\r\n"
        "[Events]\r\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\r\n"
        + "\r\n".join(events) + "\r\n" + extra
    )
    path.write_bytes(text.encode("utf-8-sig"))
    return path


def merge(paths, **kwargs):
    return merge_ass_parts(paths, header_source=paths[0], source_video_name="video.mp4",
                           output_video_name="paired.mp4", **kwargs)


def test_conflicting_style_keeps_both_definitions_and_maps_named_reset_only_inside_tags(tmp_path):
    first = make_part(tmp_path / "first.ass", [
        "Dialogue: 0,0:00:01.00,0:00:03.00,Voice,,0,0,0,,first, comma",
        "Comment: 0,0:00:02.00,0:00:04.00,Voice,,0,0,0,,retained comment",
    ])
    second = make_part(tmp_path / "second.ass", [
        r"Dialogue: 0,0:00:02.50,0:00:05.00,Voice,,0,0,0,,{\rVoice\b1}第二句{\r} literal \rVoice",
    ], size=60)
    originals = [path.read_bytes() for path in (first, second)]
    content, report = merge([first, second])
    output = tmp_path / "merged.ass"
    output.write_bytes(content)
    parsed = read_ass(output)
    alias = report["sources"][1]["style_mapping"]["Voice"]
    assert alias != "Voice"
    assert f"Style: {alias},Arial,60" in content.decode("utf-8-sig")
    assert "Style: Voice,Arial,40" in content.decode("utf-8-sig")
    assert [event["start"] for event in parsed["events"]] == [1.0, 2.0, 2.5]
    assert [event["end"] for event in parsed["events"]] == [3.0, 4.0, 5.0]
    assert [event["kind"] for event in parsed["events"]] == ["Dialogue", "Comment", "Dialogue"]
    assert parsed["events"][2]["style"] == alias
    assert parsed["events"][2]["text"] == rf"{{\r{alias}\b1}}第二句{{\r}} literal \rVoice"
    assert parsed["metadata"]["Video File"] == parsed["metadata"]["Audio File"] == "paired.mp4"
    assert content.startswith(b"\xef\xbb\xbf")
    assert b"\n" not in content.replace(b"\r\n", b"")
    assert [path.read_bytes() for path in (first, second)] == originals
    assert report["event_count"] == len(report["event_provenance"]) == 3
    for event, origin in zip(parsed["events"], report["event_provenance"]):
        assert origin["output_line"] == event["line"]
        assert Path(origin["source_path"]).read_text("utf-8-sig").splitlines()[origin["source_line"] - 1].startswith(event["kind"])


def test_identical_events_are_retained_without_retiming_or_deduplication(tmp_path):
    event = "Dialogue: 0,0:00:01.00,0:00:02.00,Voice,,0,0,0,,same"
    paths = [make_part(tmp_path / f"part{i}.ass", [event]) for i in range(2)]
    content, report = merge(paths)
    assert content.count(event.encode()) == 2
    assert content.count(b"Style: Voice,") == 1
    assert report["event_count"] == 2


def test_color_matrix_difference_requires_explicit_recorded_header_policy(tmp_path):
    paths = [make_part(tmp_path / "first.ass", [], matrix="TV.709"),
             make_part(tmp_path / "second.ass", [], matrix="TV.601")]
    with pytest.raises(ValueError, match="YCbCr Matrix"):
        merge(paths)
    content, report = merge(paths, use_header_values_for=("YCbCr Matrix",))
    assert b"YCbCr Matrix: TV.709" in content
    decision = report["script_info_conflicts"][0]
    assert decision["key"] == "YCbCr Matrix"
    assert decision["selected_value"] == "TV.709"
    assert decision["source_values"] == ["TV.709", "TV.601"]


def test_different_video_versions_cannot_be_merged(tmp_path):
    first = make_part(tmp_path / "first.ass", [])
    second = make_part(tmp_path / "second.ass", [], video="video v2.mp4")
    with pytest.raises(ValueError, match="different video"):
        merge([first, second])


def test_resolution_conflict_cannot_be_overridden_as_a_color_policy(tmp_path):
    paths = [make_part(tmp_path / "first.ass", []), make_part(tmp_path / "second.ass", [], width=1280)]
    with pytest.raises(ValueError, match="PlayResX"):
        merge(paths, use_header_values_for=("YCbCr Matrix",))
    with pytest.raises(ValueError, match="Only YCbCr Matrix"):
        merge(paths, use_header_values_for=("PlayResX",))


def test_attachments_and_missing_dialogue_styles_are_rejected(tmp_path):
    first = make_part(tmp_path / "first.ass", [])
    attached = make_part(tmp_path / "attached.ass", [], extra="[Fonts]\r\nfontname: example\r\nencoded\r\n")
    with pytest.raises(ValueError, match="Unsupported section"):
        merge([first, attached])
    missing = make_part(tmp_path / "missing.ass", [
        "Dialogue: 0,0:00:01.00,0:00:02.00,Missing,,0,0,0,,text",
    ])
    with pytest.raises(ValueError, match="Undefined dialogue style"):
        merge([first, missing])


def test_unrendered_comment_with_undefined_style_is_preserved(tmp_path):
    first = make_part(tmp_path / "first.ass", [
        "Comment: 0,0:00:00.00,0:00:00.00,Note,,0,0,0,,original note",
    ])
    second = make_part(tmp_path / "second.ass", [])
    content, report = merge([first, second])
    assert b",Note,,0,0,0,,original note" in content
    assert report["sources"][0]["undefined_comment_styles"] == ["Note"]


def test_unknown_ranges_preserve_gaps_and_use_the_media_duration():
    assert unknown_ranges([{"start": 5, "end": 9}, {"start": 1, "end": 3}, {"start": 8, "end": 10}], 12) == [
        {"start": 0.0, "end": 1.0}, {"start": 3.0, "end": 5.0}, {"start": 10.0, "end": 12.0},
    ]
    assert unknown_ranges([{"start": 0, "end": 12}], 12) == []
    with pytest.raises(ValueError, match="outside media"):
        unknown_ranges([{"start": 0, "end": 13}], 12)
