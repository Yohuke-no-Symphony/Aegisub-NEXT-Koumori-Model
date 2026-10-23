from pathlib import Path

from koumori.data.ass import read_ass, recover_events


def document(tmp_path: Path, lines: list[str]) -> dict:
    path = tmp_path / "checked.ass"
    path.write_text("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n" + "\n".join(lines), encoding="utf-8-sig")
    return read_ass(path)


def test_restores_karaoke_original_instead_of_extended_render_spans(tmp_path):
    parsed = document(tmp_path, [
        "Comment: 0,0:00:02.00,0:00:04.00,nano-日语歌词,,0,0,0,karaoke,{\\k100}one{\\k100}two",
        "Comment: 0,0:00:00.00,0:00:00.00,nano-日语歌词,,0,0,0,template syl,code",
        "Dialogue: 0,0:00:01.70,0:00:04.30,nano-日语歌词,,0,0,0,fx,{\\pos(1,2)}one",
    ])
    events, exclusions = recover_events(parsed)
    assert [(event["start"], event["end"]) for event in events] == [(2.0, 4.0)]
    assert events[0]["source"]["kind"] == "karaoke_original"
    assert any(item["reason"] == "generated_render_child" for item in exclusions)


def test_keeps_editorial_gaps_adjacent_splits_and_overlap(tmp_path):
    parsed = document(tmp_path, [
        "Dialogue: 0,0:00:01.00,0:00:02.00,甲 - 杂谈,,0,0,0,,first",
        "Dialogue: 0,0:00:02.00,0:00:03.00,甲 - 杂谈,,0,0,0,,continuous second",
        "Dialogue: 0,0:00:02.50,0:00:04.00,乙 - 杂谈,,0,0,0,,overlap",
        "Dialogue: 0,0:00:05.00,0:00:06.00,甲 - 杂谈,,0,0,0,,gap retained",
    ])
    events, _ = recover_events(parsed)
    assert [(item["start"], item["end"]) for item in events] == [(1, 2), (2, 3), (2.5, 4), (5, 6)]


def test_adjacent_bilingual_twin_uses_primary_authored_boundaries_not_average(tmp_path):
    parsed = document(tmp_path, [
        "Dialogue: 0,0:00:01.00,0:00:03.00,甲 - 中文歌词,,0,0,0,,translation",
        "Dialogue: 0,0:00:01.01,0:00:03.02,甲 - 日语歌词,,0,0,0,,original",
        "Dialogue: 0,0:00:01.02,0:00:03.03,乙 - 日语歌词,,0,0,0,,different voice",
    ])
    events, _ = recover_events(parsed)
    assert len(events) == 2
    assert (events[0]["start"], events[0]["end"]) == (1.0, 3.0)
    assert events[0]["aliases"][0]["raw_start"] == 1.01


def test_recovers_manual_fragment_comments_with_empty_effect_field(tmp_path):
    parsed = document(tmp_path, [
        "Comment: 0,0:00:01.00,0:00:02.00,甲 - 杂谈,,0,0,0,,汪汪汪！",
        "Dialogue: 0,0:00:01.00,0:00:01.40,甲 - 杂谈,汪,0,0,0,,{\\move(0,0,1,1)}汪",
        "Dialogue: 0,0:00:01.20,0:00:01.70,甲 - 杂谈,汪,0,0,0,,{\\move(0,0,1,1)}汪",
        "Dialogue: 0,0:00:01.50,0:00:02.00,甲 - 杂谈,汪,0,0,0,,{\\move(0,0,1,1)}汪",
    ])
    events, exclusions = recover_events(parsed)
    assert len(events) == 1
    assert events[0]["source"]["kind"] == "manual_effect_original"
    assert sum(item["reason"] == "manual_render_child" for item in exclusions) == 3


def test_restores_contiguous_frame_animation_without_merging_normal_short_lines(tmp_path):
    parsed = document(tmp_path, [
        "Dialogue: 0,0:00:01.00,0:00:01.04,甲 - 杂谈,,0,0,0,,{\\pos(1,2)}咕咕",
        "Dialogue: 0,0:00:01.04,0:00:01.08,甲 - 杂谈,,0,0,0,,{\\pos(2,3)}咕咕",
        "Dialogue: 0,0:00:01.08,0:00:01.12,甲 - 杂谈,,0,0,0,,{\\pos(3,4)}咕咕",
        "Dialogue: 0,0:00:02.00,0:00:02.04,甲 - 杂谈,,0,0,0,,{\\pos(3,4)}呀",
        "Dialogue: 0,0:00:03.00,0:00:03.04,甲 - 杂谈,,0,0,0,,{\\pos(3,4)}呀",
    ])
    events, _ = recover_events(parsed)
    assert [(event["start"], event["end"]) for event in events] == [(1, 1.12), (2, 2.04), (3, 3.04)]
    assert events[0]["source"]["kind"] == "frame_animation_original"
    assert len(events[0]["source"]["frame_lines"]) == 3
