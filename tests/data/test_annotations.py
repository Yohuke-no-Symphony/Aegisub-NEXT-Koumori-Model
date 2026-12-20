import copy
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from koumori.data import annotations
from koumori.data.annotations import acoustic_targets, load_annotations, save_annotations, save_review


@pytest.fixture
def record():
    return {
        "id": "rec_1",
        "source_group_id": "source_1",
        "split": "train",
        "media_sha256": "a" * 64,
        "audio_sha256": "b" * 64,
        "sample_rate": 16000,
        "audio_origin_seconds": 0.0,
        "audio_frame_count": 320000,
        "audio_stream_index": 1,
        "duration_seconds": 20.0,
        "frame_count": 2000,
        "domain": "unknown",
        "known_ranges": [{"start": 0.0, "end": 20.0}],
        "segments": [{"id": "seg_1", "start": 1.0, "end": 3.0, "slot": 0, "domain": "singing"}],
    }


def _path(tmp_path):
    return tmp_path / "data/annotations" / ("a" * 64) / "annotations.json"


def _review(tmp_path, record, **kwargs):
    args = {
        "case_id": "one",
        "decision": "acoustic",
        "start": 1.0,
        "end": 1.5,
        "time": 1.5,
        "slot": 1,
        "revision": load_annotations(tmp_path, record)["revision"],
    }
    return save_review(tmp_path, record, **(args | kwargs))


def _batch(tmp_path, record, **kwargs):
    args = {
        "acoustic": [],
        "known_ranges": [],
        "boundaries": [],
        "revision": load_annotations(tmp_path, record)["revision"],
    }
    return save_annotations(tmp_path, record, **(args | kwargs))


def test_no_annotations_leaves_editorial_and_all_acoustic_frames_unknown(tmp_path, record):
    state = load_annotations(tmp_path, record)
    assert not (tmp_path / "data").exists()
    assert len(state["revision"]) == 64
    assert state == {"acoustic": [], "known_ranges": [], "boundaries": [], "reviews": [], "edges": [],
                     "revision": state["revision"]}
    target, mask = acoustic_targets(state, 0, record["frame_count"], 3)
    assert not target.any() and not mask.any()
    assert target.shape == mask.shape == (3, 3, 1024)
    assert target.dtype == mask.dtype == np.float32


def test_single_review_is_slot_local_and_revisable(tmp_path, record):
    original = copy.deepcopy(record)
    state = _review(tmp_path, record)
    assert state["reviews"][0]["decision"] == "acoustic"
    assert state["known_ranges"] == []
    assert state["acoustic"][0]["domain"] == "singing"
    assert record == original
    target, mask = acoustic_targets(state, 0, 2000, 3)
    assert target[1, 0, 100:150].all()
    assert target[1, 1, 100] == target[1, 2, 150] == 1
    assert not mask[[0, 2]].any() and not mask[:, :, :100].any()
    assert not mask[:, :, 151:].any()
    np.testing.assert_array_equal(mask[1, :, 150], [0, 0, 1])
    replacement = _review(tmp_path, record, decision="split")
    assert replacement["revision"] != state["revision"]
    assert replacement["acoustic"] == []
    assert replacement["boundaries"][0]["time"] == 1.5
    assert replacement["boundaries"][0]["decision"] == "split"
    assert replacement == load_annotations(tmp_path, record)
    assert _review(tmp_path, record, decision="ignore")["boundaries"] == []


def test_explicit_ranges_enable_negatives_and_keep_non_grid_closing_edge_across_windows(tmp_path, record):
    state = _batch(
        tmp_path,
        record,
        acoustic=[{"start": 10.125, "end": 10.263, "slot": 1, "domain": "speech"}],
        known_ranges=[{"start": 3.0, "end": 4.0}],
        boundaries=[{"time": 10.24, "decision": "join", "slot": 1}],
    )
    target, mask = acoustic_targets(state, 0, 2000, 3)
    assert mask[:, :, 300:400].all() and not target[:, :, 300:400].any()
    assert not mask[:, :, 400:1013].any()
    assert not mask[0, :, 1023].any()
    assert target[1, 1, 1013] > 0.8
    target, mask = acoustic_targets(state, 1024, 2000, 3)
    assert target[1, 2, 2] > 0.9 and mask[1, 2, 2] == 1
    assert not mask[:, :, 3:].any()
    assert state["boundaries"][0]["decision"] == "join"


def test_replacement_retains_unrelated_reviews_and_rejects_conflicting_slots(tmp_path, record):
    _review(tmp_path, record, decision="overlap", time=1.0)
    state = _batch(tmp_path, record, acoustic=[{"start": 1.0, "end": 2.0, "slot": 1}])
    assert state["boundaries"][0]["decision"] == "overlap"
    with pytest.raises(ValueError):
        _review(tmp_path, record, case_id="two", decision="split", time=1.0)
    with pytest.raises(ValueError):
        _review(tmp_path, record, case_id="three")
    assert load_annotations(tmp_path, record) == state


@pytest.mark.parametrize(
    "change",
    [
        {"audio_sha256": "e" * 64},
        {"audio_stream_index": 2},
        {"segments": []},
        {"known_ranges": []},
        {"split": "validation"},
        {"source_group_id": "other"},
    ],
)
def test_same_media_changed_preparation_rejected_even_when_first_write(tmp_path, record, change):
    revised = record | change
    revision = load_annotations(tmp_path, record)["revision"]
    assert revision != load_annotations(tmp_path, revised)["revision"]
    with pytest.raises(ValueError, match="revision"):
        _batch(tmp_path, revised, revision=revision)
    _review(tmp_path, record)
    with pytest.raises(ValueError, match="identity"):
        load_annotations(tmp_path, revised)


def test_validation_is_hand_labelled_only_and_test_quarantine_excluded(tmp_path, record):
    val = record | {"split": "validation"}
    with pytest.raises(ValueError):
        _review(tmp_path, val)
    _batch(tmp_path, val, acoustic=[{"start": 1.0, "end": 2.0, "slot": 0}])
    assert load_annotations(tmp_path, val)["acoustic"]
    with pytest.raises(ValueError):
        load_annotations(tmp_path, record | {"split": "test"})
    path = tmp_path / "data/quarantine.json"
    path.write_text(json.dumps({"schema_version": 1, "items": [{"video_sha256": record["media_sha256"]}]}))
    with pytest.raises(ValueError, match="Quarantined"):
        load_annotations(tmp_path, val)


@pytest.mark.parametrize(("edge", "when", "channel"), [("start", 1.0, 1), ("end", 1.5, 2)])
def test_single_edge_only_supervises_confirmed_channel_and_frame(tmp_path, record, edge, when, channel):
    state = _review(tmp_path, record, decision=edge, time=1.2)
    assert state["edges"] == [{"time": when, "slot": 1, "edge": edge}]
    assert state["known_ranges"] == state["acoustic"] == state["boundaries"] == []
    target, mask = acoustic_targets(state, 0, 2000, 3)
    assert target[1, channel, int(when * 100)] == mask[1, channel, int(when * 100)] == 1
    assert np.count_nonzero(mask) == np.count_nonzero(target) == 1
    assert not acoustic_targets(state, 1024, 2000, 3)[1].any()
    with pytest.raises(ValueError, match="slots"):
        acoustic_targets(state, 0, 2000, 1)
    assert _review(tmp_path, record, decision="ignore")["edges"] == []


def test_boundary_edge_across_windows_and_at_media_end(tmp_path, record):
    state = _batch(tmp_path, record, edges=[{"time": 10.236, "slot": 2, "edge": "start"},
                                            {"time": 20., "slot": 2, "edge": "end"}])
    assert not acoustic_targets(state, 0, 2000, 3)[1].any()
    target, mask = acoustic_targets(state, 1024, 2000, 3)
    assert np.count_nonzero(mask) == np.count_nonzero(target) == 2
    assert target[2, 1, 0] == target[2, 2, 975] == 1
    updated = _batch(tmp_path, record, boundaries=[{"time": 2., "slot": 2, "decision": "join"}])
    assert updated["edges"] == state["edges"]
    assert _batch(tmp_path, record, edges=[])["edges"] == []


@pytest.mark.parametrize("change", [{"time": -1}, {"time": float("inf")}, {"slot": False}, {"edge": "coverage"}])
def test_bad_edges_are_atomic(tmp_path, record, change):
    edge = {"time": 1., "slot": 1, "edge": "start"}
    state = _review(tmp_path, record, decision="start")
    for row in (edge | change, edge):
        with pytest.raises(ValueError):
            _batch(tmp_path, record, edges=[row])
    assert load_annotations(tmp_path, record) == state


def test_legacy_revision_unchanged_until_explicit_save(tmp_path, record):
    _review(tmp_path, record, decision="split")
    path = _path(tmp_path)
    legacy = json.loads(path.read_bytes())
    legacy.pop("edges", None)
    for row in legacy["reviews"]:
        row.pop("blind", None)
    path.write_text(json.dumps(legacy))
    before = path.read_bytes()
    state = load_annotations(tmp_path, record)
    assert state["revision"] == annotations._hash(legacy)
    assert not state["edges"] and path.read_bytes() == before
    changed = _review(tmp_path, record, case_id="two", decision="end", revision=state["revision"])
    assert changed["boundaries"] == state["boundaries"]
    assert changed["edges"] == [{"edge": "end", "slot": 1, "time": 1.5}]


def test_blind_window_decisions_cannot_overwrite_model_assisted_history(tmp_path, record):
    state = _review(tmp_path, record, decision="split")
    with pytest.raises(ValueError, match="different review mode"):
        _review(tmp_path, record, decision="start", blind_window=0)
    assert state == load_annotations(tmp_path, record)


@pytest.mark.parametrize("window", [-1, 2, 1.2, True])
def test_invalid_blind_window_cannot_authorize_validation_writes(tmp_path, record, window):
    with pytest.raises(ValueError, match="window"):
        _review(tmp_path, {**record, "split": "validation"}, decision="start", blind_window=window)
    assert not _path(tmp_path).exists()


@pytest.mark.parametrize(
    "change",
    [
        {"media_sha256": "../../../corrupt"},
        {"audio_sha256": "f" * 63},
        {"sample_rate": 44100},
        {"audio_origin_seconds": -1},
    ],
)
def test_reject_invalid_media(tmp_path, record, change):
    with pytest.raises(ValueError):
        load_annotations(tmp_path, record | change)
    assert not (tmp_path / "data").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"slot": -1},
        {"slot": False},
        {"time": float("nan")},
        {"time": True},
        {"decision": "merge"},
        {"decision": "join", "time": 1.75},
        {"end": 21},
        {"start": 2},
        {"case_id": ""},
        {"start": -1},
    ],
)
def test_reject_malformed_reviews(tmp_path, record, change):
    with pytest.raises(ValueError):
        _review(tmp_path, record, **change)
    assert not _path(tmp_path).exists()


def test_no_silent_overwrite_and_failed_publish_keeps_previous_state(tmp_path, record, monkeypatch):
    state = _review(tmp_path, record)
    with pytest.raises(ValueError, match="revision"):
        _review(tmp_path, record, decision="ignore", revision="obsolete")

    def fail(*_):
        raise OSError("disk full")

    monkeypatch.setattr(annotations.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        _review(tmp_path, record, decision="ignore")
    assert list(_path(tmp_path).parent.iterdir()) == [_path(tmp_path)]
    assert load_annotations(tmp_path, record) == state


def test_competing_revisions_cannot_both_win(tmp_path, record):
    revision = load_annotations(tmp_path, record)["revision"]

    def attempt(index):
        try:
            _review(tmp_path, record, case_id=str(index), decision="ignore", revision=revision)
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sum(pool.map(attempt, range(2))) == 1
    assert len(load_annotations(tmp_path, record)["reviews"]) == 1


def test_redirected_directory_is_rejected(tmp_path, record):
    outside = tmp_path / "other"
    outside.mkdir()
    (tmp_path / "data").mkdir()
    try:
        (tmp_path / "data/annotations").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation unavailable")
    with pytest.raises(ValueError):
        _review(tmp_path, record)
    assert list(outside.iterdir()) == []


def test_outside_sentence_no_negatives_even_across_adjacent_and_overlapping_slots(tmp_path, record):
    state = _batch(
        tmp_path,
        record,
        acoustic=[
            {"slot": 0, "start": 0.01, "end": 1.0},
            {"slot": 0, "start": 1.0, "end": 1.2},
            {"slot": 1, "start": 0.9, "end": 1.1},
        ],
    )
    target, mask = acoustic_targets(state, 0, 2000, 2)
    assert target[0, 1, 100] == target[0, 2, 100] == 1
    assert target[:, 0, 100].all() and not mask[1, :, 89].any() and not mask[1, :, 111].any()
    assert not mask[:, :, 0].any()
    with pytest.raises(ValueError, match="slots"):
        acoustic_targets(state, 0, 2000, 1)


def test_invalid_ranges_and_boundary_data_do_not_publish(tmp_path, record):
    with pytest.raises(ValueError, match="Overlapping"):
        _batch(tmp_path, record, known_ranges=[{"start": 0.0, "end": 2.0}, {"start": 1.0, "end": 3.0}])
    with pytest.raises(ValueError, match="boundary"):
        _batch(tmp_path, record, boundaries=[{"time": 0.0, "slot": 0, "decision": "acoustic"}])
    with pytest.raises(ValueError, match="domain"):
        _batch(tmp_path, record, acoustic=[{"start": 0.0, "end": 1.0, "slot": 0, "domain": "instrumental"}])
    assert not _path(tmp_path).exists()


def test_manual_edit_while_saving_is_detected_before_publication(tmp_path, record, monkeypatch):
    state = _review(tmp_path, record)
    path = _path(tmp_path)
    current = json.loads(path.read_bytes())
    current["reviews"][0]["decision"] = "join"
    monkeypatch.setattr(annotations.os, "fsync", lambda fd: path.write_text(json.dumps(current)))
    with pytest.raises(ValueError, match="revision"):
        _review(tmp_path, record, decision="ignore", revision=state["revision"])
    assert json.loads(path.read_bytes()) == current
    assert list(path.parent.iterdir()) == [path]


def test_modified_file_refuses_duplicate_keys_and_invalid_trusted_ranges(tmp_path, record):
    _review(tmp_path, record)
    path = _path(tmp_path)
    contents = path.read_text()
    path.write_text('{"reviews": [],' + contents[1:])
    with pytest.raises(ValueError, match="Duplicate key"):
        load_annotations(tmp_path, record)
    path.write_text(json.dumps({**json.loads(contents), "known_ranges": [{"start": 0, "end": 30}]}))
    with pytest.raises(ValueError, match="media duration"):
        load_annotations(tmp_path, record)
