"""Keep acoustic decisions distinct from subtitle display times in every evaluation path."""

from copy import deepcopy

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.dual_decode import apply_dual, display_tracks, verify_dual
from koumori.ml.dual_experiment import CONFIG, prepare_dual, score_dual
from koumori.ml.frontend import make_frontend
from koumori.ml.release_decode import proposals


def _example(*, background=False):
    values = np.zeros((600, 2, 3), np.float32)
    values[40:320, 1, 0] = .94
    values[320, 1, 2] = .96
    if background:
        values[80:210, 0, 0] = .92
    raw = np.full((600, 82), -3., np.float32)
    raw[250:, :81] -= 3.
    raw[287:, :81] -= 4.
    table = proposals(values, raw, make_frontend(), make_decoder(), 6.)
    logits = np.zeros(len(table.frames), np.float32)
    logits[table.frames == 250] = 15.
    return table, logits, raw


def test_separated_release_keeps_original_display_and_sends_only_detected_conflicts_for_review():
    table, logits, _ = _example()
    spans, trace = apply_dual(table, logits)
    assert spans["D1"] == spans["D2"]
    assert spans["D1"][0]["end"] == 2.5
    assert spans["D1"][0]["display_end"] == spans["A0"][0]["end"] == 3.2
    assert spans["D1"][0]["review"] is None and trace[0]["later_frame"] is None
    assert display_tracks(spans)["D1"] == spans["A0"]
    logits[table.frames == 287] = 14.
    protected, trace = apply_dual(table, logits)
    assert protected["D1"][0]["end"] == 2.5 and protected["D1"][0]["review"] == "competing_release"
    assert protected["D2"][0]["end"] == 3.2 and protected["D2"][0]["review"] == "competing_release"
    assert trace[0]["later_frame"] == 287
    assert display_tracks(protected)["D2"] == spans["A0"]
    table.support[table.frames >= 270] = 0.
    assert apply_dual(table, logits)[0] == spans


def test_archived_evidence_must_match_real_edits_and_integral_positions():
    table, logits, _ = _example()
    logits[table.frames == 287] = 14.
    spans, trace = apply_dual(table, logits)
    CONFIG.verify_trace(spans, trace)
    for edit in ({"index": False}, {"later_frame": 287.25}, {"later_frame": None}, {"later_frame": 252},
                 {"review": None}, {"mass": .49}, {"spectral_support": False}, {"proposed_frame": 260}):
        with pytest.raises(ValueError):
            CONFIG.verify_trace(spans, [dict(trace[0], **edit)])
    for entries in ([], trace * 2, [{}]):
        with pytest.raises(ValueError):
            CONFIG.verify_trace(spans, entries)


def test_short_or_overlapping_releases_cannot_move_and_an_overrun_is_visible():
    table, logits, _ = _example(background=True)
    spans, trace = apply_dual(table, logits)
    assert not trace and display_tracks(spans)["D2"] == spans["A0"]
    table, logits, _ = _example()
    logits[:] = 0.
    logits[table.frames == 349] = 15.
    table.support[table.frames == 349] = .95
    table.values[320:349, 1, 0] = .6
    spans, _ = apply_dual(table, logits)
    assert spans["D2"][0]["review"] == "after_display"
    assert spans["D2"][0]["end"] == 3.49 and spans["D2"][0]["display_end"] == 3.2
    for changes in ({"display_end": 3.49}, {"review": None}, {"slot": 0}, {"start": .51}, {"end": 4.5}):
        bad = deepcopy(spans)
        bad["D1"][0].update(changes)
        with pytest.raises(ValueError):
            verify_dual(bad)


def test_dual_scoring_uses_the_right_end_for_each_reference_and_exposes_the_cost_of_overwriting(tmp_path):
    table, logits, raw = _example()
    spans, _ = apply_dual(table, logits)
    path = tmp_path / "features.npy"
    np.save(path, raw)
    row = {"id": "clip", "media_sha256": "a" * 64, "frame_count": len(raw), "duration_seconds": 6.,
           "domain": "speech", "source_group_id": "example", "known_ranges": [{"start": .0, "end": 6.}],
           "split": "validation", "features_path": str(path),
           "segments": [{"start": .4, "end": 3.2, "label_quality": "checked_gold"}],
           "annotations": {"edges": [{"slot": 1, "edge": "end", "time": 2.5}]}}
    scores = score_dual([row], {"clip": spans}, tuple(spans))
    assert scores["D1"]["acoustic_edges"]["end"]["matches_100ms"] == 1
    assert scores["A0"]["acoustic_edges"]["end"]["matches_100ms"] == 0
    assert scores["D1"]["editorial"]["all"]["matches_250ms"] == 1
    assert scores["D1"]["acoustic_as_display"]["all"]["matches_250ms"] == 0
    pool = [(dict(row, split="train"), table.values)]
    data = prepare_dual(pool, make_frontend(), make_decoder(), [])
    assert not data.features[..., -2:].any()
    assert data.targets.tolist() == [-70]
    assert data.summary["manual"] == 1
    with pytest.raises(ValueError, match="train"):
        prepare_dual([(row, table.values)], make_frontend(), make_decoder(), [])
