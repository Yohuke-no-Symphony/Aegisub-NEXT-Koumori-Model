"""Production inputs stay frozen while a trained model locates the end of one voice."""

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import make_frontend
from koumori.ml.release_decode import ARMS, apply_releases, proposals, verify_intervals
from koumori.ml.release_training import fit_release, prepare_releases
from koumori.ml.vocal_model import _logits, export_logits


def sample(tmp_path):
    raw = np.full((700, 82), -3., np.float32)
    raw[250:330, :81] -= 4.
    raw[580:, :81] -= 3.
    values = np.zeros((len(raw), 2, 3), np.float32)
    values[35:280, 1, 0] = values[330:580, 1, 0] = .94
    values[280, 1, 2] = .91
    path = tmp_path / "voice.npy"
    np.save(path, raw)
    row = {"id": "sample", "frame_count": len(raw), "duration_seconds": 7., "domain": "speech",
           "source_group_id": "original", "known_ranges": [{"start": .0, "end": 7.}],
           "split": "train", "segments": [{"start": .1, "end": 6., "label_quality": "checked_gold"}],
           "features_path": str(path)}
    window = {"recording_id": "sample", "split": "train", "origin": 0., "duration": 7.,
              "readings": [[[.34, 2.48], [3.3, 5.79]], [[.36, 2.52], [3.32, 5.81]]]}
    return row, values, raw, window


def build(row, values, *windows):
    return prepare_releases([(row, values)], make_frontend(), make_decoder(), windows)


def test_no_display_labels_no_context_leaks_and_no_training_on_validation(tmp_path):
    row, values, _, window = sample(tmp_path)
    data = build(row, values, window)
    assert data.summary["listening"] == 2 and data.summary["weak_only"]
    assert data.targets.tolist() == [-30, 0]
    row["segments"][0]["end"] = 4.
    np.testing.assert_array_equal(data.features, build(row, values, window).features)
    shared = dict(window, origin=3., duration=.3, readings=[[], []], exclude_training=True,
                  reason="possible_shared_audio")
    assert build(row, values, window, shared).targets.tolist() == [0]
    for w in (dict(window, split="validation"), dict(window, flags=[True, False]),
              dict(window, exclude_training=True), dict(window, readings=[window["readings"][0], []])):
        with pytest.raises(ValueError, match="evidence"):
            build(row, values, w)
    with pytest.raises(ValueError, match="train"):
        build(dict(row, split="validation"), values, window)
    with pytest.raises(ValueError, match="outside"):
        build(row, values, window, dict(window, recording_id="bad"))


def test_manual_priority_and_overlap_protection(tmp_path):
    row, values, _, window = sample(tmp_path)
    row["annotations"] = {"edges": [{"slot": 1, "edge": "end", "time": 2.55}]}
    data = build(row, values, window)
    assert data.targets.tolist() == [-25, 0]
    assert data.summary["manual"] == 1 and data.summary["listening"] == 1
    row["annotations"]["reviews"] = [{"start": 2., "end": 3., "decision": "ignore"}]
    assert build(row, values, window).targets.tolist() == [0]
    values[390:405, 0, 0] = .96
    with pytest.raises(ValueError, match="evidence"):
        build(row, values, window)


def test_correct_only_an_unambiguous_end_never_recut_or_move_the_start(tmp_path):
    _, values, raw, _ = sample(tmp_path)
    table = proposals(values, raw, make_frontend(), make_decoder(), 7.)
    logits = np.zeros(len(table.frames), np.float32)
    logits[table.frames == 250] = 15.
    changed, _ = apply_releases(table, logits)
    assert len(changed["A0"]) == 2 and changed["A0"][0]["end"] == pytest.approx(2.8)
    for k in ARMS:
        assert changed[k][0]["end"] == 2.5
        assert changed[k][1] == changed["A0"][1]
        verify_intervals(changed["A0"], changed[k])
        with pytest.raises(ValueError):
            verify_intervals(changed["A0"], [{**s, "start": .45} for s in changed[k]])
    logits[table.frames == 220] = 15.
    assert apply_releases(table, logits)[0][ARMS[-1]] == changed["A0"]
    with pytest.raises(ValueError):
        apply_releases(table, logits[:-1])


def test_silence_competing_voices_short_answer_and_existing_overlap_are_immutable(tmp_path):
    _, values, raw, _ = sample(tmp_path)
    raw[:] = -3.
    table = proposals(values, raw, make_frontend(), make_decoder(), 7.)
    logits = (table.frames == 250).astype(np.float32) * 20.
    predictions, _ = apply_releases(table, logits)
    assert all(x == table.baseline for x in predictions.values())
    values[90:180, 0, 0] = .95
    values[330:540, 1, 0] = 0.
    table = proposals(values, raw, make_frontend(), make_decoder(), 7.)
    assert not len(table.frames)
    assert all(v == table.baseline for v in apply_releases(table, np.empty(0))[0].values())


def test_rank_training_has_deterministic_scores_and_onnx_parity(tmp_path):
    row, values, _, window = sample(tmp_path)
    data = build(row, values, window)
    model, trace = fit_release(data, seed=17, epochs=4, device="cpu")
    other, statistics = fit_release(data, seed=17, epochs=4, device="cpu")
    assert trace == statistics and trace["final_loss"] < trace["initial_loss"]
    x = data.features[data.mask]
    network, _, stats = export_logits(model, x)
    assert stats["max_absolute_error"] < 1e-5
    np.testing.assert_allclose(_logits(network, x.numpy()), _logits(other, x.numpy()), atol=1e-5)


def test_replay_preserves_background_across_multiple_foreground_phrases():
    original = [{"start": .0, "end": 6., "confidence": .8, "slot": 0},
                {"start": 1., "end": 2., "confidence": .9, "slot": 1},
                {"start": 3., "end": 5., "confidence": .95, "slot": 1}]
    verify_intervals(original, [dict(s) for s in original])
    with pytest.raises(ValueError, match="protected"):
        verify_intervals(original, [*original[:2], dict(original[2], end=4.75)])


def test_replay_requires_conservative_edits_to_be_a_subset_and_counts_both_directions():
    from koumori.ml.release_experiment import _changes, _verify

    original = [{"start": .0, "end": 1., "confidence": .8}, {"start": 2., "end": 3., "confidence": .8}]
    revised = [dict(original[0], end=.8), dict(original[1], end=3.1)]
    spans = {"A0": original, "E1": revised, "E2": [revised[0], original[1]]}
    _verify(spans)
    with pytest.raises(ValueError, match="subset"):
        _verify(dict(spans, E2=[revised[0], dict(original[1], end=3.2)]))
    scores = {k: {"editorial": {"all": {"matches_250ms": 0, "edits": 0}}} for k in spans}
    trace = [[0, 100, 80, .9, .8, True], [1, 300, 310, .6, .3, False]]
    counts = _changes({"example": spans}, {"example": trace}, scores)
    assert counts["E1"]["earlier"] == counts["E1"]["later"] == 1
    assert counts["E1"]["median_shift_ms"] == -50
    assert counts["E2"]["median_shift_ms"] == -200
    with pytest.raises(ValueError, match="disagree"):
        _changes({"example": spans}, {"example": trace[:1]}, scores)
