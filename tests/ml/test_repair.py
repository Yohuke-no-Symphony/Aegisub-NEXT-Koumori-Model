"""Directional competition and safeguards for repairing a frozen segmentation."""

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.frontend import make_frontend
from koumori.ml.pair_samples import Evidence
from koumori.ml.repair_decode import repair, score_options
from koumori.ml.repair_training import fit_repair, prepare_repair
from koumori.ml.vocal_model import export_detector, score_frames


def example(tmp_path):
    raw = np.full((600, 82), -3., np.float32)
    raw[220:280, :81] -= 4.
    raw[:30, :81] -= 3.
    raw[550:, :81] -= 3.
    path = tmp_path / "voice.npy"
    np.save(path, raw)
    values = np.zeros((600, 2, 3), np.float32)
    values[30:550, 1, 0] = .94
    values[220:280, 1, 0] = .2
    values[220, 1, 2] = values[280, 1, 1] = .96
    row = {"id": "sample", "source_group_id": "original", "frame_count": len(raw), "duration_seconds": 6.,
           "domain": "singing", "known_ranges": [{"start": 0., "end": 6.}], "features_path": str(path),
           "segments": [{"start": .15, "end": 5.8, "label_quality": "checked_gold"}], "split": "train"}
    return row, values, raw, Evidence([(220, 280)], [(30, 220), (280, 550)])


def build(row, values, evidence):
    return prepare_repair([(row, values)], make_frontend(), make_decoder(), {"sample": evidence})


def test_local_opponents_are_from_reviewed_audio_only(tmp_path):
    row, values, _, evidence = example(tmp_path)
    data = build(row, values, evidence)
    assert data.features.shape[1:] == (2, 11, 126)
    assert data.summary["listening_pause"] == 2 and data.summary["listening_phrase"] == 4
    assert data.summary["weak_only"] and float(data.weights.mean()) == pytest.approx(1.)
    row["segments"][0]["end"] = 4.
    np.testing.assert_array_equal(data.features, build(row, values, evidence).features)
    with pytest.raises(ValueError, match="train"):
        build(dict(row, split="test"), values, evidence)
    with pytest.raises(ValueError, match="outside"):
        build(dict(row, id="other"), values, evidence)
    with pytest.raises(ValueError, match="evidence"):
        build(row, values, Evidence())
    with pytest.raises(ValueError, match="evidence"):
        build(row, values, Evidence([(220, 280)], [(30, 550)]))


def test_ignore_ambiguity_and_shared_audio_have_priority(tmp_path):
    row, values, _, evidence = example(tmp_path)
    for labels in ({"unresolved_blind_ranges": [{"start": 2., "end": 3.}]},
                   {"reviews": [{"decision": "ignore", "start": 2., "end": 3.}]},
                   {"boundaries": [{"time": 2.2, "decision": "overlap"}]}):
        with pytest.raises(ValueError, match="evidence"):
            build(dict(row, annotations=labels), values, evidence)
    row["annotations"] = {"acoustic": [{"start": .3, "end": 2.2, "slot": 1},
                                       {"start": 2.8, "end": 5.5, "slot": 1}]}
    data = build(row, values, evidence)
    assert not data.summary["weak_only"] and data.summary["listening_phrase"] == 0
    values[250, 0, 0] = 1.
    with pytest.raises(ValueError, match="evidence"):
        build(row, values, evidence)
    values[250, 0, 0] = 0.
    evidence.shared_audio.append((240, 260))
    with pytest.raises(ValueError, match="evidence"):
        build(row, values, evidence)


def test_seeded_score_reproduces_onnx(tmp_path):
    row, values, raw, evidence = example(tmp_path)
    data = build(row, values, evidence)
    model, metrics = fit_repair(data, seed=17, epochs=3, device="cpu")
    second, repeat = fit_repair(data, seed=17, epochs=3, device="cpu")
    assert metrics == repeat and metrics["final_loss"] < metrics["initial_loss"]
    network, _, stats = export_detector(model, data)
    assert stats["max_absolute_error"] < 1e-5
    np.testing.assert_allclose(score_frames(second, raw, make_frontend()), score_frames(network, raw, make_frontend()),
                               atol=1e-5)


def test_join_only_for_continuous_voice_and_no_competing_slot(tmp_path):
    _, values, raw, _ = example(tmp_path)
    scores = np.full((len(raw), 2), .05, np.float32)

    def decode():
        return repair(values, raw, make_decoder(), 6., scores)[0]

    original = decode()["A0"]
    assert len(original) == 2 and decode()["J1"] == original
    raw[220:280] = raw[210]
    changed = decode()
    assert changed["A0"] == original and len(changed["J1"]) == 1
    joined = changed["J1"][0]
    assert (joined["start"], joined["end"], joined["slot"]) == (.3, 5.5, 1)
    scores[221, 1] = .94
    assert decode()["J1"] == original
    scores[221, 1] = .05
    values[241:245, 0, 0] = .93
    assert decode()["J1"] == original
    values[241:245, 0, 0] = 0.
    values[30:190, 1, 0] = 0.
    assert len(decode()["J1"]) == 2


def test_distinct_reentries_compete_and_close_rivals_abstain(tmp_path):
    _, values, raw, _ = example(tmp_path)
    raw[245:260, :81] += 3.
    values[220:280, 1, 0] = .94
    values[:, :, 1:] = 0.
    scores = np.full((len(raw), 2), .05, np.float32)
    scores[220, 1] = scores[280, 0] = .98
    scores[245, 0] = .91
    options = [(0, 220, 245), (0, 220, 280)]
    assert score_options(scores, options)[1] > score_options(scores, options)[0]
    arms, trace = repair(values, raw, make_decoder(), 6., scores)
    assert len(arms["J1"]) == 1 and len(arms["J2"]) == 2 and len(trace["pairs"]) == 2
    assert arms["J2"][0]["end"] == 2.2 and arms["J2"][1]["start"] == 2.8
    scores[245, 0] = .98
    arms, _ = repair(values, raw, make_decoder(), 6., scores)
    assert arms["J2"] == arms["A0"]
    scores[245, 0] = .899
    scores[280, 0] = .901
    assert not score_options(scores, options).any()


def test_end_requires_a_supported_change_and_preserves_overlap(tmp_path):
    _, values, raw, _ = example(tmp_path)
    raw[510:550, :81] -= 3.
    scores = np.full((len(raw), 2), .12, np.float32)
    scores[510, 1] = .99
    arms, _ = repair(values, raw, make_decoder(), 6., scores)
    assert arms["J3"][-1]["end"] == 5.1 and arms["J2"][-1]["end"] == 5.5
    values[480:500, 0, 0] = .94
    arms, _ = repair(values, raw, make_decoder(), 6., scores)
    assert arms["J3"] == arms["J2"]
    with pytest.raises(ValueError):
        repair(values, raw, make_decoder(), 6., scores[:-1])


def test_held_out_exclusions_are_not_removed_or_reassigned():
    from koumori.ml.transition_experiment import _blocked

    w = {"recording_id": "source", "origin": 14., "duration": 6., "exclude_training": True,
         "reason": "possible_shared_audio"}
    assert _blocked({"windows": [w]}) == {("source", 14., 6.)}
    assert not _blocked({"windows": [dict(w, exclude_training=False), dict(w, reason="uncertain")]})
    assert not _blocked(None)
