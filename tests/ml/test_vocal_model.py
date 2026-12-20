"""Directional voice transitions must remain separate from editorial timing and unknown regions."""

import numpy as np
import pytest
import torch

from koumori.ml.frontend import make_frontend
from koumori.ml.vocal_model import export_detector, fit_detector, score_frames
from koumori.ml.vocal_samples import directional_features, prepare_events


def example(tmp_path):
    raw = np.zeros((600, 82), np.float32)
    raw[100:300, :81] = 2.
    raw[365:510, :81] = 1.
    raw_path = tmp_path / "input.npy"
    np.save(raw_path, raw)
    values = np.zeros((600, 2, 3), np.float32)
    values[100:510, 0, 0] = .94
    row = {"id": "train", "source_group_id": "original", "features_path": str(raw_path), "frame_count": 600,
           "duration_seconds": 6., "split": "train", "known_ranges": [{"start": 0., "end": 6.}],
           "domain": "singing", "segments": [{"start": .3, "end": 5.9, "label_quality": "checked_gold"}]}
    refs = {"train": {"start": [1., 3.65], "end": [3., 5.1],
                      "phrases": [{"start": 1., "end": 3.}, {"start": 3.65, "end": 5.1}]}}
    return row, values, refs, raw


def test_reversing_a_transition_swaps_heads_and_blocking_cannot_move_a_peak(tmp_path):
    _, _, _, raw = example(tmp_path)
    forward = directional_features(raw, np.array([100, 300]), make_frontend())
    np.testing.assert_allclose(forward[0, 0], forward[1, 1], atol=1e-5)
    np.testing.assert_allclose(forward[0, 1], forward[1, 0], atol=1e-5)
    assert not np.array_equal(forward[0, 0], forward[0, 1])


def test_editorial_time_cannot_create_edge_labels_or_fill_unknown_silence(tmp_path):
    row, values, refs, _ = example(tmp_path)
    with pytest.raises(ValueError, match="evidence"):
        prepare_events([(row, values)], make_frontend(), {})
    train = prepare_events([(row, values)], make_frontend(), refs)
    assert train.summary["listening_start"] == train.summary["listening_end"] == 2
    assert train.summary["continuity"] > 0 and train.summary["weak_only"]
    row["segments"][0]["end"] = 4.5
    same = prepare_events([(row, values)], make_frontend(), refs)
    assert torch.equal(same.features, train.features)
    assert torch.equal(same.labels, train.labels)
    refs["train"]["phrases"] = []
    with pytest.raises(ValueError, match="continuity"):
        prepare_events([(row, values)], make_frontend(), refs)


def test_other_voices_held_out_sources_and_unresolved_regions_do_not_supply_targets(tmp_path):
    row, values, refs, _ = example(tmp_path)
    with pytest.raises(ValueError, match="train"):
        prepare_events([(dict(row, split="test"), values)], make_frontend(), refs)
    with pytest.raises(ValueError, match="outside"):
        prepare_events([(row, values)], make_frontend(), dict(refs, other=refs["train"]))
    with pytest.raises(ValueError, match="evidence"):
        prepare_events([(row, np.ones_like(values))], make_frontend(), refs)
    row["annotations"] = {"unresolved_blind_ranges": [{"start": 0., "end": 6.}]}
    with pytest.raises(ValueError, match="evidence"):
        prepare_events([(row, values)], make_frontend(), refs)
    row["annotations"] = {"acoustic": [{"start": 1., "end": 3., "slot": 0}]}
    data = prepare_events([(row, values)], make_frontend(), refs)
    assert data.summary["listening_start"] == 1
    assert data.summary["manual_end"] == 1 and not data.summary["weak_only"]
    human = prepare_events([(row, values)], make_frontend(), {})
    assert "listening_start" not in human.summary and not human.summary["weak_only"]


def test_detector_export_agrees_across_inference_chunks(tmp_path):
    row, values, refs, raw = example(tmp_path)
    data = prepare_events([(row, values)], make_frontend(), refs)
    model, stats = fit_detector(data, seed=17, epochs=2, device="cpu")
    assert stats["weak_only"] and stats["epochs"] == 2
    network, weights, info = export_detector(model, data)
    assert info["max_absolute_error"] < 1e-5 and weights
    predicted = score_frames(network, raw, make_frontend(), block=71)
    assert predicted.shape == (len(raw), 2)
    np.testing.assert_allclose(predicted, score_frames(model, raw, make_frontend()), atol=1e-5)
    assert np.isfinite(predicted).all()
    assert ((predicted >= 0) & (predicted <= 1)).all()
