"""Train on audible gaps and continuous interiors without requiring a peak from the installed model."""

from copy import deepcopy

import numpy as np
import pytest

from koumori.ml.boundary_ranking import LOG_ODDS
from koumori.ml.decoder import make_decoder
from koumori.ml.export import file_hash
from koumori.ml.frontend import make_frontend
from koumori.ml.internal_decode import ARMS, candidates, reconstruct, verify_internal, verify_trace
from koumori.ml.internal_features import describe_grid, grid
from koumori.ml.internal_training import export_internal, fit_internal, prepare_internal
from koumori.ml.vocal_model import _logits


def sample(tmp_path):
    raw = np.full((800, 82), -3., np.float32)
    raw[285:340, :81] -= 3
    path = tmp_path / "voice.npy"
    np.save(path, raw)
    values = np.zeros((800, 2, 3), np.float32)
    values[25:700, 1, 0] = .94
    row = {"id": "sample", "source_group_id": "original", "frame_count": len(raw), "duration_seconds": 8.,
           "domain": "singing", "known_ranges": [{"start": 0., "end": 8.}], "features_path": str(path),
           "segments": [{"start": .15, "end": 7.8, "label_quality": "checked_gold"}], "split": "train"}
    window = {"recording_id": "sample", "split": "train", "origin": 0., "duration": 8.,
              "readings": [[[.25, 2.85], [3.4, 7.]], [[.24, 2.85], [3.4, 7.01]]]}
    baseline = [{"start": .25, "end": 7., "slot": 1, "lane": 0, "confidence": .94}]
    return row, window, values, raw, baseline


def test_context_contrast_holds_out_the_complete_recording_source(tmp_path):
    import torch

    from koumori.ml.internal_context import ContextTraining, describe_context, project

    row, window, values, _, _ = sample(tmp_path)

    def build(first, *, shared=False):
        records, windows = [], []
        for i in range(3):
            path = tmp_path / f"context-{i}.npy"
            rng = np.random.default_rng(i)
            encoded = rng.standard_normal((1, 768, 512), dtype=np.float32)
            np.save(path, encoded)
            key = f"clip{i}"
            records.append((dict(row, id=key, context_features_path=str(path), context_features_sha256=file_hash(path),
                                 source_group_id="shared" if shared or i < 2 else key), values))
            windows.append(dict(window, recording_id=key))
        windows[0]["readings"] = [[[.25, first], [3.4, 7.]]] * 2
        context = ContextTraining()
        data = prepare_internal(records, make_frontend(), make_decoder(), windows, context=context)
        augmented, fit = context.augment(data)
        assert torch.equal(augmented.features[:, :-12], data.features)
        return augmented, fit, records

    with pytest.raises(ValueError, match="source"):
        build(2.85, shared=True)
    a, _, _ = build(2.85)
    b, fit, records = build(2.6)
    idx = [j for j, g in enumerate(a.groups) if g == "shared" and a.labels[j]][1]
    torch.testing.assert_close(a.features[a.bags[idx]], b.features[b.bags[idx]], atol=0., rtol=0.)
    assert not torch.equal(a.features[a.bags[-1]], b.features[b.bags[-1]])
    curve = project(records[1][0], fit)
    assert curve.shape == (800,)
    np.testing.assert_array_equal(curve[::2], curve[1::2])
    assert describe_context(curve, [(285, 340)]).shape == (1, 12)
    model, _ = fit_internal(b, seed=17, epochs=1)
    ort, _, _ = export_internal(model, b)
    from types import SimpleNamespace

    from koumori.ml.internal_decode import predict_internal

    inputs = SimpleNamespace(decoder=make_decoder(), frontend=make_frontend())
    predict_internal(inputs, ort, values, np.load(row["features_path"]), 8., model, context=curve)
    with pytest.raises(ValueError, match="context"):
        predict_internal(inputs, ort, values, np.load(row["features_path"]), 8., model, context=curve[:-1])
    with pytest.raises(ValueError, match="context"):
        project(dict(records[1][0], frame_count=1500), fit)
    with pytest.raises(ValueError, match="cache"):
        project(dict(records[1][0], context_features_sha256="changed"), fit)


def test_dense_proposals_need_neither_parent_peaks_nor_a_broadband_valley(tmp_path):
    _, _, values, raw, base = sample(tmp_path)
    raw.fill(-3.)
    options = list(candidates(values, base))
    assert (0, 285, 340) in options and (0, 50, 65) in options
    assert all(50 <= a < b <= 675 and 15 <= b - a <= 100 for _, a, b in options)
    assert not list(candidates(values, [dict(base[0], end=.89)]))
    values[400:440, 0, 0] = .9
    assert not list(candidates(values, base))
    values[:, 0, 0] = 0.
    assert not list(candidates(values, [*base, dict(base[0], slot=0, start=4., end=4.4)]))


def test_features_match_across_streaming_blocks_and_do_not_use_the_parent_score(tmp_path):
    _, _, _, raw, _ = sample(tmp_path)
    points = list(grid(25, 700))
    assert (285, 340) in points
    dense = describe_grid(raw, points)
    subset = describe_grid(raw, [(285, 340), (385, 440)])
    np.testing.assert_allclose(dense[points.index((285, 340))], subset[0], atol=1e-5)
    assert np.isfinite(dense).all() and not np.allclose(*subset)
    with pytest.raises(ValueError):
        describe_grid(raw, [(10, 55)])


def test_training_respects_shared_audio_unknown_regions_override_and_split(tmp_path):
    row, w, values, _, _ = sample(tmp_path)

    def build(*windows):
        return prepare_internal([(row, values)], make_frontend(), make_decoder(), list(windows))

    data = build(w)
    assert data.summary["listening_pauses"] == 1 and data.summary["weak_only"]
    assert data.summary["continuity"] >= 2
    row["segments"][0]["end"] = 4.
    np.testing.assert_array_equal(build(w).features.numpy(), data.features.numpy())
    for bad in (dict(w, split="validation"), dict(w, exclude_training=True), dict(w, flags=[True, False])):
        with pytest.raises(ValueError):
            build(bad)
    with pytest.raises(ValueError):
        build(w, dict(w, reason="possible_shared_audio", exclude_training=True))
    row["annotations"] = {"reviews": [{"decision": "ignore", "start": 2.6, "end": 3.8}]}
    with pytest.raises(ValueError):
        build(w)
    row["annotations"] = {"acoustic": [{"start": .25, "end": 2.85, "slot": 1},
                                        {"start": 3.4, "end": 7., "slot": 1}]}
    human = build(w)
    assert human.summary["manual_pauses"] == 1 and not human.summary["weak_only"]
    row["split"] = "validation"
    with pytest.raises(ValueError, match="train"):
        build(w)


def test_three_successive_rounds_reproduce_the_same_scores_after_export(tmp_path):
    row, w, values, raw, _ = sample(tmp_path)
    data = prepare_internal([(row, values)], make_frontend(), make_decoder(), [w])
    model, stats = fit_internal(data, seed=17, epochs=1, device="cpu")
    assert len(stats["rounds"]) == len(ARMS) == 3
    ort, _, check = export_internal(model, data)
    assert check["parameters"] > 0
    x = describe_grid(raw, [(285, 340), (100, 190)])
    np.testing.assert_allclose(_logits(model, x, columns=3), _logits(ort, x, columns=3), atol=1e-5)


def test_gap_schedule_preserves_outer_ends_and_rejects_mismatched_traces(tmp_path):
    _, _, values, _, base = sample(tmp_path)
    options = [(0, 275, 345), (0, 285, 340), (0, 350, 370), (0, 465, 525)]
    changes = np.array([.1, 1., .2, .5])
    scores = LOG_ODDS + np.stack((changes, changes, -changes), axis=1)
    tracks, trace = reconstruct(base, values, options, scores)
    assert tracks["I3"] == base
    assert [(s["start"], s["end"]) for s in tracks["I1"]] == [(.25, 2.85), (3.4, 4.65), (5.25, 7.)]
    verify_internal(tracks)
    verify_trace(tracks, trace)
    for prop in ({"end": 2.84}, {"slot": 0}, {"start": .5}, {"confidence": 2.}):
        bad = deepcopy(tracks)
        bad["I1"][0].update(prop)
        with pytest.raises(ValueError):
            verify_trace(bad, trace)
    with pytest.raises(ValueError):
        verify_trace(tracks, {})
    with pytest.raises(ValueError):
        reconstruct(base, values, options, np.full_like(scores, np.nan))
