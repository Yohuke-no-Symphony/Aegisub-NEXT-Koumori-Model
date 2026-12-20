"""Minimum-width verification uses only training speech and never adds new cuts."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from koumori.ml.boundary_ranking import LOG_ODDS
from koumori.ml.export import file_hash
from koumori.ml.frontend import make_frontend
from koumori.ml.internal_context import ContextTraining
from koumori.ml.internal_short import ARMS, prepare_short, review_short, short_features
from koumori.ml.internal_training import export_internal, fit_internal
from koumori.ml.vocal_model import _logits


def inputs(tmp_path):
    path = tmp_path / "short.npy"
    raw = np.full((600, 82), -3., np.float32)
    raw[238:288, :80] -= 2.
    np.save(path, raw)
    values = np.zeros((600, 2, 3), np.float32)
    values[15:570, 0, 0] = .9
    row = {"id": "clip", "source_group_id": "one", "frame_count": len(raw), "duration_seconds": 6.,
           "domain": "speech", "known_ranges": [{"start": .0, "end": 6.}], "features_path": str(path),
           "segments": [{"start": .15, "end": 5.7, "label_quality": "checked_gold"}], "split": "train"}
    window = {"recording_id": "clip", "split": "train", "origin": 0., "duration": 6.,
              "readings": [[[.15, 2.38], [2.88, 5.7]], [[.16, 2.38], [2.88, 5.69]]]}
    return row, values, raw, window


def test_normalized_center_and_local_ranking_have_distinct_verified_labels(tmp_path):
    row, values, raw, w = inputs(tmp_path)
    ctx = ContextTraining()
    path = tmp_path / "context.npy"
    np.save(path, np.random.default_rng(42).standard_normal((1, 768, 512), dtype=np.float32))
    row.update(context_features_path=str(path), context_features_sha256=file_hash(path))
    data = prepare_short([(row, values)], make_frontend(), [w], context=ctx)
    assert data.summary["weak_only"] and data.summary["listening_pauses"] == 1
    assert data.summary["continuity"] == 2 and data.summary["ranked_pauses"] == 1
    anchors = [int(i[0]) for i in data.bags]
    positive = data.bags[data.labels.bool().nonzero()[0].item()]
    assert len(positive) > 1 and set(positive[1:].tolist()).issubset(set(anchors) - {int(positive[0])})
    np.testing.assert_array_equal(data.features[int(positive[0])].numpy(), short_features(raw, [(255, 270)])[0])
    other = deepcopy(row)
    other["segments"][0]["end"] = 1.1
    again = prepare_short([(other, values)], make_frontend(), [w])
    np.testing.assert_array_equal(again.features.numpy(), data.features.numpy())
    model, stats = fit_internal(data, seed=17, epochs=1)
    net, _, _ = export_internal(model, data)
    assert len(stats["rounds"]) == 3
    x = data.features.numpy()
    np.testing.assert_allclose(_logits(model, x, columns=3), _logits(net, x, columns=3), atol=1e-5)


def test_short_verifier_refuses_untrusted_inputs_and_respects_review_masks(tmp_path):
    row, values, raw, w = inputs(tmp_path)
    for bad in (dict(w, exclude_training=True), dict(w, flags=[False, True]), dict(w, split="validation")):
        with pytest.raises(ValueError):
            prepare_short([(row, values)], make_frontend(), [bad])
    with pytest.raises(ValueError):
        excluded = dict(w, reason="possible_shared_audio", exclude_training=True)
        prepare_short([(row, values)], make_frontend(), [w, excluded])
    for changed in (dict(row, split="validation"), dict(row, annotations={"reviews": [
            {"decision": "ignore", "start": 2.43, "end": 2.78}]})):
        with pytest.raises(ValueError):
            prepare_short([(changed, values)], make_frontend(), [w])
    values[255:265, 1, 0] = .99
    with pytest.raises(ValueError):
        prepare_short([(row, values)], make_frontend(), [w])
    with pytest.raises(ValueError):
        short_features(raw, [(100, 120)])


def test_review_defers_only_weak_minimum_cuts_and_preserves_input_order():
    cuts = [[0, 111, 126, 4.3], [0, 222, 242, 4.2], [1, 420, 435, 5.3]]
    before = deepcopy(cuts)
    valid = np.array([[LOG_ODDS, 6., 4.], [5., -1., 5.]])
    results = review_short(cuts, valid)
    assert tuple(results) == ARMS
    assert results["I7"] == [cuts[1], cuts[2]] and results["I8"] == cuts[:2]
    assert results["I9"] == cuts and cuts == before
    assert all(not x for x in review_short([], np.empty((0, 3))).values())
    for bad in (valid[:1], np.full_like(valid, np.nan)):
        with pytest.raises(ValueError):
            review_short(cuts, bad)


def test_supplement_adds_subgrid_evidence_without_retraining_the_context_reference(tmp_path):
    row, values, _, window = inputs(tmp_path)
    path = tmp_path / "context.npy"
    np.save(path, np.random.default_rng(42).standard_normal((1, 768, 512), dtype=np.float32))
    row.update(context_features_path=str(path), context_features_sha256=file_hash(path))
    other = dict(row, id="other", source_group_id="other")
    extra = dict(window, recording_id="other", flags=[False, False],
                 readings=[[[None, 1.53], [1.61, None]], [[None, 1.55], [1.63, None]]])
    outputs = [(row, values), (other, values)]
    old, new = ContextTraining(), ContextTraining()
    before = prepare_short(outputs, make_frontend(), [window], context=old)
    after = prepare_short(outputs, make_frontend(), [window], context=new, supplement=[extra])
    assert before.summary["listening_pauses"] == 1
    assert after.summary["listening_pauses"] == 2 and after.summary["under_minimum"] == 1
    assert after.summary["continuity"] > before.summary["continuity"]
    assert len(new._anchors) == len(old._anchors) == 3
    assert torch.equal(before.features, after.features[:len(before.features)])
    ignored = dict(other, annotations={"reviews": [{"decision": "ignore", "start": 1.23, "end": 1.26}]})
    masked = prepare_short([(row, values), (ignored, values)], make_frontend(), [window], supplement=[extra])
    assert masked.summary["under_minimum"] == 0
    assert "under_minimum" not in before.summary


def test_display_ignores_shared_audio_exclusions_even_with_valid_subtitles():
    from koumori.ml.decoder import make_decoder
    from koumori.ml.internal_display import fit_display

    row = {"id": "shared", "split": "train", "source_group_id": "original", "duration_seconds": 4.,
           "known_ranges": [{"start": .0, "end": 4.}], "frame_count": 400,
           "segments": [{"start": x, "end": y, "label_quality": "checked_gold"}
                        for x, y in ((.1, 1.8), (2.1, 3.9))]}
    values = np.zeros((400, 1, 3), np.float32)
    values[10:390, 0, 0] = .97
    values[180:210, 0, 0] = .61
    window = {"recording_id": "shared", "split": "train", "origin": 1.6, "duration": .5,
              "reason": "possible_shared_audio", "exclude_training": True}
    control = dict(row, id="control", segments=[dict(row["segments"][0], end=3.9)])
    data = [(row, values), (control, values)]
    assert fit_display(data, make_decoder()).summary["breaks"] > 0
    with pytest.raises(ValueError, match="verified subtitle"):
        fit_display(data, make_decoder(), windows=[window])


def test_replay_preserves_separate_release_and_display_times_without_cutting_short(tmp_path):
    from koumori.ml.internal_review import split_track

    _, values, _, _ = inputs(tmp_path)
    base = [{"start": .15, "end": 5.7, "slot": 0, "lane": 0, "confidence": .9}]
    cuts = [[0, 240, 260, 3.]]
    revised = [dict(base[0], end=4.7, display_end=5.7)]
    assert [s["end"] for s in split_track(base, values, cuts)] == [2.4, 5.7]
    assert [s["end"] for s in split_track(base, values, cuts, revised)] == [2.4, 4.7]
    revised[0]["end"] = 2.7
    assert split_track(base, values, cuts, revised)[-1]["end"] == 5.7
    for bad in [cuts * 2, [[1, 240, 260, 3.]], [[0, 16, 31, 3.]], [[0, 240, 261, 3.]]]:
        with pytest.raises(ValueError):
            split_track(base, values, bad)
    with pytest.raises(ValueError):
        split_track(base, values, cuts, [dict(revised[0], display_end=5.71)])


def test_joint_probe_keeps_weak_cuts_auditable_and_does_not_apply_suggestions(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from koumori.ml import internal_review

    _, values, raw, _ = inputs(tmp_path)
    base = [{"start": .15, "end": 5.7, "slot": 0, "lane": 0, "confidence": .9}]
    cuts = [[0, 100, 115, 3.], [0, 240, 260, 4.]]
    revised = [dict(base[0], end=5.4, display_end=5.7)]
    display = SimpleNamespace(scores=lambda x: np.full(len(x), 1.))
    monkeypatch.setattr(internal_review, "_logits", lambda model, x, columns: np.full((len(x), columns), model))
    args = display, values, base, cuts, raw, np.ones(600, np.float32), revised
    predicted, trace, _ = internal_review.evaluate_short(-1., -1., *args)
    assert trace["review_short"] == cuts[:1]
    assert trace["acoustic"]["I5"] == cuts and trace["acoustic"]["I9"] == cuts[1:]
    assert trace["suggestions"]["I9"] == cuts[1:]
    assert predicted["display_I9"] == base
    assert [s["end"] for s in predicted["suggested_I9"]] == [2.4, 5.7]
    assert [s["end"] for s in predicted["D2_I5"]] == [1., 2.4, 5.4]
    with pytest.raises(ValueError, match="Export"):
        internal_review.evaluate_short(-1., 3., *args)
    _, uncertain, _ = internal_review.evaluate_short(-1., -1., *args, supplemented=True)
    assert uncertain["review_short"] == cuts[:1]
    assert uncertain["acoustic"]["I12"] == cuts[1:] and uncertain["acoustic"]["guarded"] == cuts
    _, rejected, _ = internal_review.evaluate_short(-3., -3., *args, supplemented=True)
    assert rejected["acoustic"]["guarded"] == cuts[1:]
    assert rejected["acoustic"]["I5"] == cuts
    with pytest.raises(ValueError, match="Export"):
        internal_review.evaluate_short(-LOG_ODDS - 1e-6, -LOG_ODDS + 1e-6, *args, supplemented=True)
