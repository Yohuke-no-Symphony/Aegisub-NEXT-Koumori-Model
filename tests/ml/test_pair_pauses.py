"""Paired pauses must be distinct from labels, accents, competing singers and unobserved silence."""

from copy import deepcopy

import numpy as np
import pytest

from koumori.ml.boundary_ranking import LOG_ODDS
from koumori.ml.frontend import make_frontend
from koumori.ml.pair_model import calibrate, export_classifier, fit_classifier, score_pairs
from koumori.ml.pair_pauses import apply_breaks, candidates, describe
from koumori.ml.pair_samples import Evidence, _examples, prepare_pairs, training_evidence


def sample(tmp_path):
    path = tmp_path / "voice.npy"
    raw = np.full((800, 82), -3., np.float32)
    raw[286:338, :80] -= 3
    np.save(path, raw)
    values = np.zeros((800, 2, 3), np.float32)
    values[25:700, 1, 0] = .94
    scores = np.zeros((800, 2), np.float32)
    scores[286, 1] = scores[338, 0] = .92
    spans = [{"start": .25, "end": 7., "slot": 1, "lane": 0, "confidence": .94}]
    row = {"id": "sample", "source_group_id": "original", "frame_count": len(raw), "duration_seconds": 8.,
           "domain": "singing", "known_ranges": [{"start": 0., "end": 8.}], "features_path": str(path),
           "segments": [{"start": .15, "end": 7.8, "label_quality": "checked_gold"}], "split": "train"}
    window = {"recording_id": "sample", "split": "train", "origin": 0., "duration": 8.,
              "readings": [[[.25, 2.85], [3.38, 7.]], [[.24, 2.87], [3.38, 7.01]]]}
    return row, window, values, raw, scores, spans


def test_two_edges_must_be_adjacent_in_both_listening_passes_and_inside_one_window(tmp_path):
    _, window, *_ = sample(tmp_path)
    assert training_evidence([window])["sample"].pauses == [(286, 338)]
    fragment = deepcopy(window)
    fragment["readings"][0].insert(1, [3., 3.2])
    assert not training_evidence([fragment])["sample"].pauses
    assert not training_evidence([dict(window, split="validation"), dict(window, exclude_training=True)])
    left = dict(window, readings=[items[:1] for items in window["readings"]])
    right = dict(window, readings=[items[1:] for items in window["readings"]])
    assert not training_evidence([left, right])["sample"].pauses


def test_training_requires_positive_and_negative_evidence_with_manual_veto(tmp_path):
    row, window, values, *_ = sample(tmp_path)
    refs = training_evidence([window])

    def build():
        return prepare_pairs([(row, values)], make_frontend(), refs)

    data = build()
    assert data.summary["listening_pauses"] == 1 and data.summary["continuity"] > 0
    assert data.summary["weak_only"]
    row["segments"][0]["end"] = 5.
    np.testing.assert_array_equal(data.features, build().features)
    with pytest.raises(ValueError, match="evidence"):
        prepare_pairs([(row, values)], make_frontend(), {})
    with pytest.raises(ValueError, match="train"):
        prepare_pairs([(dict(row, split="validation"), values)], make_frontend(), refs)
    with pytest.raises(ValueError, match="outside"):
        prepare_pairs([(row, values)], make_frontend(), dict(refs, other=refs["sample"]))
    row["annotations"] = {"unresolved_blind_ranges": [{"start": 3., "end": 4.}]}
    with pytest.raises(ValueError, match="evidence"):
        build()
    row["annotations"] = {"reviews": [{"decision": "ignore", "start": 2., "end": 5.}]}
    with pytest.raises(ValueError, match="evidence"):
        build()
    row["annotations"] = {"acoustic": [{"start": .2, "end": 6., "slot": 1}]}
    with pytest.raises(ValueError, match="evidence"):
        build()
    row["annotations"] = {"acoustic": [{"start": .25, "end": 2.86, "slot": 1},
                                       {"start": 3.38, "end": 7., "slot": 1}]}
    assert not build().summary["weak_only"]
    values[300:310, 0, 0] = .95
    with pytest.raises(ValueError, match="evidence"):
        build()


def test_shared_audio_exclusion_also_covers_reviews_and_overlapping_listening_windows(tmp_path):
    row, window, values, raw, *_ = sample(tmp_path)
    row["annotations"] = {"acoustic": [{"start": .25, "end": 2.86, "slot": 1},
                                       {"start": 3.38, "end": 7., "slot": 1}]}
    shared = dict(window, origin=2., duration=2., readings=[[], []], exclude_training=True,
                  reason="possible_shared_audio")
    evidence = training_evidence([window, shared])["sample"]
    assert not list(_examples(row, values, evidence, raw))
    assert not list(_examples(dict(row, annotations={}), values, evidence, raw))
    shared["duration"] = 1.
    remaining = list(_examples(row, values, training_evidence([shared])["sample"], raw))
    assert remaining and all(a >= 338 and not pause for a, b, pause, kind in remaining)
    with pytest.raises(ValueError, match="Shared audio"):
        training_evidence([dict(shared, exclude_training=False)])
    shared.pop("reason")
    assert list(_examples(row, values, Evidence(), raw))
    assert not training_evidence([shared])


def test_reviewed_outer_edges_do_not_turn_a_disputed_internal_pause_into_continuity(tmp_path):
    row, window, values, raw, *_ = sample(tmp_path)
    row["annotations"] = {"acoustic": [{"start": .25, "end": 7., "slot": 1}]}
    original = deepcopy(row["annotations"])
    clean = list(_examples(row, values, Evidence(), raw))
    assert any(a < 338 and b > 286 for a, b, _, _ in clean)
    evidence = training_evidence([window])["sample"]
    disputed = list(_examples(row, values, evidence, raw))
    assert all(not pause and (b <= 286 or a >= 338) for a, b, pause, _ in disputed)
    assert row["annotations"] == original
    raw[500:556, :80] -= 6
    retained = list(_examples(row, values, evidence, raw))
    assert any(a >= 338 and not pause and kind == "manual" for a, b, pause, kind in retained)


def test_candidate_requires_two_isolated_peaks_spectral_dip_and_an_uncontested_phrase(tmp_path):
    _, _, values, raw, scores, spans = sample(tmp_path)
    assert candidates(values, raw, scores, spans) == [(0, 286, 338)]
    assert not candidates(values, raw, scores, [dict(spans[0], start=2.6)])
    assert not candidates(values, np.full_like(raw, -3.), scores, spans)
    assert not candidates(values, raw, scores, [*spans, dict(spans[0], slot=0)])
    scores[286, 1] = .2
    assert not candidates(values, raw, scores, spans)
    scores[286, 1] = .98
    values[50:100, 0, 0] = .8
    assert not candidates(values, raw, scores, spans)


def test_cut_selection_keeps_outer_edges_and_rejects_tiny_or_competing_changes(tmp_path):
    _, _, values, _, _, spans = sample(tmp_path)
    original = deepcopy(spans)
    options = [(0, 286, 338), (0, 290, 344), (0, 360, 393), (0, 499, 550)]
    assert apply_breaks(values, spans, options, np.zeros(4)) == spans
    segments = apply_breaks(values, spans, options, np.array([4., 3., 3., 4.]))
    assert [(s["start"], s["end"]) for s in segments] == [(.25, 2.86), (3.38, 4.99), (5.5, 7.)]
    assert all(s["slot"] == 1 for s in segments) and spans == original
    with pytest.raises(ValueError):
        apply_breaks(values, spans, options, np.full(4, np.nan))


def test_acoustic_comparison_and_onnx_agree_without_any_editorial_context(tmp_path):
    row, window, values, raw, _, _ = sample(tmp_path)
    data = prepare_pairs([(row, values)], make_frontend(), training_evidence([window]))
    model, stats = fit_classifier(data, seed=17, epochs=2, device="cpu")
    network, weights, info = export_classifier(model, data)
    assert stats["weak_only"] and info["max_absolute_error"] < 1e-5 and weights
    features = describe(raw, [(286, 338), (500, 552)])
    assert not np.array_equal(*features)
    np.testing.assert_allclose(score_pairs(network, features), score_pairs(model, features), atol=1e-5)
    assert len(score_pairs(network, describe(raw, []))) == 0


def test_source_calibration_separates_related_clips_and_can_only_tighten_the_cutoff(tmp_path, monkeypatch):
    from koumori.ml import pair_model

    row, window, values, *_ = sample(tmp_path)
    records = [dict(row, id=str(i), source_group_id=str(i // 2)) for i in range(6)]
    refs = training_evidence([dict(window, recording_id=r["id"]) for r in records])
    data = prepare_pairs([(r, values) for r in records], make_frontend(), refs)
    original = data.weights.clone()
    folds = []

    def observe(batch, **kwargs):
        folds.append(set(batch.groups))
        return fit_classifier(batch, **kwargs)

    monkeypatch.setattr(pair_model, "fit_classifier", observe)
    info = calibrate(data, seed=17, epochs=1, device="cpu")
    assert folds == [{"1", "2"}, {"0", "2"}, {"0", "1"}]
    assert info["cutoff"] >= LOG_ODDS
    assert info["conservative"]["false_splits"] <= data.summary["continuity"] * .01
    np.testing.assert_array_equal(original, data.weights)


def test_interval_features_do_not_depend_on_file_gain_or_absolute_timestamp(tmp_path):
    _, _, _, raw, *_ = sample(tmp_path)
    expected = describe(raw, [(286, 338)])
    shifted = np.pad(raw, ((120, 0), (0, 0)))
    shifted[:, :80] += 2.
    shifted[:, 80] += 1.
    np.testing.assert_allclose(describe(shifted, [(406, 458)]), expected, atol=1e-5)
    with pytest.raises(ValueError, match="context"):
        describe(raw, [(0, 32)])


def test_parent_cannot_consume_new_reviews_or_discard_a_historical_manual_revision(tmp_path):
    from koumori.data.annotations import load_annotations, save_review
    from koumori.ml.vocal_experiment import parent_training

    row, _, values, *_ = sample(tmp_path)
    row.update(media_sha256="b" * 64, audio_sha256="a" * 64)
    original = load_annotations(tmp_path, row)
    source = {"annotations": {"sample": original["revision"]}}
    row["annotations"] = save_review(tmp_path, row, case_id="new", decision="acoustic", slot=1,
                                     start=1., end=4., time=3., revision=original["revision"])
    restored, _ = next(parent_training([(row, values)], source))
    assert restored["annotations"] == original
    assert row["annotations"] == load_annotations(tmp_path, row)
    assert row["annotations"]["acoustic"]
    source["annotations"]["sample"] = "0" * 64
    with pytest.raises(ValueError, match="unavailable"):
        next(parent_training([(row, values)], source))
