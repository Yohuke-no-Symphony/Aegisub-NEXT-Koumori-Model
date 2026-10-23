"""Tests of signal alignment, label semantics, and anonymous overlap capacity."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import wavfile

from koumori.ml.data import assign_slots, load_corpus, make_targets, read_audio
from koumori.ml.decoder import bridge_coverage_gaps, decode, deduplicate, make_decoder, peaks
from koumori.ml.evaluate import interval_metrics
from koumori.ml.frontend import context_window, extract_features, make_frontend, normalize
from koumori.ml.model import ExportModel, TimingModel, pit_loss


def test_frontend_is_independent_of_internal_processing_blocks():
    frontend = make_frontend()
    audio = np.random.default_rng(3).normal(0, 0.1, 16000 * 2 + 37).astype(np.float32)
    expected = extract_features(audio, frontend, block_frames=4096)
    actual = extract_features(audio, frontend, block_frames=17)
    np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=1e-6)
    assert actual.shape == (201, 82)
    assert actual[0, 81] == 0


def test_silence_floor_and_frame_center():
    frontend = make_frontend()
    silence = extract_features(np.zeros(321, np.float32), frontend)
    np.testing.assert_allclose(silence[:, :80], np.log(1e-10), atol=1e-5)
    np.testing.assert_allclose(silence[:, 80], np.log(1e-5), atol=1e-5)
    assert np.all(silence[:, 81] == 0)
    impulse = np.zeros(800, np.float32)
    impulse[400] = 1
    features = extract_features(impulse, frontend)
    assert features[0, 80] == pytest.approx(np.log(1e-5), abs=1e-5)
    assert features[2, 80] > np.log(1e-5)


def test_missing_context_is_zero_after_normalization():
    frontend = make_frontend()
    frontend["normalizationMean"] = [3.0] * 82
    features = normalize(np.ones((20, 82), np.float32), frontend)
    window = context_window(features, 0, frontend)
    assert window.shape == (82, 2048)
    assert np.all(window[:, :512] == 0)
    assert np.all(window[:, 512:532] == -2)
    assert np.all(window[:, 532:] == 0)


def test_interval_coloring_retains_three_overlapping_voices_and_reuses_end_boundary():
    intervals = [{"start": 0.12, "end": 1.1}, {"start": 0.75, "end": 1.75},
                 {"start": 1.0, "end": 1.4}, {"start": 1.1, "end": 2.0}]
    assigned, capacity = assign_slots(intervals)
    assert capacity == 3
    assert assigned[3]["slot"] == assigned[0]["slot"]
    target, mask = make_targets(assigned, [{"start": 0, "end": 3}], 0, 300, capacity)
    assert target[:, 0, 105].sum() == 3
    assert target[0, 1, 110] == 1
    assert target[0, 2, 110] == 1
    assert np.all(mask[:, :, 300:] == 0)


def test_unknown_regions_do_not_become_negatives():
    segments, _ = assign_slots([{"start": 1.0, "end": 2.0}])
    target, mask = make_targets(segments, [], 0, 400, 3)
    assert np.all(mask[:, :, :90] == 0)
    assert np.all(mask[1:, :, 100:200] == 0)
    assert np.all(target[0, 0, 100:200] == 1)
    assert target[0, 0, 200] == 0


def test_pit_is_invariant_to_global_slot_permutation_and_has_finite_gradient():
    torch.manual_seed(1)
    logits = torch.randn(2, 3, 3, 20, requires_grad=True)
    targets = torch.rand_like(logits)
    mask = torch.ones_like(logits)
    expected = pit_loss(logits, targets, mask)
    actual = pit_loss(logits, targets[:, [2, 0, 1]], mask[:, [2, 0, 1]])
    torch.testing.assert_close(expected, actual)
    actual.backward()
    assert torch.isfinite(logits.grad).all()


def test_trusted_overlap_targets_decode_to_original_intervals():
    segments, _ = assign_slots([{"start": 0.12, "end": 1.1}, {"start": 0.75, "end": 1.75},
                                {"start": 1.0, "end": 1.4}, {"start": 2.1, "end": 2.8}])
    target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, 3)
    predictions = decode(target[:, :, :300].transpose(2, 0, 1), make_decoder(), 3)
    assert len(predictions) == 4
    assert interval_metrics(segments, predictions)["f1_50ms"] == 1
    assert max(item["lane"] for item in predictions) == 2


def test_touching_continuous_coverage_retains_ass_sentence_boundary():
    segments, _ = assign_slots([{"start": 0.5, "end": 1.5}, {"start": 1.5, "end": 2.5}])
    target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, 3)
    predictions = decode(target[:, :, :300].transpose(2, 0, 1), make_decoder(), 3)
    assert [(item["start"], item["end"]) for item in predictions] == [(0.5, 1.5), (1.5, 2.5)]


def test_paired_boundary_suppresses_orphan_start_without_losing_touching_or_overlap():
    segments, _ = assign_slots([{"start": 0.5, "end": 1.5}, {"start": 1.5, "end": 2.5},
                                {"start": 0.75, "end": 1.75}, {"start": 1, "end": 1.4}])
    target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, 3)
    target[0, 1, 100] = 1
    decoder = make_decoder()
    decoder["profiles"]["default"]["requirePairedInternalBoundary"] = True
    predictions = decode(target[:, :, :300].transpose(2, 0, 1), decoder, 3)
    assert len(predictions) == 4
    assert interval_metrics(segments, predictions)["matches_20ms"] == 4


def test_micro_gap_bridge_is_bounded_and_respects_learned_edge_pairs():
    active = np.ones(100, dtype=bool)
    active[20:23] = False
    active[60:66] = False
    bridged = bridge_coverage_gaps(active, [], [], 3, 5)
    assert np.all(bridged[20:23])
    assert not np.any(bridged[60:66])
    protected = bridge_coverage_gaps(active, [23], [20], 3, 5)
    np.testing.assert_array_equal(protected, active)
    np.testing.assert_array_equal(bridge_coverage_gaps(active, [], [], 0, 5), active)


def test_micro_island_filter_and_gap_bridge_recover_original_ass_without_merging_real_pause():
    for intervals, hole in (([(0.5, 2.5)], (100, 103)), ([(0.5, 1.0), (1.03, 2)], None)):
        segments, _ = assign_slots([{"start": start, "end": end} for start, end in intervals])
        target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, 3)
        target[0, 0, 10:13] = 1
        if hole:
            target[0, 0, hole[0]:hole[1]] = 0
        decoder = make_decoder()
        decoder["profiles"]["default"].update(requirePairedInternalBoundary=True, maxCoverageGapFrames=3, minDurationFrames=10)
        predictions = decode(target[:, :, :300].transpose(2, 0, 1), decoder, 3)
        assert len(predictions) == len(segments)
        assert interval_metrics(segments, predictions)["matches_20ms"] == len(segments)


def test_default_decoder_repairs_micro_gaps_and_orphan_peaks_without_losing_short_overlap():
    segments, _ = assign_slots([{"start": 0.5, "end": 2.5}, {"start": 0.75, "end": 0.9}])
    target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, 3)
    target[0, 0, 10:13] = 1
    target[0, 0, 100:105] = 0
    target[0, 1, 150] = 1
    decoder = make_decoder()

    for profile in decoder["profiles"].values():
        assert profile["minDurationFrames"] == 10
        assert profile["maxCoverageGapFrames"] == 5
        assert profile["requirePairedInternalBoundary"] is True
    predictions = decode(target[:, :, :300].transpose(2, 0, 1), decoder, 3)

    assert [(item["start"], item["end"]) for item in predictions] == [(0.5, 2.5), (0.75, 0.9)]
    assert {item["lane"] for item in predictions} == {0, 1}


@pytest.mark.parametrize("paired", [False, True])
def test_too_close_start_peak_does_not_discard_coverage(paired):
    probabilities = np.zeros((60, 1, 3), dtype=np.float32)
    probabilities[10:50, 0, 0] = 0.9
    probabilities[[10, 20, 25], 0, 1] = 0.9
    probabilities[50, 0, 2] = 0.9
    if paired:
        probabilities[20, 0, 2] = 0.9
    decoder = make_decoder()
    decoder["profiles"]["default"].update(minDurationFrames=10, requirePairedInternalBoundary=paired)

    predictions = decode(probabilities, decoder, 0.6)

    assert [(item["start"], item["end"]) for item in predictions] == [(0.1, 0.2), (0.2, 0.5)]


@pytest.mark.parametrize("duration, expected_count", [(0.561, 0), (0.5699375, 0), (0.57, 1), (0.58, 1)])
def test_minimum_duration_applies_after_media_end_clipping(duration, expected_count):
    probabilities = np.zeros((57, 1, 3), dtype=np.float32)
    probabilities[47:57, 0, 0] = 0.9
    probabilities[47, 0, 1] = 0.9
    decoder = make_decoder()
    decoder["profiles"]["default"]["minDurationFrames"] = 10

    predictions = decode(probabilities, decoder, duration)

    assert len(predictions) == expected_count
    if predictions:
        assert predictions[0]["start"] == pytest.approx(0.47)
        assert predictions[0]["end"] == pytest.approx(0.57)


def test_explicit_legacy_decoder_profile_retains_its_short_interval_policy():
    probabilities = np.zeros((40, 1, 3), dtype=np.float32)
    probabilities[10:13, 0, 0] = 0.9
    decoder = make_decoder()
    profile = decoder["profiles"]["default"]
    profile["minDurationFrames"] = 1
    profile.pop("maxCoverageGapFrames")
    profile.pop("requirePairedInternalBoundary")

    predictions = decode(probabilities, decoder, 0.4)

    assert [(item["start"], item["end"]) for item in predictions] == [(0.1, 0.13)]


def test_shared_decoder_regression_fixtures_match_python():
    fixture = Path(__file__).parent / "fixtures" / "contract-v1" / "reference_decode_regressions.json"
    for case in json.loads(fixture.read_text())["cases"]:
        probabilities = np.asarray(case["probabilities"], dtype=np.float32)
        predictions = decode(probabilities, case["decoder"], case["durationSeconds"])

        assert len(predictions) == len(case["segments"]), case["name"]
        for actual, expected in zip(predictions, case["segments"]):
            assert actual == pytest.approx(expected), case["name"]


def test_simultaneous_independent_voices_are_not_deduplicated_across_slots():
    segments, capacity = assign_slots([{"id": "voice-a", "start": 0.5, "end": 1.5},
                                      {"id": "voice-b", "start": 0.5, "end": 1.5}])
    target, _ = make_targets(segments, [{"start": 0, "end": 3}], 0, 300, capacity)
    predictions = decode(target[:, :, :300].transpose(2, 0, 1), make_decoder(), 3)
    assert len(predictions) == 2
    assert {item["lane"] for item in predictions} == {0, 1}


def test_peak_ties_keep_earliest_within_neighborhood():
    assert peaks(np.asarray([0.0, 1.0, 1.0, 0.0, 0.7]), 0.5, 1) == [1, 4]


def test_dedup_recent_window_retains_updated_earlier_indices():
    candidates = [{"start": start, "end": start + 0.01, "slot": slot, "confidence": confidence}
                  for start, slot, confidence in ((0.1, 0, 0.2), (0.1, 1, 0.1), (0.1, 2, 0.1),
                                                  (0.11, 0, 0.5), (0.12, 0, 0.9))]
    result = deduplicate(candidates, 0.01)
    assert len(result) == 3
    assert next(item for item in result if item["slot"] == 0)["start"] == 0.12


def test_model_global_grid_outputs_do_not_depend_on_chunk_boundary():
    torch.set_num_threads(2)
    torch.manual_seed(4)
    model = ExportModel(TimingModel(3)).eval()
    features = np.random.default_rng(4).normal(size=(3000, 82)).astype(np.float32)
    frontend = make_frontend()
    first = torch.from_numpy(context_window(features, 512, frontend)[None])
    second = torch.from_numpy(context_window(features, 1024, frontend)[None])
    with torch.no_grad():
        a, b = model(first), model(second)
    torch.testing.assert_close(a[:, 512:], b[:, :512], atol=1e-5, rtol=1e-4)


def test_source_groups_must_not_cross_partitions(tmp_path):
    recordings = [{"id": "a", "source_group_id": "source", "split": "train", "audio_path": "a.wav"},
                  {"id": "b", "source_group_id": "source", "split": "test", "audio_path": "b.wav"}]
    records_path = tmp_path / "recordings.jsonl"
    segments_path = tmp_path / "segments.jsonl"
    records_path.write_text("\n".join(json.dumps(item) for item in recordings))
    segments_path.write_text("")
    with pytest.raises(ValueError, match="leakage"):
        load_corpus(tmp_path, records_path, segments_path)


def test_float_pcm_preserves_native_gain_and_rejects_old_pcm16(tmp_path):
    path = tmp_path / "float.wav"
    signal = np.asarray([0, 0.5, -0.25, 1.25], dtype=np.float32)
    wavfile.write(path, 16000, signal)
    np.testing.assert_array_equal(read_audio(path), signal)
    wavfile.write(path, 16000, (signal * 1000).astype(np.int16))
    with pytest.raises(ValueError, match="float32"):
        read_audio(path)
