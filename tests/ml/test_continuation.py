"""Sentence-pause decoding keeps weak resumption fragments inside their outer edges."""

import copy
import json
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest

from koumori.ml.decoder import decode, make_decoder


def sentence_fixture(strong_internal=False):
    values = np.zeros((800, 2, 3), dtype=np.float32)
    values[50:630, 0, 0] = 0.9
    values[310:367, 0, 0] = 0.1
    values[392:402, 0, 0] = 0.1
    values[50, 0, 1] = 0.95
    values[630, 0, 2] = 0.95
    values[320, 0, 2] = 0.95 if strong_internal else 0.52
    values[369, 0, 1] = 0.95 if strong_internal else 0.69
    values[402, 0, 1] = 0.54
    return values


def continuation_decoder():
    decoder = make_decoder()
    decoder["algorithm"] = "coverage-boundary-slots-v2"
    for profile in decoder["profiles"].values():
        profile.update(minDurationFrames=15, maxContinuationGapFrames=60,
                       maxContinuationSpanFrames=2101, internalStartThreshold=0.65,
                       internalEndThreshold=0.65)
    return decoder


def intervals(values, decoder):
    return [(round(item["start"], 9), round(item["end"], 9), item["slot"])
            for item in decode(values, decoder, len(values) * 0.01)]


def test_suffix_first_continuation_recovers_a_long_sentence_with_an_unclosed_resumption_fragment():
    values, decoder = sentence_fixture(), continuation_decoder()
    result = decode(values, decoder, 8)
    assert intervals(values, decoder) == [(0.5, 6.3, 0)]
    assert result[0]["confidence"] == pytest.approx(float(values[50:630, 0, 0].mean()))
    assert result[0]["confidence"] < 0.9


def test_trusted_internal_pair_keeps_a_true_subtitle_break():
    assert intervals(sentence_fixture(True), continuation_decoder()) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_continuation_does_not_merge_independent_overlapping_slots():
    values = sentence_fixture()
    values[200:480, 1, 0] = 0.9
    values[200, 1, 1] = 0.95
    values[480, 1, 2] = 0.95
    result = decode(values, continuation_decoder(), 8)
    assert [(item["start"], item["end"], item["slot"], item["lane"]) for item in result] == [
        (0.5, 6.3, 0, 0), (2.0, 4.8, 1, 1)]


def test_a_pause_beyond_the_limit_keeps_the_previous_sentence_separate():
    decoder = continuation_decoder()
    decoder["profiles"]["default"]["maxContinuationGapFrames"] = 20
    assert intervals(sentence_fixture(), decoder) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_the_span_limit_prevents_unbounded_sentence_chains():
    decoder = continuation_decoder()
    decoder["profiles"]["default"]["maxContinuationSpanFrames"] = 400
    assert intervals(sentence_fixture(), decoder) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_missing_outer_edge_does_not_invent_a_sentence_envelope():
    values = sentence_fixture()
    values[50, 0, 1] = 0
    assert intervals(values, continuation_decoder()) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_true_short_subtitles_and_touching_boundaries_are_preserved():
    values = np.zeros((180, 1, 3), dtype=np.float32)
    for start, end in ((10, 25), (55, 70), (70, 100)):
        values[start:end, 0, 0] = 0.9
        values[start, 0, 1] = 0.95
        values[end, 0, 2] = 0.95
    assert intervals(values, continuation_decoder()) == [(0.1, 0.25, 0), (0.55, 0.7, 0), (0.7, 1.0, 0)]


def test_microgap_only_legacy_profile_keeps_its_original_segmentation():
    assert intervals(sentence_fixture(), make_decoder()) == [(0.5, 3.2, 0), (3.69, 3.92, 0), (4.02, 6.3, 0)]


@pytest.mark.parametrize("field,value", [("maxContinuationGapFrames", -1),
                                         ("maxContinuationSpanFrames", 10001),
                                         ("internalStartThreshold", float("nan")),
                                         ("internalEndThreshold", 1.1)])
def test_invalid_continuation_profiles_are_rejected(field, value):
    decoder = continuation_decoder()
    decoder["profiles"]["default"][field] = value
    with pytest.raises(ValueError, match="continuation"):
        decode(sentence_fixture(), decoder, 8)


def test_legacy_algorithm_cannot_silently_ignore_new_continuation_fields():
    decoder = continuation_decoder()
    decoder["algorithm"] = "coverage-boundary-slots-v1"
    with pytest.raises(ValueError, match="v2"):
        decode(sentence_fixture(), decoder, 8)


def test_v2_with_no_continuation_fields_preserves_legacy_output():
    original = make_decoder()
    updated = copy.deepcopy(original)
    updated["algorithm"] = "coverage-boundary-slots-v2"
    assert decode(sentence_fixture(), original, 8) == decode(sentence_fixture(), updated, 8)


def test_continuation_does_not_override_a_protected_microgap():
    values = np.zeros((150, 1, 3), dtype=np.float32)
    values[10:130, 0, 0] = 0.9
    values[65:68, 0, 0] = 0
    values[[10, 68], 0, 1] = 0.55
    values[[65, 130], 0, 2] = 0.55
    assert intervals(values, continuation_decoder()) == [(0.1, 0.65, 0), (0.68, 1.3, 0)]


def test_nullable_internal_thresholds_fall_back_to_generation_thresholds():
    decoder = continuation_decoder()
    for profile in decoder["profiles"].values():
        profile["internalStartThreshold"] = None
        profile["internalEndThreshold"] = None
    assert intervals(sentence_fixture(), decoder) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_internal_pair_detection_can_use_a_lower_threshold_than_outer_edge_detection():
    values = sentence_fixture()
    values[320, 0, 2] = 0.45
    decoder = continuation_decoder()
    decoder["profiles"]["default"].update(internalStartThreshold=0.4, internalEndThreshold=0.4)
    assert intervals(values, decoder) == [(0.5, 3.1, 0), (3.69, 6.3, 0)]


def fragment_continuation_decoder():
    decoder = continuation_decoder()
    for profile in decoder["profiles"].values():
        profile.update(maxContinuationGapFrames=20, maxFragmentContinuationGapFrames=60,
                       maxContinuationFragmentFrames=30, internalStartThreshold=0.55,
                       internalEndThreshold=0.55)
    return decoder


def test_a_short_resumption_already_connected_to_its_tail_can_recover_a_longer_pause():
    assert intervals(sentence_fixture(), fragment_continuation_decoder()) == [(0.5, 6.3, 0)]


def test_a_large_resumption_does_not_enable_the_long_fragment_exception():
    decoder = fragment_continuation_decoder()
    decoder["profiles"]["default"]["maxContinuationFragmentFrames"] = 20
    assert intervals(sentence_fixture(), decoder) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_an_isolated_short_subtitle_does_not_enable_a_long_fragment_connection():
    values = sentence_fixture()
    values[402:630, 0, 0] = 0
    values[630, 0, 2] = 0
    values[392, 0, 2] = 0.95
    assert intervals(values, fragment_continuation_decoder()) == [(0.5, 3.2, 0), (3.69, 3.92, 0)]


def test_a_true_paired_boundary_still_overrides_fragment_continuation():
    assert intervals(sentence_fixture(True), fragment_continuation_decoder()) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


def test_weak_end_and_weak_resumption_are_insufficient_for_a_long_connection():
    values = sentence_fixture()
    values[369, 0, 1] = 0.54
    assert intervals(values, fragment_continuation_decoder()) == [(0.5, 3.2, 0), (3.69, 6.3, 0)]


@pytest.mark.parametrize("field,value", [("maxFragmentContinuationGapFrames", 1001),
                                         ("maxFragmentContinuationGapFrames", 10),
                                         ("maxContinuationFragmentFrames", 0),
                                         ("maxContinuationFragmentFrames", -1)])
def test_invalid_fragment_continuation_profiles_are_rejected(field, value):
    decoder = fragment_continuation_decoder()
    decoder["profiles"]["default"][field] = value
    with pytest.raises(ValueError, match="continuation"):
        decode(sentence_fixture(), decoder, 8)


def test_training_calibration_can_select_bounded_continuation_using_validation_only(monkeypatch):
    module = import_module("koumori.ml.train")
    values = np.zeros((450, 1, 3), dtype=np.float32)
    values[50:400, 0, 0] = 0.9
    values[200:210, 0, 0] = 0.1
    values[[50, 210], 0, 1] = [0.95, 0.54]
    values[[200, 400], 0, 2] = [0.54, 0.95]
    records = [{"id": split, "source_group_id": split, "split": split, "duration_seconds": 4.5,
                "known_ranges": [{"start": 0, "end": 4.5}],
                "segments": [{"start": 0.5, "end": 4, "slot": 0, "domain": "speech"}]}
               for split in ("train", "validation", "test")]

    def prediction(model, recording, frontend, device):
        assert recording["split"] == "validation"
        return values

    monkeypatch.setattr(module, "predict_recording", prediction)
    decoder, report = module.calibrate(None, records, {}, "cpu")
    assert decoder["algorithm"] == "coverage-boundary-slots-v2"
    assert decoder["profiles"]["default"]["maxContinuationGapFrames"] == 20
    assert decoder["profiles"]["default"]["maxContinuationSpanFrames"] == 350
    assert decoder["profiles"]["default"].get("maxFragmentContinuationGapFrames", 0) == 0
    assert report["generation_grid"]["continuation_gap_frames"] == [0, 20]
    assert intervals(values, decoder) == [(0.5, 4.0, 0)]


def test_shared_sentence_continuation_fixtures_match_python():
    fixture = Path(__file__).parent / "fixtures/contract-v1/reference_decode_continuation.json"
    for case in json.loads(fixture.read_text())["cases"]:
        actual = decode(np.asarray(case["probabilities"], dtype=np.float32), case["decoder"], case["durationSeconds"])
        assert len(actual) == len(case["segments"]), case["name"]
        for segment, expected in zip(actual, case["segments"]):
            assert segment == pytest.approx(expected), case["name"]
