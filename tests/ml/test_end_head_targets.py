import copy
import json

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.end_head_targets import make_capture_negative_mask


def fixture(*, slots=3, end=1.0, known=None, extra_segments=None, frames=200):
    record = {"id": "train-record", "split": "train", "frame_count": frames,
              "known_ranges": known or [{"start": 0, "end": frames * 0.01}],
              "segments": [{"id": "gold", "start": 0.2, "end": end, "slot": 0,
                            "label_quality": "checked_gold"}, *(extra_segments or [])]}
    values = np.full((frames, slots, 3), -10, dtype=np.float32)
    values[round(end * 100), 0, 2] = 3
    return record, values, make_decoder()


def test_real_nearest_candidate_can_steal_probes_from_another_slot_and_marks_its_whole_basin():
    record, values, decoder = fixture()
    values[118, 2, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert mask.dtype == np.float32 and mask.shape == (200, 3)
    np.testing.assert_array_equal(mask[115:122], np.ones((7, 3), dtype=np.float32))
    assert not mask[:115].any() and not mask[122:].any()
    assert report["unique_stealing_peaks"] == 1
    assert report["stealing_peaks"][0]["origin_slots"] == [2]
    assert report["marked_frame_slot_count"] == 21
    assert report["false_peak_error_probes"] > 0


def test_nearest_distance_controls_selection_even_when_another_peak_has_a_higher_score():
    record, values, decoder = fixture()
    values[120, 1, 2] = 1
    values[145, 2, 2] = 8
    _, report = make_capture_negative_mask(record, values, decoder)
    frames = {item["frame"] for item in report["stealing_peaks"]}
    assert 120 in frames
    assert 145 not in frames


def test_equal_distance_uses_the_earlier_peak_and_can_reach_exactly_500ms_from_gold():
    record, values, decoder = fixture()
    values[50, 1, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert mask[50].all()
    assert report["stealing_peaks"][0]["maximum_distance_from_target_ms"] == 500
    assert report["protocol"]["maximum_stealing_peak_distance_from_gold_ms"] == 500


def test_false_peak_beyond_250ms_can_steal_the_250ms_probe_but_not_beyond_500ms():
    record, values, decoder = fixture()
    values[149, 1, 2] = 4
    values[151, 2, 2] = 5
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert mask[149].all()
    assert {item["frame"] for item in report["stealing_peaks"]} == {149}
    assert report["stealing_peaks"][0]["maximum_distance_from_target_ms"] == pytest.approx(490)


def test_every_true_end_is_protected_in_every_slot_even_when_it_belongs_to_a_different_sentence():
    extra = [{"id": "next", "start": 1.1, "end": 1.25, "slot": 1, "label_quality": "checked_gold"}]
    record, values, decoder = fixture(extra_segments=extra)
    values[118, 2, 2] = 4
    values[125, 1, 2] = 3
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert mask[118].all() and mask[119].all()
    assert not mask[95:106].any()
    assert not mask[120:131].any()
    assert report["protected_other_gold_error_probes"] > 0


def test_a_nearby_real_end_that_steals_a_probe_is_never_mislabeled_as_a_negative():
    extra = [{"id": "next", "start": 1.05, "end": 1.2, "slot": 1, "label_quality": "checked_gold"}]
    record, values, decoder = fixture(extra_segments=extra)
    values[120, 1, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert not mask.any()
    assert report["error_probes"] > 0
    assert report["false_peak_error_probes"] == 0
    assert report["protected_other_gold_error_probes"] == report["error_probes"]


def test_unknown_nearest_candidates_are_skipped_without_labeling_the_unknown_region():
    record, values, decoder = fixture(known=[{"start": 0, "end": 1.3}])
    values[135, 2, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert not mask.any()
    assert report["unknown_selected_probes"] > 0
    assert report["false_peak_error_probes"] == 0


def test_negative_basin_keeps_the_original_half_open_known_frame_mask():
    record, values, decoder = fixture(known=[{"start": 0, "end": 1.18}])
    values[117, 1, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert mask[114:118].all()
    assert not mask[118:].any()
    assert report["unknown_initial_probes"] > 0
    assert report["protocol"]["negative_frame_known_ranges"] == "start_inclusive_end_exclusive_like_make_targets"


def test_candidate_at_the_known_endpoint_is_observable_but_that_frame_is_not_negative_supervision():
    record, values, decoder = fixture(known=[{"start": 0, "end": 1.3}])
    values[130, 1, 2] = 4
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert report["unique_stealing_peaks"] == 1
    assert report["stealing_peaks"][0]["frame"] == 130
    assert mask[127:130].all()
    assert not mask[130:].any()


def test_duplicate_gold_timestamps_and_cross_slot_peaks_do_not_create_independent_probes():
    extra = [{"id": "overlap", "start": 0.3, "end": 1.0, "slot": 1, "label_quality": "checked_gold"}]
    record, values, decoder = fixture(extra_segments=extra)
    values[100, 1, 2] = 3
    values[118, :, 2] = 4
    _, report = make_capture_negative_mask(record, values, decoder)
    assert report["gold_interval_count"] == 2 and report["unique_gold_end_count"] == 1
    assert report["total_nonzero_probes"] == 8
    assert report["unique_stealing_peaks"] == 1
    assert report["stealing_peaks"][0]["origin_slots"] == [0, 1, 2]
    assert not report["protocol"]["probes_are_independent_examples"]


def test_finite_smaller_radius_and_threshold_fallback_follow_the_actual_decoder():
    record, values, decoder = fixture()
    values[149, 1, 2] = 4
    decoder["profiles"]["default"].update(snapRadiusFrames=5, snapEndThreshold=None, endThreshold=0.8)
    mask, report = make_capture_negative_mask(record, values, decoder)
    assert not mask.any()
    assert report["protocol"]["snap_radius_ms"] == 50
    assert report["protocol"]["maximum_stealing_peak_distance_from_gold_ms"] == 300
    assert report["protocol"]["snap_end_threshold"] == 0.8


def test_zero_published_peaks_return_a_finite_empty_mask_and_preserve_inputs():
    record, values, decoder = fixture()
    values[:] = -1000
    before = copy.deepcopy((record, decoder))
    first, report = make_capture_negative_mask(record, values, decoder)
    second, repeated = make_capture_negative_mask(record, values, decoder)
    assert not first.any() and report["published_unique_end_peaks"] == 0
    assert report["abstained_probes"] == 8
    assert (record, decoder) == before
    assert np.all(values == -1000)
    np.testing.assert_array_equal(first, second)
    assert report == repeated
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("split", ["validation", "test", "", None])
def test_nontraining_data_can_never_be_used_to_mine_negatives(split):
    record, values, decoder = fixture()
    record["split"] = split
    with pytest.raises(ValueError, match="train split"):
        make_capture_negative_mask(record, values, decoder)


@pytest.mark.parametrize("invalid", ["no_labels", "no_known", "untrusted", "outside_known", "empty", "nan", "wrong_shape"])
def test_empty_unlabeled_untrusted_or_invalid_inputs_are_rejected(invalid):
    record, values, decoder = fixture()
    if invalid == "no_labels":
        record["segments"] = []
    elif invalid == "no_known":
        record["known_ranges"] = []
    elif invalid == "untrusted":
        record["segments"][0]["label_quality"] = "unreviewed"
    elif invalid == "outside_known":
        record["known_ranges"] = [{"start": 1.1, "end": 2}]
    elif invalid == "empty":
        values = values[:0]
    elif invalid == "nan":
        values[0, 0, 2] = np.nan
    else:
        values = values[:, :, :2]
    with pytest.raises(ValueError):
        make_capture_negative_mask(record, values, decoder)


def test_decoder_threshold_identity_changes_without_modifying_the_original_labels():
    record, values, decoder = fixture()
    original = copy.deepcopy(record)
    _, first = make_capture_negative_mask(record, values, decoder)
    decoder["profiles"]["default"]["snapEndThreshold"] = 0.7
    _, second = make_capture_negative_mask(record, values, decoder)
    assert first["decoder_identity_sha256"] != second["decoder_identity_sha256"]
    assert record == original
    assert not first["labels_modified"]
