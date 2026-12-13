"""The offline sweep must preserve frozen probabilities and distinguish timing errors from misses."""

import copy

import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.decoder_sweep import compare, measure


def test_a_merge_cannot_claim_two_matches_and_duplicate_predictions_do_not_extend_coverage():
    reference = [{"start": 1, "end": 2}, {"start": 2.2, "end": 3.2}]
    predictions = [{"start": 1, "end": 3.2}]
    stats = measure(reference, predictions)
    assert stats["merges"] == [0] and not stats["splits"]
    assert stats["isolated_pairs"]["count"] == 0
    assert stats["uncovered"] == [] and len(stats["unmatched"]) == 1
    assert stats["extra_seconds"] == pytest.approx(.2)
    assert stats["both_250ms"] == 0
    predictions += predictions
    stats = measure(reference, predictions)
    assert stats["coverage"] == pytest.approx(1)
    assert stats["extra_seconds"] == pytest.approx(.2)


def test_reference_without_prediction_and_outside_predictions_are_reported_separately():
    reference = [{"start": 0, "end": 1}, {"start": 3, "end": 4}]
    stats = measure(reference, [{"start": 0, "end": .4}, {"start": .5, "end": 1}, {"start": 5, "end": 6}])
    assert stats["splits"] == [0] and not stats["merges"]
    assert stats["uncovered"] == stats["unmatched"] == [1]
    assert stats["coverage"] == pytest.approx(.45)
    assert stats["extra_seconds"] == 0
    empty = measure(reference, [])
    assert empty["unmatched"] == [0, 1] and empty["median_ms"] is None


def test_overlap_multiplicity_is_counted_by_matches_and_not_duration():
    gold = [{"start": 1, "end": 2}] * 2
    measured = measure(gold, gold[:1])
    assert measured["coverage"] == 1 and measured["both_250ms"] == 1
    assert measured["start_250ms"] == measured["end_250ms"] == 1
    assert len(measured["unmatched"]) == 1


def test_decode_sweep_preserves_inputs_and_separates_raw_evidence_from_postprocessing():
    decoder = make_decoder()
    decoder["algorithm"] = "coverage-boundary-slots-v2"
    original = copy.deepcopy(decoder)
    values = np.zeros((300, 1, 3), dtype=np.float32)
    values[100:200, :, 0] = .65
    values[100, :, 1] = values[200, :, 2] = .85
    values.flags.writeable = False
    report = compare(values, decoder, 3, [{"start": 1, "end": 2}], [])
    assert report["raw"]["start_peaks_250ms"] == report["raw"]["end_peaks_250ms"] == 1
    assert report["postprocessed"]["uncovered"] == [0]
    assert report["raw"]["boundary_support"][0]["max_start"] == pytest.approx(.85)
    assert report["raw"]["boundary_support"][0]["max_end"] == pytest.approx(.85)
    assert report["trials"]["default"]["metrics"]["isolated_pairs"]["count"] == 1
    assert decoder == original
    trials = report["trials"]
    assert all(trials[key]["metrics"]["both_250ms"] == 1 for key in ("default", "speech", "singing"))
    assert any(trial["metrics"]["coverage"] == 0 for trial in trials.values())
    assert len({trial["profile"]["internalStartThreshold"] for trial in trials.values()
                if "internalStartThreshold" in trial["profile"]}) > 1


@pytest.mark.parametrize("reference", [[], [{"start": .5, "end": .1}], [{"start": 0., "end": float("nan")}]])
def test_invalid_annotations_are_rejected(reference):
    with pytest.raises(ValueError):
        measure(reference, [])


def test_isolated_pairs_exclude_merged_intervals_and_preserve_signed_tail_error():
    reference = [{"start": 1, "end": 2}, {"start": 3, "end": 4}, {"start": 5, "end": 6}]
    predicted = [{"start": .9, "end": 2.2}, {"start": 3, "end": 6}]
    isolated = measure(reference, predicted)["isolated_pairs"]
    assert isolated["count"] == 1
    assert isolated["median_ms"] == pytest.approx(150)
    assert isolated["start_p95_ms"] == pytest.approx(100)
    assert isolated["end_p95_ms"] == pytest.approx(200)
    assert isolated["signed_end_median_ms"] == pytest.approx(200)
