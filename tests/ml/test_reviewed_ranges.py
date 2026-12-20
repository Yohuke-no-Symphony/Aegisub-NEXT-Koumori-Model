import numpy as np
import pytest

from koumori.ml.decoder import make_decoder
from koumori.ml.phrase_metrics import compare_scores, score_phrases
from koumori.ml.phrase_review import find_cases
from koumori.ml.phrase_supervision import prepare_phrase_training


def span(a, b):
    return {"start": a, "end": b, "slot": 0, "domain": "singing", "label_quality": "checked_gold"}


def record(*spans):
    return {"id": "r", "media_sha256": "a" * 64, "audio_sha256": "b" * 64, "split": "validation",
            "source_group_id": "group", "duration_seconds": 4., "domain": "singing",
            "segments": list(spans), "known_ranges": [{"start": s["start"], "end": s["end"]} for s in spans]}


def test_crossing_is_scored_with_both_original_endpoints_and_masked_duration():
    rec = record(span(1., 2.))
    pred = [span(1., 2.01)]
    stats = score_phrases([(rec, pred)])
    assert stats["evaluation_protocol"] == "reviewed-overlap-v2"
    assert stats["editorial"]["singing"]["matches_50ms"] == 1
    assert stats["editorial"]["all"]["extra_seconds"] == pytest.approx(0.)
    assert stats["editorial"]["all"]["mean_iou"] == pytest.approx(1 / 1.01)
    assert not find_cases({**rec, "split": "train"}, pred)
    assert pred[0]["end"] == 2.01
    wrong = score_phrases([(rec, [span(.6, 2.7)])])["editorial"]["all"]
    assert wrong["matches_250ms"] == 0 and wrong["shifted_edges"] == 2
    assert wrong["coverage"] == pytest.approx(1.)
    with pytest.raises(ValueError, match="protocol"):
        compare_scores(stats, {**stats, "evaluation_protocol": "contained-v1"})


def test_one_prediction_spanning_separate_known_windows_is_a_merge_not_two_hits():
    rec = record(span(1., 1.8), span(2., 2.6))
    pred = [span(.95, 2.65)]
    report = score_phrases([(rec, pred)])["editorial"]["all"]
    assert report["predicted_count"] == 1 and report["merges"] == 1
    assert report["missing"] == report["matches_250ms"] == 0
    assert report["extra_seconds"] == pytest.approx(0.)
    assert [r["kind"] for r in find_cases({**rec, "split": "train"}, pred)] == ["merge"]


def test_unmatched_crossings_and_outside_predictions_are_not_false_positives():
    rec = record(span(1., 2.))
    rec["known_ranges"] = [span(.5, 2.5)]
    pred = [span(.1, .6), span(1., 2.), span(2.1, 2.3), span(3., 3.8)]
    stats = score_phrases([(rec, pred)])["editorial"]["all"]
    assert stats["range_uncertain"] == 1 and stats["extra"] == 1 and stats["predicted_count"] == 2
    assert stats["extra_seconds"] == pytest.approx(.2)
    assert {r["kind"] for r in find_cases({**rec, "split": "train"}, pred)} == {"range_uncertain", "extra"}


def test_reviewed_edge_and_decision_are_usable_across_unknown_gap_but_editorial_is_not():
    rec = {**record(span(.2, 1.16), span(1.54, 3.1)), "split": "train"}
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[20:310, 1, 0] = .94
    values[20, 1, 1] = values[310, 1, 2] = .9
    values[120:154, 1, 0] = .36
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(rec, values)], make_decoder())
    rec["annotations"] = {"edges": [{"edge": "end", "slot": 1, "time": 1.16}]}
    data = prepare_phrase_training([(rec, values)], make_decoder())
    assert data.split.tolist() == [-1] and data.side_mask.tolist() == [[True, False]]
    rec["annotations"]["boundaries"] = [{"slot": 1, "time": 1.2, "decision": "split"}]
    data = prepare_phrase_training([(rec, values)], make_decoder())
    assert data.split.tolist() == [1] and data.location[0][0].item() == pytest.approx(-.4)
    rec["annotations"]["boundaries"].append({"slot": 0, "time": 1.21, "decision": "overlap"})
    with pytest.raises(ValueError, match="No reviewed"):
        prepare_phrase_training([(rec, values)], make_decoder())


def test_independent_edge_counts_do_not_assume_unconfirmed_side_or_negative_audio():
    rec = record(span(.5, 2.))
    rec["annotations"] = {"edges": [{"time": 1.75, "edge": "end", "slot": 0}]}
    stats = score_phrases([(rec, [span(.1, 1.72)])])
    assert stats["acoustic"] is None
    assert stats["acoustic_edges"]["end"]["matches_50ms"] == 1
    assert stats["acoustic_edges"]["start"]["references"] == 0


def test_blind_recall_keeps_unresolved_phrases_and_cannot_promote_a_lost_voice():
    rec = record(span(1., 2.))
    rec["annotations"] = {"reviews": [
        {"decision": "acoustic", "blind_window": 0, "slot": 0, "start": 2.5, "end": 3.},
        {"decision": "end", "blind_window": 0, "slot": 1, "start": 2., "end": 3.1},
        {"decision": "ignore", "blind_window": 0, "slot": 0, "start": 1., "end": 4.}]}
    before = score_phrases([(rec, [span(1., 2.2), {**span(2.5, 3.), "slot": 2}])])
    assert before["acoustic_positive_only"]["references"] == 0
    blind = before["blind_recall"]
    assert blind["phrases"] == {"references": 1, "matches_250ms": 1}
    assert blind["end"]["references"] == 2 and blind["end"]["matches_250ms"] == 1
    assert blind["start"]["references"] == 1
    after = score_phrases([(rec, [span(1., 2.)])])
    assert any(f["scope"].startswith("blind_recall") for f in compare_scores(before, after)["failures"])
