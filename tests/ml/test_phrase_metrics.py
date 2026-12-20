import pytest

from koumori.ml.phrase_metrics import compare_scores, proposal_limit, score_phrases
from koumori.ml.phrase_review import find_cases


def span(start, end, slot=0):
    return {"start": start, "end": end, "slot": slot, "domain": "speech"}


def sample(*segments, split="validation"):
    return {"id": "record", "media_sha256": "a" * 64, "audio_sha256": "b" * 64, "split": split,
            "source_group_id": "group", "duration_seconds": 10, "domain": "speech",
            "segments": list(segments), "known_ranges": [span(0, 7)]}


def test_dual_references_measure_the_same_output_without_changing_the_editorial_axis():
    gold = [span(1, 2), span(2.4, 3.2)]
    record = sample(span(1, 3.5))
    record["annotations"] = {"acoustic": gold, "known_ranges": [span(0, 4)]}
    result = score_phrases([(record, [*gold, span(8, 9)])])
    assert result["editorial"]["all"]["matches_250ms"] == 0
    assert result["editorial"]["all"]["splits"] == 1
    assert result["acoustic"]["all"]["matches_250ms"] == 2
    assert result["acoustic"]["all"]["f1_50ms"] == 1
    assert result["acoustic"]["all"]["edits_per_100"] == 0
    assert record["segments"] == [span(1, 3.5)]


def test_partial_review_masks_unknown_audio_instead_of_inventing_silence():
    record = sample(span(1, 2))
    record["annotations"] = {"acoustic": [span(1, 2)], "known_ranges": []}
    report = score_phrases([(record, [span(1, 2), span(3, 5)])])
    assert report["acoustic"] is None
    assert report["acoustic_positive_only"] == {"references": 1, "matches_250ms": 1}
    assert report["editorial"]["all"]["extra_seconds"] == pytest.approx(2)
    assert report["editorial"]["all"]["edits_per_100"] == 100
    assert score_phrases([(sample(span(1, 2)), [])])["acoustic"] is None


def test_guards_check_matched_population_domain_and_source_regression():
    record = sample(span(1, 2), span(3, 4))
    parent = score_phrases([(record, [span(1, 2), span(3, 4.12)])])
    candidate = score_phrases([(record, record["segments"])])
    assert compare_scores(parent, candidate)["eligible"]
    assert not compare_scores(parent, parent)["eligible"]
    assert not compare_scores(candidate, parent)["eligible"]
    alien = score_phrases([({**record, "id": "another"}, record["segments"])])
    with pytest.raises(ValueError):
        compare_scores(parent, alien)
    with pytest.raises(ValueError):
        score_phrases([(sample(span(0, 2), split="test"), [])])


def test_simultaneous_independent_speech_is_not_an_edit_or_a_join_request():
    gold = [span(1, 3), span(1.3, 2, 1)]
    stats = score_phrases([(sample(*gold), gold)])["editorial"]["all"]
    assert stats["merges"] == stats["splits"] == stats["edits_per_100"] == 0
    cases = find_cases(sample(*gold, split="train"), gold)
    assert {case["kind"] for case in cases} == {"overlap"}
    assert cases[0]["action"] == "overlap"


def test_training_queue_keeps_identifiers_when_protection_or_review_focus_changes():
    from koumori.ml.phrase_candidates import Alternative

    record = {**sample(span(0, 3), split="train"), "domain": "singing"}
    pred = [span(0, 1), span(1.2, 3)]
    guarded = [Alternative(0, 0, 0, 100, 120, 300, True, True)]
    wrong_slot = [Alternative(0, 1, 0, 100, 120, 300, True)]
    available = [Alternative(0, 0, 0, 100, 120, 300, True)]
    cases = [find_cases(record, pred, options)[0] for options in (guarded, wrong_slot, available)]
    assert len({row["id"] for row in cases}) == 1
    assert [row["action"] for row in cases] == ["interval", "interval", "boundary"]
    assert {row["domain"] for row in cases} == {"singing"}


def test_hard_examples_use_reviewed_ranges_and_preserve_decision_context():
    record = sample(span(0, 2), span(2.2, 3), span(3.2, 4), span(5, 6), split="train")
    pred = [span(0, 1), span(1, 2), span(2.2, 4), span(6.5, 6.8), span(8, 8.5)]
    cases = find_cases(record, pred)
    assert {r["kind"] for r in cases} == {"split", "merge", "miss", "extra"}
    assert len({r["id"] for r in cases}) == len(cases) == 4
    assert next(r["time"] for r in cases if r["kind"] == "split") == 1
    assert next(r["time"] for r in cases if r["kind"] == "merge") == pytest.approx(3.1)
    assert all(0 <= r["start"] <= r["time"] <= r["end"] <= 7 for r in cases)
    assert find_cases(record, pred) == cases
    with pytest.raises(ValueError):
        find_cases({**record, "split": "validation"}, pred)


def test_late_end_and_weak_predictions_are_distinct():
    cases = find_cases(sample(span(1, 2), span(3, 4), split="train"),
                       [span(1, 2.45), {**span(3, 4), "confidence": .2}])
    assert [row["kind"] for row in cases] == ["late_end", "weak"]


def test_relaxed_proposal_ceiling_is_not_the_measured_score_and_keeps_protected_boundaries():
    from koumori.ml.phrase_candidates import Alternative

    gold = [span(0, 3), span(4, 6), span(7, 9), span(9.5, 11)]
    pred = [span(0, 1), span(1.2, 3), span(4, 5), span(5.2, 6), span(7, 11)]
    proposals = [Alternative(0, 0, 0, 100, 120, 300, True),
                 Alternative(2, 0, 400, 500, 520, 600, True, True),
                 Alternative(4, 0, 700, 900, 950, 1100, False)]
    result = proposal_limit(gold, pred, proposals)
    assert result["baseline_250ms"] == 0
    assert result["upper_bound_250ms"] == 3
    assert result["no_matching_span"] == [1]
    assert result["no_start"] == result["no_end"] == []
    assert pred[0]["end"] == 1


def test_relaxed_ceiling_respects_one_to_one_matching_for_overlapping_speech():
    result = proposal_limit([span(0, 2), span(0, 2, 1), span(3, 5)], [span(0, 2)], [])
    assert result["upper_bound_250ms"] == result["baseline_250ms"] == 1
    assert result["no_matching_span"] == result["no_start"] == result["no_end"] == [2]


def test_boundary_distribution_reports_only_unambiguous_pairs_per_recording():
    parent = score_phrases([(sample(span(0, 2), span(3, 5)), [span(.1, 2.2), span(3, 4), span(4, 5)])])
    stats = parent["editorial"]["all"]["recordings"]["record"]["isolated_pairs"]
    assert stats["count"] == 1
    assert stats["median_ms"] == pytest.approx(150)
    assert stats["end_p95_ms"] == pytest.approx(200)
    assert stats["start_p95_ms"] == pytest.approx(100)
