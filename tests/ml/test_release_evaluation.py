"""Audit the same original releases before and after each correction."""

from koumori.ml.release_evaluation import release_errors


def span(start, end):
    return {"start": start, "end": end}


def test_the_unchanged_control_keeps_the_same_pairs_and_exposes_new_early_cuts():
    refs = {"clip": {"end": [1., 5., 8.]}}
    predictions = {"clip": {"A0": [span(0, 1.3), span(1.31, 1.93), span(4, 5.1)],
                            "E1": [span(0, .85), span(1.31, 1.91), span(4, 5.)]}}
    result = release_errors(refs, predictions)
    assert result["references"] == 3 and result["paired"] == 2
    assert result["excluded"] == {"missing": 1}
    base, new = (result["arms"][k] for k in ("A0", "E1"))
    assert base["median_ms"] == 200 and new["median_ms"] == 75
    assert new["p95_ms"] == 142.5 and new["better"] == 2 and new["worse"] == 0
    assert base["late"] == 1 and base["within_100ms"] == 1 and new["new_cuts"] == 1


def test_disputed_overlapping_missing_or_reused_releases_do_not_imply_zero_error():
    refs = {"clip": {"end": [1., 1.65, 4., 7., 10.]}}
    spans = [span(0, 1.25), span(3, 3.7), span(3.75, 4.5), span(6, 9.1), span(6.5, 7.1)]
    result = release_errors(refs, {"clip": {"A0": spans, "E1": spans}})
    assert result["paired"] == 0 and result["references"] == 5
    assert result["excluded"] == {"ambiguous_reference": 2, "ambiguous_prediction": 1, "overlap": 1, "missing": 1}
    assert result["arms"]["A0"]["median_ms"] is None and result["arms"]["E1"]["p95_ms"] is None
    assert release_errors({}, {})["paired"] == 0


def test_complete_phrase_anchor_reports_late_release_instead_of_matching_the_previous_reply():
    refs = {"clip": {"end": [1.35], "phrases": [span(1., 1.35)]}}
    predictions = {"clip": {"A0": [span(.2, 1.), span(1., 3.8)],
                            "D2": [span(.2, .8), span(1., 3.5)]}}
    assert release_errors(refs, predictions)["arms"]["D2"]["worse"] == 1
    result = release_errors(refs, predictions, by_start=True)
    assert result["references"] == result["paired"] == 1
    assert result["arms"]["A0"]["median_ms"] == 2450
    assert result["arms"]["D2"]["median_ms"] == 2150
    assert result["arms"]["D2"]["better"] == 1
    assert result["arms"]["D2"]["late"] == 1


def test_onset_pairs_require_unique_non_overlapping_complete_phrases_with_shared_audio():
    refs = {"clip": {"end": [1., 4., 7., 8., 10.],
                     "phrases": [span(.5, 1.), span(3., 4.), span(6., 7.), span(6.6, 8.)]}}
    base = [span(.25, .48), span(2.9, 3.1), span(3.13, 4.), span(6., 6.5), span(6.6, 8.)]
    score = release_errors(refs, {"clip": {"A0": base}}, by_start=True)
    assert score["references"] == 4 and score["paired"] == 0
    assert score["excluded"] == {"disjoint": 1, "ambiguous_prediction": 1, "overlap": 2}
    assert not score["used_for_selection"]
