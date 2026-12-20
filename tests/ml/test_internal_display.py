"""An acoustic interruption need not change the supplied display line."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml.decoder import decode, make_decoder
from koumori.ml.internal_display import fit_display, predict_display


def _example(name, split):
    lines = [(0.2, 1.8), (2.1, 4.)] if split else [(0.2, 4.)]
    record = {"id": name, "source_group_id": name, "split": "train", "frame_count": 420, "duration_seconds": 4.2,
              "segments": [{"start": a, "end": b, "label_quality": "checked_gold"} for a, b in lines],
              "known_ranges": [{"start": 0., "end": 4.2}]}
    values = np.zeros((420, 2, 3), np.float32)
    values[20:400, 1, 0] = .98
    if split:
        values[180:210, 1, 0] = .61
        values[180, 1, 2] = .42
        values[210, 1, 1] = .43
    return record, values


def _fit():
    return fit_display((_example(str(i), i % 2) for i in range(8)), make_decoder())


def test_display_uses_only_training_layout_and_leaves_acoustic_candidates_intact():
    model = _fit()
    assert model.summary["recordings"] == 8
    assert model.summary["breaks"] > 0 and model.summary["continuations"] > 0
    cuts = [[0, 180, 210, 3.2]]
    for expected in [True, False]:
        _, values = _example("query", expected)
        base = decode(values, make_decoder(), 4.2)
        original = deepcopy((cuts, base))
        saved = values.copy()
        assert predict_display(model, values, base, cuts) == (cuts if expected else [])
        assert (cuts, base) == original
        np.testing.assert_array_equal(values, saved)


def test_validation_duplicate_and_unverified_records_are_refused():
    yes, values = _example("yes", True)
    no = _example("no", False)
    for record in [dict(yes, split="validation"), dict(yes, split="test"), dict(yes, frame_count=400),
                   dict(yes, segments=[dict(s, label_quality="draft") for s in yes["segments"]])]:
        with pytest.raises(ValueError):
            fit_display([no, (record, values)], make_decoder())
    with pytest.raises(ValueError):
        fit_display([no, no, (yes, values)], make_decoder())
    with pytest.raises(ValueError):
        fit_display([no], make_decoder())


def test_unknown_or_conflicted_intervals_do_not_teach_a_display_break():
    yes, values = _example("yes", True)
    no = _example("no", False)
    for bad in [dict(yes, known_ranges=[{"start": 0., "end": 1.8}, {"start": 2.1, "end": 4.2}]),
                dict(yes, segments=[*yes["segments"], dict(yes["segments"][0], start=.9)]),
                dict(yes, annotations={"unresolved_blind_ranges": [{"start": 1.4, "end": 2.2}]}),
                dict(yes, annotations={"reviews": [{"decision": "ignore", "start": 1.4, "end": 2.2}]})]:
        with pytest.raises(ValueError):
            fit_display([(bad, values), no], make_decoder())
    values[175:191, 0, 0] = .95
    with pytest.raises(ValueError):
        fit_display([(yes, values), no], make_decoder())


def test_exclude_acoustic_labels_and_protect_short_replies_and_competing_voices():
    record, values = _example("yes", True)
    no = _example("no", False)
    d = make_decoder()
    model = fit_display([(record, values), no], d)
    record["annotations"] = {"acoustic": [{"start": .2, "end": 4., "slot": 0}]}
    other = fit_display([(record, values), no], d)
    assert model.summary == other.summary
    np.testing.assert_array_equal(model.coefficients, other.coefficients)
    base = decode(values, d, 4.2)
    cuts = [[0, 180, 210, 4.]]
    assert predict_display(model, values, base, []) == []
    assert predict_display(model, values, [dict(base[0], end=2.4)], cuts) == []
    competing = dict(base[0], start=1.5, end=2.3, slot=0)
    assert predict_display(model, values, [*base, competing], cuts) == []
    assert predict_display(model, values, [*base, dict(competing, slot=1)], cuts) == []
    values[175:191, 0, 0] = .95
    assert predict_display(model, values, base, cuts) == []
    for invalid in [[[0, 210, 180, 4.]], [[-1, 180, 210, 4.]], [[0, 180, 210, np.nan]], [cuts[0]] * 2]:
        with pytest.raises(ValueError):
            predict_display(model, values, base, invalid)


def test_close_acoustic_breaks_cannot_create_a_short_display_fragment():
    model = SimpleNamespace(scores=lambda x: np.array([3., 7., 4.]))
    _, values = _example("query", True)
    base = decode(values, make_decoder(), 4.2)
    cuts = [[0, 100, 125, 9.], [0, 150, 175, 3.], [0, 260, 275, 6.]]
    assert predict_display(model, values, base, cuts) == cuts[1:]
    values[122, 1, 0] = np.nan
    with pytest.raises(ValueError):
        predict_display(model, values, base, cuts)


def test_an_overlap_annotation_vetoes_editorial_training():
    yes, values = _example("yes", True)
    yes["annotations"] = {"boundaries": [{"time": 1.85, "decision": "overlap"}]}
    with pytest.raises(ValueError, match="verified subtitle"):
        fit_display([(yes, values), _example("no", False)], make_decoder())


def test_additional_review_suggestions_do_not_displace_a_confident_display_cut():
    from koumori.ml.internal_display import display_tiers

    _, values = _example("query", True)
    base = decode(values, make_decoder(), 4.2)
    cuts = [[0, 100, 125, 9.], [0, 150, 175, 3.], [0, 270, 285, 6.]]
    model = SimpleNamespace(scores=lambda x: np.array([1.5, 2.4, 1.1]))
    accepted, suggested = display_tiers(model, values, base, cuts)
    assert accepted == cuts[1:2]
    assert suggested == cuts[2:]
    assert display_tiers(model, values, base, []) == ([], [])
    model.scores = lambda x: np.full(len(x), np.nan)
    with pytest.raises(ValueError):
        display_tiers(model, values, base, cuts)
