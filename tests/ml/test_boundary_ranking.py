"""Candidate scoring uses only observed audio. No reference can change proposal generation."""

import numpy as np
import pytest

from koumori.ml.boundary_ranking import propose, select
from koumori.ml.decoder import decode, make_decoder


def audio():
    values = np.zeros((840, 2, 3), np.float32)
    raw = np.zeros((840, 82), np.float32)
    raw[:, 80] = -2.
    values[40:790, 1, 0] = .94
    values[40, 1, 1] = values[790, 1, 2] = .91
    for a, b in ((225, 264), (520, 579)):
        values[a, 1, 2] = values[b, 1, 1] = .85
        values[a:b, 1, 0] = .74
        raw[a:b, 80] = -5.
    return values, raw, make_decoder()


def test_ranker_can_select_two_distinct_breaks_or_abstain_without_reserializing():
    p, raw, d = audio()
    baseline = decode(p, d, 8.4)
    table = propose(p, raw, d, 8.4)
    assert table.baseline == baseline and len(baseline) == 1
    assert np.isfinite(table.features).all()
    scores = np.zeros(len(table.options))
    assert select(table, scores).segments == baseline
    scores[:] = [5. if (o.left, o.right) in ((225, 264), (520, 579)) else -4. for o in table.options]
    result = select(table, scores, expanded=False)
    assert [(s["start"], s["end"]) for s in result.segments] == [(.4, 2.25), (2.64, 5.2), (5.79, 7.9)]
    assert all(x["slot"] == 1 for x in result.segments)
    with pytest.raises(ValueError):
        select(table, scores[:-1])
    with pytest.raises(ValueError):
        select(table, scores * np.nan)


def test_extra_candidates_need_a_real_change_and_cannot_override_other_voices():
    p, raw, d = audio()
    p[150:700, 1, 1:] = 0.
    raw[:, 80] = -2.
    raw[225:264, 80] = -2.95
    p[225:264, 1, 0] = .71
    t = propose(p, raw, d, 8.4)
    assert any(o.extra and o.kind == "split" for o in t.options)
    scores = np.full(len(t.options), 8.)
    assert select(t, scores, expanded=False).segments == t.baseline
    assert len(select(t, scores).segments) == 2
    p[183:279, 0, 0] = .84
    protected = propose(p, raw, d, 8.4)
    assert not protected.options
    assert select(protected, np.zeros(0)).segments == decode(p, d, 8.4)


def test_short_answers_silence_and_configured_pause_limit_always_win():
    p, raw, d = audio()
    d["algorithm"] = "coverage-boundary-slots-v2"
    d["profiles"]["default"].update(maxContinuationGapFrames=20, maxContinuationSpanFrames=2101)
    p[100:680, 1, 1:] = 0.
    raw[:, 80] = -2.
    p[215:256, 1, 0] = .39
    assert not any(o.kind == "join" for o in propose(p, raw, d, 8.4).options)
    p[:] = 0.
    assert not propose(p, raw, d, 8.4).options
    p[20:53, 1, 0] = .9
    p[78:348, 1, 0] = .87
    assert not any(o.index == 0 for o in propose(p, raw, d, 8.4).options)
    with pytest.raises(ValueError):
        propose(p, raw[:-1], d, 8.4)


def test_competing_onset_and_offset_cannot_delete_a_short_phrase():
    p, raw, d = audio()
    p[:] = 0.
    p[130:250, 1, 0] = .88
    p[184, 1, 1] = p[199, 1, 2] = .86
    raw[:, 80] = -6
    raw[184:199, 80] = -1
    table = propose(p, raw, d, 8.4)
    assert {"start", "end"} <= {o.kind for o in table.options}
    result = select(table, np.full(len(table.options), 5.))
    assert len(result.segments) == 1 and result.segments[0]["end"] - result.segments[0]["start"] >= .5


def test_high_rank_alone_cannot_shorten_a_sustained_note_or_split_constant_activity():
    p, raw, d = audio()
    p[40:790, 1, 0] = .94
    p[790, 1, 2] = 0.
    p[750, 1, 2] = .86
    p[150:700, 1, 1:] = 0.
    t = propose(p, raw, d, 8.4)
    assert t.options
    assert select(t, np.full(len(t.options), 10.)).segments == t.baseline
