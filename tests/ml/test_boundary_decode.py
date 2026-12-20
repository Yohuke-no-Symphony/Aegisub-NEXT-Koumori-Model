import numpy as np
import pytest

from koumori.ml.boundary_decode import decode_boundaries, select_breaks
from koumori.ml.decoder import decode, make_decoder


def audio():
    values = np.zeros((940, 2, 3), np.float32)
    values[40:890, 1, 0] = .94
    values[40, 1, 1] = values[890, 1, 2] = .94
    raw = np.zeros((940, 82), np.float32)
    raw[:, 80] = -2.
    return values, raw, make_decoder()


def test_dynamic_program_keeps_two_compatible_splits_and_avoids_greedy_conflict():
    assert select_breaks([(100, 110, .7), (100, 202, 1.), (195, 220, .8)], 15) == [
        (100, 110, .7), (195, 220, .8)]
    assert select_breaks([(100, 102, -.1)], 15) == []


def test_long_phrase_can_have_two_new_breaths_without_changing_original_model():
    p, raw, d = audio()
    for a, b in ((241, 302), (593, 640)):
        p[a, 1, 2] = p[b, 1, 1] = .89
        raw[a:b, 80] = -5.
        p[a:b, 1, 0] = .74
    assert len(decode(p, d, 9.4)) == 1
    before = p.copy()
    result = decode_boundaries(p, raw, d, 9.4)
    assert [(s["start"], s["end"]) for s in result.segments] == [(.4, 2.41), (3.02, 5.93), (6.4, 8.9)]
    assert result.changes and np.array_equal(before, p)
    assert all(x["slot"] == 1 for x in result.segments)
    assert {(.4, 2.41), (3.02, 5.93), (6.4, 8.9)} <= {(x["start"], x["end"]) for x in result.available}


def test_never_fabricate_timings_in_silence():
    p, raw, d = audio()
    p[:] = 0.
    raw[50:440, :80] = 4.
    assert not decode_boundaries(p, raw, d, 9.4).segments


def test_global_join_can_link_three_fragments_but_protects_real_silence():
    p, raw, d = audio()
    p[230:267, 1, 0] = p[486:526, 1, 0] = .39
    assert len(decode(p, d, 9.4)) == 3
    r = decode_boundaries(p, raw, d, 9.4)
    assert len(r.segments) == 1 and r.segments[0]["end"] == 8.9
    p[230:267, 1, 0] = 0
    assert len(decode_boundaries(p, raw, d, 9.4).segments) == 2


def test_earlier_offset_weak_tail_and_short_answer_have_independent_guards():
    p, raw, d = audio()
    p[890, 1, 2] = 0.
    p[850, 1, 2] = .88
    raw[850:, 80] = -6
    early = decode_boundaries(p, raw, d, 9.4)
    assert early.segments[0]["end"] == 8.5
    p[850, 1, 2] = 0
    p[924, 1, 2] = .90
    p[890:924, 1, 0] = .4
    raw[850:924, 80] = -2
    assert decode_boundaries(p, raw, d, 9.4).segments[0]["end"] == 9.24
    p[890:924, 1, 0] = 0.
    assert decode_boundaries(p, raw, d, 9.4).segments[0]["end"] == 8.9
    p, raw, d = audio()
    p[75:106, 1, 0] = .38
    assert len(decode_boundaries(p, raw, d, 9.4).segments) == 2


def test_same_original_when_other_voice_simultaneous_and_prohibit_invalid_features():
    p, raw, d = audio()
    p[230:267, 1, 0] = .39
    p[120:390, 0, 0] = .85
    expected = decode(p, d, 9.4)
    result = decode_boundaries(p, raw, d, 9.4)
    assert result.segments == expected and not result.changes
    with pytest.raises(ValueError):
        decode_boundaries(p, raw[:-1], d, 9.4)
    with pytest.raises(ValueError):
        decode_boundaries(p, raw, d, 8.4)


def test_internal_accent_without_a_release_cannot_shorten_a_sustained_note():
    p, raw, d = audio()
    p[890, 1, 2] = 0.
    p[850, 1, 2] = .94
    expected = decode(p, d, 9.4)
    assert expected[0]["end"] == 8.9
    result = decode_boundaries(p, raw, d, 9.4)
    assert result.segments == expected


def test_two_complete_phrases_with_a_sustained_acoustic_pause_are_not_joined():
    p, raw, d = audio()
    p[380:440, 1, 0] = .34
    raw[380:440, 80] = -4.
    expected = decode(p, d, 9.4)
    assert len(expected) == 2
    assert decode_boundaries(p, raw, d, 9.4).segments == expected


def test_an_accompaniment_dip_with_no_model_offset_cannot_force_an_early_end():
    p, raw, d = audio()
    p[890, 1, 2] = 0.
    raw[850:, 80] = -10.
    raw[850:, :80] = -10.
    assert decode_boundaries(p, raw, d, 9.4).segments == decode(p, d, 9.4)


def test_release_and_reentry_inside_a_gap_outweigh_weak_continuation():
    p, raw, d = audio()
    p[380:440, 1, 0] = .37
    raw[392:428, 80] = -6
    expected = decode(p, d, 9.4)
    assert len(expected) == 2
    assert decode_boundaries(p, raw, d, 9.4).segments == expected


def test_release_and_reentry_can_fall_just_outside_the_coverage_gap():
    p, raw, d = audio()
    p[380:415, 1, 0] = .39
    change = np.zeros((len(p), 2), np.float32)
    change[368, 1] = change[427, 0] = .9
    expected = decode(p, d, 9.4)
    assert len(expected) == 2
    assert decode_boundaries(p, raw, d, 9.4, evidence=change).segments == expected


def test_legacy_profile_without_a_continuation_limit_tracks_missing_activity():
    p, raw, d = audio()
    p[380:430, 1, 0] = .25
    expected = decode(p, d, 9.4)
    assert len(expected) == 2
    result = decode_boundaries(p, raw, d, 9.4)
    assert result.segments == expected
    assert any(s["start"] == .4 and s["end"] == 8.9 for s in result.available)
    p[380:430, 1, 0] = .39
    assert len(decode_boundaries(p, raw, d, 9.4).segments) == 1


@pytest.mark.parametrize("limit", [0, 20, 49, 50])
def test_complete_phrases_respect_the_configured_gap_even_with_residual_activity(limit):
    p, raw, d = audio()
    d["algorithm"] = "coverage-boundary-slots-v2"
    d["profiles"]["default"].update(coverageThreshold=.7, maxContinuationGapFrames=limit,
                                    maxContinuationSpanFrames=2101)
    if limit and limit < 50:
        d["profiles"]["default"].update(maxFragmentContinuationGapFrames=60,
                                        maxContinuationFragmentFrames=30)
    p[380:430, 1, 0] = .54
    assert len(decode_boundaries(p, raw, d, 9.4).segments) == (1 if limit >= 50 else 2)
