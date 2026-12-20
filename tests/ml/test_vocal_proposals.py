"""An extra onset or release can propose a break without remaking the original timing grid."""

import numpy as np
import pytest

from koumori.ml.boundary_candidates import acoustic_evidence
from koumori.ml.boundary_ranking import propose, select
from koumori.ml.decoder import make_decoder
from koumori.ml.vocal_proposals import event_tables


def _input():
    raw = np.full((800, 82), -3., np.float32)
    raw[286:338, :81] -= 3.
    parent = np.zeros((800, 2, 3), np.float32)
    parent[25:700, 1, 0] = .94
    parent[25, 1, 1] = parent[700, 1, 2] = .88
    scores = np.zeros((800, 2), np.float32)
    scores[286, 1] = scores[338, 0] = .93
    return parent, raw, scores


def test_new_candidates_keep_the_original_voice_activity_and_short_phrase_protections():
    parent, raw, scores = _input()
    original = parent.copy()
    baseline = propose(parent, raw, make_decoder(), 8.)
    for t in event_tables(parent, raw, make_decoder(), 8., scores).values():
        assert t.baseline == baseline.baseline
        assert np.array_equal(t.activity, baseline.activity)
        assert any(o.left == 286 and o.right == 338 and o.slot == 1 for o in t.options)
        assert select(t, np.zeros(len(t.options))).segments == baseline.baseline
    np.testing.assert_array_equal(parent, original)
    parent[230:350, 0, 0] = .88
    for table in event_tables(parent, raw, make_decoder(), 8., scores).values():
        assert not any(o.kind == "split" for o in table.options)


def test_an_unconfirmed_spectral_peak_does_not_cut_a_sustained_note():
    parent, raw, scores = _input()
    raw[:] = -3.
    for table in event_tables(parent, raw, make_decoder(), 8., scores).values():
        assert select(table, np.full(len(table.options), 10.)).segments == table.baseline
    scores[:] = .35
    for table in event_tables(parent, raw, make_decoder(), 8., scores).values():
        assert table.options == propose(parent, raw, make_decoder(), 8.).options
    with pytest.raises(ValueError):
        event_tables(parent, raw, make_decoder(), 8., scores[:-1])
    with pytest.raises(ValueError):
        event_tables(parent, raw, make_decoder(), 8., scores * np.nan)


def test_slow_rises_add_support_only_when_a_matching_detector_fired():
    parent, raw, scores = _input()
    raw[286:338, :81] += 3.
    raw[286:338, 8:28] -= 4.
    assert acoustic_evidence(raw)[286, 1] < .3
    tables = event_tables(parent, raw, make_decoder(), 8., scores)
    assert not tables["V1"].supported.any()
    assert tables["V2"].supported.any()
    assert not event_tables(parent, raw, make_decoder(), 8., scores * 0)["V2"].supported.any()


def test_floating_point_ties_pick_the_same_frame_across_backends():
    from koumori.ml.vocal_proposals import _isolated_peaks

    parent, _, scores = _input()
    scores[338:340, 0] = .99160856
    expected = _isolated_peaks(parent, scores)
    scores[339, 0] += 1.2e-7
    actual = _isolated_peaks(parent, scores)
    np.testing.assert_array_equal(actual, expected)
    scores[339, 0] += .001
    assert _isolated_peaks(parent, scores)[339, 1, 0] > 0


def test_paired_fallback_preserves_control_features_and_needs_both_peaks_and_a_valley():
    parent, raw, scores = _input()
    control = propose(parent, raw, make_decoder(), 8.)
    protected = event_tables(parent, raw, make_decoder(), 8., scores)["V3"]
    assert any(o.kind == "split" and o.left == 286 and o.right == 338 for o in protected.options)
    np.testing.assert_array_equal(protected.features[:len(control.options)], control.features)
    scores[286, 1] = 0.
    single = event_tables(parent, raw, make_decoder(), 8., scores)["V3"]
    assert single.options == control.options
    scores[286, 1] = .92
    raw[290:334] = -3.
    dip = event_tables(parent, raw, make_decoder(), 8., scores)["V3"]
    assert dip.options == propose(parent, raw, make_decoder(), 8.).options
