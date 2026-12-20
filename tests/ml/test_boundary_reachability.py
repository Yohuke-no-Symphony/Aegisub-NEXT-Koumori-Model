"""Separate proposal, acoustic-support and selection misses after the model is frozen."""

from koumori.ml.boundary_ranking import Candidates, Option
from koumori.ml.boundary_reachability import diagnose, diagnose_pauses


def _span(a, b, slot=0):
    return {"start": a, "end": b, "slot": slot}


def _table():
    baseline = [_span(0, 6), _span(6.1, 7), _span(8, 8.2, 1)]
    options = [
        Option(0, 0, "split", 0, 600, 125, 160),
        Option(0, 0, "split", 0, 600, 290, 330, extra=True),
        Option(0, 0, "end", 0, 600, 600, 540),
        Option(0, 0, "join", 0, 700, 600, 610),
    ]
    return Candidates(baseline, options, None, [True, True, False, True], None, 9., 50)


def test_possible_middle_phrase_needs_two_compatible_breaks_and_the_right_candidate_pool():
    table = _table()
    refs = [_span(1.6, 2.9), _span(1.6, 5.4), _span(1.6, 7), _span(0, 7), _span(8., 8.2)]
    assert diagnose(table, refs, []) == [
        "not_selected", "acoustic_filter", "incompatible", "not_selected", "not_selected"]
    assert diagnose(table, refs[:1], [], expanded=False) == ["missing_end"]
    assert diagnose(table, refs[-1:], table.baseline, by_slot=True) == ["missing_both"]


def test_reachability_respects_minimum_span_and_preserves_the_tolerance_boundary():
    table = _table()
    table.options.append(Option(0, 0, "split", 0, 600, 205, 255))
    table.supported.append(True)
    refs = [_span(1.6, 2.05), _span(0, 1.5), _span(4, 6), _span(4, 5), _span(7.85, 8.45, 1)]
    assert diagnose(table, refs, [_span(0, 1.25), _span(8., 8.2, 1)]) == [
        "incompatible", "matched", "missing_start", "missing_both", "matched"]


def test_pause_diagnosis_separates_unavailable_cuts_from_threshold_and_selection_losses():
    original = [_span(0, 6), _span(7, 9, 1)]
    options = [(0, 125, 160, 2.), (0, 290, 330, 4.), (0, 360, 420, 5.)]
    chosen = [_span(0, 3.6), _span(4.2, 6), _span(7, 9, 1)]
    refs = [_span(0, 1.25), _span(1.6, 2.9), _span(3.3, 3.6), _span(3.3, 6),
            _span(4.2, 6), _span(7, 9), _span(1.6, 2.3)]
    assert diagnose_pauses(original, options, 2., refs, chosen, by_slot=True) == [
        "below_cutoff", "below_cutoff", "incompatible", "not_selected", "matched", "missing_both", "missing_end"]
    assert diagnose_pauses(original, options, None, [_span(0, 2.9)], original) == ["uncalibrated"]
    assert diagnose_pauses(original, options, 2., [_span(0, 6)], chosen) == ["split_original"]
