from copy import deepcopy

import pytest

from koumori.ml.boundary_blind import resolve_blind


def _span(start, end, slot=0):
    return {"start": start, "end": end, "slot": slot}


def _row(start, end, slot=0, decision="acoustic", window=0):
    return {**_span(start, end, slot), "time": (start + end) / 2, "decision": decision, "blind_window": window}


def _record(*rows):
    labels = {"reviews": [], "revision": "unchanged", "boundaries": [], "known_ranges": [], "acoustic": [], "edges": []}
    for i, row in enumerate(rows):
        labels["reviews"].append({**row, "case_id": str(i)})
        edge = row["decision"]
        if edge == "acoustic":
            labels["acoustic"].append({**_span(row["start"], row["end"], row["slot"]), "domain": "singing"})
        elif edge in {"start", "end"}:
            labels["edges"].append({"time": row[edge], "slot": row["slot"], "edge": edge})
        elif edge == "overlap":
            labels["boundaries"].append({"time": row["time"], "slot": row["slot"], "decision": edge})
    return {"annotations": labels, "known_ranges": [{"start": 0., "end": 20.}]}


def test_no_blind_endpoints_are_a_noop_even_for_regular_reviews():
    regular = _row(1., 2.)
    del regular["blind_window"]
    record = _record(regular, _row(3., 4., decision="ignore"), _row(5., 6., decision="overlap"))
    result, stats = resolve_blind(record, [])
    assert result is record
    assert stats == {"reviewed": 0, "resolved": 0, "remapped": 0, "unresolved": 0}


def test_unique_frozen_voice_maps_whole_and_single_edges_only_preserving_human_times():
    record = _record(_row(1., 2.), _row(3., 10., decision="start"), _row(0., 4., decision="end"),
                     _row(11., 13., window=1))
    baseline = [_span(1.05, 1.4, 2), _span(1.5, 1.97, 2), _span(3.06, 3.91, 2), _span(6., 8., 1), _span(10., 14.)]
    before = deepcopy((record, baseline))
    result, stats = resolve_blind(record, baseline)
    assert (record, baseline) == before
    assert stats == {"reviewed": 4, "resolved": 4, "remapped": 3, "unresolved": 0}
    labels = result["annotations"]
    assert labels["reviews"] == record["annotations"]["reviews"]
    assert labels["revision"] == "unchanged"
    assert labels["acoustic"] == [{**_span(1., 2., 2), "domain": "singing"},
                                   {**_span(11., 13.), "domain": "singing"}]
    assert labels["edges"] == [{"time": 3., "edge": "start", "slot": 2}, {"time": 4., "edge": "end", "slot": 2}]
    assert resolve_blind(record, baseline[::-1]) == (result, stats)


@pytest.mark.parametrize("baseline", [
    [], [_span(0., 1.), _span(2., 3.)], [_span(1., 2., 2), _span(1.95, 2.1, 1)],
    [_span(1., 1.5), _span(1.5, 2., 1)], [_span(1.9, 2.)], [{**_span(1., 2.), "confidence": .2}],
])
def test_silence_weak_support_or_multiple_voices_cannot_turn_into_known_negatives(baseline):
    record = _record(_row(1., 2.))
    record["annotations"]["known_ranges"] = [{"start": 0., "end": 3.}, {"start": 4., "end": 5.}]
    result, stats = resolve_blind(record, baseline)
    assert stats == {"reviewed": 1, "resolved": 0, "remapped": 0, "unresolved": 1}
    assert result["annotations"]["acoustic"] == []
    assert result["annotations"]["known_ranges"] == [{"start": 4., "end": 5.}]
    assert len(record["annotations"]["known_ranges"]) == 2
    assert result["known_ranges"] == record["known_ranges"]


def test_endpoint_uses_only_vocal_side_and_rejects_competing_talk_or_human_overlap():
    record = _record(_row(1., 4., decision="start"), _row(0., 3., decision="end"), _row(5., 6.),
                     _row(5.3, 5.7, decision="overlap"))
    record["annotations"]["known_ranges"] = [{"start": 2., "end": 3.}]
    baseline = [_span(.2, 1., 2), _span(2., 3.1, 2), _span(2.93, 3., 1), _span(5., 6., 2)]
    result, stats = resolve_blind(record, baseline)
    assert stats == {"reviewed": 3, "resolved": 0, "remapped": 0, "unresolved": 3}
    assert result["annotations"]["edges"] == result["annotations"]["acoustic"] == []
    assert result["annotations"]["known_ranges"] == []
    assert result["annotations"]["boundaries"] == record["annotations"]["boundaries"]


@pytest.mark.parametrize("local, frozen", [(0, 1), (1, 2)])
def test_mapping_must_be_unambiguous_in_both_directions_within_each_blind_window(local, frozen):
    record = _record(_row(1., 2.), _row(3., 4., local), _row(11., 12., window=1))
    result, stats = resolve_blind(record, [_span(1., 2., 2), _span(3., 4., frozen), _span(11., 12., 2)])
    assert stats == {"reviewed": 3, "resolved": 1, "remapped": 1, "unresolved": 2}
    assert result["annotations"]["acoustic"] == [{**_span(11., 12., 2), "domain": "singing"}]


def test_conflicting_manual_labels_are_preserved_and_overlapping_blind_labels_are_withheld():
    record = _record(_row(1., 2.), _row(3., 4., decision="end"), _row(9., 11.), _row(10., 12., 1, window=1))
    fixed = {**_span(1.3, 2., 2), "domain": "speech"}
    edge = {"time": 4., "edge": "end", "slot": 2}
    record["annotations"]["acoustic"].append(fixed)
    record["annotations"]["edges"].append(edge)
    result, stats = resolve_blind(record, [_span(1., 2., 2), _span(3., 4., 2), _span(9., 12., 2)])
    assert stats == {"reviewed": 4, "resolved": 0, "remapped": 0, "unresolved": 4}
    assert result["annotations"]["acoustic"] == [fixed]
    assert result["annotations"]["edges"] == [edge]


def test_unresolved_ranges_drop_ambiguous_endpoint_at_checked_start_and_merge_for_weak_masking():
    record = _record(_row(0., 2., decision="end"), _row(1., 3., decision="end"), _row(5., 6.))
    record["annotations"]["known_ranges"] = [{"start": 3., "end": 4.}, {"start": 7., "end": 8.}]
    labels = resolve_blind(record, [])[0]["annotations"]
    assert labels["unresolved_blind_ranges"] == [{"start": 0., "end": 3.}, {"start": 5., "end": 6.}]
    assert labels["known_ranges"] == [{"start": 7., "end": 8.}]
    assert "unresolved_blind_ranges" not in record["annotations"]


def test_cross_window_duplicate_endpoints_cannot_count_twice_or_map_to_one_channel():
    record = _record(_row(9., 10., decision="end"), _row(9.5, 10.003, slot=1, decision="end", window=1))
    result, stats = resolve_blind(record, [_span(9., 10., 2)])
    assert stats == {"reviewed": 2, "resolved": 0, "remapped": 0, "unresolved": 2}
    assert result["annotations"]["edges"] == []


def test_repeated_different_manual_times_on_a_single_voice_are_not_synthetic_negatives():
    record = _record(_row(1., 1.5, decision="start"), _row(1.7, 2., decision="end"))
    result, stats = resolve_blind(record, [_span(1., 2., 2)])
    assert stats["resolved"] == 2
    assert "unresolved_blind_ranges" not in result["annotations"]
    assert result["annotations"]["acoustic"] == []
    assert len(result["annotations"]["edges"]) == 2


def test_a_fixed_edge_inside_a_blind_span_takes_precedence_without_losing_its_voice():
    record = _record(_row(1., 2.))
    fixed = {"time": 1.65, "edge": "end", "slot": 1}
    record["annotations"]["edges"].append(fixed)
    result, stats = resolve_blind(record, [_span(1., 2., 2)])
    assert stats["unresolved"] == 1
    assert result["annotations"]["acoustic"] == []
    assert result["annotations"]["edges"] == [fixed]


def test_reject_stale_snapshot_instead_of_inventing_a_missing_label_from_reviews():
    record = _record(_row(1., 2.))
    record["annotations"]["acoustic"] = []
    with pytest.raises(ValueError, match="original annotation snapshot"):
        resolve_blind(record, [_span(1., 2., 2)])
