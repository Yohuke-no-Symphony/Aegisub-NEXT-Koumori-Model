from collections import Counter

import pytest

from koumori.ml.boundary_review import control_cases, representative_cases


def _record(key, group):
    return {"id": key, "source_group_id": group, "split": "train", "media_sha256": "a" * 64, "audio_sha256": "b" * 64,
            "known_ranges": [{"start": 0., "end": 6.}], "domain": "singing",
            "segments": [{"start": 1., "end": 2., "slot": 0, "domain": "singing"}]}


def _case(record, kind, i, domain="singing", duration=1.5):
    return {"id": f"{record['id']}.{kind}.{i}", "recording_id": record["id"], "domain": domain, "kind": kind,
            "slot": 1, "start": i, "time": i + .5, "end": i + duration}


def test_control_cases_are_isolated_matches_on_the_predicted_voice_only():
    rec = _record("a", "group")
    predicted = [{"start": .98, "end": 2.01, "slot": 2}]
    result, = control_cases(rec, predicted)
    assert result["kind"] == "control" and result["slot"] == 2 and result["domain"] == "singing"
    assert result["suggested_start"] == .98 and result["suggested_end"] == 2.01
    assert control_cases(rec, [*predicted, {"start": 1.15, "end": 1.98, "slot": 1}]) == []
    assert control_cases(rec, [{"start": .7, "end": 2., "slot": 1}]) == []
    with pytest.raises(ValueError):
        control_cases({**rec, "split": "validation"}, predicted)


def test_sampling_rotates_source_groups_and_six_reasons_and_uses_24_speech_controls():
    records = [_record("a", "g1"), _record("b", "g1"), _record("c", "g2"), _record("d", "g3")]
    kinds = ("weak", "late_end", "merge", "split", "early_start", "control")
    cases = [_case(r, kind, i * 10 + k) for r in records for i in range(8) for k, kind in enumerate(kinds)]
    for i in range(12):
        cases.extend([_case(records[0], "control", 100 + i, "speech"),
                      _case(records[1], "control", 120 + i, "speech", .45),
                      _case(records[2], "overlap", 140 + i, "speech")])
    cases.append(_case(records[3], "range_uncertain", 250, "speech"))
    selected = representative_cases(records, cases)
    assert selected == representative_cases(records, list(reversed(cases)))
    chosen = [c for c in selected if c["representative"]]
    assert len(chosen) == 96
    assert [c["representative_rank"] for c in chosen] == list(range(1, 97))
    assert sorted(Counter(c["selection_reason"] for c in chosen[:72]).values()) == [12] * 6
    groups = {r["id"]: r["source_group_id"] for r in records}
    assert sorted(Counter(groups[c["recording_id"]] for c in chosen[:72]).values()) == [24, 24, 24]
    assert sorted(Counter(c["selection_reason"] for c in chosen[72:]).values()) == [8] * 3
    assert not any(c["kind"] == "range_uncertain" for c in chosen)
    assert not any(c["kind"] == "control" and not c["representative"] for c in selected)


def test_shortages_are_balanced_across_other_kinds_and_no_case_is_repeated():
    records = [_record("a", "g1"), _record("b", "g2"), _record("c", "g3")]
    cases = [_case(record, "split", i) for record in records for i in range(28)]
    cases.extend(_case(records[0], "split", i) for i in range(10))
    selected = representative_cases(records, cases)
    chosen = [c for c in selected if c["representative"]]
    assert len(chosen) == len({c["id"] for c in chosen}) == 72
    assert sorted(Counter(c["recording_id"] for c in chosen).values()) == [24] * 3
    assert len(selected) == 84
    with pytest.raises(ValueError):
        representative_cases([{**records[0], "split": "test"}], cases)
