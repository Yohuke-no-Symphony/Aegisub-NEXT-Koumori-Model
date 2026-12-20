import pytest

from koumori.ml.boundary_stability import consensus


def span(a, b, slot=0):
    return {"start": a, "end": b, "slot": slot, "lane": slot, "confidence": .9}


def test_majority_votes_on_complete_edits_and_preserves_simultaneous_voices():
    original = [span(0, 3), span(.1, 1, 1), span(4, 8)]
    one = [span(0, 1.2), original[1], span(1.7, 3), span(4, 5), span(6, 8)]
    two = [*one[:3], span(4, 5.2), span(6.2, 8)]
    three = [original[0], original[1], span(4, 7.8)]
    major, unanimous, stats = consensus(original, [one, two, three])
    assert major == [*one[:3], original[2]]
    assert unanimous == original
    assert stats == {"unanimous_edit": 0, "majority_edit": 1, "majority_keep": 0, "conflict": 1}


def test_join_keeps_both_originals_if_only_one_seed_agrees():
    original = [span(.1, .9), span(.97, 3)]
    joined = [span(.1, 3)]
    major, unanimous, stats = consensus(original, [joined, original, original])
    assert unanimous == major == original and stats["majority_keep"] == 1
    major, unanimous, stats = consensus(original, [joined, joined, joined])
    assert unanimous == major == joined and stats["unanimous_edit"] == 1
    with pytest.raises(ValueError):
        consensus(original, [joined, joined])
    with pytest.raises(ValueError):
        consensus(original, [joined, [], joined])
