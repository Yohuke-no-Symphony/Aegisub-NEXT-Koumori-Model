"""AI listening trials are deliberately isolated from human labels and model selection."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from koumori.ml.boundary_listening import agreement, listening_scores, listening_sets


def _window():
    return {"recording_id": "train", "audio_sha256": "a" * 64, "split": "train",
            "origin": 3.2, "duration": 8., "readings": [[[.52, 2.4], [3.4, 6.27]], [[.54, 2.46], [3.82, 6.28]]]}


def _inputs():
    train = {"id": "train", "audio_sha256": "a" * 64, "duration_seconds": 18., "split": "train",
             "source_group_id": "first"}
    return SimpleNamespace(train=[train], dev=[dict(train, id="dev", split="validation", source_group_id="second",
                                                    audio_sha256="b" * 64)], version="trial1")


def _payload():
    return {"schema_version": 1, "version": "trial1", "kind": "ai_listening", "windows": [_window()]}


def test_agreement_preserves_independent_one_sided_edges_and_does_not_invent_complete_pairs():
    original = _window()
    check = deepcopy(original)
    result = agreement(original)
    assert original == check
    assert result["start"] == [3.73]
    assert result["end"] == [5.63, 9.475]
    assert result["phrases"] == [{"start": 3.73, "end": 5.63}]
    # Both sides have agreement, but each side came from a different phrase in the second pass.
    original["readings"] = [[[1.1, 5.1]], [[1.1, 2.9], [3.4, 5.1]]]
    result = agreement(original)
    assert result["phrases"] == [] and result["end"] == [8.3]
    assert result["start"] == [4.3]


def test_clipped_and_competing_edges_are_not_matched_and_disagreement_is_not_silence():
    win = _window()
    win["readings"] = [[[0, .8], [1.01, 2.], [1.12, None], [4.1, 8.]],
                       [[None, .81], [1.06, 2.], [4.4, 8.]]]
    result = agreement(win)
    assert result["start"] == [] and result["end"] == [4.005, 5.2]
    assert not result["phrases"]


@pytest.mark.parametrize("changes", [
    {"recording_id": "history"}, {"recording_id": "dev"}, {"split": "test"},
    {"recording_id": []}, {"split": {}},
    {"audio_sha256": "c" * 64}, {"duration": 99.}, {"origin": -1.},
    {"readings": [[]]}, {"readings": [[[1., 9.]], []]}, {"readings": [[[False, 1.]], []]},
    {"readings": [[[None, None]], []]}, {"readings": [[[2., 1.]], []]}, {"origin": float("nan")},
])
def test_untrusted_or_changed_listening_windows_are_rejected(changes):
    body = _payload()
    body["windows"][0].update(changes)
    with pytest.raises(ValueError):
        listening_sets(_inputs(), body)


def test_roles_are_separate_and_repeated_context_cannot_multiply_the_same_evidence():
    body = _payload()
    body["windows"].append(dict(_window(), recording_id="dev", split="validation", audio_sha256="b" * 64))
    body["windows"].append(dict(_window(), duration=7., origin=3.21))
    inputs = _inputs()
    sets = listening_sets(inputs, body)
    assert set(sets["train"]) == {"train"} and set(sets["validation"]) == {"dev"}
    assert len(sets["train"]["train"]["start"]) == 1
    assert len(sets["train"]["train"]["phrases"]) == 1
    assert listening_scores(sets["validation"], {"dev": {"A0": [{"start": 3.75, "end": 5.69}]}})["A0"] == {
        "phrases": 1, "matches_250ms": 1, "starts": 1, "ends": 2,
        "start_100ms": 1, "end_100ms": 1, "start_250ms": 1, "end_250ms": 1}
    inputs.dev[0]["source_group_id"] = "first"
    with pytest.raises(ValueError):
        listening_sets(inputs, body)


def test_withheld_training_example_is_auditable_but_cannot_be_used_or_suppress_validation():
    payload = _payload()
    payload["windows"][0]["exclude_training"] = True
    assert not listening_sets(_inputs(), payload)["train"]
    payload["windows"][0].update(recording_id="dev", split="validation", audio_sha256="b" * 64)
    with pytest.raises(ValueError):
        listening_sets(_inputs(), payload)


def test_tail_diagnosis_is_conditional_on_a_unique_onset_and_never_borrows_another_end():
    from koumori.ml.boundary_listening import listening_tails

    gold = {"dev": {"start": [1., 3., 6., 9., 12., 15., 15.3],
                    "phrases": [{"start": s, "end": s + 1.} for s in (1., 3., 6., 9., 12., 15.)]}}
    predictions = {"dev": {"A0": [{"start": a, "end": b} for a, b in
                                    [(1.2, 3.8), (1.6, 2.), (3., 3.6), (6.25, 7.25), (9., 10.),
                                     (9.1, 10.5), (15.1, 16.)]]}}
    assert listening_tails(gold, predictions)["A0"] == {
        "missing_start": 1, "ambiguous": 2, "on_time": 1, "early": 1, "late": 1, "crossed_onset": 1}
