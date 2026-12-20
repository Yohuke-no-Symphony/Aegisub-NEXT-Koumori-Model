from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml.boundary_preferences import prepare_preferences
from koumori.ml.boundary_ranking import Option


def example():
    row = {"id": "a", "split": "train", "source_group_id": "aa", "known_ranges": [{"start": .0, "end": 5.}],
           "segments": [{"start": .3, "end": 2., "label_quality": "checked_gold"},
                        {"start": 2.4, "end": 4.7, "label_quality": "checked_gold"}]}
    options = [Option(0, 0, "split", 30, 470, 200, 240), Option(0, 0, "split", 30, 470, 80, 120),
               Option(0, 0, "end", 30, 470, 470, 436), Option(0, 0, "start", 30, 470, 56, 30)]
    return row, SimpleNamespace(options=options, features=np.eye(4, dtype=np.float32))


def test_editorial_can_teach_a_break_but_never_the_exact_endpoint():
    row, table = example()
    data = prepare_preferences([(row, table)])
    assert data.labels.tolist() == [1, 0]
    assert data.summary["weak_only"] and data.summary["pairs"] == 1
    assert data.summary["sources"] == {"editorial": 2}
    assert data.summary["positive"] == {"split": 1}


def test_ai_teaches_a_weak_endpoint_preference_without_fabricating_other_side_or_silence():
    row, table = example()
    row["known_ranges"] = []
    observed = {"a": {"start": [], "end": [4.33], "phrases": []}}
    data = prepare_preferences([(row, table)], listening=observed)
    assert data.summary["weak_only"]
    assert data.labels.tolist() == [1]
    assert data.summary["positive"] == {"end": 1}
    row["annotations"] = {"edges": [{"time": 4.7, "slot": 0, "edge": "end"}]}
    data = prepare_preferences([(row, table)], listening=observed)
    assert data.labels.tolist() == [0] and not data.summary["weak_only"]
    assert data.summary["sources"] == {"human": 1}
    row["annotations"]["edges"][0]["slot"] = 1
    with pytest.raises(ValueError, match="preferences"):
        prepare_preferences([(row, table)], listening=observed)


def test_paired_release_and_attack_support_a_split_even_without_editorial_labels():
    row, table = example()
    row["segments"] = []
    observed = {"a": {"end": [2.05], "start": [2.43], "phrases": []}}
    data = prepare_preferences([(row, table)], listening=observed)
    assert data.summary["positive"] == {"split": 1}
    assert data.summary["sources"] == {"listening": 1}
    row["annotations"] = {"unresolved_blind_ranges": [{"start": 0., "end": 5.}]}
    with pytest.raises(ValueError, match="preferences"):
        prepare_preferences([(row, table)], listening=observed)


def test_continuous_phrase_prefers_join_and_rejects_split():
    row, table = example()
    table.options[1] = Option(0, 0, "join", 30, 470, 200, 215)
    row["annotations"] = {"acoustic": [{"start": .3, "end": 4.7, "slot": 0}]}
    data = prepare_preferences([(row, table)])
    assert data.summary["positive"] == {"join": 1}
    assert data.labels.tolist() == [0, 1, 0, 0]


def test_test_dev_unknown_duplicate_and_overlapping_labels_are_never_training_data():
    row, table = example()
    for role in ("validation", "test"):
        with pytest.raises(ValueError):
            prepare_preferences([(dict(row, split=role), table)])
    with pytest.raises(ValueError):
        prepare_preferences([(row, table), (row, table)])
    with pytest.raises(ValueError):
        prepare_preferences([(row, table)], listening={"dev": {}})
    row["segments"][0]["end"] = 3.4
    with pytest.raises(ValueError, match="preferences"):
        prepare_preferences([(row, table)])
