import hashlib
import json

import pytest

from koumori.data.splits import merge_ranges, source_groups, split_groups, training_sources, verify_training_sources


def test_training_only_sources_include_every_version_of_the_group_without_consuming_holdouts(tmp_path):
    recordings = [{"id": str(i), "source_group_id": str(i // 2), "known_ranges": [{"start": 0, "end": 1}],
                   "media_sha256": hashlib.sha256(str(i).encode()).hexdigest()} for i in range(12)]
    selected = [recordings[i]["media_sha256"] for i in (0, 3, 7)]
    (tmp_path / "data").mkdir()
    (tmp_path / "data/training-sources.json").write_text(json.dumps({"schema_version": 1, "media_sha256": selected}))
    pins = training_sources(tmp_path)
    assert pins == set(selected)
    ratios = {"train": .8, "validation": .1, "test": .1}
    assignments = split_groups(recordings, [], ratios, 1, train_only=pins)
    for row in recordings:
        row["split"] = assignments[row["source_group_id"]]
    verify_training_sources(recordings, pins)
    assert all(assignments[key] == "train" for key in ("0", "1", "3"))
    assert set(assignments.values()) == {"train", "validation", "test"}
    recordings[1]["split"] = "test"
    with pytest.raises(ValueError, match="training-only"):
        verify_training_sources(recordings, pins)
    with pytest.raises(ValueError, match="Missing training-only"):
        split_groups(recordings, [], ratios, 1, train_only={"f" * 64})
    with pytest.raises(ValueError, match="holdout"):
        split_groups(recordings, [], ratios, 1, train_only={r["media_sha256"] for r in recordings})


def test_same_project_versions_and_detected_cross_project_clips_share_group():
    media = [{"id": "raw", "project": "a"}, {"id": "rendered", "project": "a"}, {"id": "clip", "project": "b"}, {"id": "other", "project": "c"}]
    groups = source_groups(media, [{"left_recording_id": "raw", "right_recording_id": "clip"}], [])
    assert groups["raw"] == groups["rendered"] == groups["clip"]
    assert groups["other"] != groups["raw"]


def test_split_is_deterministic_and_keeps_both_domains_in_held_out_sets():
    recordings = [{"id": str(index), "source_group_id": str(index // 2), "known_ranges": [{"start": 0, "end": 300 + index * 15}]} for index in range(20)]
    segments = [{"recording_id": str(index), "domain": "singing" if index < 8 else "speech", "start": 0, "end": 2} for index in range(20)]
    ratios = {"train": .8, "validation": .1, "test": .1}
    first = split_groups(recordings, segments, ratios, 20261023)
    second = split_groups(list(reversed(recordings)), list(reversed(segments)), ratios, 20261023)
    assert first == second
    assert {first[str(index)] for index in range(4)} == {"train", "validation", "test"}


def test_three_source_groups_produce_three_nonempty_splits():
    recordings = [{"id": str(index), "source_group_id": str(index), "known_ranges": [{"start": 0, "end": 1}]} for index in range(3)]
    result = split_groups(recordings, [], {"train": .8, "validation": .1, "test": .1}, 1)
    assert set(result.values()) == {"train", "validation", "test"}


def test_known_ranges_merge_without_filling_unchecked_holes():
    assert merge_ranges([{"start": 0, "end": 5}, {"start": 4, "end": 6}, {"start": 10, "end": 20}]) == [{"start": 0, "end": 6}, {"start": 10, "end": 20}]


def test_multitarget_split_keeps_large_singing_sources_for_training_and_diverse_holdouts():
    durations = [7159, 6630, 3546, 1577] + [300] * 20
    singing_counts = [706, 967, 364, 220]
    recordings = [{"id": str(index), "source_group_id": str(index), "known_ranges": [{"start": 0, "end": duration}]}
                  for index, duration in enumerate(durations)]
    segments = [{"recording_id": str(index), "domain": "speech", "start": 0, "end": 2}
                for index in range(len(durations)) for _ in range(100)]
    segments.extend({"recording_id": str(index), "domain": "singing", "start": 0, "end": 3.5}
                    for index, count in enumerate(singing_counts) for _ in range(count))
    result = split_groups(recordings, segments, {"train": .8, "validation": .1, "test": .1}, 20261023,
                          minimum_holdout_groups=5, minimum_train_singing_fraction=.6)
    assert result["0"] == result["1"] == "train"
    for split in ("validation", "test"):
        assert sum(value == split for value in result.values()) >= 5
        assert {segment["domain"] for segment in segments if result[segment["recording_id"]] == split} == {"speech", "singing"}
    training_singing = sum(count for index, count in enumerate(singing_counts) if result[str(index)] == "train")
    assert training_singing >= .6 * sum(singing_counts)
