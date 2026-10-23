import copy
import hashlib
import json

import numpy as np
import pytest

from koumori.ml.dataset import TimingDataset
from koumori.ml.frontend import make_frontend
from koumori.ml.replay import replay_sampling


def setup_replay(tmp_path):
    recordings = []
    for split in ("train", "validation", "test"):
        recordings.append({"id": split, "split": split, "source_group_id": split, "frame_count": 4096,
                           "domain": "speech", "known_ranges": [{"start": 0, "end": 40.96}],
                           "segments": [{"id": "sentence", "start": 9, "end": 13, "slot": 0,
                                         "label_quality": "checked_gold", "domain": "speech"}]})
    dataset = TimingDataset(recordings, make_frontend(), 3, "train")
    dataset.weights = [1.0, 2.0, 3.0, 4.0]
    manifest = {"schema_version": 1, "corpus_sha256": "corpus-sha", "purpose": "reviewed_training_feedback",
                "segments": [{"recording_id": "train", "segment_id": "sentence"}]}
    path = tmp_path / "replay.json"
    path.write_text(json.dumps(manifest))
    return recordings, dataset, manifest, path


def test_replay_mixes_only_supervised_training_windows_and_preserves_background_mass(tmp_path):
    records, dataset, _, path = setup_replay(tmp_path)
    weights, identity = replay_sampling(dataset, records, path, "corpus-sha", 0.2)
    assert weights == pytest.approx([0.18, 0.26, 0.24, 0.32])
    assert sum(weights) == pytest.approx(1)
    assert dataset.weights == [1, 2, 3, 4]
    assert identity["selected_windows"] == [{"recording_id": "train", "begin_frame": 0},
                                             {"recording_id": "train", "begin_frame": 1024}]
    assert identity["manifest_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert identity["replay_fraction"] == 0.2


@pytest.mark.parametrize("split", ["validation", "test", "missing"])
def test_held_out_or_missing_recordings_cannot_be_replayed(tmp_path, split):
    records, dataset, manifest, path = setup_replay(tmp_path)
    manifest["segments"][0]["recording_id"] = split
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="training"):
        replay_sampling(dataset, records, path, "corpus-sha", 0.2)


@pytest.mark.parametrize("change", ["missing_segment", "unchecked", "unknown_coverage", "shared_group", "duplicate"])
def test_feedback_requires_existing_reviewed_gold_and_exclusive_source_group(tmp_path, change):
    records, dataset, manifest, path = setup_replay(tmp_path)
    if change == "missing_segment":
        manifest["segments"][0]["segment_id"] = "missing"
    elif change == "unchecked":
        records[0]["segments"][0]["label_quality"] = "silver"
    elif change == "unknown_coverage":
        records[0]["known_ranges"] = [{"start": 0, "end": 10}]
    elif change == "shared_group":
        records[1]["source_group_id"] = "train"
    else:
        manifest["segments"].append(copy.deepcopy(manifest["segments"][0]))
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        replay_sampling(dataset, records, path, "corpus-sha", 0.2)


@pytest.mark.parametrize("fraction", [-1, 0, 1, float("nan"), float("inf")])
def test_invalid_replay_mass_is_rejected(tmp_path, fraction):
    records, dataset, _, path = setup_replay(tmp_path)
    with pytest.raises(ValueError, match="fraction"):
        replay_sampling(dataset, records, path, "corpus-sha", fraction)


def test_feedback_corpus_identity_and_payload_are_bound_to_the_run(tmp_path):
    records, dataset, manifest, path = setup_replay(tmp_path)
    with pytest.raises(ValueError, match="corpus"):
        replay_sampling(dataset, records, path, "other-corpus", 0.2)
    manifest["segments"] = []
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="segments"):
        replay_sampling(dataset, records, path, "corpus-sha", 0.2)
    assert np.isfinite(dataset.weights).all()


def test_no_manifest_preserves_the_original_sampler_and_rejects_implicit_replay(tmp_path):
    records, dataset, _, _ = setup_replay(tmp_path)
    assert replay_sampling(dataset, records, None, "corpus-sha", 0) == (dataset.weights, None)
    with pytest.raises(ValueError, match="manifest"):
        replay_sampling(dataset, records, None, "corpus-sha", 0.1)
