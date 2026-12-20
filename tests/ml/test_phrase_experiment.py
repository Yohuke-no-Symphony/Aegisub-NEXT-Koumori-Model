import json
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml import phrase_experiment as experiment
from koumori.ml.decoder import make_decoder


def _example(key, split="train", divided=True):
    times = [(.2, 1.2), (1.54, 3.1)] if divided else [(.2, 3.1)]
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[20:310, 1, 0] = .94
    values[20, 1, 1] = values[310, 1, 2] = .9
    if divided:
        values[120:154, 1, 0] = .36
    else:
        values[120, 1, 2] = values[154, 1, 1] = .82
    return ({"id": key, "split": split, "duration_seconds": 4, "source_group_id": key,
             "media_sha256": "a" * 64, "annotations": {"revision": "b" * 64},
             "known_ranges": [{"start": 0., "end": 4.}], "domain": "speech",
             "segments": [{"start": a, "end": b, "slot": 0, "label_quality": "checked_gold", "domain": "speech"}
                          for a, b in times]}, values)


def _inputs(root):
    dev = [_example("dev", "validation")[0]]
    return SimpleNamespace(root=root, directory=root / "report", version="example", identity={"baseline": "frozen"},
                           train=[_example("train1")[0], _example("train2", divided=False)[0]],
                           dev=dev, regression=[*dev, _example("history", "validation")[0]],
                           decoder=make_decoder(), device="cpu")


def _outputs(pool):
    return [(row, _example(row["id"], divided=len(row["segments"]) > 1)[1]) for row in pool]


def test_no_change_is_a_rejected_real_onnx_trial_without_any_checkpoint(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    visited = []

    def infer(_, pool):
        visited.append([r["id"] for r in pool])
        return _outputs(pool)

    monkeypatch.setattr(experiment, "infer", infer)
    monkeypatch.setattr(experiment, "_check_snapshot", lambda *_: None)
    def replay():
        assert visited[-1] == ["history"]
        yield "recording-a", 4., _example("comparison")[1]

    result = experiment.run_experiment(inputs, epochs=1, replay=replay)
    assert not result["installed"] and result["status"] == "parent_retained"
    assert visited == [["train1", "train2"], ["dev"], ["history"]]
    report = json.loads((inputs.directory / result["trial"] / "report.json").read_bytes())
    assert len({step["training"]["seed"] for step in report["trials"]}) == 3
    assert all(step["onnx"]["max_absolute_error"] < 1e-5 for step in report["trials"])
    assert report["feedback"] is None and not report["independent_test_verified"]
    assert report["regression"]["baseline"]["editorial"]["all"]["reference_count"] == 4
    assert report["proposal_diagnostics"]["editorial"]["dev"]["upper_bound_250ms"] == 2
    assert report["proposal_diagnostics"]["acoustic"] is None
    replayed = json.loads((inputs.directory / result["trial"] / "replay.json").read_bytes())
    assert replayed["recording-a"]["candidate"] == replayed["recording-a"]["baseline"]
    assert replayed["recording-a"]["changes"] == []
    assert not list(tmp_path.rglob("*.onnx")) and not list(tmp_path.rglob("*.pt"))


def test_training_rejects_mixed_versions_and_does_not_leave_partial_files(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    monkeypatch.setattr(experiment, "infer", lambda _, pool: _outputs(pool))

    def changed(*_):
        raise ValueError("annotations changed")

    monkeypatch.setattr(experiment, "_check_snapshot", changed)
    with pytest.raises(ValueError, match="annotations changed"):
        experiment.run_experiment(inputs, epochs=1)
    assert not inputs.directory.exists() or not list(inputs.directory.iterdir())


def test_feedback_inputs_are_a_pair_and_training_requires_positive_epochs(tmp_path):
    inputs = _inputs(tmp_path)
    with pytest.raises(ValueError, match="feedback"):
        experiment.run_experiment(inputs, feedback_manifest=tmp_path)
    with pytest.raises(ValueError, match="epochs"):
        experiment.run_experiment(inputs, epochs=0)
    assert not inputs.directory.exists()


def test_candidate_must_replicate_and_pass_reviewed_feedback_and_regression():
    passes = {"eligible": True}
    fails = {"eligible": False}
    trials = [{"comparison": passes}] * 3
    feedback = {"candidate": {"passed": True}}
    assert experiment.accepted(trials, passes, feedback)
    assert not experiment.accepted(trials[:2], passes, feedback)
    assert not experiment.accepted(trials[:2] + [{"comparison": fails}], passes, feedback)
    assert not experiment.accepted(trials, fails, feedback)
    assert not experiment.accepted(trials, passes, None)
    assert not experiment.accepted(trials, passes, {"candidate": {"passed": False}})


def test_local_feedback_configuration_requires_managed_paths_and_allows_explicit_pair(tmp_path):
    root = tmp_path / "project"
    configuration = root / "data/phrase-feedback.json"
    configuration.parent.mkdir(parents=True)
    assert experiment._feedback_paths(root, None, None) is None
    paths = []
    for version in ("old", "new"):
        context = root / "artifacts/context" / version
        context.mkdir(parents=True)
        (context / "corpus.json").write_text("{}")
        notes = root / "data" / f"{version}.json"
        notes.write_text("{}")
        paths.append((context, notes))
    config = {"schema_version": 1, "previous_context": "artifacts/context/old", "feedback_manifest": "data/old.json"}
    configuration.write_text(json.dumps(config))
    assert experiment._feedback_paths(root, None, None) == paths[0]
    assert experiment._feedback_paths(root, *paths[1]) == paths[1]
    for bad in ("../project/data/old.json", str(paths[0][1]), "data/missing.json"):
        configuration.write_text(json.dumps({**config, "feedback_manifest": bad}))
        with pytest.raises(ValueError):
            experiment._feedback_paths(root, None, None)


def test_final_recheck_catches_user_change_to_annotations_or_frozen_inputs(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path)
    revisions = {r["id"]: r["annotations"]["revision"] for r in inputs.train + inputs.regression}
    monkeypatch.setattr(experiment, "load_inputs", lambda *_: inputs)
    monkeypatch.setattr(experiment, "load_annotations", lambda root, row: row["annotations"])
    experiment._check_snapshot(inputs, revisions)
    with pytest.raises(ValueError, match="annotations changed"):
        experiment._check_snapshot(inputs, {**revisions, "history": "a" * 64})
    monkeypatch.setattr(experiment, "load_inputs", lambda *_: SimpleNamespace(identity={"baseline": "other"}))
    with pytest.raises(ValueError, match="inputs changed"):
        experiment._check_snapshot(inputs, revisions)
