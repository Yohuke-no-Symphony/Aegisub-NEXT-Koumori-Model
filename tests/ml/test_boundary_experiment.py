"""Protocol and retention tests for an offline comparison on a frozen acoustic grid."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml import boundary_experiment as experiment
from koumori.ml.boundary_evaluation import assess, choose, inspect_ranges
from koumori.ml.decoder import make_decoder
from koumori.ml.phrase_metrics import score_phrases


def _example(root, key, *, train=False, divided=True):
    path = root / (key + ".npy")
    np.save(path, np.zeros((400, 82), np.float32), allow_pickle=False)
    times = [(.2, 1.2), (1.54, 3.1)] if divided else [(.2, 3.1)]
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[20:310, 1, 0] = .94
    values[20, 1, 1] = values[310, 1, 2] = .9
    if divided:
        values[120:154, 1, 0] = .36
    else:
        values[120, 1, 2] = values[154, 1, 1] = .82
    return ({"id": key, "split": "train" if train else "validation", "duration_seconds": 4,
             "source_group_id": key, "frame_count": len(values), "features_path": str(path),
             "media_sha256": "a" * 64, "annotations": {"revision": "b" * 64},
             "known_ranges": [{"start": 0., "end": 4.}], "domain": "speech",
             "segments": [{"start": a, "end": b, "slot": 1, "label_quality": "checked_gold", "domain": "speech"}
                          for a, b in times]}, values)


def test_partial_review_audit_retains_real_endpoints_without_using_unknown_silence(tmp_path):
    record, _ = _example(tmp_path, "audio", divided=False)
    record["known_ranges"] = [{"start": .2, "end": 3.1}]
    row = inspect_ranges(record, [{"start": .18, "end": 3.11, "slot": 0}])
    assert row["contained-v1"]["missing"] == 1
    assert row["reviewed-overlap-v2"]["missing"] == 0
    assert row["reviewed-overlap-v2"]["matches_250ms"] == 1


def test_improvement_requires_acoustic_evidence_and_preserves_editorial_gates(tmp_path):
    record, _ = _example(tmp_path, "audio", divided=False)
    gold = record["segments"]
    shifted = [{**gold[0], "end": 2.8}]
    before, after = [score_phrases([(record, s)]) for s in (shifted, gold)]
    assert not assess(before, after)["eligible"]
    record["annotations"]["edges"] = [{"time": 3.1, "slot": 1, "edge": "end"}]
    before, after = [score_phrases([(record, s)]) for s in (shifted, gold)]
    assert assess(before, after)["eligible"]
    assert not assess(before, before)["eligible"]
    worse = deepcopy(after)
    worse["editorial"]["all"]["edits"] = 20
    assert not assess(before, worse)["eligible"]


def test_all_seeds_and_human_evidence_required_in_fixed_priority_order():
    def row(seed):
        return {"seed": seed, "arms": {k: {"comparison": {"eligible": True}, "weak_only": False,
                                           "parity": True} for k in ("B1", "B2", "B3")}}

    trials = [row(i) for i in (17, 29, 43)]
    assert choose(trials) == "B1"
    trials[1]["arms"]["B1"]["weak_only"] = True
    assert choose(trials) == "B2"
    trials[2]["arms"]["B2"]["parity"] = False
    assert choose(trials) == "B3"
    assert choose(trials[:2]) is None
    trials[0]["arms"]["B3"]["comparison"]["eligible"] = False
    assert choose(trials) is None


def test_improving_an_unrelated_voice_cannot_confirm_the_reviewed_phrase(tmp_path):
    record, _ = _example(tmp_path, "audio", divided=False)
    record["annotations"]["acoustic"] = [dict(record["segments"][0], slot=0)]
    wrong = record["segments"]
    before = score_phrases([(record, [dict(wrong[0], end=3.5)])])
    after = score_phrases([(record, wrong)])
    assert after["editorial"]["all"]["matches_250ms"] == 1
    assert after["acoustic_positive_only"]["matches_250ms"] == 0
    assert not assess(before, after)["eligible"]
    right = score_phrases([(record, record["annotations"]["acoustic"])])
    assert right["acoustic_positive_only"]["matches_250ms"] == 1
    assert assess(before, right)["eligible"]


def _inputs(root, monkeypatch):
    pairs = [_example(root, "first", train=True), _example(root, "second", train=True, divided=False),
             _example(root, "dev"), _example(root, "history", divided=False)]
    records = [r for r, _ in pairs]
    scores = {r["id"]: v for r, v in pairs}
    seen = []

    def infer(inputs, pool):
        seen.append([row["id"] for row in pool])
        return [(r, scores[r["id"]]) for r in pool]

    monkeypatch.setattr(experiment, "infer", infer)
    monkeypatch.setattr(experiment, "_check_snapshot", lambda *_: None)
    monkeypatch.setattr(experiment, "load_annotations", lambda _, row: row["annotations"])
    frontend = {"featureCount": 82, "sampleRate": 16000, "hopSamples": 160,
                "normalizationMean": [0.] * 82, "normalizationStd": [1.] * 82}
    return SimpleNamespace(root=root, version="example", identity={"baseline": "frozen"},
                           train=records[:2], dev=records[2:3], regression=records[2:],
                           decoder=make_decoder(), frontend=frontend, device="cpu"), seen


def test_audit_has_no_test_or_historical_access(tmp_path, monkeypatch):
    inputs, seen = _inputs(tmp_path, monkeypatch)
    labels = inputs.dev[0]["annotations"]
    labels["edges"] = [{"edge": "end", "slot": 0, "time": 3.1}]
    labels["reviews"] = [{"case_id": "local", "blind_window": 0, "decision": "end", "slot": 0,
                          "start": .2, "end": 3.1, "time": 1.}]
    result = experiment.audit_boundaries(inputs)
    assert result["training"]["weak_only"]
    assert result["validation"]["usable_end"] == 1
    assert result["blind"]["dev"]["remapped"] == 1
    assert result["acoustic_edges"]["end"]["matches_50ms"] == 1
    assert labels["edges"][0]["slot"] == 0
    assert not any("history" in names for names in seen)
    assert not (tmp_path / "artifacts").exists()


def test_training_replay_recomputes_frozen_predictions_without_rejected_weights(tmp_path, monkeypatch):
    inputs, seen = _inputs(tmp_path, monkeypatch)
    labels = inputs.regression[-1]["annotations"]
    labels["acoustic"] = [{"start": .2, "end": 3.1, "slot": 0}]
    labels["reviews"] = [{"case_id": "test-history", "blind_window": 0, "decision": "acoustic", "slot": 0,
                          "start": .2, "end": 3.1, "time": 1.}]

    def replay():
        assert seen[-1] == ["history"]
        record, values = _example(tmp_path, "external")
        yield "external", 4., values, np.load(record["features_path"])

    result = experiment.train_boundaries(inputs, epochs=1, replay=replay)
    assert result["status"] == "parent_retained" and result["weak_only"]
    directory = tmp_path / "artifacts/experiments/example-boundaries" / result["trial"]
    assert {f.name for f in directory.iterdir()} == {"report.json", "predictions.json", "replay.json"}
    seen.clear()
    verified = experiment.evaluate_boundaries(inputs)
    assert verified["trial"] == result["trial"] and verified["recomputed"]
    assert not seen and set(verified["regression"]) == {"A0", "A1", "B0", "B1", "B2", "B3"}
    with pytest.raises(ValueError, match="trial"):
        experiment.evaluate_boundaries(inputs, trial="../bad")
    inputs.identity["baseline"] = "new"
    with pytest.raises(ValueError, match="changed"):
        experiment.evaluate_boundaries(inputs)
    inputs.identity["baseline"] = "frozen"
    report_file = directory / "report.json"
    report = json.loads(report_file.read_bytes())
    assert report["blind"]["history"]["remapped"] == 1
    assert report["availability"]["history"]["B0"]["editorial"]["reference_count"] == 1
    assert report["availability"]["history"]["B3"]["acoustic"]["reference_count"] == 1
    for tampered in (dict(report, status="validation_candidate", selected="B1"),
                     dict(report, weak_only=False), dict(report, comparisons={})):
        report_file.write_text(json.dumps(tampered))
        with pytest.raises(ValueError, match="changed"):
            experiment.evaluate_boundaries(inputs)
    report_file.write_text(json.dumps(report))
    (directory / "predictions.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        experiment.evaluate_boundaries(inputs)


def test_only_the_selected_primary_model_may_remain(tmp_path):
    from koumori.ml.export import file_hash

    model = tmp_path / "both-17.onnx"
    model.write_bytes(b"frozen model")
    trials = [{"onnx": {"both": {"sha256": file_hash(model)}}}]
    experiment._verify_weights(tmp_path, trials, "B3")
    with pytest.raises(ValueError, match="changed"):
        experiment._verify_weights(tmp_path, trials, None)
    model.write_bytes(b"other model")
    with pytest.raises(ValueError, match="changed"):
        experiment._verify_weights(tmp_path, trials, "B2")
    model.unlink()
    with pytest.raises(ValueError, match="changed"):
        experiment._verify_weights(tmp_path, trials, "B3")


def test_invalid_local_listening_file_fails_before_inference(tmp_path, monkeypatch):
    inputs, seen = _inputs(tmp_path, monkeypatch)
    file = tmp_path / "data/listening/example.json"
    file.parent.mkdir(parents=True)
    file.write_text("null")
    with pytest.raises(ValueError, match="listening"):
        experiment.audit_boundaries(inputs)
    assert not seen


def test_listening_trial_uses_training_only_and_replays_its_archived_snapshot(tmp_path, monkeypatch):
    inputs, _ = _inputs(tmp_path, monkeypatch)
    for row in [*inputs.train, *inputs.regression]:
        row["audio_sha256"] = row["id"].ljust(64, "0")
    file = tmp_path / "data/listening/example.json"
    file.parent.mkdir(parents=True)
    windows = [{"recording_id": r["id"], "audio_sha256": r["audio_sha256"], "origin": 0., "duration": 4.,
                "split": r["split"], "readings": [[[.21, 3.08]], [[.20, 3.11]]]}
               for r in [inputs.train[0], inputs.dev[0]]]
    payload = {"schema_version": 1, "version": "example", "kind": "ai_listening", "windows": windows}
    file.write_text(json.dumps(payload))
    result = experiment.train_boundaries(inputs, epochs=1)
    assert result["status"] == "parent_retained" and result["weak_only"]
    directory = tmp_path / "artifacts/experiments/example-boundaries" / result["trial"]
    report = json.loads((directory / "report.json").read_bytes())
    assert report["training"]["listening_start"] == report["training"]["listening_end"] == 1
    assert not report["training"]["manual_edges"] and "listening_start" not in report["validation"]
    assert report["listening"]["validation"]["A0"]["phrases"] == 1
    assert not report["listening"]["used_for_selection"]
    assert json.loads((directory / "listening.json").read_bytes()) == payload
    file.unlink()
    replayed = experiment.evaluate_boundaries(inputs)
    assert replayed["recomputed"]
    assert replayed["listening_tails"]["A0"]["early"] == 1
    assert replayed["listening_tails"]["B0"]["on_time"] == 1
    (directory / "listening.json").write_text("{}")
    with pytest.raises(ValueError, match="listening"):
        experiment.evaluate_boundaries(inputs)


def test_rank_training_checks_inputs_and_replays_without_weights(tmp_path, monkeypatch):
    from koumori.ml import boundary_rank_experiment as rank

    inputs, seen = _inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(rank, "infer", experiment.infer)
    monkeypatch.setattr(rank, "_check_snapshot", experiment._check_snapshot)
    for row in [*inputs.train, *inputs.regression]:
        row["audio_sha256"] = row["id"].ljust(64, "0")
    inputs.train[1]["segments"] = deepcopy(inputs.train[0]["segments"])
    window = {"recording_id": "dev", "audio_sha256": inputs.dev[0]["audio_sha256"], "origin": 0., "duration": 4.,
              "split": "validation", "readings": [[[.21, 3.08]], [[.20, 3.11]]]}
    payload = {"schema_version": 1, "version": "example", "kind": "ai_listening", "windows": [window]}

    def replay():
        assert seen[-1] == ["history"]
        row, values = _example(tmp_path, "replay")
        yield "clip", 4., values, np.load(row["features_path"])

    result = rank.train_ranking(inputs, epochs=1, listening=payload, replay=replay)
    directory = tmp_path / "artifacts/experiments/example-ranking" / result["trial"]
    assert result["status"] == "parent_retained" and result["weak_only"]
    assert result["seeds_passed"] == {"R1": 0, "R2": 0}
    assert not list(directory.glob("*.onnx"))
    assert set(result["regression"]) == {"A0", "B0", "R1", "R2"}
    assert result["listening"]["validation"]["R2"]["phrases"] == 1
    diagnostic = json.loads((directory / "report.json").read_bytes())["availability"]["dev"]["R2"]["reachability"]
    assert sum(diagnostic["listening"].values()) == 1
    assert sum(diagnostic["editorial"].values()) == len(inputs.dev[0]["segments"])
    seen.clear()
    verified = rank.evaluate_ranking(inputs)
    assert verified["recomputed"] and not seen
    assert verified["stability"]["used_for_selection"] is False
    assert "R2" in verified["stability"]["validation"]
    with pytest.raises(ValueError, match="trial"):
        rank.evaluate_ranking(inputs, trial="../bad")
    path = directory / "report.json"
    report = json.loads(path.read_bytes())
    path.write_text(json.dumps(dict(report, status="validation_candidate", selected="R2")))
    with pytest.raises(ValueError, match="changed"):
        rank.evaluate_ranking(inputs)
    path.write_text(json.dumps(report))
    validation = directory / "validation.json"
    original = validation.read_bytes()
    validation.write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        rank.evaluate_ranking(inputs)
    validation.write_bytes(original)
    (directory / "listening.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        rank.evaluate_ranking(inputs)


def test_rank_training_rejects_source_leakage_even_without_listening_files(tmp_path, monkeypatch):
    from koumori.ml import boundary_rank_experiment as rank

    inputs, seen = _inputs(tmp_path, monkeypatch)
    monkeypatch.setattr(rank, "infer", experiment.infer)
    inputs.dev[0]["source_group_id"] = inputs.train[0]["source_group_id"]
    with pytest.raises(ValueError, match="overlap"):
        rank.train_ranking(inputs, epochs=1)
    assert not seen


def test_vocal_experiment_recreates_the_locked_ranker_and_never_uses_weak_labels_to_promote(tmp_path, monkeypatch):
    from koumori.ml import boundary_rank_experiment as rank
    from koumori.ml import vocal_experiment as vocal

    inputs, seen = _inputs(tmp_path, monkeypatch)
    for module in (rank, vocal):
        monkeypatch.setattr(module, "infer", experiment.infer)
        monkeypatch.setattr(module, "_check_snapshot", experiment._check_snapshot)
    for row in [*inputs.train, *inputs.regression]:
        row["audio_sha256"] = row["id"].ljust(64, "0")
    inputs.train[1]["segments"] = deepcopy(inputs.train[0]["segments"])
    source = rank.train_ranking(inputs, epochs=1)
    window = {"recording_id": "first", "audio_sha256": inputs.train[0]["audio_sha256"], "origin": 0., "duration": 4.,
              "split": "train", "readings": [[[.21, 1.21], [1.50, 3.08]], [[.20, 1.2], [1.52, 3.11]]]}
    payload = {"schema_version": 1, "version": inputs.version, "kind": "ai_listening", "windows": [window]}
    result = vocal.train_vocal(inputs, trial=source["trial"], listening=payload, epochs=1)
    assert result["status"] == "parent_retained" and result["weak_only"]
    assert result["seeds_passed"] == {"V1": 0, "V2": 0, "V3": 0}
    assert result["regression"]["R2"] == source["regression"]["R2"]
    assert result["rank_trial"] == source["trial"]
    folder = tmp_path / "artifacts/experiments/example-vocal" / result["trial"]
    assert not list(folder.glob("*.onnx"))
    seen.clear()
    checked = vocal.evaluate_vocal(inputs, trial=result["trial"])
    assert checked["recomputed"] and not seen
    assert checked["regression"] == result["regression"]
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    for change in ({"selected": "V1"}, {"rank_trial": "0" * 32}, {"weak_only": False}):
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises((ValueError, FileNotFoundError)):
            vocal.evaluate_vocal(inputs)
    path.write_text(json.dumps(original))
    (folder / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        vocal.evaluate_vocal(inputs)


def _paired_trial(tmp_path, monkeypatch):
    from koumori.ml import boundary_rank_experiment as rank
    from koumori.ml import pair_experiment as pair
    from koumori.ml import vocal_experiment as vocal

    inputs, seen = _inputs(tmp_path, monkeypatch)
    for module in (rank, vocal, pair):
        monkeypatch.setattr(module, "infer", experiment.infer)
        monkeypatch.setattr(module, "_check_snapshot", experiment._check_snapshot)
    for row in [*inputs.train, *inputs.regression]:
        row["audio_sha256"] = row["id"].ljust(64, "0")
    inputs.train[1]["segments"] = deepcopy(inputs.train[0]["segments"])
    source = rank.train_ranking(inputs, epochs=1)
    window = {"recording_id": "first", "audio_sha256": inputs.train[0]["audio_sha256"], "origin": 0., "duration": 4.,
              "split": "train", "readings": [[[.21, 1.21], [1.50, 3.08]], [[.20, 1.2], [1.52, 3.11]]]}
    payload = {"schema_version": 1, "version": inputs.version, "kind": "ai_listening", "windows": [window]}
    parent = vocal.train_vocal(inputs, trial=source["trial"], listening=payload, epochs=1)
    result = pair.train_pairs(inputs, trial=parent["trial"], epochs=1)
    return inputs, seen, source, parent, result


def test_pair_trial_keeps_parents_unchanged_and_rechecks_all_archived_seeds(tmp_path, monkeypatch):
    from koumori.ml import pair_experiment as pair

    inputs, seen, source, parent, result = _paired_trial(tmp_path, monkeypatch)
    assert result["status"] == "parent_retained" and result["weak_only"]
    assert result["seeds_passed"] == {"P1": 0, "P2": 0, "P3": 0}
    for arm in ("A0", "R2"):
        assert result["regression"][arm] == source["regression"][arm]
    assert result["vocal_trial"] == parent["trial"]
    folder = tmp_path / "artifacts/experiments/example-pairs" / result["trial"]
    assert not list(folder.glob("*.onnx"))
    seen.clear()
    checked = pair.evaluate_pairs(inputs, trial=result["trial"])
    assert checked["recomputed"] and not seen and checked["regression"] == result["regression"]
    assert set(checked["reachability"]) == {"P1", "P2", "P3"}
    assert sum(checked["reachability"]["P1"]["editorial"].values()) > 0
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    assert original["trials"][0]["calibration"]["cutoff"] is None
    for change in ({"selected": "P1"}, {"vocal_sha256": "0" * 64}, {"threshold": .1},
                   {"weak_only": False}, {"reachability": {}}):
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises(ValueError):
            pair.evaluate_pairs(inputs)
    path.write_text(json.dumps(original))
    (folder / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        pair.evaluate_pairs(inputs)


def _repair_trial(tmp_path, monkeypatch):
    from koumori.ml import repair_experiment as child
    from koumori.ml import transition_experiment as transition

    inputs, seen, _, _, parent = _paired_trial(tmp_path, monkeypatch)
    monkeypatch.setattr(transition, "infer", experiment.infer)
    monkeypatch.setattr(transition, "_check_snapshot", experiment._check_snapshot)
    result = child.train_repairs(inputs, trial=parent["trial"], epochs=1)
    return inputs, seen, parent, result


def test_repair_replays_all_seeds_without_modifying_the_parent(tmp_path, monkeypatch):
    from koumori.ml import repair_experiment as child

    inputs, seen, parent, result = _repair_trial(tmp_path, monkeypatch)
    assert result["status"] == "parent_retained" and result["weak_only"]
    assert result["seeds_passed"] == {"J1": 0, "J2": 0, "J3": 0}
    assert result["regression"]["A0"] == parent["regression"]["A0"]
    folder = tmp_path / "artifacts/experiments/example-repairs" / result["trial"]
    assert not list(folder.glob("*.onnx"))
    seen.clear()
    checked = child.evaluate_repairs(inputs)
    assert checked["pair_trial"] == parent["trial"] and checked["recomputed"] and not seen
    for arm, before in zip(("J1", "J2", "J3"), ("A0", "J1", "J2"), strict=True):
        step = checked["changes"][arm]
        a = result["regression"][before]
        b = result["regression"][arm]
        assert step["matches_delta"] == b["matches_250ms"] - a["matches_250ms"]
        assert step["edits_delta"] == b["edits"] - a["edits"]
        assert step["changed_edges"] >= 0
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    for changed in ({"selected": "J1"}, {"pair_sha256": "0" * 64}, {"threshold": .7}, {"weak_only": False}):
        path.write_text(json.dumps({**original, **changed}))
        with pytest.raises(ValueError):
            child.evaluate_repairs(inputs, trial=result["trial"])
    path.write_text(json.dumps(original))
    (folder / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        child.evaluate_repairs(inputs)


def test_release_trial_rechecks_primary_controls_all_seeds_and_timing(tmp_path, monkeypatch):
    from koumori.ml import release_experiment as release

    inputs, seen, _, parent = _repair_trial(tmp_path, monkeypatch)
    result = release.train_releases(inputs, trial=parent["trial"], epochs=1)
    assert result["status"] == "parent_retained" and result["weak_only"]
    assert result["seeds_passed"] == {"E1": 0, "E2": 0}
    assert result["regression"]["A0"] == parent["regression"]["A0"]
    folder = tmp_path / "artifacts/experiments/example-releases" / result["trial"]
    assert not list(folder.glob("*.onnx"))
    seen.clear()
    checked = release.evaluate_releases(inputs)
    assert checked["repair_trial"] == parent["trial"] and checked["recomputed"] and not seen
    assert set(checked["release_errors"]) == {"17", "29", "43"}
    assert all(not row["used_for_selection"] for row in checked["release_errors"].values())
    for row in checked["changes"].values():
        assert row["earlier"] + row["later"] == row["changed_edges"]
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    for changed in ({"selected": "E2"}, {"repair_sha256": "0" * 64}, {"thresholds": [.2, .4]},
                    {"weak_only": False}):
        path.write_text(json.dumps({**original, **changed}))
        with pytest.raises(ValueError):
            release.evaluate_releases(inputs, trial=result["trial"])
    path.write_text(json.dumps(original))
    (folder / "candidates.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        release.evaluate_releases(inputs)


def test_dual_trial_recomputes_both_tracks_and_verifies_the_parent(tmp_path, monkeypatch):
    from koumori.ml import dual_experiment as dual
    from koumori.ml import release_experiment as release

    inputs, seen, _, source = _repair_trial(tmp_path, monkeypatch)
    parent = release.train_releases(inputs, trial=source["trial"], epochs=1)
    result = dual.train_dual(inputs, trial=parent["trial"], epochs=1)
    assert result["seeds_passed"] == {"D1": 0, "D2": 0} and not result["installed"]
    assert result["regression"]["D2"] == parent["regression"]["A0"]
    folder = tmp_path / "artifacts/experiments/example-duals" / result["trial"]
    assert not list(folder.glob("*.onnx"))
    seen.clear()
    checked = dual.evaluate_dual(inputs)
    assert checked["release_trial"] == parent["trial"] and checked["recomputed"] and not seen
    assert set(checked["release_errors"]) == {"17", "29", "43"}
    assert set(checked["release_by_onset"]) == {"17", "29", "43"}
    for row in checked["changes"].values():
        assert row["display_changes"] == 0 and row["edits_delta"] == 0
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    for changed in ({"selected": "D2"}, {"release_sha256": "0" * 64}, {"display_policy": "replace"}):
        path.write_text(json.dumps({**original, **changed}))
        with pytest.raises(ValueError):
            dual.evaluate_dual(inputs)
    path.write_text(json.dumps(original))
    (folder / "validation.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        dual.evaluate_dual(inputs)


def test_internal_trial_preserves_baseline_and_recomputes_all_three_rounds(tmp_path, monkeypatch):
    from koumori.ml import dual_experiment as dual
    from koumori.ml import internal_experiment as child
    from koumori.ml import release_experiment as release

    inputs, seen, _, source = _repair_trial(tmp_path, monkeypatch)
    prior = release.train_releases(inputs, trial=source["trial"], epochs=1)
    parent = dual.train_dual(inputs, trial=prior["trial"], epochs=1)
    trial = child.train_internal(inputs, trial=parent["trial"], epochs=1)
    seen.clear()
    checked = child.evaluate_internal(inputs)
    assert checked["dual_trial"] == parent["trial"] and checked["recomputed"] and not seen
    assert checked["regression"]["A0"] == parent["regression"]["A0"]
    assert checked["weak_only"] and checked["seeds_passed"] == {"I1": 0, "I2": 0, "I3": 0}
    folder = Path(trial["output"])
    assert not list(folder.glob("*.onnx"))
    for arm, row in checked["changes"].items():
        assert row["cuts"] >= row["split_parents"] >= 0
        expected = checked["regression"][arm]["matches_250ms"] - trial["regression"]["A0"]["matches_250ms"]
        assert row["matches_delta"] == expected
    path = folder / "report.json"
    original = json.loads(path.read_bytes())
    for change in ({"stride": 1}, {"dual_sha256": "0" * 64}, {"rounds": ["classification"]}):
        path.write_text(json.dumps({**original, **change}))
        with pytest.raises(ValueError):
            child.evaluate_internal(inputs)
    altered = deepcopy(original)
    altered["trials"][-1]["training"]["rounds"].reverse()
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="rounds"):
        child.evaluate_internal(inputs)
    path.write_text(json.dumps(original))
    (folder / "candidates.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        child.evaluate_internal(inputs)


def test_aborted_trial_has_no_checkpoint(tmp_path, monkeypatch):
    inputs, _ = _inputs(tmp_path, monkeypatch)

    def abort(*_):
        raise ValueError("annotations changed")

    monkeypatch.setattr(experiment, "_experiment", abort)
    with pytest.raises(ValueError, match="annotations changed"):
        experiment.train_boundaries(inputs)
    assert not list((tmp_path / "artifacts/experiments/example-boundaries").iterdir())
