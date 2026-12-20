import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml import phrase_workflow as workflow
from koumori.ml.phrase_candidates import Alternative
from koumori.ml.phrase_inputs import pool


def sha(data):
    return hashlib.sha256(data).hexdigest()


def record(root):
    audio = root / "artifacts/corpora/v/data/processed/audio/id.wav"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"training")
    return {"id": "id", "project": "样本", "source_group_id": "group", "split": "train", "domain": "speech",
            "media_sha256": sha(b"video"), "audio_sha256": sha(b"training"), "duration_seconds": 5.,
            "resolved_audio": str(audio), "known_ranges": [{"start": 0., "end": 5.}],
            "segments": [{"start": 1., "end": 3., "slot": 0, "domain": "speech", "label_quality": "checked_gold"}]}


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    item = record(tmp_path)
    area = SimpleNamespace(root=tmp_path, version="v", directory=tmp_path / "experiments",
                           identity={"manifest": "a"}, slots=3, train=[item], decoder={})
    monkeypatch.setattr(workflow, "load_inputs", lambda *args, **kwargs: area)
    monkeypatch.setattr(workflow, "infer", lambda *_: [(item, np.zeros((500, 3, 3)))])
    predictions = [{"start": 1., "end": 2., "slot": 1}, {"start": 2., "end": 3., "slot": 1}]
    candidates = [Alternative(0, 1, 100, 200, 200, 300, True)]
    monkeypatch.setattr(workflow, "alternatives", lambda *_: (predictions, candidates, []))
    return area


def test_preflight_pool_rejects_held_out_sources(tmp_path):
    item = record(tmp_path)
    assert pool([item], ["id"], "train", 3) == [item]
    for split in ("test", "validation"):
        with pytest.raises(ValueError):
            pool([{**item, "split": split}], ["id"], "train", 3)
    with pytest.raises(ValueError):
        pool([item], ["id", "id"], "train", 3)
    with pytest.raises(ValueError):
        pool([item], ["unlisted"], "train", 3)
    with pytest.raises(ValueError):
        pool([{**item, "segments": [{**item["segments"][0], "label_quality": "draft"}]}], ["id"], "train", 3)


def test_cli_round_trip_and_review_identity(workspace, capsys):
    def invoke(*args):
        workflow.main(["--root", str(workspace.root), "--version", "v", *args])
        return json.loads(capsys.readouterr().out)

    assert invoke("analyze", "--summary-only")["case_count"] == 1
    row, = invoke("list")["cases"]
    assert row["kind"] == "split" and row["slot"] == 1 and row["slots"] == 3
    assert row["domain"] == "speech" and row["action"] == "boundary"
    assert row["decision"] is None and row["revision"]
    assert row["audio_path"] == workspace.train[0]["resolved_audio"]
    args = ["review", "--case-id", row["id"], "--decision", "join", "--revision", row["revision"],
            "--start", "1.02", "--end", "3", "--time", "2.01", "--slot", "1"]
    after, = invoke(*args)["cases"]
    assert after["decision"] == "join" and after["time"] == 2.01 and after["revision"] != row["revision"]
    with pytest.raises(SystemExit):
        invoke(*args)
    assert invoke("list")["cases"] == [after]
    workspace.identity["manifest"] = "changed"
    with pytest.raises(SystemExit):
        invoke("list")


def test_review_checks_audio_and_never_accepts_an_unknown_case(workspace):
    row, = workflow.analyze(workspace)["cases"]
    params = {"start": 1., "end": 3., "time": 2., "slot": 1, "decision": "split", "revision": row["revision"]}
    with pytest.raises(ValueError, match="case"):
        workflow.review(workspace, case_id="wrong", **params)
    with pytest.raises(ValueError, match="slot"):
        workflow.review(workspace, case_id=row["id"], **{**params, "slot": 3})
    Path(row["audio_path"]).write_bytes(b"wrong")
    with pytest.raises(ValueError, match="audio"):
        workflow.review(workspace, case_id=row["id"], **params)
    assert not (workspace.root / "data/annotations").exists()


def test_duplicate_audited_recording_is_not_silently_overwritten(tmp_path):
    item = record(tmp_path)
    with pytest.raises(ValueError, match="duplicate"):
        pool([item, item], ["id"], "train", 3)


def test_stale_snapshot_or_nontraining_case_cannot_be_listed(workspace):
    workflow.analyze(workspace)
    path = workspace.directory / "cases.json"
    changed = json.loads(path.read_bytes())
    changed["cases"][0]["recording_id"] = "test"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        workflow.list_cases(workspace)


@pytest.mark.parametrize("split", ["validation", "test"])
def test_prior_training_queue_checks_current_split_before_opening_audio(workspace, monkeypatch, split):
    workflow.analyze(workspace)
    workspace.train[0]["split"] = split
    monkeypatch.setattr(workflow, "load_annotations", lambda *_: pytest.fail("opened a held-out recording"))
    with pytest.raises(ValueError, match="training pool"):
        workflow.list_cases(workspace)


def _edit(workspace, row, decision, *, blind=False, **times):
    params = {"start": 1.05, "end": 1.88, "time": 1.4, "slot": 1, **times}
    return workflow.review(workspace, case_id=row["id"], revision=row["revision"], decision=decision,
                           blind=blind, **params)


def test_legacy_queue_is_readable_and_new_queue_retains_reviewed_cases(workspace, monkeypatch):
    workflow.analyze(workspace)
    path = workspace.directory / "cases.json"
    old = json.loads(path.read_bytes())
    del old["evaluation_protocol"], old["sha256"]
    old["sha256"] = workflow._digest(old)
    path.write_text(json.dumps(old))
    legacy = workflow.list_cases(workspace)
    assert legacy["evaluation_protocol"] == "contained-v1"
    row, = legacy["cases"]
    updated, = _edit(workspace, row, "end")["cases"]
    assert updated["annotation_count"] == updated["usable_edges"] == 1
    monkeypatch.setattr(workflow, "alternatives", lambda *_: ([], [], []))
    current = workflow.analyze(workspace)
    assert current["evaluation_protocol"] == "reviewed-overlap-v2"
    kept, = [c for c in current["cases"] if c["id"] == row["id"]]
    assert kept["decision"] == "end" and kept["kind"] == "reviewed"
    changed = _edit(workspace, kept, "start")
    assert changed["cases"][0]["usable_edges"] == 1


def test_blind_validation_and_train_use_only_fixed_audio_windows_and_are_revisable(workspace, monkeypatch):
    original, = workflow.analyze(workspace)["cases"]
    _edit(workspace, original, "split")
    workspace.dev = [{**workspace.train[0], "id": "blind-record", "source_group_id": "unseen", "split": "validation",
                      "media_sha256": sha(b"validation"), "duration_seconds": 22.56}]
    monkeypatch.setattr(workflow, "_snapshot", lambda *_: pytest.fail("blind read the prediction queue"))
    queue = workflow.list_cases(workspace, blind=True)
    assert queue["evaluation_protocol"] == "blind-v1"
    rows = queue["cases"]
    assert {(c["start"], c["end"]) for c in rows} == {(0, 5.), (0, 10), (10, 20), (20, 22.56)}
    for row in rows:
        assert row["blind"] and not row["predicted"] and not row["evidence"]
        assert row["decision"] is row["suggested_start"] is row["suggested_end"] is None
        assert not row["annotation_count"] and row["domain"] == "unknown"
    first = next(c for c in rows if c["split"] == "validation" and c["start"] == 0.)
    with pytest.raises(ValueError):
        _edit(workspace, first, "join", blind=True)
    with pytest.raises(ValueError, match="window"):
        _edit(workspace, first, "start", blind=True, start=12., end=15.)
    saved = _edit(workspace, first, "acoustic", blind=True)
    second, = [r for r in saved["cases"] if r["split"] == "validation" and r["start"] == 0.]
    assert second["id"] != first["id"] and second["usable_edges"] == 2 and second["annotation_count"] == 1
    with pytest.raises(ValueError, match="revision"):
        _edit(workspace, first, "ignore", blind=True)
    updated = _edit(workspace, second, "end", blind=True, start=3.1, end=4.2)
    other, = [r for r in updated["cases"] if r["id"] == first["id"]]
    assert other["usable_edges"] == 3 and other["annotation_count"] == 2
    assert not other["predicted"] and other["decision"] == "acoustic"


def test_blind_mode_cannot_open_test_audio_or_apply_assisted_ids(workspace):
    row, = workflow.analyze(workspace)["cases"]
    workspace.dev = []
    with pytest.raises(ValueError, match="case"):
        _edit(workspace, row, "end", blind=True)
    blind, = workflow.list_cases(workspace, blind=True)["cases"]
    with pytest.raises(ValueError, match="case"):
        _edit(workspace, blind, "start")
    workspace.dev = [{**workspace.train[0], "id": "protected", "split": "test", "resolved_audio": "never-open"}]
    with pytest.raises(ValueError, match="validation"):
        workflow.list_cases(workspace, blind=True)
    assert not (workspace.root / "data/annotations").exists()


def test_analysis_suggestions_are_not_confirmation_or_audio_labels(workspace, monkeypatch):
    import sys

    def suggest(record, values, decoder, frontend, cases):
        cases[0].update(suggested_start=.9, suggested_end=2.95, evidence=["test"])

    monkeypatch.setitem(sys.modules, "koumori.ml.boundary_candidates", SimpleNamespace(suggest_boundaries=suggest))
    workspace.frontend = {}
    workspace.train[0]["features_path"] = "features"
    row, = workflow.analyze(workspace)["cases"]
    assert row["representative"] and row["selection_reason"] and row["representative_rank"] == 1
    assert row["start"] == 1 and row["end"] == 3 and row["decision"] is None
    assert row["suggested_start"] == .9 and row["suggested_end"] == 2.95
    assert not row["annotation_count"] and not row["usable_edges"]
    assert not (workspace.root / "data/annotations").exists()


def test_boundary_cli_commands_dispatch_to_audited_experiment(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(audit_boundaries=lambda i: {"stage": "audit", "version": i.version},
                               train_boundaries=lambda i: {"stage": "train", "version": i.version},
                               evaluate_boundaries=lambda i, trial: {"stage": "evaluate", "trial": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.boundary_experiment", commands)
    for name in ("audit", "train", "evaluate"):
        options = {"audit": [], "train": ["--device", "cpu"], "evaluate": ["--trial", "tag"]}[name]
        workflow.main(["--version", "v", "boundary-" + name, *options])
        report = json.loads(capsys.readouterr().out)
        assert report["stage"] == name
        if name == "evaluate":
            assert report["trial"] == "tag"


def test_vocal_cli_uses_the_requested_ranking_source_or_vocal_trial(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_vocal=lambda i, trial: {"ranking": trial},
                               evaluate_vocal=lambda i, trial: {"vocal": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.vocal_experiment", commands)
    for name, key in (("train", "ranking"), ("evaluate", "vocal")):
        trial = "3" * 32
        workflow.main(["--version", "v", "vocal-" + name, "--trial", trial])
        assert json.loads(capsys.readouterr().out) == {key: trial}
        workflow.main(["--version", "v", "vocal-" + name])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_pair_cli_forwards_the_correct_source_and_trial(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_pairs=lambda i, trial: {"vocal": trial},
                               evaluate_pairs=lambda i, trial: {"pair": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.pair_experiment", commands)
    for name, key in (("train", "vocal"), ("evaluate", "pair")):
        trial = "4" * 32
        workflow.main(["--version", "v", "pair-" + name, "--trial", trial])
        assert json.loads(capsys.readouterr().out) == {key: trial}
        workflow.main(["--version", "v", "pair-" + name])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_repair_cli_distinguishes_source_from_replay(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_repairs=lambda i, trial: {"pair": trial},
                               evaluate_repairs=lambda i, trial: {"repair": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.repair_experiment", commands)
    for name, key in (("train", "pair"), ("evaluate", "repair")):
        trial = "5" * 32
        workflow.main(["--version", "v", "repair-" + name, "--trial", trial])
        assert json.loads(capsys.readouterr().out) == {key: trial}
        workflow.main(["--version", "v", "repair-" + name])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_release_cli_loads_a_repair_trial_then_a_release_trial(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_releases=lambda i, trial: {"repair": trial},
                               evaluate_releases=lambda i, trial: {"release": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.release_experiment", commands)
    for name, key in (("train", "repair"), ("evaluate", "release")):
        trial = "6" * 32
        workflow.main(["--version", "v", "release-" + name, "--trial", trial])
        assert json.loads(capsys.readouterr().out) == {key: trial}
        workflow.main(["--version", "v", "release-" + name])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_dual_cli_uses_release_parent_and_dual_replay(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_dual=lambda i, trial: {"release": trial},
                               evaluate_dual=lambda i, trial: {"dual": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.dual_experiment", commands)
    for action, key in (("train", "release"), ("evaluate", "dual")):
        workflow.main(["--version", "v", "dual-" + action, "--trial", "a" * 32])
        assert json.loads(capsys.readouterr().out) == {key: "a" * 32}
        workflow.main(["--version", "v", "dual-" + action])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_internal_cli_routes_one_multiround_run_or_replays_the_given_archive(workspace, monkeypatch, capsys):
    import sys

    commands = SimpleNamespace(train_internal=lambda i, trial: {"dual": trial},
                               evaluate_internal=lambda i, trial: {"internal": trial})
    monkeypatch.setitem(sys.modules, "koumori.ml.internal_experiment", commands)
    for action, key in (("train", "dual"), ("evaluate", "internal")):
        workflow.main(["--version", "v", "internal-" + action, "--trial", "a" * 32])
        assert json.loads(capsys.readouterr().out) == {key: "a" * 32}
        workflow.main(["--version", "v", "internal-" + action])
        assert json.loads(capsys.readouterr().out) == {key: None}


def test_blind_cli_requires_current_audio_and_hides_other_review_context(workspace, capsys):
    workspace.dev = []

    def invoke(*args):
        workflow.main(["--version", "v", *args, "--blind"])
        return json.loads(capsys.readouterr().out)

    row, = invoke("list")["cases"]
    args = ["review", "--case-id", row["id"], "--revision", row["revision"], "--decision", "start",
            "--start", "1.11", "--end", "2.72", "--time", "2", "--slot", "0"]
    audio = Path(row["audio_path"])
    audio.write_bytes(b"edited")
    with pytest.raises(SystemExit):
        invoke(*args)
    assert not (workspace.root / "data/annotations").exists()
    audio.write_bytes(b"training")
    updated = invoke(*args)["cases"]
    assert len(updated) == 2
    assert updated[0]["decision"] == "start" and updated[0]["usable_edges"] == 1
    assert updated[0]["original_start"] == 0 and updated[0]["original_end"] == 5
    assert updated[1]["decision"] is None
    finalized = _edit(workspace, updated[1], "ignore", blind=True)["cases"]
    assert len(finalized) == 2 and all(r["decision"] for r in finalized)
    assert not (workspace.directory / "cases.json").exists()


def test_source_group_counts_are_aggregated_without_exposing_model_assisted_choices_in_blind_mode(workspace,
                                                                                                  monkeypatch):
    first, = workspace.train
    second = {**first, "id": "id2", "media_sha256": sha(b"other")}
    workspace.train = [first, second]
    workspace.dev = []
    monkeypatch.setattr(workflow, "infer", lambda *_: [(r, np.zeros((500, 3, 3))) for r in workspace.train])
    a, b = workflow.analyze(workspace)["cases"]
    cases = _edit(workspace, a, "acoustic")["cases"]
    assert {(c["usable_edges"], c["annotation_count"]) for c in cases} == {(2, 1)}
    queue = _edit(workspace, b, "end")
    assert {(c["usable_edges"], c["annotation_count"]) for c in queue["cases"]} == {(3, 2)}
    hidden = workflow.list_cases(workspace, blind=True)
    assert all(not c["annotation_count"] and not c["usable_edges"] for c in hidden["cases"])
