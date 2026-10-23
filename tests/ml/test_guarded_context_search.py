import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from koumori.ml.decoder import make_decoder
from koumori.ml.export import file_hash
from koumori.ml.frontend import save_json

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/guarded_context_search.py"
SPEC = importlib.util.spec_from_file_location("guarded_context_search", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def snap_counts(coverage=0.8):
    return {domain: {edge: {"eligible": 100, "accepted": int(coverage * 100), "precision": 0.95,
                            "coverage": coverage, "worsened_rate": 0.01}
                     for edge in ("start", "end")} for domain in module.DOMAINS}


def test_edge_search_rejects_the_raw_best_when_actual_coverage_regresses(monkeypatch):
    decoder = make_decoder()
    baseline = {edge + "_" + metric: 0.5 for edge in ("start", "end") for metric in ("precision", "recall", "f1")}

    def raw(outputs, candidate, edge):
        value = candidate["profiles"]["default"]["snap" + edge.title() + "Threshold"]
        return {metric: 0.6 + value * 0.2 for metric in ("precision", "recall", "f1")}

    def measured(outputs, candidate):
        result = snap_counts()
        for edge, cutoff in (("start", 0.45), ("end", 0.25)):
            if candidate["profiles"]["default"]["snap" + edge.title() + "Threshold"] > cutoff:
                for domain in module.DOMAINS:
                    result[domain][edge]["coverage"] = 0.7
        return result

    monkeypatch.setattr(module, "_edge_summary", raw)
    monkeypatch.setattr(module, "_snap_summary", measured)
    monkeypatch.setattr(module, "feedback_report", lambda *args: {"snaps": [{edge: {"passed": True}
                                                                            for edge in ("start", "end")}]})
    selected, audit = module._edge_search([], [], decoder, baseline, snap_counts(), {})
    assert selected["profiles"]["default"]["snapStartThreshold"] == 0.45
    assert selected["profiles"]["default"]["snapEndThreshold"] == 0.25
    assert audit["start"]["candidates"][-1]["raw"]["f1"] > audit["start"]["selected"]["raw"]["f1"]
    assert not audit["start"]["candidates"][-1]["eligible"]
    assert any(row["gate"] == "actual_snap" for row in audit["end"]["candidates"][-1]["failures"])


def test_edge_search_keeps_original_grid_and_explicitly_includes_inherited_threshold(monkeypatch):
    decoder = make_decoder()
    decoder["profiles"]["default"].update(snapStartThreshold=0.47, snapEndThreshold=0.27)
    baseline = {edge + "_" + metric: 0.9 for edge in ("start", "end") for metric in ("precision", "recall", "f1")}
    monkeypatch.setattr(module, "_edge_summary", lambda *args: dict.fromkeys(("precision", "recall", "f1"), 0.8))
    monkeypatch.setattr(module, "_snap_summary", lambda *args: snap_counts())
    monkeypatch.setattr(module, "feedback_report", lambda *args: {"snaps": []})
    selected, audit = module._edge_search([], [], decoder, baseline, snap_counts(), {})
    assert selected is None
    for edge, inherited in (("start", 0.47), ("end", 0.27)):
        assert {row["threshold"] for row in audit[edge]["candidates"]} == {*module.SNAP_GRID[edge], inherited}
        assert not any(row["eligible"] for row in audit[edge]["candidates"])


def test_generation_search_checks_all_75_plus_inherited_and_can_select_a_lower_raw_rank(monkeypatch, tmp_path):
    decoder = make_decoder()
    calls = []

    def report(outputs, candidate):
        return {"score": candidate["profiles"]["default"]["coverageThreshold"]}

    monkeypatch.setattr(module, "generation_report", report)
    monkeypatch.setattr(module, "refinement_summary", lambda value: {"score": value["score"]})
    monkeypatch.setattr(module, "refinement_is_eligible", lambda candidate, baseline: candidate["score"] >= 0.5)
    monkeypatch.setattr(module, "refinement_rank", lambda summary: (summary["score"],))

    def comparison(first, second, original, candidate, **options):
        value = candidate["profiles"]["default"]["coverageThreshold"]
        calls.append(value)
        passed = value == 0.5
        return {"eligible": passed, "failures": [] if passed else [{"gate": "per_recording"}]}

    monkeypatch.setattr(module, "compare_candidate_outputs", comparison)
    selected, best, audit = module._generation_search([], [], [], [], decoder, decoder, {}, {"score": 0.4}, tmp_path)
    assert selected["profiles"]["default"]["coverageThreshold"] == 0.5
    assert best["comparison"]["eligible"]
    assert audit["candidate_count"] == 76
    assert len(calls) == 51
    assert {row["thresholds"]["coverageThreshold"] for row in audit["candidates"]} == {0.3, 0.5, 0.7}
    assert all(not row["eligible"] for row in audit["candidates"] if row["thresholds"]["coverageThreshold"] == 0.7)
    assert len(list((tmp_path / "comparisons").glob("*.json"))) == 51


def epoch_fixture(tmp_path):
    source, run = tmp_path / "source", tmp_path / "calibration"
    (source / "epochs").mkdir(parents=True)
    (run / "predictions/epoch-1").mkdir(parents=True)
    save_json(source / "configuration.json", {"training": True})
    configuration = {"source_run": str(source), "source_configuration_sha256": file_hash(source / "configuration.json"),
                     "source_training_configuration": {"slots": 1}}
    save_json(run / "configuration.json", configuration)
    checkpoint_path = source / "epochs/epoch-1.pt"
    torch.save({"configuration_sha256": configuration["source_configuration_sha256"], "epoch": 1,
                "model": {"weight": torch.ones(1)}}, checkpoint_path)
    checkpoint = {"path": str(checkpoint_path), "sha256": file_hash(checkpoint_path), "epoch": 1}
    values_path = run / "predictions/epoch-1/record.npy"
    np.save(values_path, np.zeros((5, 1, 3), dtype=np.float32), allow_pickle=False)
    identity = {"configuration_sha256": file_hash(run / "configuration.json"), "checkpoint": checkpoint,
                "predictions": [{"recording_id": "record", "split": "validation", "path": str(values_path),
                                 "sha256": file_hash(values_path), "shape": [5, 1, 3]}]}
    save_json(values_path.parent / "identity.json", identity)
    records = [{"id": "record", "split": "validation", "frame_count": 5}]
    return run, configuration, checkpoint, records, identity, values_path


def test_verified_probability_cache_loads_without_reading_audio_or_other_features(tmp_path):
    run, configuration, checkpoint, records, _, values_path = epoch_fixture(tmp_path)
    inputs = {}
    outputs = module._load_epoch(run, configuration, checkpoint, records, inputs)
    assert outputs[0][0] == records[0]
    assert outputs[0][1].shape == (5, 1, 3)
    assert str(values_path) in inputs
    assert len(inputs) == 3


@pytest.mark.parametrize("change", ["hash", "configuration", "checkpoint", "split", "path", "shape", "orphan"])
def test_probability_cache_corruption_or_identity_changes_are_rejected(tmp_path, change):
    run, configuration, checkpoint, records, identity, values_path = epoch_fixture(tmp_path)
    if change == "hash":
        identity["predictions"][0]["sha256"] = "0" * 64
    elif change == "configuration":
        identity["configuration_sha256"] = "0" * 64
    elif change == "checkpoint":
        identity["checkpoint"] = {**checkpoint, "epoch": 2}
    elif change == "split":
        identity["predictions"][0]["split"] = "test"
    elif change == "path":
        identity["predictions"][0]["path"] = str(tmp_path / "elsewhere.npy")
    elif change == "shape":
        identity["predictions"][0]["shape"] = [5, 2, 3]
    else:
        np.save(values_path.parent / "orphan.npy", np.zeros(1))
    save_json(values_path.parent / "identity.json", identity)
    with pytest.raises(ValueError):
        module._load_epoch(run, configuration, checkpoint, records, {})


def test_checkpoint_contents_must_match_the_registered_epoch_and_source_configuration(tmp_path):
    run, configuration, checkpoint, records, _, _ = epoch_fixture(tmp_path)
    path = Path(checkpoint["path"])
    torch.save({"configuration_sha256": "0" * 64, "epoch": 1, "model": {"weight": torch.ones(1)}}, path)
    checkpoint["sha256"] = file_hash(path)
    with pytest.raises(ValueError, match="checkpoint epoch"):
        module._load_epoch(run, configuration, checkpoint, records, {})


def test_snapshot_verifies_names_and_contents_and_rejects_symlinks(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "one.py").write_text("one = 1\n")
    digest = module.hashlib.sha256(b"one.py" + b"one = 1\n").hexdigest()
    assert module._snapshot(snapshot, digest, {})["one.py"] == file_hash(snapshot / "one.py")
    (snapshot / "one.py").write_text("one = 2\n")
    with pytest.raises(ValueError, match="snapshot checksum"):
        module._snapshot(snapshot, digest, {})
    (snapshot / "one.py").unlink()
    (snapshot / "one.py").symlink_to(tmp_path / "external.py")
    with pytest.raises(ValueError, match="regular"):
        module._snapshot(snapshot, digest, {})


@pytest.mark.parametrize("relative", ["../outside", "/absolute"])
def test_completion_paths_cannot_escape_their_output(tmp_path, relative):
    with pytest.raises(ValueError, match="inside"):
        module._relative_artifact(tmp_path, relative)


def completed_fixture(tmp_path, monkeypatch):
    output = tmp_path / "completed"
    output.mkdir()
    plan = {"source_code_sha256": "fixed-source"}
    monkeypatch.setattr(module, "source_hash", lambda: "fixed-source")
    source = tmp_path / "source.json"
    save_json(source, {"input": True})
    configuration = {"search_plan": plan, "search_plan_sha256": "plan-sha",
                     "search_script_sha256": file_hash(SCRIPT), "torch_version": torch.__version__,
                     "onnxruntime_version": module.ort.__version__, "input_artifacts": {str(source): file_hash(source)}}
    save_json(output / "configuration.json", configuration)
    for name in ("best.pt", "selected-decoder.json", "selected-validation.json"):
        (output / name).write_bytes(b"synthetic-completion")
    result = {"status": "parent_retained", "configuration_sha256": file_hash(output / "configuration.json"),
              "completion_artifacts": {path.name: file_hash(path) for path in output.iterdir()}}
    save_json(output / "guarded-search-summary.json", result)
    return output, plan, source


def test_completed_parent_retained_search_is_idempotently_verified_without_rewriting(tmp_path, monkeypatch):
    output, plan, _ = completed_fixture(tmp_path, monkeypatch)
    before = {path.name: path.stat().st_mtime_ns for path in output.iterdir()}
    result = module._reuse(output, plan, "plan-sha")
    assert result["status"] == "parent_retained"
    assert {path.name: path.stat().st_mtime_ns for path in output.iterdir()} == before


@pytest.mark.parametrize("change", ["input", "output", "extra", "plan", "source"])
def test_completed_search_cannot_be_reused_after_identity_drift(tmp_path, monkeypatch, change):
    output, plan, source = completed_fixture(tmp_path, monkeypatch)
    if change == "input":
        source.write_text("changed input")
    elif change == "output":
        (output / "best.pt").write_bytes(b"changed output")
    elif change == "extra":
        (output / "unregistered.npy").write_bytes(b"orphan")
    elif change == "plan":
        plan = copy.deepcopy(plan)
        plan["changed"] = True
    else:
        monkeypatch.setattr(module, "source_hash", lambda: "changed-source")
    with pytest.raises(ValueError):
        module._reuse(output, plan, "plan-sha")


def test_search_uses_only_the_declared_finite_threshold_grids():
    assert module.SNAP_GRID == {"start": [0.4, 0.45, 0.5, 0.55, 0.6],
                                "end": [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]}
    assert module.GENERATION_GRID == {"coverageThreshold": [0.3, 0.5, 0.7],
                                      "startThreshold": [0.25, 0.4, 0.5, 0.6, 0.75],
                                      "endThreshold": [0.25, 0.4, 0.5, 0.6, 0.75]}
    assert len(list(module.product(*module.GENERATION_GRID.values()))) == 75


def preflight_fixture(tmp_path, monkeypatch, status="running", experiment_status="parent_retained"):
    matrix = tmp_path / "matrix"
    matrix.mkdir()
    save_json(matrix / "plan.json", {"matrix": [{"version": "candidate"}]})
    save_json(matrix / "progress.json", {"status": status, "experiments": [
        {"version": "candidate", "status": experiment_status}]})
    output = tmp_path / "output"
    plan = {"version": "search-1", "output": str(output), "matrix_directory": str(matrix),
            "source_code_sha256": "fixed", "snap_grid": module.SNAP_GRID, "generation_grid": module.GENERATION_GRID,
            "maximum_recording_iou_drop": 0.03, "publish": False, "frozen_test_read": False,
            "matrix_plan_sha256": file_hash(matrix / "plan.json"),
            **{key: str(tmp_path / key) for key in ("baseline_package", "baseline_calibration", "prepared", "context_root")}}
    save_json(matrix / "search-plan.json", plan)
    monkeypatch.setattr(module, "source_hash", lambda: "fixed")
    monkeypatch.setattr(module, "load_contextual_corpus", lambda *args: pytest.fail("preflight must precede corpus access"))
    return matrix, output


def test_search_cannot_run_while_the_matrix_is_still_training(tmp_path, monkeypatch):
    matrix, output = preflight_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="matrix completes"):
        module.run_search(matrix, output, "search-1")
    assert not output.exists()


def test_fallback_search_cannot_run_after_the_matrix_has_already_selected_an_upgrade(tmp_path, monkeypatch):
    matrix, output = preflight_fixture(tmp_path, monkeypatch, "complete", "validation_improved")
    with pytest.raises(ValueError, match="already selected"):
        module.run_search(matrix, output, "search-1")
    assert not output.exists()


def test_incomplete_nonempty_output_is_never_overwritten(tmp_path, monkeypatch):
    matrix, output = preflight_fixture(tmp_path, monkeypatch)
    output.mkdir()
    marker = output / "keep.json"
    marker.write_text("preserve me")
    with pytest.raises(ValueError, match="nonempty and incomplete"):
        module.run_search(matrix, output, "search-1")
    assert marker.read_text() == "preserve me"


def test_search_rejects_unregistered_output_or_version_before_loading_inputs(tmp_path, monkeypatch):
    matrix, output = preflight_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="preregistered"):
        module.run_search(matrix, output, "other-version")
    with pytest.raises(ValueError, match="preregistered"):
        module.run_search(matrix, output / "other", "search-1")
