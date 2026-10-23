"""Self-contained terminal trust-region orchestration and immutable completion evidence."""

import copy
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_end_head_cache import setup_inputs

from koumori.ml.end_head_cache import prepare_end_head_cache
from koumori.ml.end_head_core import fold_end_delta
from koumori.ml.end_head_dataset import FrozenEndDataset
from koumori.ml.feedback import load_feedback_spec
from koumori.ml.frontend import save_json
from koumori.ml.replay import replay_sampling

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/search_end_head_trust_region.py"
SPEC = importlib.util.spec_from_file_location("search_end_head_trust_region", SCRIPT)
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def search_fixture(tmp_path, monkeypatch, *, qualified=False, ort_passed=True):
    inputs = setup_inputs(tmp_path)
    cache = prepare_end_head_cache(*inputs[:4])
    prepared, context, _parent_package, cache_root = inputs[:4]
    parent = inputs[6]
    matrix = tmp_path / "matrix"
    matrix.mkdir()
    source = tmp_path / "source"
    source.mkdir()
    (source / "frozen.py").write_text("frozen = True\n")

    def source_hash():
        digest = hashlib.sha256()
        for path in sorted(source.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        return digest.hexdigest()

    monkeypatch.setattr(module, "ML_SOURCE", source)
    monkeypatch.setattr(module, "source_hash", source_hash)
    feedback = tmp_path / "feedback.json"
    request = {"recording_id": "train", "segment_id": "train-sentence"}
    save_json(feedback, {"schema_version": 1, "purpose": "reviewed_training_feedback",
                         "corpus_sha256": cache["prepared_corpus_sha256"], "segments": [request],
                         "acceptance": {"whole_sentence_segments": [request], "snap_segments": [], "distinct_sentence_pairs": []}})
    spec, feedback_identity = load_feedback_spec(feedback, {"recordings": cache["recordings"]}, cache["prepared_corpus_sha256"])
    capability_root = matrix / "capacity"
    capability_root.mkdir()
    decoder = cache["parent_initialization"]["decoder"]
    training = FrozenEndDataset(cache, inputs[5], "train", decoder, capability_root / "supervision")
    validation = FrozenEndDataset(cache, inputs[5], "validation", decoder, capability_root / "validation-supervision")
    _, replay = replay_sampling(training, cache["recordings"], feedback, cache["prepared_corpus_sha256"], 0.02)
    probe_delta = {"delta_weight": torch.full((3, 4, 1), 0.001), "delta_bias": torch.zeros(3)}
    _, probe_proof = fold_end_delta(parent, **probe_delta)
    torch.save(probe_delta, capability_root / "delta-0.001.pt")
    capability_config = {"cache_corpus_sha256": module.file_hash(cache_root / "corpus.json"),
                         "parent_manifest_sha256": cache["parent_initialization"]["manifestSha256"],
                         "supervision": training.supervision_identity, "thresholds_calibrated": False,
                         "windows": [{"recording_id": "train", "begin_frame": 0}], "learning_rates": [0.001]}
    save_json(capability_root / "configuration.json", capability_config)
    capability = capability_root / "capacity-summary.json"
    save_json(capability, {"passed": True, "frozen_test_read": False,
                          "configuration_sha256": module.file_hash(capability_root / "configuration.json"),
                          "results": [{"learning_rate": 0.001, "fold": probe_proof,
                                       "full_forward_proof": {"passed": True, "coverage_start_exact": True}}]})
    run = tmp_path / "train-run"
    (run / "epochs").mkdir(parents=True)
    shutil.copytree(source, run / "source-snapshot")
    registered = {"version": "test-training-1", "name": "synthetic-frozen-end", "seed": 17,
                  "learning_rate": 0.001, "objective": "bce", "localization_weight": 0.0,
                  "capture_weight": 0.0, "teacher_weight": 0.0}
    matrix_plan = {"matrix": [registered], "source_code_sha256": source_hash(),
                   "cache_corpus_sha256": module.file_hash(cache_root / "corpus.json"),
                   "capability_report_sha256": module.file_hash(capability),
                   "baseline_manifest_sha256": cache["parent_initialization"]["manifestSha256"],
                   "epochs": 1, "patience": 1, "batch_size": 2, "epoch_samples": len(training), "device": "cpu",
                   "publish": False, "test_features_read": False}
    configuration = {"purpose": "validation_only_frozen_terminal_output_training", "model_version": registered["version"],
                     "parent_initialization": cache["parent_initialization"], "source_code_sha256": source_hash(),
                     "cache_corpus_sha256": matrix_plan["cache_corpus_sha256"],
                     "capability_report_sha256": matrix_plan["capability_report_sha256"],
                     "prepared_corpus_sha256": cache["prepared_corpus_sha256"], "frontend_sha256": cache["frontend_sha256"],
                     "context_identity": cache["context_identity"], "feedback": feedback_identity, "replay": replay,
                     "train_supervision": training.supervision_identity, "validation_supervision": validation.supervision_identity,
                     "training_windows": len(training), "validation_windows": len(validation), "trainable_parameters": 15,
                     "loss_options": {key: registered[key] for key in ("objective", "localization_weight", "capture_weight", "teacher_weight")},
                     "seed": 17, "learning_rate": 0.001, "frozen_test_read": False,
                     **{key: matrix_plan[key] for key in ("epochs", "patience", "batch_size", "epoch_samples", "device")}}
    save_json(run / "configuration.json", configuration)
    configuration_sha = module.file_hash(run / "configuration.json")
    delta = {"delta_weight": torch.full((3, 4, 1), 0.1), "delta_bias": torch.zeros(3)}
    folded, proof = fold_end_delta(parent, **delta)
    checkpoint = {"configuration_sha256": configuration_sha, "epoch": 1, **delta,
                  "model": folded.state_dict(), "non_end_invariance": proof}
    torch.save(checkpoint, run / "epochs/epoch-1.pt")
    torch.save({"configuration_sha256": configuration_sha, "epoch": 1, "stale": 1, "best_epoch": 0, **delta}, run / "last.pt")
    torch.save(parent.state_dict(), run / "best.pt")
    torch.save({"delta_weight": torch.zeros(3, 4, 1), "delta_bias": torch.zeros(3)}, run / "selected-delta.pt")
    save_json(run / "selected-decoder.json", decoder)
    save_json(run / "selected-validation.json", {"score": 0.5})
    save_json(run / "parent-validation.json", {"score": 0.5})
    summary = {"status": "parent_retained", "selected_epoch": 0, "model_version": registered["version"],
               "configuration_sha256": configuration_sha, "source_code_sha256": source_hash(), "frozen_test_read": False,
               "completion_artifacts": {str(path.relative_to(run)): module.file_hash(path)
                                        for path in run.rglob("*") if path.is_file()}}
    save_json(run / "end-head-summary.json", summary)
    save_json(matrix / "matrix-plan.json", matrix_plan)
    save_json(matrix / "matrix-progress.json", {"status": "complete", "experiments": [
        {**registered, "status": "parent_retained", "selected_epoch": 0, "run": str(run)}]})
    argv = ["python", "-m", "koumori.ml", "train-end-head", "--end-cache", str(cache_root), "--prepared", str(prepared),
            "--context-root", str(context), "--feedback-manifest", str(feedback), "--capability-report", str(capability),
            "--output", str(run), "--version", registered["version"]]
    for key in ("epochs", "patience", "batch_size", "device"):
        argv.extend(["--" + key.replace("_", "-"), str(matrix_plan[key])])
    for key in ("seed", "learning_rate", "objective", "localization_weight", "capture_weight", "teacher_weight"):
        argv.extend(["--" + key.replace("_", "-"), str(registered[key])])
    (matrix / (registered["version"] + "-command.json")).write_text(json.dumps(argv))
    output = tmp_path / "search-output"
    plan = {"purpose": "validation_only_terminal_trust_region_calibration", "version": "test-search-1", "output": str(output),
            "matrix_directory": str(matrix), "matrix_plan_sha256": module.file_hash(matrix / "matrix-plan.json"),
            "source_code_sha256": source_hash(), "cache_corpus_sha256": matrix_plan["cache_corpus_sha256"],
            "parent_manifest_sha256": matrix_plan["baseline_manifest_sha256"], "scales": list(module.SCALES),
            "end_thresholds": module.SNAP_GRID["end"], "generation_grid": "unchanged_original_75_plus_inherited",
            "start_snap": "unchanged_parent", "test_features_read": False, "publish": False,
            "full_upgrade_guards": "all_existing_plus_exact_coverage_start",
            "only_if_matrix_has_no_qualified_upgrade": True}
    save_json(matrix / "trust-region-plan.json", plan)
    events = {"predictions": [], "selections": 0, "exports": 0, "ort": 0}

    def predict(record, delta_weight, delta_bias, **kwargs):
        assert record["split"] in ("train", "validation")
        events["predictions"].append((record["id"], float(delta_weight.mean())))
        result = np.full((record["frame_count"], 3, 3), 0.5, dtype=np.float32)
        result[:, :, 2] += float(delta_weight.mean())
        return result

    def report(outputs, candidate):
        return {"score": float(outputs[0][1][0, 0, 2])}

    def select(baseline, outputs, candidate, **kwargs):
        events["selections"] += 1
        assert candidate["profiles"]["default"]["snapStartThreshold"] == decoder["profiles"]["default"]["snapStartThreshold"]
        assert kwargs["spec"] == spec
        audit = {"selected_eligible": qualified, "end_thresholds": [{"eligible": qualified} for _ in range(7)],
                 "generation_candidates": [{"raw_eligible": index == 0} for index in range(76)] if qualified else []}
        if not qualified:
            audit["generation_pruned_by_necessary_end_guards"] = 76
        return (copy.deepcopy(candidate), report(outputs, candidate), audit) if qualified else (None, None, audit)

    def export(parent_path, candidate, destination, **kwargs):
        events["exports"] += 1
        shutil.copytree(parent_path, destination)
        exported = json.loads((destination / "manifest.json").read_text())
        exported.update(modelVersion=kwargs["version"], modelId=kwargs["model_id"], training=kwargs["training"])
        save_json(destination / "manifest.json", exported)
        return exported

    def verify(*args):
        events["ort"] += 1
        return {"score": 0.7}, {"eligible": ort_passed}, {
            "passed": ort_passed, "coverage_start_bitwise_unchanged": ort_passed}

    monkeypatch.setattr(module, "predict_cached_end", predict)
    monkeypatch.setattr(module, "generation_report", report)
    monkeypatch.setattr(module, "refinement_summary", lambda value: value.copy())
    monkeypatch.setattr(module, "refinement_rank", lambda value: (value["score"],))
    monkeypatch.setattr(module, "select_end_head_candidate", select)
    monkeypatch.setattr(module, "export_end_head_package", export)
    monkeypatch.setattr(module, "verify_end_package", verify)
    return matrix, output, run, events


def test_all_scales_are_really_screened_and_pruning_never_claims_generation_or_ort(tmp_path, monkeypatch):
    matrix, output, _, events = search_fixture(tmp_path, monkeypatch)
    result = module.run_search(matrix, output, "test-search-1")
    assert result["status"] == "parent_retained"
    assert result["all_registered_checkpoint_scales_screened"] is True
    assert result["counts"]["source_checkpoints"] == 1
    assert result["counts"]["scale_candidates"] == events["selections"] == 4
    assert result["counts"]["end_thresholds_evaluated"] == 28
    assert result["counts"]["generation_evaluated"] == result["counts"]["ort_package_verifications"] == 0
    assert result["counts"]["generation_pruned_by_necessary_end_guards"] == 304
    assert events["exports"] == events["ort"] == 0
    assert {round(weight, 4) for _, weight in events["predictions"]} == {0, 0.005, 0.01, 0.025, 0.05}
    assert not (output / "package").exists()
    assert len(list((output / "audits").rglob("selection.json"))) == 4


def test_qualified_scale_requires_full_fold_and_actual_ort_then_reuses_immutable_completion(tmp_path, monkeypatch):
    matrix, output, _, events = search_fixture(tmp_path, monkeypatch, qualified=True)
    result = module.run_search(matrix, output, "test-search-1")
    assert result["status"] == "validation_improved"
    assert result["selected_scale"] == 0.5
    assert result["counts"]["generation_evaluated"] == 304
    assert result["counts"]["generation_pruned_by_necessary_end_guards"] == 0
    assert result["counts"]["ort_package_verifications"] == events["ort"] == 1
    assert result["counts"]["exports_completed"] == events["exports"] == 1
    assert result["published"] is False
    before = {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path))
              for path in output.rglob("*") if path.is_file()}
    event_copy = copy.deepcopy(events)
    assert module.run_search(matrix, output, "test-search-1") == result
    assert events == event_copy
    assert before == {str(path): (path.stat().st_ino, path.stat().st_mtime_ns, module.file_hash(path))
                      for path in output.rglob("*") if path.is_file()}


def test_failed_actual_ort_quarantines_candidate_and_restores_parent_outputs(tmp_path, monkeypatch):
    matrix, output, _, events = search_fixture(tmp_path, monkeypatch, qualified=True, ort_passed=False)
    result = module.run_search(matrix, output, "test-search-1")
    assert result["status"] == "parent_retained"
    assert result["selected_scale"] is None
    assert (output / "rejected-package-ort/manifest.json").is_file()
    assert not (output / "package").exists()
    assert events["ort"] == 1
    selected = torch.load(output / "selected-delta.pt", weights_only=True)
    assert all(torch.count_nonzero(value) == 0 for value in selected.values())
    assert json.loads((output / "selected-validation.json").read_text()) == {"score": 0.5}


@pytest.mark.parametrize("fault", ["incomplete", "qualified_matrix", "scale", "source", "existing_output"])
def test_unregistered_or_unfinished_search_is_rejected_without_prediction(tmp_path, monkeypatch, fault):
    matrix, output, _, events = search_fixture(tmp_path, monkeypatch)
    if fault in ("incomplete", "qualified_matrix"):
        path = matrix / "matrix-progress.json"
        value = json.loads(path.read_text())
        if fault == "incomplete":
            value["status"] = "running"
        else:
            value["experiments"][0]["status"] = "validation_improved"
        save_json(path, value)
    elif fault == "scale":
        path = matrix / "trust-region-plan.json"
        value = json.loads(path.read_text())
        value["scales"] = [0.9]
        save_json(path, value)
    elif fault == "source":
        (module.ML_SOURCE / "frozen.py").write_text("changed = True\n")
    else:
        output.mkdir()
        (output / "unknown").write_text("preserve")
    with pytest.raises(ValueError):
        module.run_search(matrix, output, "test-search-1")
    assert events["predictions"] == []


@pytest.mark.parametrize("fault", ["cross_head", "configuration", "epoch", "dtype"])
def test_even_rehashed_checkpoint_cannot_bypass_full_fold_or_configuration_identity(tmp_path, monkeypatch, fault):
    matrix, output, run, events = search_fixture(tmp_path, monkeypatch)
    path = run / "epochs/epoch-1.pt"
    value = torch.load(path, weights_only=True)
    if fault == "cross_head":
        value["model"]["context_projection.weight"][0, 0, 0] += 0.1
    elif fault == "configuration":
        value["configuration_sha256"] = "0" * 64
    elif fault == "epoch":
        value["epoch"] = 2
    else:
        value["delta_weight"] = value["delta_weight"].double()
    torch.save(value, path)
    summary_path = run / "end-head-summary.json"
    summary = json.loads(summary_path.read_text())
    summary["completion_artifacts"]["epochs/epoch-1.pt"] = module.file_hash(path)
    save_json(summary_path, summary)
    with pytest.raises(ValueError):
        module.run_search(matrix, output, "test-search-1")
    assert not output.exists()
    assert events["predictions"] == []


def test_completed_search_rejects_changed_input_and_unregistered_output_files(tmp_path, monkeypatch):
    matrix, output, _, _ = search_fixture(tmp_path, monkeypatch)
    module.run_search(matrix, output, "test-search-1")
    (output / "unregistered").write_text("keep")
    with pytest.raises(ValueError, match="registration"):
        module.run_search(matrix, output, "test-search-1")
    (output / "unregistered").unlink()
    (matrix / "matrix-progress.json").write_bytes((matrix / "matrix-progress.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        module.run_search(matrix, output, "test-search-1")


def test_rehashed_snapshot_tampering_cannot_bypass_original_source_identity(tmp_path, monkeypatch):
    matrix, output, run, events = search_fixture(tmp_path, monkeypatch)
    path = run / "source-snapshot/frozen.py"
    path.write_text("changed = True\n")
    summary_path = run / "end-head-summary.json"
    summary = json.loads(summary_path.read_text())
    summary["completion_artifacts"]["source-snapshot/frozen.py"] = module.file_hash(path)
    save_json(summary_path, summary)
    with pytest.raises(ValueError, match="snapshot"):
        module.run_search(matrix, output, "test-search-1")
    assert not output.exists()
    assert events["predictions"] == []


def test_cli_exposes_only_the_three_explicit_search_arguments(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--matrix-directory", "matrix", "--output", "output", "--version", "test"])

    def search(matrix, output, version):
        calls.append((matrix, output, version))
        return {"status": "parent_retained"}

    monkeypatch.setattr(module, "run_search", search)
    module.main()
    assert calls == [(Path("matrix"), Path("output"), "test")]
    assert json.loads(capsys.readouterr().out) == {"status": "parent_retained"}


def test_completed_summary_cannot_claim_generation_or_ort_work_that_was_not_performed(tmp_path, monkeypatch):
    matrix, output, _, _ = search_fixture(tmp_path, monkeypatch)
    module.run_search(matrix, output, "test-search-1")
    path = output / module.SUMMARY_NAME
    summary = json.loads(path.read_text())
    summary["counts"]["ort_package_verifications"] = 72
    save_json(path, summary)
    with pytest.raises(ValueError, match="counts changed"):
        module.run_search(matrix, output, "test-search-1")
