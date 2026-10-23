"""Reproduce the preregistered finite search over verified, completed validation caches."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.capi.onnxruntime_pybind11_state import (
    Fail,
    InvalidArgument,
    InvalidGraph,
    NoSuchFile,
    RuntimeException,
)

from koumori.ml.candidate_comparison import _snap_summary, compare_candidate_outputs
from koumori.ml.contextual_calibration import _strict_state, _verify_ort
from koumori.ml.contextual_dataset import ContextualTimingDataset
from koumori.ml.contextual_export import export_contextual_package
from koumori.ml.contextual_model import ContextualTimingModel
from koumori.ml.contextual_snap import SNAP_GRID, _edge_summary
from koumori.ml.contextual_training import load_contextual_corpus
from koumori.ml.decoder import snap_threshold
from koumori.ml.export import file_hash
from koumori.ml.feedback import feedback_report, load_feedback_spec
from koumori.ml.frontend import save_json
from koumori.ml.packages import validate_version
from koumori.ml.refinement_calibration import GENERATION_GRID, generation_report
from koumori.ml.selection import refinement_is_eligible, refinement_rank, refinement_summary
from koumori.ml.train import atomic_torch_save, source_hash

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-8
DOMAINS = ("all", "speech", "singing")
PAYLOADS = {"model": "model.onnx", "frontend": "frontend.json", "decoder": "decoder.json",
            "encoder": "encoder.onnx", "encoderFrontend": "encoder-frontend.json",
            "encoderLicense": "WHISPER-LICENSE.txt"}


def _regular(path: Path) -> Path:
    if path.is_symlink() or any(parent.is_symlink() for parent in path.parents) or not path.is_file():
        raise ValueError(f"Expected a regular, nonsymlink artifact: {path}")
    return path


def _checked(path: Path, expected: str, inputs: dict) -> Path:
    _regular(path)
    if not isinstance(expected, str) or len(expected) != 64 or file_hash(path) != expected:
        raise ValueError(f"Artifact checksum mismatch: {path}")
    key = str(path.resolve())
    if key in inputs and inputs[key] != expected:
        raise ValueError(f"Artifact was assigned conflicting identities: {path}")
    inputs[key] = expected
    return path


def _read(path: Path) -> dict:
    value = json.loads(_regular(path).read_text())
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def _snapshot(directory: Path, expected: str, inputs: dict) -> dict:
    files = sorted(directory.glob("*.py"))
    if not files:
        raise ValueError(f"Missing source snapshot: {directory}")
    digest, hashes = hashlib.sha256(), {}
    for path in files:
        payload = _regular(path).read_bytes()
        digest.update(path.name.encode())
        digest.update(payload)
        hashes[path.name] = hashlib.sha256(payload).hexdigest()
        _checked(path, hashes[path.name], inputs)
    if digest.hexdigest() != expected:
        raise ValueError(f"Source snapshot checksum mismatch: {directory}")
    return hashes


def _relative_artifact(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or not path.parts or ".." in path.parts:
        raise ValueError("Completion artifact paths must remain inside their run.")
    return root / path


def _verify_completion(directory: Path, summary: dict, inputs: dict) -> None:
    artifacts = summary.get("completion_artifacts")
    required = {"configuration.json", "best.pt", "selected-decoder.json", "selected-validation.json"}
    if not isinstance(artifacts, dict) or not required <= artifacts.keys():
        raise ValueError(f"Incomplete completed-calibration identity: {directory}")
    for relative, checksum in artifacts.items():
        _checked(_relative_artifact(directory, relative), checksum, inputs)


def _verify_package(directory: Path, manifest_sha256: str, inputs: dict) -> dict:
    manifest_path = _checked(directory / "manifest.json", manifest_sha256, inputs)
    manifest = _read(manifest_path)
    if manifest.get("schemaVersion") != 2:
        raise ValueError("Guarded search requires the fixed schema-2 contextual parent.")
    for prefix, filename in PAYLOADS.items():
        if manifest.get(prefix + "File") != filename:
            raise ValueError("Unexpected parent package payload path.")
        _checked(directory / filename, manifest.get(prefix + "Sha256"), inputs)
    return manifest


def _validate_run(directory: Path, records: list[dict], context_identity: dict,
                  input_identity: list[dict], inputs: dict, *, current_source: str | None = None,
                  parent_manifest_sha256: str | None = None) -> tuple[dict, dict]:
    configuration_path, summary_path = directory / "configuration.json", directory / "calibration-summary.json"
    configuration, summary = _read(configuration_path), _read(summary_path)
    _checked(configuration_path, summary.get("completed_configuration_sha256"), inputs)
    _checked(summary_path, file_hash(summary_path), inputs)
    if (configuration.get("mode") != "validation_only_joint_contextual_calibration"
            or summary.get("status") not in ("parent_retained", "validation_improved")
            or configuration.get("context_identity") != context_identity
            or configuration.get("prediction_inputs") != input_identity):
        raise ValueError("Calibration inputs, completion status or canonical context identity changed.")
    _verify_completion(directory, summary, inputs)
    source = Path(configuration["source_run"])
    source_configuration = _read(_checked(source / "configuration.json", configuration["source_configuration_sha256"], inputs))
    if source_configuration != configuration.get("source_training_configuration"):
        raise ValueError("Embedded source training configuration differs from its actual file.")
    for filename, key in (("contextual-summary.json", "source_summary_sha256"),
                          ("parent-validation.json", "source_parent_validation_sha256"),
                          ("last.pt", "source_last_checkpoint_sha256")):
        _checked(source / filename, configuration[key], inputs)
    if (source_configuration.get("context_identity") != context_identity
            or source_configuration.get("purpose") != "validation_only_contextual_training"
            or source_configuration.get("encoder_frozen") is not True):
        raise ValueError("Source training context or frozen-encoder lineage changed.")
    source_sha = source_configuration["source_code_sha256"]
    hashes = _snapshot(source / "source-snapshot", source_sha, inputs)
    snapshot_identity = configuration.get("source_training_snapshot", {})
    if (snapshot_identity.get("source_code_sha256") != source_sha
            or any(hashes.get(name) != value for name, value in snapshot_identity.get("inference_source_hashes", {}).items())):
        raise ValueError("Calibration source snapshot proof differs from the actual snapshot.")
    _snapshot(directory / "calibration-source-snapshot", configuration["calibration_source_code_sha256"], inputs)
    if current_source is not None:
        if source_sha != current_source or configuration["calibration_source_code_sha256"] != current_source:
            raise ValueError("Matrix training/calibration sources differ from the preregistered source.")
        if (source_configuration.get("guard_actual_quality") is not True
                or source_configuration.get("context_initialization", {}).get("manifestSha256") != parent_manifest_sha256):
            raise ValueError("Matrix candidate must retain the exact guarded .25.1 parent.")
    checkpoints = configuration.get("checkpoints", [])
    last = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
    if (last.get("configuration_sha256") != file_hash(source / "configuration.json")
            or type(last.get("epoch")) is not int
            or [row.get("epoch") for row in checkpoints] != list(range(1, last["epoch"] + 2))):
        raise ValueError("Completed calibration must account for every completed source epoch.")
    if {path.name for path in (directory / "predictions").iterdir()} != {f"epoch-{row['epoch']}" for row in checkpoints}:
        raise ValueError("Calibration probability directories do not exactly match its completed checkpoints.")
    if len({record["id"] for record in records}) != len(records):
        raise ValueError("Prediction input recording IDs must be unique.")
    return configuration, summary


def _load_epoch(directory: Path, configuration: dict, checkpoint: dict, records: list[dict],
                 inputs: dict) -> list[tuple[dict, np.ndarray]]:
    source = Path(configuration["source_run"])
    expected_checkpoint = source / "epochs" / f"epoch-{checkpoint['epoch']}.pt"
    if Path(checkpoint["path"]) != expected_checkpoint:
        raise ValueError("Checkpoint path does not belong to the registered source epoch.")
    path = _checked(expected_checkpoint, checkpoint["sha256"], inputs)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("configuration_sha256") != configuration["source_configuration_sha256"]
            or state.get("epoch") != checkpoint["epoch"] or not isinstance(state.get("model"), dict)
            or any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
                   for value in state["model"].values())):
        raise ValueError("Prediction checkpoint epoch, configuration or tensor state is invalid.")
    root = directory / "predictions" / f"epoch-{checkpoint['epoch']}"
    identity_path = root / "identity.json"
    identity = _read(identity_path)
    _checked(identity_path, file_hash(identity_path), inputs)
    if (identity.get("configuration_sha256") != file_hash(directory / "configuration.json")
            or identity.get("checkpoint") != checkpoint
            or [row.get("recording_id") for row in identity.get("predictions", [])] != [record["id"] for record in records]
            or {path.name for path in root.glob("*.npy")} != {record["id"] + ".npy" for record in records}):
        raise ValueError("Cached probability identities, order or checkpoint proof changed.")
    outputs = []
    slots = configuration["source_training_configuration"]["slots"]
    for record, item in zip(records, identity["predictions"], strict=True):
        expected = root / (record["id"] + ".npy")
        if item.get("split") != record["split"] or record["split"] not in ("train", "validation") or Path(item["path"]) != expected:
            raise ValueError("Cached probabilities may only reference their exact validation/reviewed-train record.")
        values = np.load(_checked(expected, item["sha256"], inputs), mmap_mode="r", allow_pickle=False)
        shape = (record["frame_count"], slots, 3)
        if (values.shape != shape or list(shape) != item.get("shape") or values.dtype != np.float32
                or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
            raise ValueError("Cached probabilities have invalid shape, dtype or values.")
        outputs.append((record, values))
    return outputs


def _split(outputs: list) -> tuple[list, list]:
    return ([item for item in outputs if item[0]["split"] == "validation"],
            [item for item in outputs if item[0]["split"] == "train"])


def _edge_search(outputs: list, feedback: list, decoder: dict, baseline: dict, baseline_snap: dict,
                  spec: dict) -> tuple[dict | None, dict]:
    selected_decoder, audit = copy.deepcopy(decoder), {}
    for edge in ("start", "end"):
        rows = []
        for threshold in sorted({*SNAP_GRID[edge], snap_threshold(decoder["profiles"]["default"], edge)}):
            candidate = copy.deepcopy(decoder)
            candidate["profiles"]["default"]["snap" + edge.title() + "Threshold"] = threshold
            raw = _edge_summary(outputs, candidate, edge)
            measured = _snap_summary(outputs, candidate)
            checked = feedback_report(feedback, candidate, spec)
            failures = []
            for metric in ("precision", "recall", "f1"):
                if raw[metric] < baseline[edge + "_" + metric] - TOLERANCE:
                    failures.append({"gate": "raw_snap", "metric": metric, "baseline": baseline[edge + "_" + metric],
                                     "candidate": raw[metric]})
            for domain in DOMAINS:
                first, second = baseline_snap[domain][edge], measured[domain][edge]
                if first["eligible"] != second["eligible"]:
                    raise ValueError("Snap probe populations changed across the identical corpus.")
                for metric in ("precision", "coverage", "worsened_rate"):
                    previous, current = first[metric], second[metric]
                    if previous is not None and (current is None or not math.isfinite(current)
                            or (current > previous + TOLERANCE if metric == "worsened_rate"
                                else current < previous - TOLERANCE)):
                        failures.append({"gate": "actual_snap", "scope": domain, "metric": metric,
                                         "baseline": previous, "candidate": current})
            if not all(row[edge]["passed"] for row in checked["snaps"]):
                failures.append({"gate": "reviewed_training_snap", "metric": edge})
            rows.append({"threshold": threshold, "raw": raw,
                         "actual_snap": {domain: measured[domain][edge] for domain in DOMAINS},
                         "feedback_snaps": checked["snaps"], "eligible": not failures, "failures": failures})
        feasible = [row for row in rows if row["eligible"]]
        chosen = max(feasible, key=lambda row: (row["raw"]["f1"], row["raw"]["precision"],
                                                row["raw"]["recall"], row["threshold"])) if feasible else None
        audit[edge] = {"candidates": rows, "selected": chosen}
        if chosen is not None:
            selected_decoder["profiles"]["default"]["snap" + edge.title() + "Threshold"] = chosen["threshold"]
    return selected_decoder if all(audit[edge]["selected"] is not None for edge in audit) else None, audit


def _generation_search(baseline_outputs: list, outputs: list, baseline_feedback: list, feedback: list,
                        baseline_decoder: dict, decoder: dict, spec: dict, baseline: dict,
                        directory: Path) -> tuple[dict | None, dict | None, dict]:
    profile = decoder["profiles"]["default"]
    grids = [(True, {key: profile[key] for key in GENERATION_GRID})]
    grids += [(False, dict(zip(GENERATION_GRID, values))) for values in product(*GENERATION_GRID.values())]
    rows, best = [], None
    for index, (inherited, thresholds) in enumerate(grids):
        candidate = copy.deepcopy(decoder)
        candidate["profiles"]["default"].update(thresholds)
        report = generation_report(outputs, candidate)
        summary = refinement_summary(report)
        raw_eligible = refinement_is_eligible(summary, baseline)
        row = {"index": index, "inherited": inherited, "thresholds": thresholds, "summary": summary,
               "raw_eligible": raw_eligible, "eligible": False}
        if raw_eligible:
            comparison = compare_candidate_outputs(baseline_outputs, outputs, baseline_decoder, candidate,
                                                    feedback_spec=spec, baseline_feedback_outputs=baseline_feedback,
                                                    candidate_feedback_outputs=feedback)
            path = directory / "comparisons" / f"candidate-{index}.json"
            save_json(path, comparison)
            row.update(eligible=comparison["eligible"], failures=comparison["failures"],
                       comparison_path=str(path), comparison_sha256=file_hash(path))
            if comparison["eligible"] and (best is None or refinement_rank(summary) > refinement_rank(best["summary"])):
                best = {"decoder": candidate, "report": report, "summary": summary,
                        "comparison": comparison, "index": index}
        else:
            row["failures"] = [{"gate": "raw_refinement", "rule": "eight_global_and_domain_metrics_nondecreasing",
                                "baseline": baseline, "candidate": summary}]
        rows.append(row)
    return (best["decoder"] if best else None, best, {"candidate_count": len(rows), "candidates": rows,
            "selected_index": best["index"] if best else None,
            "snap_separability": "explicit_snap_thresholds_do_not_change_generation_and_each_edge_is_independent"})


def _reuse(output: Path, plan: dict, plan_sha: str) -> dict:
    result = _read(output / "guarded-search-summary.json")
    configuration = _read(output / "configuration.json")
    if (result.get("status") not in ("parent_retained", "validation_improved")
            or result.get("configuration_sha256") != file_hash(output / "configuration.json")
            or configuration.get("search_plan") != plan or configuration.get("search_plan_sha256") != plan_sha
            or configuration.get("search_script_sha256") != file_hash(Path(__file__))
            or configuration.get("torch_version") != torch.__version__
            or configuration.get("onnxruntime_version") != ort.__version__
            or source_hash() != plan["source_code_sha256"]):
        raise ValueError("Completed search identity differs from its frozen plan or script.")
    required = {"configuration.json", "best.pt", "selected-decoder.json", "selected-validation.json"}
    if not required <= result.get("completion_artifacts", {}).keys():
        raise ValueError("Completed search artifact proof is incomplete.")
    for path, checksum in configuration["input_artifacts"].items():
        _checked(Path(path), checksum, {})
    for relative, checksum in result["completion_artifacts"].items():
        _checked(_relative_artifact(output, relative), checksum, {})
    if {str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()
            and path.name not in ("console.log", "guarded-search-summary.json")} != set(result["completion_artifacts"]):
        raise ValueError("Completed search contains unregistered artifacts.")
    if result["status"] == "validation_improved":
        manifest = _verify_package(output / "package", result["final_manifest_sha256"], {})
        proof = _read(output / "ort-verification.json")
        if (not proof.get("passed") or not proof.get("actual_quality_comparison", {}).get("eligible")
                or manifest.get("training", {}).get("qualityAcceptance", {}).get("status") != "not_met"
                or manifest.get("training", {}).get("cpuOrtValidation") != proof):
            raise ValueError("Completed search package lacks its full actual-quality ORT proof.")
    elif (output / "package").exists():
        raise ValueError("Parent-retained search must not contain a publishable candidate package.")
    return result


def run_search(matrix_directory: Path, output: Path, version: str) -> dict:
    validate_version(version)
    matrix_directory, output = matrix_directory.resolve(), output.resolve()
    plan_path = matrix_directory / "search-plan.json"
    plan, inputs = _read(plan_path), {}
    plan_sha = file_hash(plan_path)
    if (plan.get("version") != version or Path(plan.get("output", "")) != output
            or Path(plan.get("matrix_directory", "")) != matrix_directory
            or plan.get("snap_grid") != SNAP_GRID or plan.get("generation_grid") != GENERATION_GRID
            or plan.get("maximum_recording_iou_drop") != 0.03 or plan.get("publish") is not False
            or plan.get("frozen_test_read") is not False or source_hash() != plan.get("source_code_sha256")):
        raise ValueError("Search arguments, sources or finite grids differ from the preregistered plan.")
    for path in (matrix_directory, Path(plan["baseline_package"]), Path(plan["baseline_calibration"]),
                 Path(plan["prepared"]), Path(plan["context_root"])):
        if output == path or output.is_relative_to(path) or path.is_relative_to(output):
            raise ValueError("Search output must remain separate from every protected input directory.")
    if output.exists() and any(output.iterdir()):
        if (output / "guarded-search-summary.json").exists():
            return _reuse(output, plan, plan_sha)
        raise ValueError("Search output is nonempty and incomplete; refusing to overwrite artifacts.")
    _checked(plan_path, plan_sha, inputs)
    matrix = _read(_checked(matrix_directory / "plan.json", plan["matrix_plan_sha256"], inputs))
    progress_path = matrix_directory / "progress.json"
    progress = _read(progress_path)
    if progress.get("status") != "complete":
        raise ValueError("Guarded fallback search may only run after the finite training matrix completes.")
    _checked(progress_path, file_hash(progress_path), inputs)
    rows = progress.get("experiments", [])
    if [row.get("version") for row in rows] != [row["version"] for row in matrix["matrix"]]:
        raise ValueError("Matrix completion does not account for every registered experiment.")
    if any(row.get("status") in ("validation_improved", "skipped_existing_qualified_upgrade") for row in rows):
        raise ValueError("The matrix already selected a qualified upgrade; fallback search is not authorized.")
    if any(row.get("status") not in ("parent_retained", "failed") for row in rows):
        raise ValueError("Unresolved matrix experiment status.")
    prepared, context = Path(plan["prepared"]), Path(plan["context_root"])
    for path, key in ((prepared / "corpus.json", "prepared_corpus_sha256"),
                      (prepared / "frontend.json", "frontend_sha256"),
                      (context / "corpus.json", "context_corpus_sha256")):
        _checked(path, plan[key], inputs)
    corpus, all_records, frontend, context_identity = load_contextual_corpus(prepared, context)
    for path, key in ((context / "encoder-package/encoder.onnx", "encoder_sha256"),
                      (context / "encoder-package/encoder-frontend.json", "encoder_frontend_sha256")):
        _checked(path, plan[key], inputs)
    feedback_path = _checked(Path(plan["feedback_manifest"]), plan["feedback_sha256"], inputs)
    spec, feedback_identity = load_feedback_spec(feedback_path, corpus, plan["prepared_corpus_sha256"])
    feedback_ids = set(feedback_identity["recording_ids"])
    records = [row for row in all_records if row["split"] == "validation"] + [
        row for row in all_records if row["id"] in feedback_ids]
    if {row["id"] for row in records if row["split"] == "train"} != feedback_ids:
        raise ValueError("Reviewed training feedback records are missing.")
    input_identity = []
    for record in records:
        raw = Path(record["features_path"])
        raw_sha = file_hash(_regular(raw))
        _checked(raw, raw_sha, inputs)
        _checked(Path(record["context_features_path"]), record["context_features_sha256"], inputs)
        input_identity.append({"recording_id": record["id"], "split": record["split"],
                               "features_sha256": raw_sha, "context_features_sha256": record["context_features_sha256"]})
    parent_package, parent_run = Path(plan["baseline_package"]), Path(plan["baseline_calibration"])
    manifest = _verify_package(parent_package, plan["baseline_manifest_sha256"], inputs)
    if (manifest.get("modelVersion") != "2026.10.25.1" or manifest["training"].get("context_identity") != context_identity
            or manifest["training"].get("corpus_sha256") != plan["prepared_corpus_sha256"]):
        raise ValueError("The fixed .25.1 parent package no longer matches the registered corpus.")
    _checked(parent_run / "configuration.json", plan["baseline_configuration_sha256"], inputs)
    _checked(parent_run / "predictions/epoch-5/identity.json", plan["baseline_prediction_identity_sha256"], inputs)
    parent_configuration, parent_summary = _validate_run(parent_run, records, context_identity, input_identity, inputs)
    if (parent_summary.get("selected_epoch") != 5 or not parent_summary.get("ort_verified")
            or parent_summary.get("final_manifest_sha256") != plan["baseline_manifest_sha256"]):
        raise ValueError("Baseline cached epoch must be the CPU-ORT-verified .25.1 epoch 5.")
    parent_checkpoint = next(row for row in parent_configuration["checkpoints"] if row["epoch"] == 5)
    if (manifest["training"].get("sourceCheckpoint") != parent_checkpoint
            or manifest["training"].get("calibration") != parent_configuration
            or manifest["training"].get("cpuOrtValidation", {}).get("passed") is not True
            or manifest["training"]["cpuOrtValidation"].get("validation_report_sha256")
            != file_hash(parent_run / "selected-ort-validation.json")):
        raise ValueError("Baseline package, probability checkpoint and final ORT proof do not share one lineage.")
    parent_all = _load_epoch(parent_run, parent_configuration, parent_checkpoint, records, inputs)
    baseline_outputs, baseline_feedback = _split(parent_all)
    decoder = _read(parent_package / "decoder.json")
    baseline_report = generation_report(baseline_outputs, decoder)
    baseline = refinement_summary(baseline_report)
    if baseline != parent_summary["selected"] or not feedback_report(baseline_feedback, decoder, spec)["passed"]:
        raise ValueError("Fixed baseline probabilities fail their original selection or reviewed-feedback identity.")
    baseline_snap = _snap_summary(baseline_outputs, decoder)
    candidates, excluded = [], []
    for row in rows:
        if row["status"] == "failed":
            excluded.append({"version": row["version"], "reason": "matrix_stage_failed_no_completed_calibration",
                             "failed_stage": row.get("failed_stage")})
            continue
        directory = ROOT / "artifacts/runs" / row["version"]
        if Path(row.get("calibration", "")) != directory:
            raise ValueError("Matrix calibration output differs from its registered version directory.")
        configuration, summary = _validate_run(directory, records, context_identity, input_identity, inputs,
                                                current_source=plan["source_code_sha256"],
                                                parent_manifest_sha256=plan["baseline_manifest_sha256"])
        source_configuration = configuration["source_training_configuration"]
        registered = next(item for item in matrix["matrix"] if item["version"] == row["version"])
        if (configuration["model_version"] != row["version"]
                or Path(configuration["source_run"]) != ROOT / "artifacts/runs" / (row["version"] + "-training")
                or source_configuration["model_version"] != row["version"] + "-training"
                or any(source_configuration[key] != registered[registered_key] for key, registered_key in (
                    ("seed", "seed"), ("learning_rate", "learning_rate"), ("local_learning_rate", "local_learning_rate"),
                    ("hard_weight", "hard_weight"), ("loss_objective", "loss_objective")))
                or source_configuration["epoch_samples"] != source_configuration["training_windows"]
                or any(source_configuration[key] != matrix[key] for key in ("epochs", "patience", "batch_size", "overfit_steps"))):
            raise ValueError("Completed matrix training differs from its registered version or hyperparameters.")
        if summary["status"] != "parent_retained":
            raise ValueError("A completed matrix calibration already contains an upgrade.")
        for checkpoint in configuration["checkpoints"]:
            outputs = _load_epoch(directory, configuration, checkpoint, records, inputs)
            candidates.append({"directory": directory, "configuration": configuration, "checkpoint": checkpoint,
                               "outputs": outputs})
    if not candidates:
        raise ValueError("No fully verified completed matrix probabilities are available.")
    configuration = {"search_plan": plan, "search_plan_sha256": plan_sha,
                     "search_script_sha256": file_hash(Path(__file__)), "input_artifacts": inputs,
                     "context_identity": context_identity, "prediction_inputs": input_identity,
                     "torch_version": torch.__version__, "onnxruntime_version": ort.__version__,
                     "feedback_acceptance": feedback_identity, "baseline": baseline,
                     "candidates": [{"directory": str(row["directory"]), "checkpoint": row["checkpoint"]}
                                    for row in candidates], "excluded_experiments": excluded}
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "configuration.json", configuration)
    best, matrix_rows = None, []
    for candidate in candidates:
        values, feedback = _split(candidate["outputs"])
        checkpoint = candidate["checkpoint"]
        name = candidate["directory"].name + "-epoch-" + str(checkpoint["epoch"])
        directory = output / "audits" / name
        selected, snap_audit = _edge_search(values, feedback, decoder, baseline, baseline_snap, spec)
        save_json(directory / "snap-grid.json", snap_audit)
        row = {"source_run": str(candidate["directory"]), "checkpoint": checkpoint,
               "eligible": False, "generation_combinations": 76}
        if selected is None:
            row["reason"] = "no_edge_threshold_passing_all_raw_actual_snap_and_feedback_guards"
            row["generation_pruned_by_edge_infeasibility"] = 76
        else:
            _, measured, audit = _generation_search(baseline_outputs, values, baseline_feedback, feedback,
                                                    decoder, selected, spec, baseline, directory)
            save_json(directory / "generation-grid.json", audit)
            row.update(eligible=measured is not None, selected_index=audit["selected_index"])
            if measured is not None and (best is None or refinement_rank(measured["summary"]) > refinement_rank(best["summary"])):
                best = {**measured, "source": candidate}
        matrix_rows.append(row)
        save_json(output / "selection-matrix.json", {"checkpoints": matrix_rows, "excluded_experiments": excluded})
        print(json.dumps({"event": "guarded_search_checkpoint", **row}), flush=True)
    result = {"status": "parent_retained", "model_version": version, "baseline": baseline, "selected": baseline,
              "searched_checkpoints": len(candidates), "selection_matrix": matrix_rows,
              "all_registered_finite_combinations_screened": not excluded,
              "all_verified_completed_checkpoint_combinations_screened": True,
              "search_scope": "completed_matrix_calibration_checkpoints_only",
              "snap_pair_pruning": "independent_edge_guards_and_additive_refinement_rank_make_other_feasible_pairs_dominated",
              "excluded_experiments": excluded, "independent_quality_acceptance": False,
              "frozen_test_read": False, "published": False}
    parent_state = torch.load(parent_run / "best.pt", map_location="cpu", weights_only=True)
    best_state, best_decoder, best_report = parent_state, copy.deepcopy(decoder), baseline_report
    if best is not None:
        source = best["source"]
        source_configuration = source["configuration"]["source_training_configuration"]
        model = ContextualTimingModel(source_configuration["slots"], context_width=source_configuration["context_width"]).eval()
        state = torch.load(source["checkpoint"]["path"], map_location="cpu", weights_only=True)["model"]
        _strict_state(model, state)
        identity = {"purpose": "validation_only_preregistered_fully_guarded_contextual_search", "trained": True,
                    "weightsRetrained": False, "sourceTraining": source_configuration,
                    "sourceCheckpoint": source["checkpoint"], "selectedEpoch": source["checkpoint"]["epoch"],
                    "corpus_sha256": plan["prepared_corpus_sha256"], "frontend_sha256": plan["frontend_sha256"],
                    "context_identity": context_identity, "guardedSearch": configuration,
                    "qualityAcceptance": {"status": "not_met", "reason": "validation_only_historical_source_regression"}}
        dataset = ContextualTimingDataset([record for record, _ in baseline_outputs], frontend, model.slots, "validation")
        features, hidden, _, _ = dataset[0]
        try:
            export_contextual_package(model, frontend, best["decoder"], context / "encoder-package", output / "package",
                                      f"koumori-context-{version}-fully-guarded", identity, model_version=version,
                                      example_features=features[None], example_context=hidden[None])
            ort_report, ort_feedback, proof = _verify_ort(
                output / "package", records, frontend, best["decoder"], baseline, spec, model.slots, source["outputs"],
                quality_baseline=baseline_outputs, quality_decoder=decoder, quality_baseline_feedback=baseline_feedback)
        except (ValueError, RuntimeError, OSError, Fail, InvalidArgument, InvalidGraph, NoSuchFile, RuntimeException) as error:
            ort_report = {"verification_error": str(error)}
            ort_feedback = {"passed": False, "verification_error": str(error)}
            proof = {"passed": False, "verification_error": str(error)}
        save_json(output / "selected-pytorch-validation.json", best["report"])
        save_json(output / "selected-pytorch-comparison.json", best["comparison"])
        save_json(output / "selected-ort-validation.json", ort_report)
        save_json(output / "selected-ort-feedback.json", ort_feedback)
        save_json(output / "ort-verification.json", proof)
        if proof["passed"]:
            best_state, best_decoder, best_report = state, best["decoder"], ort_report
            manifest_path = output / "package/manifest.json"
            selected_manifest = _read(manifest_path)
            selected_manifest["training"]["cpuOrtValidation"] = proof
            save_json(manifest_path, selected_manifest)
            result.update(status="validation_improved", selected=refinement_summary(ort_report),
                          selected_source_checkpoint=source["checkpoint"], selected_source_run=str(source["directory"]),
                          package=str(output / "package"), ort_verified=True, final_manifest_sha256=file_hash(manifest_path))
        else:
            if (output / "package").exists():
                (output / "package").rename(output / "rejected-package-ort")
            result["rejected_ort_candidate"] = {"source_checkpoint": source["checkpoint"], "proof": proof}
    atomic_torch_save(output / "best.pt", best_state)
    save_json(output / "selected-decoder.json", best_decoder)
    save_json(output / "selected-validation.json", best_report)
    for path, checksum in inputs.items():
        _checked(Path(path), checksum, {})
    result["configuration_sha256"] = file_hash(output / "configuration.json")
    result["completion_artifacts"] = {str(path.relative_to(output)): file_hash(path)
                                       for path in sorted(output.rglob("*")) if path.is_file()
                                       and path.name not in ("console.log", "guarded-search-summary.json")}
    save_json(output / "guarded-search-summary.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()
    print(json.dumps(run_search(args.matrix_directory, args.output, args.version)), flush=True)


if __name__ == "__main__":
    main()
