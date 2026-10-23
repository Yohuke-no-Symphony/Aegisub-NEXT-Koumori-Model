"""Resumable frozen-backbone endpoint training with fully guarded validation and export."""

from __future__ import annotations

import copy
import json
import math
import shutil
import time
from collections import Counter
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
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from .candidate_comparison import compare_candidate_outputs
from .contextual_calibration import _predict_ort
from .end_head_core import fold_end_delta, load_frozen_parent, predict_cached_end, verify_fold_examples
from .end_head_dataset import FrozenEndDataset
from .end_head_export import export_end_head_package
from .end_head_loss import end_head_loss
from .end_head_probe import canonical_examples
from .end_head_selection import select_end_head_candidate
from .export import file_hash
from .feedback import load_feedback_spec
from .frontend import save_json
from .packages import validate_version
from .refinement_calibration import generation_report
from .replay import replay_sampling
from .selection import refinement_rank, refinement_summary
from .train import atomic_torch_save, emit, set_seed, source_hash


def run_end_epoch(loader, weight, bias, device, options, optimizer=None) -> float:
    """Optimize only independent leaf deltas, leaving the complete parent absent from the optimizer."""
    total, count = 0.0, 0
    for batch in loader:
        fused, _, parent, target, mask, capture, protection = [item.to(device) for item in batch]
        with torch.set_grad_enabled(optimizer is not None):
            predicted = parent + F.conv1d(fused, weight, bias)
            loss = end_head_loss(predicted, target, mask, parent_logits=parent,
                                 capture_negative_mask=capture, true_end_protection_mask=protection, **options)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite frozen terminal-head training loss.")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(parameter.grad is None or not torch.isfinite(parameter.grad).all() for parameter in (weight, bias)):
                raise ValueError("Nonfinite frozen terminal-head gradients.")
            torch.nn.utils.clip_grad_norm_([weight, bias], 1)
            optimizer.step()
        total += float(loss.detach().cpu()) * len(fused)
        count += len(fused)
    return total / max(count, 1)


def _session(package: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.add_session_config_entry("optimization.enable_gelu_approximation", "0")
    options.add_session_config_entry("mlas.enable_gemm_fastmath_arm64_bfloat16", "0")
    return ort.InferenceSession(str(package / "model.onnx"), options, providers=["CPUExecutionProvider"])


def verify_end_package(parent_package: Path, package: Path, records: list, frontend: dict,
                        parent_decoder: dict, decoder: dict, spec: dict,
                        expected_outputs: list, slots: int) -> tuple[dict, dict, dict]:
    """Recompute both actual ORT packages and demand bitwise preserved non-end outputs."""
    if any(record["split"] not in ("train", "validation") for record in records):
        raise ValueError("Endpoint package verification must not read test features.")
    parent_session, candidate_session = _session(parent_package), _session(package)
    expected = {record["id"]: values for record, values in expected_outputs}
    parent_outputs, candidate_outputs, errors = [], [], {}
    exact, parity = True, True
    for record in records:
        old = _predict_ort(parent_session, record, frontend, slots)
        new = _predict_ort(candidate_session, record, frontend, slots)
        exact &= np.array_equal(old[:, :, :2], new[:, :, :2])
        errors[record["id"]] = float(np.max(np.abs(new - expected[record["id"]])))
        parity &= np.allclose(new, expected[record["id"]], atol=1e-5, rtol=1e-4)
        parent_outputs.append((record, old))
        candidate_outputs.append((record, new))
    baseline = [item for item in parent_outputs if item[0]["split"] == "validation"]
    candidate = [item for item in candidate_outputs if item[0]["split"] == "validation"]
    comparison = compare_candidate_outputs(
        baseline, candidate, parent_decoder, decoder, feedback_spec=spec,
        baseline_feedback_outputs=[item for item in parent_outputs if item[0]["split"] == "train"],
        candidate_feedback_outputs=[item for item in candidate_outputs if item[0]["split"] == "train"])
    report = generation_report(candidate, decoder)
    proof = {"passed": bool(exact and parity and comparison["eligible"]),
             "provider": "CPUExecutionProvider", "coverage_start_bitwise_unchanged": bool(exact),
             "probability_parity": bool(parity), "maximum_probability_errors": errors,
             "absolute_tolerance": 1e-5, "relative_tolerance": 1e-4,
             "full_validation_recordings": len(candidate),
             "reviewed_training_recordings": len(candidate_outputs) - len(candidate),
             "independent_quality_acceptance": False, "test_features_read": False}
    return report, comparison, proof


def _reuse(output: Path, configuration: dict) -> dict:
    result = json.loads((output / "end-head-summary.json").read_text())
    if result.get("configuration_sha256") != file_hash(output / "configuration.json"):
        raise ValueError("Completed terminal training configuration changed.")
    if result.get("source_code_sha256") != configuration["source_code_sha256"]:
        raise ValueError("Completed terminal training source identity changed.")
    required = {"configuration.json", "best.pt", "selected-delta.pt", "selected-decoder.json",
                "selected-validation.json", "parent-validation.json"}
    artifacts = result.get("completion_artifacts")
    if (result.get("status") not in ("parent_retained", "validation_improved")
            or not isinstance(artifacts, dict) or not required <= artifacts.keys()):
        raise ValueError("Completed terminal training evidence is incomplete.")
    actual = {str(path.relative_to(output)) for path in output.rglob("*")
              if path.is_file() and path.name not in ("console.log", "end-head-summary.json")}
    if actual != set(artifacts):
        raise ValueError("Completed terminal training artifact set changed.")
    for relative, checksum in artifacts.items():
        path = Path(relative)
        if (path.is_absolute() or ".." in path.parts or (output / path).is_symlink()
                or file_hash(output / path) != checksum):
            raise ValueError("Completed terminal training artifact changed.")
    if result["status"] == "validation_improved":
        required_proofs = {"package/manifest.json", "ort-verification.json", "selected-ort-comparison.json",
                           "selected-ort-validation.json"}
        if not required_proofs <= artifacts.keys():
            raise ValueError("Upgraded terminal package is missing final ORT evidence.")
        manifest = json.loads((output / "package/manifest.json").read_text())
        proof = json.loads((output / "ort-verification.json").read_text())
        comparison = json.loads((output / "selected-ort-comparison.json").read_text())
        if (proof.get("passed") is not True or proof.get("coverage_start_bitwise_unchanged") is not True
                or comparison.get("eligible") is not True
                or manifest.get("training", {}).get("configuration") != configuration
                or manifest.get("modelVersion") != configuration["model_version"]
                or file_hash(output / "package/manifest.json") != result.get("manifest_sha256")):
            raise ValueError("Upgraded terminal package final verification identity changed.")
    return result


def train_end_head(cache_root: Path, prepared: Path, context_root: Path, output: Path, *,
                   version: str, feedback_manifest: Path, capability_report: Path,
                   learning_rate: float = 0.001, seed: int = 17, epochs: int = 16,
                   patience: int = 6, batch_size: int = 32, device: str = "cpu", objective: str = "localized",
                   localization_weight: float = 0.05, capture_weight: float = 0.05,
                   teacher_weight: float = 0.25) -> dict:
    """Train a complete epoch of immutable parent features and keep only fully guarded improvements."""
    validate_version(version)
    if (not math.isfinite(learning_rate) or learning_rate <= 0 or epochs < 1 or patience < 1 or batch_size < 1
            or objective not in ("bce", "localized") or any(not math.isfinite(value) or value < 0 for value in
                                                        (localization_weight, capture_weight, teacher_weight))):
        raise ValueError("Invalid terminal-head training parameters.")
    if any(path.is_symlink() for path in (cache_root, prepared, context_root, output)):
        raise ValueError("Terminal training roots cannot be symbolic links.")
    cache_root, prepared, context_root, output = [path.resolve() for path in (cache_root, prepared, context_root, output)]
    capability_report = capability_report.resolve()
    capability = json.loads(capability_report.read_text())
    if capability.get("passed") is not True:
        raise ValueError("Terminal-only full training requires a passed real-data capacity probe.")
    for protected in (cache_root, prepared, context_root, capability_report.parent):
        if output == protected or output.is_relative_to(protected) or protected.is_relative_to(output):
            raise ValueError("Terminal training output must be separate from its protected inputs.")
    cache, parent, frontend = load_frozen_parent(cache_root, prepared)
    capability_config_path = capability_report.parent / "configuration.json"
    capability_config = json.loads(capability_config_path.read_text())
    if (capability.get("configuration_sha256") != file_hash(capability_config_path)
            or capability_config.get("cache_corpus_sha256") != file_hash(cache_root / "corpus.json")
            or capability_config.get("parent_manifest_sha256") != cache["parent_initialization"]["manifestSha256"]
            or any(item.get("recording_id") not in {record["id"] for record in cache["recordings"]
                                                    if record["split"] == "train"}
                   for item in capability_config.get("windows", []))):
        raise ValueError("Capacity report does not match this unchanged training cache and parent.")
    if file_hash(context_root / "corpus.json") != cache["context_identity"]["context_corpus_sha256"]:
        raise ValueError("Context root does not match the fixed endpoint features.")
    parent_package = Path(cache["parent_initialization"]["packageDirectory"])
    if output == parent_package or output.is_relative_to(parent_package) or parent_package.is_relative_to(output):
        raise ValueError("Terminal training output cannot overlap the parent package.")
    decoder = cache["parent_initialization"]["decoder"]
    training = FrozenEndDataset(cache, frontend, "train", decoder, capability_report.parent / "supervision")
    validation = FrozenEndDataset(cache, frontend, "validation", decoder, capability_report.parent / "validation-supervision")
    if not training or not validation:
        raise ValueError("Terminal training requires nonempty train and validation supervision.")
    domains = Counter(training.domains)
    if "speech" in domains and "singing" in domains:
        mean = (domains["speech"] + domains["singing"]) / 2
        training.weights = [value * mean / domains[domain] if domain in ("speech", "singing") else value
                            for value, domain in zip(training.weights, training.domains)]
    training.weights, replay = replay_sampling(training, cache["recordings"], feedback_manifest,
                                               cache["prepared_corpus_sha256"], 0.02)
    spec, feedback_identity = load_feedback_spec(feedback_manifest, {"recordings": cache["recordings"]},
                                                 cache["prepared_corpus_sha256"])
    feedback_ids = set(feedback_identity["recording_ids"])
    records = validation.recordings + [record for record in cache["recordings"] if record["id"] in feedback_ids]
    options = {"objective": objective, "localization_weight": localization_weight, "negative_weight": 0.0,
               "teacher_weight": teacher_weight, "capture_weight": capture_weight,
               "capture_threshold": decoder["profiles"]["default"]["snapEndThreshold"], "capture_margin": 0.2}
    configuration = {"schema_version": 1, "purpose": "validation_only_frozen_terminal_output_training",
                     "model_version": version, "parent_initialization": cache["parent_initialization"],
                     "cache_corpus_sha256": file_hash(cache_root / "corpus.json"),
                     "capability_report_sha256": file_hash(capability_report), "source_code_sha256": source_hash(),
                     "prepared_corpus_sha256": cache["prepared_corpus_sha256"], "frontend_sha256": cache["frontend_sha256"],
                     "context_identity": cache["context_identity"], "train_supervision": training.supervision_identity,
                     "validation_supervision": validation.supervision_identity, "loss_options": options,
                     "feedback": feedback_identity, "replay": replay, "training_windows": len(training),
                     "epoch_samples": len(training), "validation_windows": len(validation), "domain_counts": dict(domains),
                     "epochs": epochs, "patience": patience, "batch_size": batch_size, "learning_rate": learning_rate,
                     "optimizer": "Adam_independent_end_deltas_no_weight_decay", "gradient_clip_norm": 1,
                     "seed": seed, "device": device, "trainable_parameters": cache["slots"] * (cache["context_width"] + 1),
                     "frozen_test_read": False, "independent_quality_acceptance": False}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "configuration.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != configuration:
            raise ValueError("Terminal run identity changed; use a new version directory.")
        if (output / "end-head-summary.json").exists():
            return _reuse(output, configuration)
    elif any(path.name != "console.log" for path in output.iterdir()):
        raise ValueError("Terminal run output contains unrelated or incomplete artifacts.")
    save_json(config_path, configuration)
    snapshot = output / "source-snapshot"
    if not snapshot.exists():
        snapshot.mkdir()
        for path in Path(__file__).parent.glob("*.py"):
            shutil.copyfile(path, snapshot / path.name)
    set_seed(seed)
    weight = torch.nn.Parameter(torch.zeros((cache["slots"], cache["context_width"], 1), device=device))
    bias = torch.nn.Parameter(torch.zeros(cache["slots"], device=device))
    optimizer = torch.optim.Adam([weight, bias], lr=learning_rate)
    train_loader = DataLoader(training, batch_size=batch_size,
                              sampler=WeightedRandomSampler(training.weights, len(training), replacement=True), num_workers=0)
    validation_loader = DataLoader(validation, batch_size=batch_size, shuffle=False, num_workers=0)
    baseline_all = [(record, predict_cached_end(record, torch.zeros_like(weight), torch.zeros_like(bias), device))
                    for record in records]
    baseline_outputs = [item for item in baseline_all if item[0]["split"] == "validation"]
    baseline_feedback = [item for item in baseline_all if item[0]["split"] == "train"]
    baseline_report = generation_report(baseline_outputs, decoder)
    baseline = refinement_summary(baseline_report)
    save_json(output / "parent-validation.json", baseline_report)
    best, best_epoch, best_decoder, best_report = baseline, 0, copy.deepcopy(decoder), baseline_report
    best_delta = {"delta_weight": weight.detach().cpu().clone(), "delta_bias": bias.detach().cpu().clone()}
    start, stale = 1, 0
    last_path = output / "last.pt"
    if last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=True)
        if state["configuration_sha256"] != file_hash(config_path):
            raise ValueError("Terminal checkpoint identity differs from its configuration.")
        with torch.no_grad():
            weight.copy_(state["delta_weight"].to(device))
            bias.copy_(state["delta_bias"].to(device))
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value) and key != "step":
                    optimizer_state[key] = value.to(device)
        best, best_epoch, best_decoder = state["best_summary"], state["best_epoch"], state["best_decoder"]
        best_delta, best_report = state["best_delta"], state["best_report"]
        start, stale = state["epoch"] + 1, state["stale"]
        torch.set_rng_state(state["torch_rng"])
        if device == "mps":
            torch.mps.set_rng_state(state["mps_rng"])
    (output / "epochs").mkdir(exist_ok=True)
    for epoch in range(start, epochs + 1):
        if stale >= patience:
            break
        started = time.monotonic()
        loss = run_end_epoch(train_loader, weight, bias, device, options, optimizer)
        validation_loss = run_end_epoch(validation_loader, weight, bias, device, options)
        outputs = [(record, predict_cached_end(record, weight, bias, device)) for record in records]
        actual = [item for item in outputs if item[0]["split"] == "validation"]
        feedback = [item for item in outputs if item[0]["split"] == "train"]
        selected_decoder, selected_report, audit = select_end_head_candidate(
            baseline_outputs, actual, decoder, baseline_feedback=baseline_feedback, feedback_outputs=feedback,
            spec=spec, directory=output / "calibration" / f"epoch-{epoch}")
        report = selected_report or generation_report(actual, decoder)
        summary = refinement_summary(report)
        eligible = audit["selected_eligible"]
        improved = eligible and refinement_rank(summary) > refinement_rank(best)
        delta = {"delta_weight": weight.detach().cpu().clone(), "delta_bias": bias.detach().cpu().clone()}
        folded, invariant = fold_end_delta(parent, **delta)
        atomic_torch_save(output / "epochs" / f"epoch-{epoch}.pt",
                          {"configuration_sha256": file_hash(config_path), "epoch": epoch, **delta,
                           "model": folded.state_dict(), "summary": summary, "decoder": selected_decoder or decoder,
                           "eligible": eligible, "non_end_invariance": invariant})
        if improved:
            best, best_epoch, best_decoder, best_report = summary, epoch, selected_decoder, report
            best_delta = delta
        stale = 0 if improved else stale + 1
        checkpoint = {"configuration_sha256": file_hash(config_path), "epoch": epoch, **delta,
                      "best_summary": best, "best_epoch": best_epoch, "best_decoder": best_decoder,
                      "best_delta": best_delta, "best_report": best_report, "stale": stale,
                      "optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state()}
        if device == "mps":
            checkpoint["mps_rng"] = torch.mps.get_rng_state()
        atomic_torch_save(last_path, checkpoint)
        emit(output / "epochs.jsonl", {"event": "terminal_head_epoch", "epoch": epoch, "train_loss": loss,
                                       "validation_loss": validation_loss, "summary": summary,
                                       "eligible": eligible, "selected": improved, "stale": stale,
                                       "best_epoch": best_epoch, "seconds": time.monotonic() - started})
    result = {"status": "parent_retained", "model_version": version, "selected_epoch": 0,
              "baseline": baseline, "selected": baseline, "trainable_parameters": configuration["trainable_parameters"],
              "frozen_test_read": False, "independent_quality_acceptance": False}
    selected_model, fold_proof = fold_end_delta(parent, **best_delta)
    if best_epoch:
        examples = canonical_examples(training, [0, min(len(training) - 1, len(training) // 2)], frontend)
        save_json(output / "full-forward-invariance.json", verify_fold_examples(parent, selected_model, examples))
        identity = {"trained": True, "purpose": configuration["purpose"], "configuration": configuration,
                    "corpus_sha256": cache["prepared_corpus_sha256"], "frontend_sha256": cache["frontend_sha256"],
                    "context_identity": cache["context_identity"], "selectedEpoch": best_epoch,
                    "sourceCheckpoint": {"path": str(output / "epochs" / f"epoch-{best_epoch}.pt"),
                                         "sha256": file_hash(output / "epochs" / f"epoch-{best_epoch}.pt")},
                    "qualityAcceptance": {"status": "not_met", "reason": "validation_only_historical_source_regression"}}
        package = output / "package"
        try:
            export_end_head_package(parent_package, selected_model, package, version=version,
                                    model_id=f"koumori-context-{version}-terminal-s{seed}", decoder=best_decoder,
                                    training=identity, examples=examples)
            expected = [(record, predict_cached_end(record, **best_delta)) for record in records]
            ort_report, comparison, proof = verify_end_package(parent_package, package, records, frontend,
                                                               decoder, best_decoder, spec, expected, cache["slots"])
        except (ValueError, RuntimeError, OSError, Fail, InvalidArgument, InvalidGraph, NoSuchFile, RuntimeException) as error:
            proof = {"passed": False, "verification_error": str(error), "deployment_not_accepted": True}
            comparison = {"eligible": False, "verification_error": str(error)}
            ort_report = {"verification_error": str(error)}
        save_json(output / "selected-ort-validation.json", ort_report)
        save_json(output / "selected-ort-comparison.json", comparison)
        save_json(output / "ort-verification.json", proof)
        if proof["passed"]:
            manifest_path = package / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            manifest["training"]["cpuOrtValidation"] = {**proof, "comparison_sha256": file_hash(output / "selected-ort-comparison.json"),
                                                        "validation_sha256": file_hash(output / "selected-ort-validation.json")}
            save_json(manifest_path, manifest)
            result.update(status="validation_improved", selected_epoch=best_epoch,
                          selected=refinement_summary(ort_report), package=str(package), ort_verified=True,
                          manifest_sha256=file_hash(manifest_path))
            best_report = ort_report
        else:
            if package.exists():
                package.rename(output / "rejected-package-ort")
            result["rejected_candidate"] = {"epoch": best_epoch, "proof": proof}
            best_delta = {"delta_weight": torch.zeros_like(weight).cpu(), "delta_bias": torch.zeros_like(bias).cpu()}
            selected_model, fold_proof = fold_end_delta(parent, **best_delta)
            best_decoder, best_report = decoder, baseline_report
    atomic_torch_save(output / "best.pt", selected_model.state_dict())
    atomic_torch_save(output / "selected-delta.pt", best_delta)
    save_json(output / "selected-decoder.json", best_decoder)
    save_json(output / "selected-validation.json", best_report)
    result.update(configuration_sha256=file_hash(config_path), source_code_sha256=configuration["source_code_sha256"],
                  non_end_weights=fold_proof,
                  completion_artifacts={str(path.relative_to(output)): file_hash(path) for path in output.rglob("*")
                                        if path.is_file() and path.name not in ("console.log", "end-head-summary.json")})
    save_json(output / "end-head-summary.json", result)
    return result
