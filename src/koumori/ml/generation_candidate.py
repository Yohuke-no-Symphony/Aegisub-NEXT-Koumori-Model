"""Evaluate the frozen development choice using real CPU ONNX and the deployed snap branch."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .candidate_comparison import compare_candidate_outputs, generation_snap_report
from .contextual_calibration import _predict_ort, _snapshot_identity
from .contextual_export import export_contextual_package
from .contextual_training import load_contextual_corpus, predict_contextual_recording
from .decoder import decode
from .domains import evaluation_views, known_intervals
from .end_head_export import _session
from .export import file_hash
from .feedback import load_feedback_spec
from .frontend import save_json
from .generation_inputs import GenerationSources, check_cache, load_generation_inputs
from .generation_snap_export import ARCHITECTURE
from .generation_snap_validation import _package_snapshot
from .generation_training import ARMS
from .local_decoding import refine_local
from .metrics import interval_metrics
from .packages import validate_version
from .prediction_outputs import validate_prediction_outputs
from .selection import refinement_rank


def _read(path):
    return json.loads(path.read_bytes())


def check_frozen_files(active, candidate):
    for filename in ("frontend.json", "encoder-frontend.json", "encoder.onnx", "snap-model.onnx",
                     "decoder.json", "WHISPER-LICENSE.txt"):
        if active[filename] != candidate[filename]:
            raise ValueError(f"Candidate changed frozen payload {filename}.")


def frozen_selection(runs):
    """Use only the original development ranking. A diagnostic may never pass the export gate."""
    if [r["arm"] for r in runs[:len(ARMS)]] != list(ARMS) or any(r["seed"] != 17 for r in runs[:len(ARMS)]):
        raise ValueError("Incomplete or reordered generation experiments.")
    primary = runs[:len(ARMS)]
    winners = [r for r in primary if r["selected"]]
    if not winners:
        if len(runs) != len(primary):
            raise ValueError("Unexpected replicas without a development winner.")
        trial = max(primary, key=lambda x: refinement_rank(x["best_diagnostic"]["summary"]))
        return trial, trial["best_diagnostic"], False
    trial = max(winners, key=lambda x: refinement_rank(x["selected"]["summary"]))
    replicas = runs[len(primary):]
    if replicas and [(r["arm"], r["seed"]) for r in replicas] != [(trial["arm"], 29), (trial["arm"], 43)]:
        raise ValueError("Expected independent replicas at seeds 29 and 43.")
    stable = len(replicas) == 2 and all(r["selected"] and r["selected"]["eligible"] for r in [trial, *replicas])
    return trial, trial["selected"], bool(stable)


def _restore(run: Path, sources: GenerationSources):
    recorded = _read(run / "lineage.json")
    model, training, dev, decoder, split, verified, _ = load_generation_inputs(sources)
    if recorded != verified:
        raise ValueError("Parent or training resources changed after selection.")
    summary = _read(run / "summary.json")
    runs = summary["runs"]
    trial, epoch, stable = frozen_selection(runs)
    if stable != summary["replicated"] or summary["winner"] != (trial if trial["selected"] else None):
        raise ValueError("Winner or replica result changed after selection.")
    configuration = _read(run / "configuration.json")
    _snapshot_identity(run / "source-snapshot", configuration["source_sha256"])
    if configuration["lineage_sha256"] != file_hash(run / "lineage.json"):
        raise ValueError("Training lineage hash mismatch.")
    for row in runs:
        directory = run / f"{row['arm']}-{row['seed']}"
        expected = {**configuration, "arm": row["arm"], "seed": row["seed"], "objective": ARMS[row["arm"]],
                    "recordings": split["train_base" if row["arm"] == "B1" else "train_extended"]}
        if (row != _read(directory / "result.json") or expected != _read(directory / "configuration.json")
                or row["configuration_sha256"] != file_hash(directory / "configuration.json")):
            raise ValueError("Invalid training run or configuration.")
        selected = row["selected"]
        if file_hash(directory / f"epoch-{row['best_diagnostic']['epoch']}.pt") != row["diagnostic_sha256"]:
            raise ValueError("Diagnostic checkpoint changed after training.")
        if selected and file_hash(directory / f"epoch-{selected['epoch']}.pt") != row["checkpoint_sha256"]:
            raise ValueError("Selected checkpoint changed after training.")
    path = run / f"{trial['arm']}-{trial['seed']}" / f"epoch-{epoch['epoch']}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (checkpoint["configuration_sha256"] != trial["configuration_sha256"]
            or checkpoint["epoch"] != epoch["epoch"] or checkpoint["eligible"] != epoch["eligible"]):
        raise ValueError("Checkpoint does not match the selected experiment.")
    state = checkpoint["model"]
    for key, original in model.state_dict().items():
        value = state[key]
        if (original.dtype != value.dtype or not torch.isfinite(value).all()
                or key.startswith("local.") and not torch.equal(value, original)):
            raise ValueError("Invalid generation checkpoint or modified frozen acoustic weights.")
    model.load_state_dict(state, strict=True)
    info = {"arm": trial["arm"], "seed": trial["seed"], "epoch": epoch["epoch"], "replicated": stable,
            "development_eligible": bool(trial["selected"]), "checkpoint_sha256": file_hash(path),
            "lineage_sha256": configuration["lineage_sha256"], "configuration_sha256": trial["configuration_sha256"]}
    return model.eval(), training, dev, decoder, split, info


def stage_generation(run: Path, sources: GenerationSources, stage: Path, version: str):
    """Produce a temporary dual-head package only for verification. No automatic installation."""
    validate_version(version)
    sources.protect(stage)
    model, data, dev, decoder, split, info = _restore(run, sources)
    lineage = _read(run / "lineage.json")
    example, hidden, _, _ = data[0]
    training = {**info, "trained": True, "purpose": "offline_generation_verification",
                "corpus_sha256": lineage["corpus_sha256"], "frontend_sha256": lineage["frontend_sha256"],
                "context_identity": lineage["context_identity"], "parent_corpus_sha256": lineage["parent_corpus_sha256"],
                "qualityAcceptance": {"status": "not_met", "reason": "requires_independent_validation"}}
    manifest = export_contextual_package(model, data.frontend, decoder, sources.context_root / "encoder-package",
                                          stage, f"koumori-generation-{version}", training, model_version=version,
                                          example_features=example[None], example_context=hidden[None])
    active, hashes = _package_snapshot(sources.deployed, True)
    if hashes != lineage["deployed_hashes"]:
        raise ValueError("Deployed package changed during export.")
    for name in ("snap-model.onnx", "decoder.json"):
        shutil.copyfile(sources.deployed / name, stage / name)
    manifest.update(schemaVersion=3, architecture=ARCHITECTURE, decoderSha256=active["decoderSha256"],
                    snapModelFile="snap-model.onnx", snapModelSha256=active["snapModelSha256"],
                    generationSnapExport={"snapModelBitwiseUnchanged": True, "sharedEncoder": True,
                                          "parentManifestSha256": hashes["manifest.json"],
                                          "independentQualityAcceptance": False, "fullValidationVerified": False,
                                          "routing": {"segments": "model.onnx", "boundaries": "snap-model.onnx"}})
    save_json(stage / "manifest.json", manifest)
    check_frozen_files(hashes, _package_snapshot(stage, True)[1])
    return model, data.frontend, dev, decoder, split, info


def score_local(outputs, decoder):
    """Report D1 against identical generation probabilities, with no fitting and no label access in decoding."""
    validate_prediction_outputs(outputs, "validation")
    result = {"default": {}, "local": {}, "changes": {}}
    for record, values in outputs:
        duration = record["duration_seconds"]
        original = decode(values, decoder, duration)
        local, changes = refine_local(values, decoder, original)
        result["changes"][record["id"]] = changes
        for key, segments in (("default", original), ("local", local)):
            branch = result[key]
            predictions = known_intervals(record, segments)
            targets = known_intervals(record, record["segments"])
            branch.setdefault("records", {})[record["id"]] = interval_metrics(targets, predictions)
            for domain, (gold, actual) in evaluation_views(record, predictions).items():
                if gold or actual:
                    branch.setdefault("domains", {}).setdefault(domain, {})[record["id"]] = interval_metrics(gold, actual)
    for branch in [result["default"], result["local"]]:
        for metric in ("f1_50ms", "mean_iou"):
            branch["macro_" + metric] = float(np.mean([row[metric] for row in branch["records"].values()]))
    return result


def feedback_exposure(reviewed_ids, split):
    """Keep known engineering regressions explicit even if the historical recording ID changed."""
    roots = {item["joint_group_id"] for item in split["exposure"] if item["previous_id"] in reviewed_ids}
    current = {item["id"] for item in split["exposure"] if item["joint_group_id"] in roots}
    overlapping_test = current.intersection(split["test"])
    if overlapping_test.difference(split["excluded"]):
        raise ValueError("Historical feedback overlaps a protected test source outside engineering exclusions.")
    return {"current_test_sources": sorted(overlapping_test),
            "engineering_sources": sorted(current.intersection(split["excluded"])),
            "usage": "legacy_reviewed_regression_after_selection", "current_test_features_read": False,
            "independent_evidence": False}


def _historical_sets(sources, previous_context, feedback_manifest, split, frontend, slots):
    """Open reviewed legacy training examples only after selection. Never use new test caches."""
    from .contextual_dataset import ContextualTimingDataset

    _, current, _, _ = load_contextual_corpus(sources.prepared, sources.context_root)
    historical, old, _, identity = load_contextual_corpus(sources.previous, previous_context)
    spec, provenance = load_feedback_spec(feedback_manifest, historical, split["previous_corpus_sha256"])
    active = _read(sources.deployed / "manifest.json")
    if (identity["encoder_sha256"] != active["encoderSha256"]
            or identity["encoder_frontend_sha256"] != active["encoderFrontendSha256"]):
        raise ValueError("Historical feedback cache uses another encoder.")
    reviewed_ids = set(provenance["recording_ids"])
    provenance["historical_exposure"] = feedback_exposure(reviewed_ids, split)
    feedback = [row for row in old if row["id"] in reviewed_ids]
    regression = [row for row in current if row["id"] in split["regression"]]
    if (len(regression) != len(split["regression"]) or any(row["split"] != "validation" for row in regression)
            or len(feedback) != len(reviewed_ids) or any(row["split"] != "train" for row in feedback)):
        raise ValueError("Missing or invalid reviewed training or historical validation records.")
    for row in regression + feedback:
        check_cache(row)
    for rows, scope in ((regression, "validation"), (feedback, "train")):
        ContextualTimingDataset(rows, frontend, slots, scope)
    return regression, feedback, spec, provenance


def _verify(sources, stage, model, records, frontend):
    manifest, staged_files = _package_snapshot(stage, True)
    _, original = _package_snapshot(sources.deployed, True)
    check_frozen_files(original, staged_files)
    slots = model.slots
    parent = _session(sources.deployed / "model.onnx", slots)
    generation = _session(stage / "model.onnx", slots)
    snap = _session(stage / "snap-model.onnx", slots)
    old, candidate, boundaries, errors = [], [], [], {}
    for record in records:
        previous = _predict_ort(parent, record, frontend, slots)
        predicted = _predict_ort(generation, record, frontend, slots)
        frozen = _predict_ort(snap, record, frontend, slots)
        expected = predict_contextual_recording(model, record, frontend, "cpu")
        if not np.allclose(predicted, expected, atol=1e-5, rtol=1e-4):
            raise ValueError(f"CPU ONNX / PyTorch parity failed for {record['id']}.")
        errors[record["id"]] = float(np.max(np.abs(predicted - expected)))
        old.append((record, previous))
        candidate.append((record, predicted))
        boundaries.append((record, frozen))
    if _package_snapshot(sources.deployed, True)[1] != original or _package_snapshot(stage, True)[1] != staged_files:
        raise ValueError("Models changed during CPU verification.")
    return old, candidate, boundaries, errors, manifest


def _compare(outputs, decoder, spec=None, reviewed=None):
    old, candidate, snap = outputs
    options = {}
    if spec is not None:
        previous_feedback, candidate_feedback, feedback_snap = reviewed
        options = {"feedback_spec": spec, "baseline_feedback_outputs": previous_feedback,
                   "candidate_feedback_outputs": candidate_feedback, "baseline_feedback_snap_outputs": feedback_snap,
                   "candidate_feedback_snap_outputs": feedback_snap}
    return compare_candidate_outputs(old, candidate, decoder, decoder, baseline_snap_outputs=snap,
                                     candidate_snap_outputs=snap, **options)


def build_generation_candidate(run: Path, previous_context: Path, feedback_manifest: Path, output: Path, *, version: str):
    """Verify one frozen choice. Failed trials keep reports only and cannot overwrite a deployed package."""
    validate_version(version)
    sources = GenerationSources(**{k: Path(v) for k, v in _read(run / "lineage.json")["sources"].items()})
    sources.protect(output)
    if any(output.resolve().is_relative_to(p.resolve()) for p in (run, previous_context)):
        raise ValueError("Verification output must be separate from the run and previous cache.")
    output.mkdir(parents=True)
    with TemporaryDirectory(prefix=".verification-", dir=output) as temp:
        stage = Path(temp) / "package"
        model, frontend, dev, decoder, split, choice = stage_generation(run, sources, stage, version)
        regression, feedback, spec, provenance = _historical_sets(
            sources, previous_context, feedback_manifest, split, frontend, model.slots)
        old, candidate, snap, errors, manifest = _verify(sources, stage, model, regression + feedback, frontend)
        results = (old, candidate, snap)
        development_ids = {row["id"] for row in dev}
        development = tuple([item for item in rows[:len(regression)] if item[0]["id"] in development_ids]
                            for rows in results)
        if len(development[0]) != len(development_ids):
            raise ValueError("Development set does not match the recorded validation set.")
        historical = tuple(rows[:len(regression)] for rows in results)
        reviewed = tuple(rows[len(regression):] for rows in results)
        dev_report = _compare(development, decoder)
        regression_report = _compare(historical, decoder, spec, reviewed)
        save_json(output / "development.json", dev_report)
        save_json(output / "regression.json", regression_report)
        save_json(output / "generation.json", generation_snap_report(historical[1], historical[2], decoder))
        save_json(output / "local-decoding.json", {
            "parent": score_local(development[0], decoder), "trial": score_local(development[1], decoder)})
        eligible = choice["replicated"] and dev_report["eligible"] and regression_report["eligible"]
        result = {"status": "validation_candidate" if eligible else "parent_retained", "choice": choice,
                  "development_passed": dev_report["eligible"], "historical_regression_passed": regression_report["eligible"],
                  "historical_exposure": split["regression_previously_trained"], "feedback": provenance,
                  "independent_quality_acceptance": False, "installed": False, "onnx_max_absolute_errors": errors,
                  "generation_sha256": manifest["modelSha256"], "snap_sha256": manifest["snapModelSha256"]}
        if eligible:
            manifest["generationSnapExport"]["fullValidationVerified"] = True
            manifest["training"]["purpose"] = "validation_only_generation_candidate"
            manifest["training"]["cpuOrtValidation"] = {"maxAbsoluteError": max(errors.values()),
                                                        "reviewedFeedbackPassed": True}
            save_json(stage / "manifest.json", manifest)
            check_frozen_files(_package_snapshot(sources.deployed, True)[1], _package_snapshot(stage, True)[1])
            stage.rename(output / "package")
        save_json(output / "verification.json", result)
    return result
