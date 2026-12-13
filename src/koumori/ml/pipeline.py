"""One version-bound corpus, training, regression evaluation and local model delivery."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from ..data.curated import resolve_config_path
from ..data.prepare import prepare_corpus
from ..data.quarantine import Quarantine, check_prepared
from ..data.splits import training_sources, verify_training_sources
from .data import load_corpus, prepare_features
from .export import file_hash
from .frontend import make_frontend, save_json
from .model import LOSS_OBJECTIVE
from .packages import publish_package, validate_version
from .train import finalize, real_overfit, source_hash, train


def pipeline_paths(workspace: Path, version: str) -> dict[str, Path]:
    validate_version(version)
    artifacts = workspace / "artifacts"
    return {"artifacts": artifacts, "corpus": artifacts / "corpora" / version,
            "prepared": artifacts / "prepared" / version, "run": artifacts / "runs" / version,
            "overfit": artifacts / "runs" / version / "overfit", "stable": artifacts / "model"}


def source_history(recordings: list[dict], manifest: dict, artifacts: Path, version: str) -> dict:
    entries = {item["video_sha256"]: item for item in manifest["items"]}
    previous_hashes, previous_groups, prior_versions, unresolved_versions = set(), set(), [], []
    for entry in entries.values():
        if entry.get("previous_split"):
            previous_hashes.add(entry["video_sha256"])
            if entry.get("previous_source_group_id"):
                previous_groups.add(entry["previous_source_group_id"])
    for recording in recordings:
        if recording.get("media_sha256") in previous_hashes and recording.get("source_group_id"):
            previous_groups.add(recording["source_group_id"])
    for path in sorted((artifacts / "models").glob("*/manifest.json")):
        previous = json.loads(path.read_text())
        if previous.get("modelVersion") == version:
            continue
        previous_version = previous.get("modelVersion", path.parent.name)
        prior_versions.append(previous_version)
        exposures = (previous.get("training", {}).get("evaluationContext") or {}).get("sourceExposure", [])
        if exposures:
            previous_hashes.update(item["mediaSha256"] for item in exposures if item.get("mediaSha256"))
            previous_groups.update(item[key] for item in exposures for key in ("sourceGroupId", "historicalSourceGroupId")
                                   if item.get(key))
        else:
            unresolved_versions.append(previous_version)
    exposures = []
    for recording in recordings:
        digest = recording.get("media_sha256")
        entry = entries.get(digest, {})
        historical_group = entry.get("previous_source_group_id")
        seen = bool(entry.get("previous_split") or digest in previous_hashes or historical_group in previous_groups
                    or recording.get("source_group_id") in previous_groups)
        exposures.append({"recordingId": recording["id"], "mediaSha256": digest,
                          "sourceGroupId": recording.get("source_group_id"), "split": recording["split"],
                          "previousSplit": entry.get("previous_split"),
                          "historicalSourceGroupId": historical_group, "previouslySeen": seen})
    tests = [item for item in exposures if item["split"] == "test"]
    seen_count = sum(item["previouslySeen"] for item in tests)
    independent = bool(tests) and seen_count == 0 and not unresolved_versions and all(item["mediaSha256"] for item in tests)
    return {"independentTestVerified": independent, "testSourceCount": len(tests),
            "previouslySeenTestSources": seen_count, "priorModelVersions": prior_versions,
            "unresolvedPriorVersions": unresolved_versions,
            "evaluationPurpose": "independent_holdout" if independent else "historical_source_regression",
            "sourceExposure": exposures}


@contextmanager
def pipeline_lock(path: Path, version: str):
    token = {"schemaVersion": 1, "version": version, "pid": os.getpid(), "token": uuid4().hex}
    for attempt in range(2):
        try:
            stream = path.open("x")
            break
        except FileExistsError:
            previous = json.loads(path.read_text())
            if attempt or previous.get("schemaVersion") != 1 or previous.get("version") != version:
                raise ValueError(f"Conflicting pipeline lock: {path}") from None
            try:
                os.kill(previous["pid"], 0)
            except ProcessLookupError:
                if json.loads(path.read_text()) == previous:
                    path.unlink()
            else:
                raise ValueError(f"This model version is already running (PID {previous['pid']}).") from None
    with stream:
        json.dump(token, stream)
    try:
        yield
    finally:
        if path.exists() and json.loads(path.read_text()) == token:
            path.unlink()


def run_pipeline(workspace: Path, version: str, *, config: Path | None = None, device: str = "mps",
                 seeds: list[int] | None = None, epochs: int = 80, patience: int = 10,
                 batch_size: int = 8, objective: str = LOSS_OBJECTIVE) -> dict:
    workspace = workspace.resolve()
    paths = pipeline_paths(workspace, version)
    config = (config or workspace / "configs/corpus.json").resolve()
    configuration = json.loads(config.read_text())
    if not configuration.get("source_manifest"):
        raise ValueError("Versioned training requires an explicit curated source_manifest.")
    source_manifest = resolve_config_path(config, configuration["source_manifest"])
    source = json.loads(source_manifest.read_text())
    quarantine = Quarantine.read(config.parent.parent)
    train_only = training_sources(config.parent.parent)
    if (paths["prepared"] / "corpus.json").exists():
        check_prepared(paths["prepared"], config.parent.parent)
    parameters = {"seeds": seeds or [17, 29, 43], "epochs": epochs, "patience": patience,
                  "batch_size": batch_size, "device": device, "loss_objective": objective}
    identity = {"config_sha256": file_hash(config), "source_manifest_sha256": file_hash(source_manifest),
                "quarantine_sha256": quarantine.sha256, "training_only_media": sorted(train_only),
                "source_code_sha256": source_hash(), "parameters": parameters}
    paths["run"].mkdir(parents=True, exist_ok=True)
    state_path = paths["run"] / "pipeline.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "schemaVersion": 1, "modelVersion": version, "inputIdentity": identity, "completedStages": []}
    if state.get("modelVersion") != version or state.get("inputIdentity") != identity:
        raise ValueError("Pipeline inputs or training parameters changed; choose a new --version.")

    def complete(stage):
        if stage not in state["completedStages"]:
            state["completedStages"].append(stage)
        state["status"] = stage
        save_json(state_path, state)
        print(json.dumps({"event": "pipeline_stage_complete", "version": version, "stage": stage}), flush=True)

    def assert_inputs():
        quarantine.check_current()
        if train_only != training_sources(config.parent.parent):
            raise ValueError("Training source selection changed during processing.")
        if file_hash(config) != identity["config_sha256"] or file_hash(source_manifest) != identity["source_manifest_sha256"]:
            raise ValueError("Curated source/config changed during this versioned run.")
        if source_hash() != identity["source_code_sha256"]:
            raise ValueError("ML source code changed during this versioned run.")

    with pipeline_lock(paths["run"] / ".pipeline.lock", version):
        save_json(state_path, state)
        try:
            prepare_corpus(config, workspace=paths["corpus"], extract=True, fingerprints=True)
            assert_inputs()
            complete("data")
            manifests = paths["corpus"] / "data/manifests"
            recordings = load_corpus(paths["corpus"], manifests / "recordings.jsonl", manifests / "segments.jsonl")
            quarantine.check_recordings(recordings)
            verify_training_sources(recordings, train_only)
            frontend = prepare_features(recordings, make_frontend(), paths["prepared"] / "features")
            quarantine.check_current()
            save_json(paths["prepared"] / "frontend.json", frontend)
            save_json(paths["prepared"] / "corpus.json", {"schema_version": 1, "model_version": version,
                                                         "recordings": recordings, **quarantine.metadata()})
            complete("prepare")
            context = source_history(recordings, source, paths["artifacts"], version)
            context["sourceManifestSha256"] = identity["source_manifest_sha256"]
            audit = paths["artifacts"] / "tests" / version / "dataset-history.json"
            if audit.exists():
                context["historicalAuditSha256"] = file_hash(audit)
            context_path = paths["run"] / "source-history.json"
            if context_path.exists() and json.loads(context_path.read_text()) != context:
                raise ValueError("Historical source exposure changed; choose a new --version.")
            save_json(context_path, context)
            assert_inputs()
            slots = max(3, max(item["capacity"] for item in recordings))
            if "overfit" not in state["completedStages"]:
                real_overfit(recordings, frontend, slots, device, paths["overfit"], 100, objective)
                complete("overfit")
            frozen = paths["run"] / "evaluation-freeze.json"
            if not frozen.exists():
                quarantine.check_current()
                train(paths["prepared"], paths["run"], parameters["seeds"], epochs, patience,
                      batch_size, device, objective=objective, version=version)
            complete("train")
            assert_inputs()
            finalize(paths["prepared"], paths["run"], device, version=version,
                     independent_test=context["independentTestVerified"], evaluation_context=context)
            complete("finalize")
            assert_inputs()
            delivery = publish_package(paths["run"] / "package", paths["artifacts"], version)
            state["delivery"] = delivery
            complete("complete")
            return {"version": version, "paths": {key: str(path) for key, path in paths.items()},
                    "delivery": delivery, "independentTestVerified": context["independentTestVerified"]}
        except BaseException as error:
            state.update(status="failed", error=f"{type(error).__name__}: {error}")
            save_json(state_path, state)
            raise
