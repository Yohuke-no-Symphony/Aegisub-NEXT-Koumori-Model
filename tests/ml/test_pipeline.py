"""Versioned orchestration must keep current models intact until an entire run succeeds."""

import json
from importlib import import_module

import pytest


def test_history_uses_content_identity_and_prior_exposure_not_renamed_paths(tmp_path):
    pipeline = import_module("koumori.ml.pipeline")
    source = {"items": [{"video_sha256": "a" * 64, "previous_split": "train"},
                        {"video_sha256": "b" * 64}]}
    records = [{"id": "renamed-test", "media_sha256": "a" * 64, "source_group_id": "g1", "split": "test"},
               {"id": "train", "media_sha256": "b" * 64, "source_group_id": "g2", "split": "train"}]
    result = pipeline.source_history(records, source, tmp_path, "2026.10.23.1")
    assert result["independentTestVerified"] is False
    assert result["previouslySeenTestSources"] == 1
    assert result["sourceExposure"][0]["mediaSha256"] == "a" * 64


def test_prior_version_registry_marks_reused_test_content_as_seen(tmp_path):
    pipeline = import_module("koumori.ml.pipeline")
    previous = tmp_path / "models" / "older"
    previous.mkdir(parents=True)
    previous.joinpath("manifest.json").write_text(json.dumps({"modelVersion": "older", "training": {
        "evaluationContext": {"sourceExposure": [{"mediaSha256": "a" * 64, "split": "train"}]}}}))
    records = [{"id": "test", "media_sha256": "a" * 64, "source_group_id": "g", "split": "test"}]
    result = pipeline.source_history(records, {"items": [{"video_sha256": "a" * 64}]}, tmp_path, "newer")
    assert result["independentTestVerified"] is False
    assert result["priorModelVersions"] == ["older"]


@pytest.mark.parametrize("history", ["registry", "source_manifest"])
def test_history_keeps_a_new_cut_of_an_exposed_source_group_out_of_independent_test(tmp_path, history):
    pipeline = import_module("koumori.ml.pipeline")
    source = {"items": [{"video_sha256": "b" * 64}]}
    records = [{"id": "new-cut", "media_sha256": "b" * 64, "source_group_id": "shared", "split": "test"}]
    if history == "registry":
        previous = tmp_path / "models/older"
        previous.mkdir(parents=True)
        previous.joinpath("manifest.json").write_text(json.dumps({"modelVersion": "older", "training": {
            "evaluationContext": {"sourceExposure": [{"mediaSha256": "a" * 64, "sourceGroupId": "shared"}]}}}))
    else:
        source["items"].append({"video_sha256": "a" * 64, "previous_split": "train"})
        records.append({"id": "exposed", "media_sha256": "a" * 64, "source_group_id": "shared", "split": "test"})
    result = pipeline.source_history(records, source, tmp_path, "newer")
    assert result["independentTestVerified"] is False
    assert result["sourceExposure"][0]["previouslySeen"] is True


def test_missing_prior_provenance_cannot_certify_an_independent_test(tmp_path):
    pipeline = import_module("koumori.ml.pipeline")
    previous = tmp_path / "models/older"
    previous.mkdir(parents=True)
    previous.joinpath("manifest.json").write_text(json.dumps({"modelVersion": "older", "training": {
        "evaluationContext": None}}))
    records = [{"id": "test", "media_sha256": "a" * 64, "source_group_id": "g", "split": "test"}]
    result = pipeline.source_history(records, {"items": [{"video_sha256": "a" * 64}]}, tmp_path, "newer")
    assert result["independentTestVerified"] is False
    assert result["unresolvedPriorVersions"] == ["older"]


def test_pipeline_paths_stay_inside_artifacts_and_version_cannot_escape(tmp_path):
    pipeline = import_module("koumori.ml.pipeline")
    paths = pipeline.pipeline_paths(tmp_path, "2026.10.23.1")
    assert paths["stable"] == tmp_path / "artifacts/model"
    assert paths["run"] == tmp_path / "artifacts/runs/2026.10.23.1"
    assert paths["corpus"] == tmp_path / "artifacts/corpora/2026.10.23.1"
    with pytest.raises(ValueError):
        pipeline.pipeline_paths(tmp_path, "../outside")


def test_training_failure_never_calls_publication_or_overwrites_stable_model(tmp_path, monkeypatch):
    pipeline = import_module("koumori.ml.pipeline")
    source = tmp_path / "data/source-manifest.json"
    source.parent.mkdir()
    source.write_text(json.dumps({"items": []}))
    config = tmp_path / "configs/corpus.json"
    config.parent.mkdir()
    config.write_text(json.dumps({"source_manifest": "../data/source-manifest.json"}))
    stable = tmp_path / "artifacts/model"
    stable.mkdir(parents=True)
    stable.joinpath("keep").write_text("original")
    monkeypatch.setattr(pipeline, "prepare_corpus", lambda *args, **kwargs: {})
    monkeypatch.setattr(pipeline, "load_corpus", lambda *args: [
        {"id": "train", "capacity": 3, "split": "train", "segments": []}])
    monkeypatch.setattr(pipeline, "prepare_features", lambda *args: {})
    monkeypatch.setattr(pipeline, "real_overfit", lambda *args, **kwargs: {"passed": True})

    def failed_training(*args, **kwargs):
        assert kwargs["version"] == "2026.10.23.1"
        raise RuntimeError("training failed")

    def forbidden_publication(*args, **kwargs):
        raise AssertionError("Failed training must never publish a package.")

    monkeypatch.setattr(pipeline, "train", failed_training)
    monkeypatch.setattr(pipeline, "publish_package", forbidden_publication)
    with pytest.raises(RuntimeError, match="training failed"):
        pipeline.run_pipeline(tmp_path, "2026.10.23.1", config=config, device="cpu")
    assert stable.joinpath("keep").read_text() == "original"
    state = json.loads(tmp_path.joinpath("artifacts/runs/2026.10.23.1/pipeline.json").read_text())
    assert state["status"] == "failed"
    assert "train" not in state["completedStages"]
    assert not tmp_path.joinpath("artifacts/runs/2026.10.23.1/.pipeline.lock").exists()


def test_pipeline_rejects_source_changes_before_training_or_publication(tmp_path, monkeypatch):
    pipeline = import_module("koumori.ml.pipeline")
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"items": []}))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"source_manifest": "source.json"}))
    hashes = iter(["initial", "changed"])
    monkeypatch.setattr(pipeline, "source_hash", lambda: next(hashes))
    monkeypatch.setattr(pipeline, "prepare_corpus", lambda *args, **kwargs: {})

    def forbidden(*args, **kwargs):
        raise AssertionError("Changed source must stop before training or publication.")

    monkeypatch.setattr(pipeline, "load_corpus", forbidden)
    monkeypatch.setattr(pipeline, "train", forbidden)
    monkeypatch.setattr(pipeline, "publish_package", forbidden)
    with pytest.raises(ValueError, match="source code changed"):
        pipeline.run_pipeline(tmp_path, "source-change-test", config=config, device="cpu")
    assert not tmp_path.joinpath("artifacts/model").exists()
    assert not tmp_path.joinpath("artifacts/runs/source-change-test/.pipeline.lock").exists()
