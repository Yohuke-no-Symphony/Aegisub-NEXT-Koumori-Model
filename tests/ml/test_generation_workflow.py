import hashlib
import json
from unittest.mock import Mock

import pytest

from koumori.data.quarantine import Quarantine
from koumori.ml import generation_workflow as workflow


def save(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return workflow.file_hash(path)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def recording(name, split):
    return {"id": name, "media_sha256": digest(name), "audio_sha256": digest("audio/" + name),
            "source_group_id": name, "split": split, "source_group_evidence": "project_and_verified_audio_overlap"}


def package(path, version, schema, frontend, training):
    path.mkdir(parents=True)
    manifest = {"schemaVersion": schema, "modelVersion": version, "modelId": "id-" + version,
                "training": training, "slots": 3}
    files = {"model": "model.onnx", "decoder": "decoder.json", "frontend": "frontend.json"}
    if schema >= 2:
        manifest.update(encoderInputName="mel", encoderOutputName="hidden", contextInputName="context",
                        architecture="whisper-small-local-fusion-v1")
        files.update(encoder="encoder.onnx", encoderFrontend="encoder-frontend.json", encoderLicense="WHISPER-LICENSE.txt")
    if schema == 3:
        manifest.update(architecture="whisper-small-generation-snap-v1")
        files.update(snapModel="snap-model.onnx")
    for field, name in files.items():
        manifest[field + "File"] = name
        manifest[field + "Sha256"] = save(path / name, frontend if field == "frontend" else name)
    return save(path / "manifest.json", manifest)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path / "工程"
    artifacts = root / "artifacts"
    old, new = artifacts / "prepared/prior", artifacts / "prepared/next"
    frontend = {"normalizationMean": [0.] * 82, "normalizationStd": [1.] * 82, "sampleRate": 16000}
    records = [recording("base", "train"), recording("excluded", "train"),
               recording("dev", "validation"), recording("held", "test")]
    previous_hash = save(old / "corpus.json", {"schema_version": 1, "recordings": [*records, recording("bad", "train")]})
    frontend_hash = save(old / "frontend.json", frontend)
    save(root / "data/quarantine.json", {"schema_version": 1, "items": [{"video_sha256": digest("bad")}]})
    save(new / "corpus.json", {"schema_version": 1, "recordings": [*records, recording("added", "train")],
                               **Quarantine.read(root).metadata()})
    save(new / "frontend.json", {**frontend, "normalizationMean": [1.] * 82})
    training = {"trained": True, "corpus_sha256": previous_hash, "frontend_sha256": frontend_hash}
    acoustic = package(artifacts / "models/acoustic", "acoustic", 1, frontend, training)
    parent = package(artifacts / "models/parent", "parent", 2, frontend,
                     {**training, "calibration": {"initialization": {"manifestSha256": acoustic}}})
    current = package(artifacts / "model", "stable", 3, frontend,
                      {**training, "qualityAcceptance": {"status": "passed"},
                       "configuration": {"parent_manifest_sha256": parent}})
    save(root / "data/generation.json", {"schema_version": 1, "baseline": "stable", "manifest_sha256": current,
                                          "previous": "prior", "acoustic": "acoustic", "parent": "parent",
                                          "exclude": ["excluded"]})
    monkeypatch.setattr(workflow, "refine_generation", Mock(side_effect=AssertionError("unexpected training")))
    return root


def test_preflight_validates_real_pins_and_joint_splits_without_context_or_training(workspace, capsys):
    workflow.main(["--root", str(workspace), "--version", "next"])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "preflight_passed" and not result["training_started"] and not result["installed"]
    assert result["train_base"] == 1 and result["train_extended"] == 2 and result["validation"] == 1
    assert result["excluded"] == result["test"] == result["removed_by_quarantine"] == 1
    assert result["holdout_candidates"] == ["held"] and not result["independent_test_verified"]
    audit = workspace / "artifacts/experiments/next-generation/split-audit.json"
    assert result["audit_path"] == str(audit) and result["audit_sha256"] == workflow.file_hash(audit)
    assert json.loads(audit.read_bytes())["removed_by_quarantine"] == [digest("bad")]
    assert workflow.run_generation(workspace, "next") == result
    assert not (workspace / "artifacts/context").exists() and not (workspace / "artifacts/runs").exists()
    workflow.refine_generation.assert_not_called()


def test_explicit_training_validates_context_and_forwards_the_pinned_paths_only(workspace, monkeypatch):
    store = workspace / "artifacts"
    identity = {"encoder_sha256": workflow.file_hash(store / "model/encoder.onnx"),
                "encoder_frontend_sha256": workflow.file_hash(store / "model/encoder-frontend.json")}
    load = Mock(return_value=({}, [], {}, identity))
    monkeypatch.setattr(workflow, "load_contextual_corpus", load)
    train = Mock(return_value={"status": "parent_retained", "winner": None, "replicated": False})
    monkeypatch.setattr(workflow, "refine_generation", train)
    result = workflow.run_generation(workspace, "next", device="cpu", epochs=3, train=True)
    sources = workflow.GenerationSources(previous=store / "prepared/prior", prepared=store / "prepared/next",
                                         context_root=store / "context/next",
                                         audit=store / "experiments/next-generation/split-audit.json",
                                         acoustic=store / "models/acoustic", parent=store / "models/parent",
                                         deployed=store / "model")
    load.assert_called_once_with(sources.prepared, sources.context_root)
    train.assert_called_once_with(sources, store / "runs/next-generation", device="cpu", epochs=3)
    assert result["training_started"] and not result["installed"] and result["status"] == "parent_retained"
    identity["encoder_sha256"] = digest("other")
    with pytest.raises(ValueError, match="encoder"):
        workflow.run_generation(workspace, "next", train=True)
    train.assert_called_once()


def test_context_is_required_only_for_the_explicit_training_command(workspace, capsys):
    with pytest.raises(SystemExit) as error:
        workflow.main(["--root", str(workspace), "--version", "next", "--train"])
    streams = capsys.readouterr()
    assert error.value.code == 2 and not streams.out and "context" in streams.err
    assert not (workspace / "artifacts/runs").exists()
    workflow.refine_generation.assert_not_called()


def test_revised_exclusions_cannot_override_the_immutable_audit(workspace):
    workflow.run_generation(workspace, "next")
    audit = workspace / "artifacts/experiments/next-generation/split-audit.json"
    original = audit.read_bytes()
    path = workspace / "data/generation.json"
    pin = json.loads(path.read_bytes())
    pin["exclude"] = []
    save(path, pin)
    with pytest.raises(ValueError, match="overwrite"):
        workflow.run_generation(workspace, "next")
    assert audit.read_bytes() == original


@pytest.mark.parametrize("options", [{"train": "false"}, {"epochs": 0}, {"epochs": 13}, {"device": "unsupported"}])
def test_invalid_training_options_fail_before_audit(workspace, options):
    with pytest.raises(ValueError):
        workflow.run_generation(workspace, "next", **options)
    assert not (workspace / "artifacts/experiments").exists()
    workflow.refine_generation.assert_not_called()


@pytest.mark.parametrize("change", ["baseline", "manifest_sha256", "previous", "acoustic", "parent", "exclude"])
def test_invalid_local_pins_rejected_before_publication(workspace, change):
    path = workspace / "data/generation.json"
    pin = json.loads(path.read_bytes())
    pin[change] = {"baseline": "not-current", "manifest_sha256": "a" * 64, "exclude": "base"}.get(change, "../other")
    save(path, pin)
    with pytest.raises(ValueError):
        workflow.run_generation(workspace, "next")
    assert not (workspace / "artifacts/experiments").exists()


@pytest.mark.parametrize("change", ["acceptance", "parent", "acoustic", "corpus", "frontend", "quarantine", "payload"])
def test_broken_baseline_lineage_or_stale_preparation_blocks_training(workspace, change):
    store = workspace / "artifacts"
    if change == "acceptance":
        manifest = store / "model/manifest.json"
        data = json.loads(manifest.read_bytes())
        data["training"]["qualityAcceptance"]["status"] = "not_met"
        path = workspace / "data/generation.json"
        pin = json.loads(path.read_bytes())
        pin["manifest_sha256"] = save(manifest, data)
        save(path, pin)
    elif change in ("parent", "acoustic"):
        path = store / "models" / change / "manifest.json"
        save(path, {**json.loads(path.read_bytes()), "other": 1})
    elif change == "corpus":
        path = store / "prepared/prior/corpus.json"
        save(path, {**json.loads(path.read_bytes()), "other": 1})
    elif change == "frontend":
        save(store / "prepared/next/frontend.json", {"sampleRate": 48000})
    elif change == "quarantine":
        save(workspace / "data/quarantine.json", {"schema_version": 1, "items": []})
    else:
        (store / "model/model.onnx").write_bytes(b"corrupt")
    with pytest.raises(ValueError):
        workflow.run_generation(workspace, "next", train=True)
    workflow.refine_generation.assert_not_called()


@pytest.mark.parametrize("version", ["../outside", "bad/name", r"bad\name", "prior", ""])
def test_invalid_target_versions_are_rejected(workspace, version):
    with pytest.raises(ValueError):
        workflow.run_generation(workspace, version)


def test_symlinked_audit_location_cannot_escape_workspace(workspace, tmp_path):
    target = tmp_path / "outside"
    target.mkdir()
    try:
        (workspace / "artifacts/experiments").symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("directory symlinks unavailable")
    with pytest.raises(ValueError):
        workflow.run_generation(workspace, "next")
    assert not list(target.iterdir())
