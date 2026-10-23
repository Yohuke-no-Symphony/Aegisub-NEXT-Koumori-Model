"""Owner acceptance keeps original evidence and creates a byte-identical model version."""

import copy
import hashlib
import json
from pathlib import Path

import onnx
import pytest
from onnx import TensorProto, helper

from koumori.ml import acceptance
from koumori.ml.acceptance import accept_package, main
from koumori.ml.packages import _inspect_package, _payload_bindings, publish_package


def make_trained_package(directory: Path, schema: int = 3) -> Path:
    directory.mkdir(parents=True)
    graph = helper.make_graph(
        [helper.make_node("Add", ["input", "weight"], ["output"])], "trained-test-model",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1])],
        [helper.make_tensor("weight", TensorProto.FLOAT, [1], [0.25])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.checker.check_model(model)
    (directory / "model.onnx").write_bytes(model.SerializeToString())
    (directory / "frontend.json").write_text('{"schemaVersion":1,"normalization":[1,2]}', encoding="utf-8")
    (directory / "decoder.json").write_text('{"default":{"snapEndThreshold":0.25}}', encoding="utf-8")
    manifest = {
        "schemaVersion": schema, "modelId": "koumori-generation-snap-v1", "modelVersion": "v1",
        "independentTestVerified": False,
        "training": {"trained": True, "purpose": "corrected_recording_training",
                     "independentTestVerified": False, "corpus_sha256": "c" * 64,
                     "configuration": {"model_version": "v1", "independent_quality_acceptance": False},
                     "sourceCheckpoint": {"path": "training/epochs/epoch-1.pt", "sha256": "a" * 64},
                     "qualityAcceptance": {"status": "not_met", "reason": "independent_test_not_verified",
                                           "automaticTargetsPassed": False, "metrics": {"f1": 0.74}}}}
    if schema in (2, 3):
        manifest.update(architecture="whisper-small-local-fusion-v1" if schema == 2 else
                        "whisper-small-generation-snap-v1", encoderInputName="mel", encoderOutputName="hidden",
                        contextInputName="context")
        (directory / "encoder.onnx").write_bytes(model.SerializeToString())
        (directory / "encoder-frontend.json").write_text('{"schemaVersion":1}', encoding="utf-8")
        (directory / "WHISPER-LICENSE.txt").write_text("MIT license test payload", encoding="utf-8")
    if schema == 3:
        (directory / "snap-model.onnx").write_bytes(model.SerializeToString())
    for prefix, filename in _payload_bindings(manifest):
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    save_manifest(directory, manifest)
    return directory


def save_manifest(directory: Path, manifest: dict) -> None:
    (directory / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")


def contents(directory: Path) -> dict:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


def identities(directory: Path) -> dict:
    return {path.name: (path.stat().st_ino, path.stat().st_mtime_ns) for path in directory.iterdir()}


def promote(source: Path, output: Path, **kwargs) -> dict:
    return accept_package(source, output, version="v2", reviewer="project_owner", reason="已经基本可用", **kwargs)


@pytest.mark.parametrize("schema", [1, 2, 3])
def test_owner_approval_preserves_real_payload_bytes_and_all_training_facts(tmp_path, schema):
    source = make_trained_package(tmp_path / "source", schema)
    original = contents(source)
    original_identities = identities(source)
    previous = json.loads(original["manifest.json"])
    output = tmp_path / "approved"

    manifest = promote(source, output)

    assert _inspect_package(output, "v2", managed=True)["manifest"] == manifest
    assert contents(source) == original
    assert identities(source) == original_identities
    assert set(contents(output)) == set(original)
    assert {key: value for key, value in contents(output).items() if key != "manifest.json"} == {
        key: value for key, value in original.items() if key != "manifest.json"}
    assert manifest["modelVersion"] == "v2"
    assert manifest["modelId"] == "koumori-generation-snap-v2"
    assert manifest["training"]["qualityAcceptance"] == {
        "status": "passed", "method": "project_owner_review", "reviewer": "project_owner", "reason": "已经基本可用",
        "sourceManifestSha256": hashlib.sha256(original["manifest.json"]).hexdigest(),
        "sourceModelId": previous["modelId"], "sourceModelVersion": "v1",
        "previousQualityAcceptance": previous["training"]["qualityAcceptance"]}
    expected = copy.deepcopy(previous)
    expected["modelVersion"] = manifest["modelVersion"]
    expected["modelId"] = manifest["modelId"]
    expected["training"]["qualityAcceptance"] = manifest["training"]["qualityAcceptance"]
    assert manifest == expected
    assert manifest["training"]["independentTestVerified"] is False
    assert manifest["independentTestVerified"] is False
    assert not list(output.parent.glob(".*.acceptance-*.staging"))


def test_repeated_acceptance_is_deterministic_and_does_not_rewrite_files(tmp_path):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    first = promote(source, output)
    before, before_identities = contents(output), identities(output)

    assert promote(source, output) == first
    assert contents(output) == before
    assert identities(output) == before_identities
    assert not list(output.parent.glob(".*.acceptance-*.staging"))


@pytest.mark.parametrize("change", ["reason", "reviewer", "source"])
def test_existing_decision_is_bound_to_source_and_owner_review(tmp_path, change):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    promote(source, output)
    before = contents(output)
    arguments = {"version": "v2", "reviewer": "project_owner", "reason": "已经基本可用"}
    if change == "source":
        manifest = json.loads((source / "manifest.json").read_text())
        manifest["training"]["selectedEpoch"] = 2
        save_manifest(source, manifest)
    else:
        arguments[change] = "另一位审核成员" if change == "reviewer" else "人工验证后接受其实际表现"
    with pytest.raises(FileExistsError, match="different source or review"):
        accept_package(source, output, **arguments)
    assert contents(output) == before


@pytest.mark.parametrize("target", ["source", "output"])
@pytest.mark.parametrize("filename", ["model.onnx", "snap-model.onnx", "encoder.onnx", "decoder.json"])
def test_payload_tampering_is_rejected_without_repair_or_overwrite(tmp_path, target, filename):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    if target == "output":
        promote(source, output)
    altered = (source if target == "source" else output) / filename
    altered.write_bytes(b"corrupt")
    before = contents(source if target == "source" else output)

    with pytest.raises(ValueError, match="hash"):
        promote(source, output)

    assert contents(source if target == "source" else output) == before
    if target == "source":
        assert not output.exists()


@pytest.mark.parametrize("training", [None, {}, {"trained": False}, {"trained": "true"}, {"trained": 1},
                                      {"trained": True, "purpose": "synthetic_contract_fixture"},
                                      {"trained": True, "configuration": {"purpose": "fixture_only"}},
                                      {"trained": True, "fixtureOnly": True}])
def test_untrained_and_fixture_packages_cannot_be_owner_approved(tmp_path, training):
    source = make_trained_package(tmp_path / "source")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["training"] = training
    save_manifest(source, manifest)
    with pytest.raises(ValueError, match="trained|fixture"):
        promote(source, tmp_path / "approved")
    assert not (tmp_path / "approved").exists()


@pytest.mark.parametrize("reason", [None, "", " ", "ok", "pass", "approved", "approved!", "通过", "....", "abcd\nreason",
                                    "abcd\x00reason", "abcd\u200breason"])
def test_unclear_or_control_character_reasons_are_rejected(tmp_path, reason):
    source = make_trained_package(tmp_path / "source")
    with pytest.raises(ValueError, match="reason"):
        accept_package(source, tmp_path / "approved", version="v2", reviewer="project_owner", reason=reason)
    assert not (tmp_path / "approved").exists()


@pytest.mark.parametrize("reviewer", [None, "", " ", "____", "owner\nuser"])
def test_review_requires_an_explicit_reviewer_identity(tmp_path, reviewer):
    source = make_trained_package(tmp_path / "source")
    with pytest.raises(ValueError, match="reviewer"):
        accept_package(source, tmp_path / "approved", version="v2", reviewer=reviewer, reason="已经基本可用")


@pytest.mark.parametrize("relative", ["source", "source/approved", ".", "source/../source"])
def test_output_cannot_replace_or_overlap_source(tmp_path, relative):
    source = make_trained_package(tmp_path / "source")
    before = contents(source)
    with pytest.raises(ValueError, match="separate"):
        promote(source, tmp_path / relative)
    assert contents(source) == before


def test_source_version_is_immutable_and_unsafe_new_versions_are_rejected(tmp_path):
    source = make_trained_package(tmp_path / "source")
    before = contents(source)
    for version in ("v1", "../v2", "v2/other", "v2\\other", ""):
        with pytest.raises(ValueError, match="version"):
            accept_package(source, tmp_path / "approved", version=version, reviewer="owner", reason="已经基本可用")
    assert contents(source) == before
    assert not (tmp_path / "approved").exists()


@pytest.mark.parametrize("linked_target", ["source", "output", "output_parent", "payload"])
def test_linked_sources_outputs_and_payloads_are_rejected(tmp_path, linked_target):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    if linked_target == "source":
        linked = tmp_path / "source-link"
        linked.symlink_to(source, target_is_directory=True)
        source = linked
    elif linked_target == "output":
        output.symlink_to(tmp_path / "missing", target_is_directory=True)
    elif linked_target == "output_parent":
        linked = tmp_path / "parent-link"
        linked.symlink_to(tmp_path, target_is_directory=True)
        output = linked / "approved"
    else:
        payload = source / "snap-model.onnx"
        actual = tmp_path / "snap.onnx"
        payload.rename(actual)
        payload.symlink_to(actual)
    with pytest.raises(ValueError, match="linked|real directory|regular"):
        promote(source, output)
    assert not (tmp_path / "approved" / "manifest.json").exists()


def test_unknown_existing_output_is_preserved(tmp_path):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    output.mkdir()
    (output / "keep.txt").write_text("existing user data")
    with pytest.raises(ValueError, match="regular"):
        promote(source, output)
    assert contents(output) == {"keep.txt": b"existing user data"}


def test_valid_rewritten_manifest_is_not_silently_reaccepted(tmp_path):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    manifest = promote(source, output)
    save_manifest(output, manifest)
    before = contents(output)
    with pytest.raises(FileExistsError, match="different source or review"):
        promote(source, output)
    assert contents(output) == before


def test_hardlinked_payload_is_rejected_without_touching_original(tmp_path):
    source = make_trained_package(tmp_path / "source")
    linked = tmp_path / "linked-snap.onnx"
    linked.hardlink_to(source / "snap-model.onnx")
    before = contents(source)
    with pytest.raises(ValueError, match="regular"):
        promote(source, tmp_path / "approved")
    assert contents(source) == before
    assert linked.read_bytes() == before["snap-model.onnx"]


def test_copy_failure_removes_only_owned_stage_and_preserves_source(tmp_path, monkeypatch):
    source = make_trained_package(tmp_path / "source")
    before = contents(source)
    copyfile = acceptance.shutil.copyfile

    def fail_snap_copy(source_path, destination):
        if source_path.name == "snap-model.onnx":
            Path(destination).write_bytes(b"partial")
            raise OSError("simulated snap copy failure")
        return copyfile(source_path, destination)

    monkeypatch.setattr(acceptance.shutil, "copyfile", fail_snap_copy)
    with pytest.raises(OSError, match="snap copy failure"):
        promote(source, tmp_path / "approved")
    assert contents(source) == before
    assert not (tmp_path / "approved").exists()
    assert not list(tmp_path.glob(".*.acceptance-*.staging"))


def test_changed_source_manifest_during_copy_rejects_complete_stage(tmp_path, monkeypatch):
    source = make_trained_package(tmp_path / "source")
    copyfile = acceptance.shutil.copyfile

    def change_source(source_path, destination):
        result = copyfile(source_path, destination)
        if source_path.name == "snap-model.onnx":
            manifest = json.loads((source / "manifest.json").read_text())
            manifest["training"]["selectedEpoch"] = 3
            save_manifest(source, manifest)
        return result

    monkeypatch.setattr(acceptance.shutil, "copyfile", change_source)
    with pytest.raises(ValueError, match="source changed"):
        promote(source, tmp_path / "approved")
    assert not (tmp_path / "approved").exists()
    assert not list(tmp_path.glob(".*.acceptance-*.staging"))


def test_concurrently_created_output_is_not_replaced(tmp_path, monkeypatch):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"
    copyfile = acceptance.shutil.copyfile

    def create_output(source_path, destination):
        result = copyfile(source_path, destination)
        if source_path.name == "snap-model.onnx":
            output.mkdir()
            (output / "keep.txt").write_bytes(b"created concurrently")
        return result

    monkeypatch.setattr(acceptance.shutil, "copyfile", create_output)
    with pytest.raises(FileExistsError, match="appeared"):
        promote(source, output)
    assert contents(output) == {"keep.txt": b"created concurrently"}
    assert not list(tmp_path.glob(".*.acceptance-*.staging"))


def test_legacy_id_and_absent_previous_quality_decision_have_explicit_provenance(tmp_path):
    source = make_trained_package(tmp_path / "source", schema=1)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["modelId"] = "legacy-trained-model"
    del manifest["modelVersion"]
    del manifest["training"]["qualityAcceptance"]
    save_manifest(source, manifest)
    result = promote(source, tmp_path / "approved")
    assert result["modelId"] == "legacy-trained-model-accepted-v2"
    decision = result["training"]["qualityAcceptance"]
    assert decision["sourceModelVersion"] is None
    assert decision["previousQualityAcceptance"] is None


def test_cli_without_artifacts_only_creates_reviewed_package(tmp_path, capsys, monkeypatch):
    source = make_trained_package(tmp_path / "source")
    output = tmp_path / "approved"

    def forbid_publication(*args):
        raise AssertionError("Publication was not requested")

    monkeypatch.setattr(acceptance, "publish_package", forbid_publication)
    main(["--package", str(source), "--output", str(output), "--version", "v2",
          "--reviewer", "project_owner", "--reason", "已经基本可用"])
    result = json.loads(capsys.readouterr().out)
    assert set(result) == {"manifest"}
    assert result["manifest"] == _inspect_package(output, "v2", managed=True)["manifest"]


def test_cli_optional_publication_is_idempotent_and_retains_original_history(tmp_path, capsys):
    source = make_trained_package(tmp_path / "source")
    output, artifacts = tmp_path / "approved", tmp_path / "artifacts"
    publish_package(source, artifacts, "v1")
    original = contents(artifacts / "models" / "v1")
    arguments = ["--package", str(source), "--output", str(output), "--version", "v2",
                 "--reviewer", "project_owner", "--reason", "已经基本可用", "--artifacts", str(artifacts)]
    main(arguments)
    first = json.loads(capsys.readouterr().out)
    identities_before = {name: identities(artifacts / name) for name in ("model", "model.previous", "models/v2")}
    main(arguments)
    repeated = json.loads(capsys.readouterr().out)
    assert first["publication"]["changed"] is True
    assert repeated["publication"]["changed"] is False
    assert repeated["manifest"] == first["manifest"]
    assert {name: identities(artifacts / name) for name in identities_before} == identities_before
    assert contents(artifacts / "models" / "v1") == original
    assert contents(artifacts / "model.previous") == original
    assert contents(artifacts / "model") == contents(output)
