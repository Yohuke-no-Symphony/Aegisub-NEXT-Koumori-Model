"""Versioned package publication preserves the last usable local model."""

import hashlib
import json
from pathlib import Path

import pytest

from koumori.ml import packages
from koumori.ml.packages import publish_package, validate_version


def make_package(directory, version, payload=b"model"):
    directory.mkdir(parents=True)
    (directory / "model.onnx").write_bytes(payload)
    (directory / "frontend.json").write_text('{"schemaVersion":1}')
    (directory / "decoder.json").write_text('{"schemaVersion":1}')
    manifest = {"schemaVersion": 1, "modelId": f"koumori-{version}", "modelVersion": version}
    for prefix, filename in (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json")):
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def make_context_package(directory, version):
    make_package(directory, version)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(schemaVersion=2, architecture="whisper-small-local-fusion-v1",
                    encoderInputName="mel", encoderOutputName="hidden", contextInputName="context")
    for prefix, filename in (("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                             ("encoderLicense", "WHISPER-LICENSE.txt")):
        (directory / filename).write_bytes((prefix + " bytes").encode())
        manifest[prefix + "File"] = filename
        manifest[prefix + "Sha256"] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def make_generation_snap_package(directory, version):
    make_context_package(directory, version)
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest.update(schemaVersion=3, architecture="whisper-small-generation-snap-v1",
                    snapModelFile="snap-model.onnx")
    (directory / "snap-model.onnx").write_bytes(b"independent snap model")
    manifest["snapModelSha256"] = hashlib.sha256((directory / "snap-model.onnx").read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


def contents(directory):
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.mark.parametrize("version", ["2026.10.23.1", "v2", "V1-alpha_2", "a" * 64])
def test_safe_single_segment_versions_are_accepted(version):
    assert validate_version(version) == version


@pytest.mark.parametrize("version", ["", ".", "..", "../v1", "a/b", "a\\b", "/v1", "v1:two",
                                     " v1", "v1\n", "-v1", "a" * 65, None])
def test_unsafe_versions_are_rejected_before_filesystem_changes(tmp_path, version):
    with pytest.raises(ValueError, match="version"):
        publish_package(tmp_path / "missing", tmp_path / "artifacts", version)
    assert not (tmp_path / "artifacts").exists()


def test_first_publication_creates_real_stable_and_immutable_history_copies(tmp_path):
    source = make_package(tmp_path / "source", "2026.10.23.1")
    artifacts = tmp_path / "artifacts"

    result = publish_package(source, artifacts, "2026.10.23.1")

    assert result == {"version": "2026.10.23.1", "model_id": "koumori-2026.10.23.1",
                      "manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
                      "history_directory": str(artifacts / "models" / "2026.10.23.1"),
                      "stable_directory": str(artifacts / "model"), "previous_directory": None, "changed": True}
    assert contents(artifacts / "model") == contents(source)
    assert contents(artifacts / "models" / "2026.10.23.1") == contents(source)
    assert all(not path.is_symlink() for path in (artifacts / "model").iterdir())
    assert not (artifacts / "model").is_symlink()


def test_identical_publication_is_idempotent_without_replacing_stable_files(tmp_path):
    source = make_package(tmp_path / "source", "v1")
    artifacts = tmp_path / "artifacts"
    publish_package(source, artifacts, "v1")
    before = (artifacts / "model" / "manifest.json").stat()

    result = publish_package(source, artifacts, "v1")

    after = (artifacts / "model" / "manifest.json").stat()
    assert result["changed"] is False
    assert (before.st_ino, before.st_mtime_ns) == (after.st_ino, after.st_mtime_ns)
    assert not (artifacts / "model.previous").exists()
    assert not (artifacts / ".model.staging").exists()


def test_same_version_with_different_manifest_is_rejected(tmp_path):
    source = make_package(tmp_path / "source", "v1")
    artifacts = tmp_path / "artifacts"
    publish_package(source, artifacts, "v1")
    previous = contents(artifacts / "model")
    different = make_package(tmp_path / "different", "v1", b"different weights")

    with pytest.raises(FileExistsError, match="version"):
        publish_package(different, artifacts, "v1")

    assert contents(artifacts / "model") == previous
    assert contents(artifacts / "models" / "v1") == previous


@pytest.mark.parametrize("filename", ["model.onnx", "frontend.json", "decoder.json"])
def test_corrupt_source_hash_is_rejected_without_touching_existing_model(tmp_path, filename):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "first", "v1")
    publish_package(first, artifacts, "v1")
    source = make_package(tmp_path / "source", "v2")
    (source / filename).write_bytes(b"corrupt")

    with pytest.raises(ValueError, match="hash"):
        publish_package(source, artifacts, "v2")

    assert contents(artifacts / "model") == contents(first)
    assert not (artifacts / "models" / "v2").exists()


def test_manifest_version_and_file_paths_must_match_the_publication_contract(tmp_path):
    source = make_package(tmp_path / "source", "v1")
    with pytest.raises(ValueError, match="version"):
        publish_package(source, tmp_path / "artifacts", "v2")
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["modelFile"] = "../outside.onnx"
    (source / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="modelFile"):
        publish_package(source, tmp_path / "artifacts", "v1")
    assert not (tmp_path / "artifacts").exists()


def test_existing_corrupt_history_is_preserved_and_rejected(tmp_path):
    source = make_package(tmp_path / "source", "v1")
    artifacts = tmp_path / "artifacts"
    publish_package(source, artifacts, "v1")
    (artifacts / "models" / "v1" / "model.onnx").write_bytes(b"damaged archive")

    with pytest.raises(ValueError, match="hash"):
        publish_package(source, artifacts, "v1")

    assert contents(artifacts / "model") == contents(source)
    assert (artifacts / "models" / "v1" / "model.onnx").read_bytes() == b"damaged archive"


def test_new_versions_keep_one_previous_package_and_all_history(tmp_path):
    artifacts = tmp_path / "artifacts"
    sources = [make_package(tmp_path / version, version, version.encode()) for version in ("v1", "v2", "v3")]
    for source in sources:
        result = publish_package(source, artifacts, source.name)

    assert result["previous_directory"] == str(artifacts / "model.previous")
    assert contents(artifacts / "model") == contents(sources[2])
    assert contents(artifacts / "model.previous") == contents(sources[1])
    for source in sources:
        assert contents(artifacts / "models" / source.name) == contents(source)
    assert not (artifacts / ".model.previous.staging").exists()


@pytest.mark.parametrize("conflict", [".model.staging", ".model.previous.staging", "models/.v1.staging"])
def test_foreign_staging_or_backup_paths_are_never_deleted(tmp_path, conflict):
    source = make_package(tmp_path / "source", "v1")
    artifacts = tmp_path / "artifacts"
    publish_package(source, artifacts, "v1")
    foreign = artifacts / conflict
    foreign.mkdir(parents=True, exist_ok=True)
    (foreign / "keep.txt").write_text("user data")

    with pytest.raises(FileExistsError):
        publish_package(source, artifacts, "v1")

    assert (foreign / "keep.txt").read_text() == "user data"
    assert contents(artifacts / "model") == contents(source)


def test_unknown_previous_contents_block_rotation_without_deleting_files(tmp_path):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "v1", "v1")
    second = make_package(tmp_path / "v2", "v2")
    third = make_package(tmp_path / "v3", "v3")
    publish_package(first, artifacts, "v1")
    publish_package(second, artifacts, "v2")
    (artifacts / "model.previous" / "keep.txt").write_text("user data")

    with pytest.raises(ValueError, match="unknown"):
        publish_package(third, artifacts, "v3")

    assert contents(artifacts / "model") == contents(second)
    assert (artifacts / "model.previous" / "keep.txt").read_text() == "user data"


def test_copy_failure_preserves_current_model_and_cleans_its_own_partial_stage(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "v1", "v1")
    second = make_package(tmp_path / "v2", "v2")
    publish_package(first, artifacts, "v1")

    def fail_copy(*args, **kwargs):
        raise OSError("simulated copy failure")

    monkeypatch.setattr(packages.shutil, "copyfile", fail_copy)
    with pytest.raises(OSError, match="copy failure"):
        publish_package(second, artifacts, "v2")

    assert contents(artifacts / "model") == contents(first)
    assert not (artifacts / ".model.staging").exists()


@pytest.mark.parametrize("has_previous", [False, True])
def test_install_rename_failure_restores_model_and_existing_previous(tmp_path, monkeypatch, has_previous):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "v1", "v1")
    second = make_package(tmp_path / "v2", "v2")
    third = make_package(tmp_path / "v3", "v3")
    publish_package(first, artifacts, "v1")
    if has_previous:
        publish_package(second, artifacts, "v2")
    before = contents(artifacts / "model")
    previous = contents(artifacts / "model.previous") if has_previous else None
    rename = Path.rename

    def fail_install(path, target):
        if path == artifacts / ".model.staging" and target == artifacts / "model":
            raise OSError("simulated install failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_install)
    with pytest.raises(OSError, match="install failure"):
        publish_package(third, artifacts, "v3")

    assert contents(artifacts / "model") == before
    if has_previous:
        assert contents(artifacts / "model.previous") == previous
    else:
        assert not (artifacts / "model.previous").exists()
    assert not (artifacts / ".model.staging").exists()
    assert not (artifacts / ".model.previous.staging").exists()


def test_post_install_validation_failure_rolls_back_both_directories(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    sources = [make_package(tmp_path / version, version) for version in ("v1", "v2", "v3")]
    publish_package(sources[0], artifacts, "v1")
    publish_package(sources[1], artifacts, "v2")
    inspect = packages._inspect_package
    stable_inspections = 0

    def fail_new_stable(directory, *args, **kwargs):
        nonlocal stable_inspections
        if directory == artifacts / "model":
            stable_inspections += 1
            if stable_inspections == 2:
                raise OSError("simulated post-install validation failure")
        return inspect(directory, *args, **kwargs)

    monkeypatch.setattr(packages, "_inspect_package", fail_new_stable)
    with pytest.raises(OSError, match="post-install"):
        publish_package(sources[2], artifacts, "v3")

    assert contents(artifacts / "model") == contents(sources[1])
    assert contents(artifacts / "model.previous") == contents(sources[0])


def test_hash_mismatch_in_copied_stage_never_replaces_current_model(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "v1", "v1")
    second = make_package(tmp_path / "v2", "v2")
    publish_package(first, artifacts, "v1")
    copy = packages.shutil.copyfile

    def corrupt_copy(source, destination):
        copy(source, destination)
        if destination.name == "model.onnx":
            destination.write_bytes(b"corrupted during copy")

    monkeypatch.setattr(packages.shutil, "copyfile", corrupt_copy)
    with pytest.raises(ValueError, match="hash"):
        publish_package(second, artifacts, "v2")

    assert contents(artifacts / "model") == contents(first)
    assert not (artifacts / "model.previous").exists()
    assert not (artifacts / ".model.staging").exists()


def test_current_to_previous_rename_failure_restores_retired_previous(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    sources = [make_package(tmp_path / version, version) for version in ("v1", "v2", "v3")]
    publish_package(sources[0], artifacts, "v1")
    publish_package(sources[1], artifacts, "v2")
    rename = Path.rename

    def fail_current_move(path, target):
        if path == artifacts / "model" and target == artifacts / "model.previous":
            raise OSError("current model is locked")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_current_move)
    with pytest.raises(OSError, match="locked"):
        publish_package(sources[2], artifacts, "v3")

    assert contents(artifacts / "model") == contents(sources[1])
    assert contents(artifacts / "model.previous") == contents(sources[0])
    assert not (artifacts / ".model.previous.staging").exists()


@pytest.mark.parametrize("source_path", ["model", "models/v1"])
def test_already_published_package_can_be_its_own_idempotent_source(tmp_path, source_path):
    artifacts = tmp_path / "artifacts"
    source = make_package(tmp_path / "v1", "v1")
    publish_package(source, artifacts, "v1")

    result = publish_package(artifacts / source_path, artifacts, "v1")

    assert result["changed"] is False
    assert contents(artifacts / "model") == contents(source)


def test_unknown_current_files_are_preserved_and_block_replacement(tmp_path):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "v1", "v1")
    second = make_package(tmp_path / "v2", "v2")
    publish_package(first, artifacts, "v1")
    (artifacts / "model" / "notes.txt").write_text("user data")

    with pytest.raises(ValueError, match="unknown"):
        publish_package(second, artifacts, "v2")

    assert (artifacts / "model" / "notes.txt").read_text() == "user data"
    assert not (artifacts / "model.previous").exists()


def test_v1_v2_rotation_preserves_context_payloads_and_license_and_can_return_to_v1(tmp_path):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "first", "v1")
    contextual = make_context_package(tmp_path / "context", "context-v2")
    final = make_package(tmp_path / "last", "v3")
    publish_package(first, artifacts, "v1")
    publish_package(contextual, artifacts, "context-v2")
    assert contents(artifacts / "model") == contents(contextual)
    assert contents(artifacts / "model.previous") == contents(first)
    assert publish_package(contextual, artifacts, "context-v2")["changed"] is False
    publish_package(final, artifacts, "v3")
    assert contents(artifacts / "model") == contents(final)
    assert contents(artifacts / "model.previous") == contents(contextual)
    assert contents(artifacts / "models/context-v2") == contents(contextual)


@pytest.mark.parametrize("filename", ["encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt"])
def test_corrupt_context_payload_cannot_replace_a_usable_v1_package(tmp_path, filename):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "first", "v1")
    publish_package(first, artifacts, "v1")
    contextual = make_context_package(tmp_path / "context", "context-v2")
    (contextual / filename).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        publish_package(contextual, artifacts, "context-v2")
    assert contents(artifacts / "model") == contents(first)


def test_partial_encoder_copy_failure_is_cleaned_without_replacing_stable(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    first = make_package(tmp_path / "first", "v1")
    contextual = make_context_package(tmp_path / "context", "context-v2")
    publish_package(first, artifacts, "v1")
    copy = packages.shutil.copyfile

    def fail_encoder(source, destination):
        copy(source, destination)
        if source.name == "encoder.onnx":
            raise OSError("encoder copy failure")

    monkeypatch.setattr(packages.shutil, "copyfile", fail_encoder)
    with pytest.raises(OSError, match="encoder copy failure"):
        publish_package(contextual, artifacts, "context-v2")
    assert contents(artifacts / "model") == contents(first)
    assert not (artifacts / ".model.staging").exists()


def test_context_schema_requires_known_architecture_and_canonical_tensor_names(tmp_path):
    contextual = make_context_package(tmp_path / "context", "context-v2")
    path = contextual / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["architecture"] = "unknown"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract"):
        publish_package(contextual, tmp_path / "artifacts", "context-v2")
    manifest["architecture"] = "whisper-small-local-fusion-v1"
    manifest["encoderInputName"] = "wrong"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="contract"):
        publish_package(contextual, tmp_path / "artifacts", "context-v2")


def test_v2_v3_v2_rotation_and_idempotence_preserve_exact_seven_eight_file_history(tmp_path):
    artifacts = tmp_path / "artifacts"
    first = make_context_package(tmp_path / "first", "context-before")
    snap = make_generation_snap_package(tmp_path / "snap", "generation-snap")
    last = make_context_package(tmp_path / "last", "context-after")
    publish_package(first, artifacts, "context-before")
    publish_package(snap, artifacts, "generation-snap")
    assert len(contents(artifacts / "model")) == 8
    assert contents(artifacts / "model") == contents(snap)
    assert contents(artifacts / "model.previous") == contents(first)
    before = {path.name: (path.stat().st_ino, path.stat().st_mtime_ns) for path in (artifacts / "model").iterdir()}
    assert publish_package(snap, artifacts, "generation-snap")["changed"] is False
    assert before == {path.name: (path.stat().st_ino, path.stat().st_mtime_ns) for path in (artifacts / "model").iterdir()}
    publish_package(last, artifacts, "context-after")
    assert len(contents(artifacts / "model")) == 7
    assert contents(artifacts / "model.previous") == contents(snap)
    for package in (first, snap, last):
        version = json.loads((package / "manifest.json").read_text())["modelVersion"]
        assert contents(artifacts / "models" / version) == contents(package)
    assert not list(artifacts.glob(".*staging"))


@pytest.mark.parametrize("fault", ["missing_file", "missing_binding", "missing_hash", "hash", "architecture", "alias",
                                   "traversal", "absolute", "windows_drive", "symlink", "hardlink"])
def test_schema3_snap_binding_is_complete_canonical_regular_and_hash_verified(tmp_path, fault):
    source = make_generation_snap_package(tmp_path / "source", "snap-v3")
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    if fault == "missing_file":
        (source / "snap-model.onnx").unlink()
    elif fault == "missing_binding":
        del manifest["snapModelFile"]
    elif fault == "missing_hash":
        del manifest["snapModelSha256"]
    elif fault == "hash":
        (source / "snap-model.onnx").write_bytes(b"changed")
    elif fault == "architecture":
        manifest["architecture"] = "whisper-small-local-fusion-v1"
    elif fault == "alias":
        manifest["snapModelFile"] = "model.onnx"
        manifest["snapModelSha256"] = manifest["modelSha256"]
    elif fault == "traversal":
        manifest["snapModelFile"] = "../snap-model.onnx"
    elif fault == "absolute":
        manifest["snapModelFile"] = str(source / "snap-model.onnx")
    elif fault == "windows_drive":
        manifest["snapModelFile"] = "C:snap-model.onnx"
    else:
        (source / "snap-model.onnx").unlink()
        if fault == "symlink":
            (source / "snap-model.onnx").symlink_to(source / "model.onnx")
        else:
            (source / "snap-model.onnx").hardlink_to(source / "model.onnx")
        manifest["snapModelSha256"] = manifest["modelSha256"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        publish_package(source, tmp_path / "artifacts", "snap-v3")
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("schema", [1, 2])
@pytest.mark.parametrize("field,value", [("snapModelFile", "snap-model.onnx"), ("snapModelSha256", "a" * 64),
                                         ("snapModelFile", None), ("SnapModelFile", "snap-model.onnx")])
def test_legacy_schemas_cannot_silently_ignore_snap_fields(tmp_path, schema, field, value):
    source = (make_package if schema == 1 else make_context_package)(tmp_path / "source", "legacy")
    path = source / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="schemaVersion 3"):
        publish_package(source, tmp_path / "artifacts", "legacy")


def test_partial_snap_copy_failure_cleans_all_eight_file_stages_and_preserves_both_current_packages(tmp_path, monkeypatch):
    artifacts = tmp_path / "artifacts"
    first = make_context_package(tmp_path / "first", "first")
    second = make_context_package(tmp_path / "second", "second")
    snap = make_generation_snap_package(tmp_path / "snap", "snap")
    publish_package(first, artifacts, "first")
    publish_package(second, artifacts, "second")
    copy_file = packages.shutil.copyfile

    def fail_snap(source, destination):
        copy_file(source, destination)
        if source.name == "snap-model.onnx":
            raise OSError("snap copy interrupted")

    monkeypatch.setattr(packages.shutil, "copyfile", fail_snap)
    with pytest.raises(OSError, match="snap copy interrupted"):
        publish_package(snap, artifacts, "snap")
    assert contents(artifacts / "model") == contents(second)
    assert contents(artifacts / "model.previous") == contents(first)
    assert not (artifacts / ".model.staging").exists()
    assert not (artifacts / "models/.snap.staging").exists()
    assert not (artifacts / "models/snap").exists()


@pytest.mark.parametrize("failure", ["retire_previous", "move_current", "install", "validate"])
def test_schema3_rotation_failure_rolls_back_current_and_previous_without_losing_snap_history(tmp_path, monkeypatch, failure):
    artifacts = tmp_path / "artifacts"
    first = make_context_package(tmp_path / "first", "first")
    second = make_generation_snap_package(tmp_path / "second", "second")
    third = make_context_package(tmp_path / "third", "third")
    publish_package(first, artifacts, "first")
    publish_package(second, artifacts, "second")
    rename, inspect = Path.rename, packages._inspect_package

    def fail_move(path, destination):
        fail = (failure == "retire_previous" and path == artifacts / "model.previous"
                or failure == "move_current" and path == artifacts / "model"
                or failure == "install" and path == artifacts / ".model.staging")
        if fail:
            raise OSError("rotation interrupted")
        return rename(path, destination)

    stable_calls = 0

    def fail_validation(directory, *args, **kwargs):
        nonlocal stable_calls
        if directory == artifacts / "model":
            stable_calls += 1
            if failure == "validate" and stable_calls == 2:
                raise OSError("validation interrupted")
        return inspect(directory, *args, **kwargs)

    monkeypatch.setattr(Path, "rename", fail_move)
    monkeypatch.setattr(packages, "_inspect_package", fail_validation)
    with pytest.raises(OSError, match="interrupted"):
        publish_package(third, artifacts, "third")
    assert contents(artifacts / "model") == contents(second)
    assert contents(artifacts / "model.previous") == contents(first)
    assert contents(artifacts / "models/second") == contents(second)
    assert not (artifacts / ".model.staging").exists()
    assert not (artifacts / ".model.previous.staging").exists()


@pytest.mark.parametrize("property_name", ["schemaVersion", "snapModelFile", "snapModelSha256"])
def test_duplicate_or_case_aliased_manifest_bindings_are_rejected(tmp_path, property_name):
    source = make_generation_snap_package(tmp_path / "source", "snap")
    path = source / "manifest.json"
    payload = path.read_text().rstrip()
    manifest = json.loads(payload)
    path.write_text(payload[:-1] + "," + json.dumps(property_name.upper()) + ":" + json.dumps(manifest[property_name]) + "}")
    with pytest.raises(ValueError, match="Duplicate or aliased"):
        publish_package(source, tmp_path / "artifacts", "snap")
