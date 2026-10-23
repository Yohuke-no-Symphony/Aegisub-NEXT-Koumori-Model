"""Publish hashed model packages without replacing the last usable copy on failure."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import warnings
from pathlib import Path

_PACKAGE_FILES = {"manifest.json", "model.onnx", "frontend.json", "decoder.json"}
_CONTEXT_PACKAGE_FILES = _PACKAGE_FILES | {"encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt"}
_GENERATION_SNAP_PACKAGE_FILES = _CONTEXT_PACKAGE_FILES | {"snap-model.onnx"}


def _manifest_object(pairs: list[tuple[str, object]]) -> dict:
    result, names = {}, set()
    for key, value in pairs:
        if key.casefold() in names:
            raise ValueError(f"Duplicate or aliased package manifest property: {key}")
        names.add(key.casefold())
        result[key] = value
    return result


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Package manifests must use finite JSON values: {value}")


def _manifest(content: bytes) -> dict:
    result = json.loads(content, object_pairs_hook=_manifest_object, parse_constant=_invalid_constant)
    if (not isinstance(result, dict) or type(result.get("schemaVersion")) is not int
            or result["schemaVersion"] not in (1, 2, 3)):
        raise ValueError("Unsupported package manifest schemaVersion.")
    return result


def _linked(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _regular_file(path: Path) -> bool:
    return not _linked(path) and path.is_file() and path.stat().st_nlink == 1


def _payload_bindings(manifest: dict) -> tuple[tuple[str, str], ...]:
    schema = manifest.get("schemaVersion")
    if schema != 3 and (any(key.casefold() in ("snapmodelfile", "snapmodelsha256") for key in manifest)
                        or manifest.get("architecture") == "whisper-small-generation-snap-v1"):
        raise ValueError("Snap model fields require package schemaVersion 3.")
    bindings = (("model", "model.onnx"), ("frontend", "frontend.json"), ("decoder", "decoder.json"))
    if schema in (2, 3):
        architecture = "whisper-small-local-fusion-v1" if schema == 2 else "whisper-small-generation-snap-v1"
        if (manifest.get("architecture") != architecture
                or manifest.get("encoderInputName") != "mel" or manifest.get("encoderOutputName") != "hidden"
                or manifest.get("contextInputName") != "context"):
            raise ValueError("Unsupported contextual package contract.")
        bindings += (("encoder", "encoder.onnx"), ("encoderFrontend", "encoder-frontend.json"),
                     ("encoderLicense", "WHISPER-LICENSE.txt"))
    if schema == 3:
        bindings += (("snapModel", "snap-model.onnx"),)
    return bindings


def validate_version(version: str) -> str:
    """Return a safe single-segment model version or raise ValueError."""
    if not isinstance(version, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", version) is None:
        raise ValueError("Model version must be a safe 1-64 character path segment.")
    return version


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _exists(path: Path) -> bool:
    return path.exists() or _linked(path)


def _inspect_package(directory: Path, version: str | None = None, *, managed: bool = False) -> dict:
    if _linked(directory) or any(_linked(parent) for parent in directory.parents) or not directory.is_dir():
        raise ValueError(f"Package must be a real directory: {directory}")
    for filename in _PACKAGE_FILES:
        path = directory / filename
        if not _regular_file(path):
            raise ValueError(f"Package file must be a regular file: {path}")
    manifest_bytes = (directory / "manifest.json").read_bytes()
    manifest = _manifest(manifest_bytes)
    bindings = _payload_bindings(manifest)
    if manifest["schemaVersion"] != 3 and _exists(directory / "snap-model.onnx"):
        raise ValueError("A snap-model.onnx payload requires package schemaVersion 3.")
    files = {"manifest.json", *(filename for _, filename in bindings)}
    if managed and {path.name for path in directory.iterdir()} != files:
        raise ValueError(f"Package directory contains missing or unknown files: {directory}")
    if version is not None and manifest.get("modelVersion") != version:
        raise ValueError(f"Package model version does not match {version!r}: {directory}")
    if not isinstance(manifest.get("modelId"), str) or not manifest["modelId"].strip():
        raise ValueError(f"Package modelId is missing: {directory}")
    for prefix, filename in bindings:
        if not _regular_file(directory / filename):
            raise ValueError(f"Package file must be a regular file: {directory / filename}")
        if manifest.get(prefix + "File") != filename:
            raise ValueError(f"Unsupported package {prefix}File: {directory}")
        declared = manifest.get(prefix + "Sha256")
        if (not isinstance(declared, str) or re.fullmatch(r"[0-9a-fA-F]{64}", declared) is None
                or _sha256(directory / filename) != declared.lower()):
            raise ValueError(f"Package {prefix} hash mismatch: {directory}")
    return {"manifest": manifest, "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}


def _copy_package(source: Path, destination: Path, version: str, manifest_hash: str) -> None:
    manifest = _manifest((source / "manifest.json").read_bytes())
    for filename in sorted({"manifest.json", *(filename for _, filename in _payload_bindings(manifest))}):
        shutil.copyfile(source / filename, destination / filename)
    if _inspect_package(destination, version, managed=True)["manifest_sha256"] != manifest_hash:
        raise ValueError("Package manifest changed while copying.")


def _remove_owned_stage(directory: Path) -> None:
    if not _exists(directory):
        return
    if _linked(directory) or not directory.is_dir():
        raise ValueError(f"Refusing to remove an unknown staging path: {directory}")
    paths = list(directory.iterdir())
    if any(path.name not in _GENERATION_SNAP_PACKAGE_FILES or not _regular_file(path) for path in paths):
        raise ValueError(f"Refusing to remove unknown staging contents: {directory}")
    for path in paths:
        path.unlink()
    directory.rmdir()


def publish_package(package_directory: Path, artifacts_directory: Path, version: str) -> dict:
    """Archive a version and install verified v1/v2/v3 payloads in artifacts/model with rollback.

    Existing history is immutable by manifest byte hash. Conflicting staging paths
    and unmanaged backup contents are preserved and rejected. A successful result
    contains version, model_id, manifest_sha256, history_directory,
    stable_directory, previous_directory and changed; directory values are absolute
    strings, with previous_directory set to None when no prior copy exists.
    Verified history can remain after a failed stable installation and supports
    retrying the same version without replacing historical files.
    """
    validate_version(version)
    source = Path(package_directory).absolute()
    incoming = _inspect_package(source, version)
    manifest_hash = incoming["manifest_sha256"]
    artifacts = Path(artifacts_directory).absolute()
    if _linked(artifacts) or any(_linked(parent) for parent in artifacts.parents):
        raise ValueError("Artifact publication roots cannot be linked directories.")
    artifacts.mkdir(parents=True, exist_ok=True)
    stable, previous = artifacts / "model", artifacts / "model.previous"
    stage, retired = artifacts / ".model.staging", artifacts / ".model.previous.staging"
    models = artifacts / "models"
    history, history_stage = models / version, models / f".{version}.staging"
    for conflict in (stage, retired, history_stage):
        if _exists(conflict):
            raise FileExistsError(f"Package staging or backup path already exists: {conflict}")
    if _exists(models) and (_linked(models) or not models.is_dir()):
        raise ValueError(f"History root must be a real directory: {models}")
    stage.mkdir()
    history_stage_owned = False
    rollback_failed = False
    try:
        old = _inspect_package(stable, managed=True) if _exists(stable) else None
        if _exists(previous):
            _inspect_package(previous, managed=True)
        archived = _inspect_package(history, version, managed=True) if _exists(history) else None
        if archived is not None and archived["manifest_sha256"] != manifest_hash:
            raise FileExistsError(f"A different manifest is already published for version {version!r}.")
        changed = archived is None
        stable_changed = old is None or old["manifest_sha256"] != manifest_hash
        if changed or stable_changed:
            _copy_package(source, stage, version, manifest_hash)
        if archived is None:
            models.mkdir(exist_ok=True)
            history_stage.mkdir()
            history_stage_owned = True
            _copy_package(stage, history_stage, version, manifest_hash)
            history_stage.rename(history)
        if stable_changed:
            previous_retired = old_moved = installed = False
            try:
                if old is not None:
                    if _exists(previous):
                        previous.rename(retired)
                        previous_retired = True
                    stable.rename(previous)
                    old_moved = True
                stage.rename(stable)
                installed = True
                if _inspect_package(stable, version, managed=True)["manifest_sha256"] != manifest_hash:
                    raise ValueError("Installed package manifest changed during publication.")
            except BaseException as error:
                rollback_errors = []
                for should_restore, current, destination in ((installed, stable, stage),
                                                             (old_moved, previous, stable),
                                                             (previous_retired, retired, previous)):
                    if should_restore:
                        try:
                            current.rename(destination)
                        except OSError as rollback_error:
                            rollback_errors.append(rollback_error)
                if rollback_errors:
                    rollback_failed = True
                    raise BaseExceptionGroup("Package publication failed; retained copies require recovery.",
                                             [error, *rollback_errors])
                raise
            if previous_retired:
                try:
                    _remove_owned_stage(retired)
                except (OSError, ValueError) as cleanup_error:
                    warnings.warn(f"Model published successfully; prior backup cleanup requires attention: {cleanup_error}",
                                  RuntimeWarning, stacklevel=2)
            changed = True
        return {"version": version, "model_id": incoming["manifest"]["modelId"],
                "manifest_sha256": manifest_hash, "history_directory": str(history),
                "stable_directory": str(stable), "previous_directory": str(previous) if _exists(previous) else None,
                "changed": changed}
    finally:
        if not rollback_failed:
            _remove_owned_stage(stage)
        if history_stage_owned:
            _remove_owned_stage(history_stage)
