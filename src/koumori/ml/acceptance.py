"""Create a separately versioned owner-approved package without changing training evidence."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
import unicodedata
import uuid
from collections.abc import Sequence
from pathlib import Path

from .packages import (
    _exists,
    _inspect_package,
    _linked,
    _payload_bindings,
    _remove_owned_stage,
    publish_package,
    validate_version,
)

_UNCLEAR_REASONS = {
    "accept", "accepted", "approve", "approved", "done", "n/a", "na", "none", "not_met", "ok", "okay",
    "pass", "passed", "tbd", "test", "todo", "true", "yes", "同意", "已通过", "测试", "确认", "通过",
}


def _review_text(value: str, label: str, *, minimum: int, maximum: int) -> str:
    if not isinstance(value, str) or any(unicodedata.category(character).startswith("C") for character in value):
        raise ValueError(f"Owner acceptance {label} must be explicit text without control characters.")
    value = value.strip()
    meaningful = "".join(character for character in value.casefold() if character.isalnum())
    if len(value) > maximum or len(meaningful) < minimum:
        raise ValueError(f"Owner acceptance {label} must contain meaningful review text.")
    unclear = {"".join(character for character in reason if character.isalnum()) for reason in _UNCLEAR_REASONS}
    if label == "reason" and meaningful in unclear:
        raise ValueError("Owner acceptance reason must describe the owner's usability decision.")
    return value


def _fixture_marker(value: object) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            if key.casefold() == "purpose" and isinstance(item, str) and "fixture" in item.casefold():
                return True
            if key.casefold().replace("_", "") in ("fixture", "fixtureonly", "syntheticfixture") and item is True:
                return True
            if isinstance(item, (dict, list)) and _fixture_marker(item):
                return True
    elif isinstance(value, list):
        return any(_fixture_marker(item) for item in value)
    return False


def _output_directory(path: Path) -> Path:
    directory = Path(path).absolute()
    if _linked(directory) or any(_linked(parent) for parent in directory.parents):
        raise ValueError("Owner acceptance output cannot contain linked directories.")
    return directory.resolve()


def _accepted_manifest(original: dict, manifest_sha256: str, version: str, reviewer: str, reason: str) -> dict:
    training = original.get("training")
    if not isinstance(training, dict) or training.get("trained") is not True:
        raise ValueError("Owner acceptance requires a trained model package with training.trained=true.")
    if _fixture_marker(original):
        raise ValueError("Owner acceptance cannot promote a fixture package.")
    previous_version = original.get("modelVersion")
    if version == previous_version:
        raise ValueError("Owner acceptance requires a new model version; the source version is immutable.")
    result = copy.deepcopy(original)
    previous_id = original["modelId"]
    result["modelVersion"] = version
    result["modelId"] = (previous_id.replace(previous_version, version, 1)
                         if isinstance(previous_version, str) and previous_version and previous_id.count(previous_version) == 1
                         else f"{previous_id}-accepted-{version}")
    result["training"]["qualityAcceptance"] = {
        "status": "passed",
        "method": "project_owner_review",
        "reviewer": reviewer,
        "reason": reason,
        "sourceManifestSha256": manifest_sha256,
        "sourceModelId": previous_id,
        "sourceModelVersion": previous_version,
        "previousQualityAcceptance": copy.deepcopy(training.get("qualityAcceptance")),
    }
    return result


def accept_package(source: Path, output: Path, *, version: str, reviewer: str, reason: str) -> dict:
    """Copy a verified trained package to a new version with an explicit owner-review decision.

    All payload bytes and training facts except the current qualityAcceptance are
    preserved. The prior quality decision and source manifest hash are retained
    in the review record; owner approval does not assert automated quality targets
    or independent test acceptance. Identical repeated inputs verify and reuse the
    existing output without rewriting files. This function does not publish.
    """
    validate_version(version)
    reviewer = _review_text(reviewer, "reviewer", minimum=1, maximum=200)
    reason = _review_text(reason, "reason", minimum=4, maximum=4000)
    source = Path(source).absolute()
    incoming = _inspect_package(source, managed=True)
    source = source.resolve()
    output = _output_directory(output)
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Owner acceptance output must be separate from the immutable source package.")
    manifest = _accepted_manifest(incoming["manifest"], incoming["manifest_sha256"], version, reviewer, reason)
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if _exists(output):
        existing = _inspect_package(output, version, managed=True)
        if existing["manifest_sha256"] != manifest_sha256:
            raise FileExistsError("Owner acceptance output already has a different source or review decision.")
        return existing["manifest"]
    output.parent.mkdir(parents=True, exist_ok=True)
    _output_directory(output)
    stage = output.parent / f".{output.name}.acceptance-{uuid.uuid4().hex}.staging"
    stage.mkdir()
    try:
        for _, filename in _payload_bindings(manifest):
            shutil.copyfile(source / filename, stage / filename)
        (stage / "manifest.json").write_bytes(manifest_bytes)
        staged = _inspect_package(stage, version, managed=True)
        if staged["manifest_sha256"] != manifest_sha256:
            raise ValueError("Owner acceptance manifest changed while copying.")
        if _inspect_package(source, managed=True)["manifest_sha256"] != incoming["manifest_sha256"]:
            raise ValueError("Owner acceptance source changed while copying.")
        if _exists(output):
            raise FileExistsError("Owner acceptance output appeared while copying; no existing output was replaced.")
        stage.rename(output)
    finally:
        _remove_owned_stage(stage)
    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    """Create an owner-approved version and optionally publish through the transactional publisher."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Verified trained schema1/2/3 source package")
    parser.add_argument("--output", type=Path, required=True, help="New package directory; existing decisions are immutable")
    parser.add_argument("--version", required=True, help="New package version")
    parser.add_argument("--reviewer", required=True, help="Person or project-owner identity approving usability")
    parser.add_argument("--reason", required=True, help="Explicit reason for the owner's usability acceptance")
    parser.add_argument("--artifacts", type=Path, help="Optionally publish the approved version into this artifacts root")
    args = parser.parse_args(argv)
    manifest = accept_package(args.package, args.output, version=args.version, reviewer=args.reviewer, reason=args.reason)
    result = {"manifest": manifest}
    if args.artifacts is not None:
        result["publication"] = publish_package(args.output, args.artifacts, args.version)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
