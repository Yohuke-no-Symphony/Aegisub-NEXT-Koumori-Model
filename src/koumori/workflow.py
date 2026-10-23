"""Small workspace operations used by the cross-platform PowerShell workflow."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

from .data.ass import read_ass, recover_events
from .data.curated import load_curated_sources, resolve_config_path, validate_curated_media
from .data.media import inventory_media, sha256_file
from .data.prepare import write_json


def _output(root: Path, path: Path, *protected: Path) -> Path:
    root = root.resolve()
    if path.is_symlink():
        raise ValueError("Workflow output cannot be a symbolic link.")
    path = path.resolve()
    if path == root / "artifacts" or not path.is_relative_to(root / "artifacts"):
        raise ValueError("Workflow output must be inside this project's artifacts directory.")
    if any(path == source.resolve() or path.is_relative_to(source.resolve())
           or source.resolve().is_relative_to(path) for source in protected):
        raise ValueError("Workflow output must be separate from source inputs.")
    return path


def analyze_corpus(root: Path, config: Path, output: Path) -> dict:
    """Check checked-pair identities, editorial coverage and media without extracting audio or splitting sources."""
    root, config = root.resolve(), config.resolve()
    settings = json.loads(config.read_text(encoding="utf-8"))
    source = resolve_config_path(config, settings["source_root"])
    manifest_path = resolve_config_path(config, settings["source_manifest"])
    provenance = resolve_config_path(config, settings.get("source_provenance_root", ".."))
    output = _output(root, output, source)
    sources = load_curated_sources(manifest_path, source, provenance, int(settings.get("workers", 4)))
    identity = {"config_sha256": sha256_file(config), "source_manifest_sha256": sha256_file(manifest_path),
                "pairs": sorted([{"ass": str(entry["ass_path"].relative_to(source)),
                                 "video": str(entry["media_path"].relative_to(source)),
                                 "ass_sha256": entry["item"]["ass_sha256"],
                                 "video_sha256": entry["item"]["video_sha256"]} for entry in sources.values()],
                                key=lambda item: item["video"])}
    if output.exists():
        if ({path.name for path in output.iterdir()} != {"analysis.json", "media.json", "completion.json"}
                or any(path.is_symlink() or not path.is_file() for path in output.iterdir())):
            raise ValueError("Analysis output contains unknown/incomplete contents; use a new version.")
        completion = json.loads((output / "completion.json").read_text())
        result = json.loads((output / "analysis.json").read_text())
        if (completion != {name: sha256_file(output / name) for name in ("analysis.json", "media.json")}
                or result.get("input_identity") != identity
                or result.get("media_sha256") != sha256_file(output / "media.json")):
            raise ValueError("Analysis inputs or evidence changed; use a new version.")
        return result
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".analyze-" + uuid4().hex)
    stage.mkdir()
    try:
        media = inventory_media(source, stage / "media.json", int(settings.get("workers", 4)))
        lookup = {Path(record["media_path"]): record for record in media}
        if set(lookup) != {entry["media_path"] for entry in sources.values()}:
            raise ValueError("Media inventory differs from the registered pairs.")
        rows, domains = [], Counter()
        for entry in sources.values():
            item = entry["item"]
            validate_curated_media(entry, lookup[entry["media_path"]])
            document = read_ass(entry["ass_path"])
            recovered, exclusions = recover_events(document, settings.get("bilingual_tolerance_seconds", .1))
            known = [event for event in recovered if any(
                interval["start"] - 1e-8 <= event["start"] and event["end"] <= interval["end"] + 1e-8
                for interval in item["known_ranges"])]
            override = item.get("domain")
            for event in known:
                domains[override if override in ("speech", "singing") else event["domain"]] += 1
            rows.append({"title": item.get("display_title", entry["media_path"].parent.name),
                         "video": str(entry["media_path"].relative_to(source)),
                         "ass": str(entry["ass_path"].relative_to(source)), "duration_seconds": item["duration_seconds"],
                         "completeness": item["completeness"], "known_ranges": item["known_ranges"],
                         "unknown_ranges": item["unknown_ranges"], "raw_events": len(document["events"]),
                         "recovered_events": len(recovered), "within_checked_coverage": len(known),
                         "outside_checked_coverage": len(recovered) - len(known), "structural_exclusions": len(exclusions)})
        result = {"schema_version": 1, "purpose": "source_pair_and_coverage_analysis", "valid": True,
                  "pair_count": len(rows), "complete_pairs": sum(row["completeness"] == "complete" for row in rows),
                  "partial_pairs": sum(row["completeness"] == "partial" for row in rows),
                  "duration_seconds": sum(row["duration_seconds"] for row in rows),
                  "known_seconds": sum(span["end"] - span["start"] for row in rows for span in row["known_ranges"]),
                  "domain_event_counts": dict(domains), "recordings": rows, "input_identity": identity,
                  "audio_extracted": False, "fingerprints_audited": False, "splits_created": False,
                  "media_sha256": sha256_file(stage / "media.json")}
        if sha256_file(config) != identity["config_sha256"] or sha256_file(manifest_path) != identity["source_manifest_sha256"]:
            raise ValueError("Source configuration changed during analysis.")
        write_json(stage / "analysis.json", result)
        write_json(stage / "completion.json", {name: sha256_file(stage / name) for name in ("analysis.json", "media.json")})
        if output.exists() or output.is_symlink():
            raise ValueError("Analysis destination appeared while processing; refusing to overwrite it.")
        stage.rename(output)
        return result
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def workspace_status(root: Path, config: Path) -> dict:
    """Report active model identity, registered sample counts and available command-line tools."""
    from .ml.packages import _inspect_package

    root, config = root.resolve(), config.resolve()
    settings = json.loads(config.read_text(encoding="utf-8"))
    manifest = resolve_config_path(config, settings["source_manifest"])
    sample_count = len(json.loads(manifest.read_text()).get("items", [])) if manifest.exists() else 0
    model_path = root / "artifacts/model"
    model = _inspect_package(model_path, managed=True)["manifest"] if model_path.exists() else None
    return {"project_root": str(root), "config": str(config), "registered_pairs": sample_count,
            "source_root": str(resolve_config_path(config, settings["source_root"])),
            "model": {"directory": str(model_path), "version": model.get("modelVersion"), "id": model["modelId"],
                      "schema": model["schemaVersion"],
                      "acceptance": model.get("training", {}).get("qualityAcceptance", {}).get("status")}
            if model else None, "python": sys.version.split()[0],
            "tools": {name: shutil.which(name) for name in ("uv", "ffmpeg", "ffprobe")}}


def install_accepted_package(root: Path, package: Path) -> dict:
    """Install a trained package accepted by automated criteria or an explicit project-owner review."""
    from .ml.packages import _inspect_package, publish_package

    manifest = _inspect_package(package, managed=True)["manifest"]
    training = manifest.get("training", {})
    if training.get("trained") is not True or training.get("qualityAcceptance", {}).get("status") != "passed":
        raise ValueError("Install requires an accepted trained package; review the candidate and use Accept first.")
    return publish_package(package, root.resolve() / "artifacts", manifest["modelVersion"])


def _encoder_identity(package: Path) -> dict:
    from .ml.speech_encoder import CHECKPOINT_SHA256

    if package.is_symlink() or not package.is_dir():
        raise ValueError("Encoder package must be a regular directory.")
    names = ("encoder-info.json", "encoder.onnx", "encoder-frontend.json", "WHISPER-LICENSE.txt")
    if any((package / name).is_symlink() or not (package / name).is_file() for name in names):
        raise ValueError("The shared encoder package is incomplete or linked.")
    info = json.loads((package / "encoder-info.json").read_text())
    if (info.get("schemaVersion") != 1 or info.get("license") != "MIT"
            or info.get("qualificationComplete") is not True or info.get("sourceCheckpointSha256") != CHECKPOINT_SHA256
            or info.get("inputName") != "mel" or info.get("outputName") != "hidden"
            or info.get("inputShape") != [1, 80, 3000] or info.get("outputShape") != [1, 1500, 768]
            or info.get("dtype") != "float32"):
        raise ValueError("Shared encoder identity/qualification does not match Whisper-small.")
    for name, key in (("encoder.onnx", "encoderSha256"), ("encoder-frontend.json", "encoderFrontendSha256"),
                      ("WHISPER-LICENSE.txt", "encoderLicenseSha256")):
        if info.get(key) != sha256_file(package / name):
            raise ValueError(f"Shared encoder payload checksum changed: {name}")
    return {name: sha256_file(package / name) for name in names}


def prepare_encoder(root: Path, prepared: Path, output: Path, source: Path, download_cache: Path) -> dict:
    """Reuse a verified frozen encoder across corpora, or export and qualify it for a fresh checkout."""
    from .ml.speech_encoder import download_checkpoint, export_encoder_package
    from .ml.whisper_frontend import load_encoder_frontend

    output = _output(root, output, prepared)
    if not (prepared / "corpus.json").is_file() or not (prepared / "frontend.json").is_file():
        raise ValueError("Context needs prepared features; run Prepare first with the same version.")
    if output.exists():
        identity = _encoder_identity(output)
        load_encoder_frontend(output / "encoder-frontend.json")
        return {"encoder": str(output), "reused": True, "payloads": identity}
    if source.exists() or source.is_symlink():
        identity = _encoder_identity(source)
        load_encoder_frontend(source / "encoder-frontend.json")
        output.parent.mkdir(parents=True, exist_ok=True)
        stage = output.with_name("." + output.name + ".encoder-" + uuid4().hex)
        stage.mkdir()
        try:
            for name in identity:
                shutil.copyfile(source / name, stage / name)
            if _encoder_identity(stage) != identity or _encoder_identity(source) != identity:
                raise ValueError("Shared encoder changed while copying.")
            if output.exists() or output.is_symlink():
                raise ValueError("Encoder destination appeared while copying.")
            stage.rename(output)
        finally:
            if stage.exists():
                shutil.rmtree(stage)
        return {"encoder": str(output), "shared_source": str(source), "reused": True, "payloads": identity}
    download_cache = download_cache.resolve()
    if not download_cache.is_relative_to(root.resolve() / ".cache"):
        raise ValueError("Whisper downloads must stay in the project's .cache directory.")
    checkpoint = download_checkpoint(download_cache)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".encoder-" + uuid4().hex)
    stage.mkdir()
    try:
        result = export_encoder_package(checkpoint, stage, threads=4, prepared=prepared)
        _encoder_identity(stage)
        load_encoder_frontend(stage / "encoder-frontend.json")
        if output.exists() or output.is_symlink():
            raise ValueError("Encoder destination appeared while exporting.")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return {"encoder": str(output), "reused": False, "qualification": result["qualificationComplete"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("device")
    for name in ("status", "analyze", "install", "encoder"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, required=True)
        if name in ("status", "analyze"):
            command.add_argument("--config", type=Path, required=True)
        if name in ("analyze", "encoder"):
            command.add_argument("--output", type=Path, required=True)
        if name == "install":
            command.add_argument("--package", type=Path, required=True)
        if name == "encoder":
            command.add_argument("--prepared", type=Path, required=True)
            command.add_argument("--source", type=Path, required=True)
            command.add_argument("--download-cache", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == "device":
        import torch

        print("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        return
    if arguments.command == "status":
        result = workspace_status(arguments.root, arguments.config)
    elif arguments.command == "analyze":
        result = analyze_corpus(arguments.root, arguments.config, arguments.output)
        result = {key: value for key, value in result.items() if key not in ("recordings", "input_identity")}
    elif arguments.command == "install":
        result = install_accepted_package(arguments.root, arguments.package)
    else:
        result = prepare_encoder(arguments.root, arguments.prepared, arguments.output, arguments.source, arguments.download_cache)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
