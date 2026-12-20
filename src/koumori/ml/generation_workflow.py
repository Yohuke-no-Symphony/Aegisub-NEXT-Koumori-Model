"""Verify an accepted deployed baseline and audit a prepared generation before optional refinement."""

from __future__ import annotations

import argparse
import json
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

import torch

from ..data.quarantine import Quarantine, check_prepared
from .contextual_training import load_contextual_corpus
from .export import file_hash
from .generation_inputs import GenerationSources, verified_frontend
from .generation_training import refine_generation
from .initialization import _json_object
from .packages import _inspect_package, validate_version
from .split_audit import audit_splits

_DEVICES = ("auto", "cpu", "mps", "cuda")
_VERSIONS = ("baseline", "previous", "parent", "acoustic")


def _local(root: Path, path: Path) -> Path:
    if not path.is_relative_to(root) or path.resolve() != path or path.is_symlink() or path.is_junction():
        raise ValueError(f"Generation inputs and outputs must be local project paths: {path}")
    return path


def _read_pin(raw: bytes) -> dict:
    pin = _json_object(raw, "generation.json")
    if (set(pin) != {"schema_version", "manifest_sha256", "exclude", *_VERSIONS}
            or type(pin["schema_version"]) is not int or pin["schema_version"] != 1
            or not isinstance(pin["manifest_sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", pin["manifest_sha256"])
            or not isinstance(pin["exclude"], list)
            or any(not isinstance(key, str) or not key.strip() for key in pin["exclude"])
            or len(set(pin["exclude"])) != len(pin["exclude"])):
        raise ValueError("Invalid data/generation.json baseline identity or exclusion list.")
    for key in _VERSIONS:
        validate_version(pin[key])
    return pin


def _verify_baseline(sources: GenerationSources, pin: dict) -> tuple[dict, str]:
    previous = file_hash(sources.previous / "corpus.json")
    frontend = file_hash(sources.previous / "frontend.json")
    packages = {}
    for key, path, schema in (("baseline", sources.deployed, 3), ("parent", sources.parent, 2),
                              ("acoustic", sources.acoustic, 1)):
        package = _inspect_package(path, pin[key], managed=True)
        manifest = package["manifest"]
        training = manifest.get("training", {})
        if (manifest["schemaVersion"] != schema or training.get("trained") is not True
                or training.get("corpus_sha256") != previous or training.get("frontend_sha256") != frontend
                or manifest["frontendSha256"] != frontend):
            raise ValueError(f"Generation {key} has a different training corpus, frontend or schema.")
        packages[key] = package
    active = packages["baseline"]["manifest"]
    parent = packages["parent"]["manifest"]
    training = active["training"]
    if (packages["baseline"]["manifest_sha256"] != pin["manifest_sha256"]
            or training.get("qualityAcceptance", {}).get("status") != "passed"):
        raise ValueError("The installed model is not the pinned, accepted generation baseline.")
    if (training.get("configuration", {}).get("parent_manifest_sha256") != packages["parent"]["manifest_sha256"]
            or parent["training"].get("calibration", {}).get("initialization", {}).get("manifestSha256")
            != packages["acoustic"]["manifest_sha256"]
            or active["slots"] != packages["acoustic"]["manifest"]["slots"]
            or any(active[key] != parent[key] for key in (
                "modelSha256", "encoderSha256", "encoderFrontendSha256", "slots"))):
        raise ValueError("Generation parent or acoustic ancestor does not match the pinned lineage.")
    verified_frontend(json.loads((sources.deployed / "frontend.json").read_bytes()),
                      json.loads((sources.prepared / "frontend.json").read_bytes()))
    return active, previous


def generation_sources(root: Path, version: str, pin: dict) -> GenerationSources:
    """Resolve the same managed parent, audit and context directories for both training paths."""
    validate_version(version)
    store = root / "artifacts"
    sources = GenerationSources(previous=store / "prepared" / pin["previous"], prepared=store / "prepared" / version,
                                context_root=store / "context" / version,
                                audit=store / "experiments" / (version + "-generation") / "split-audit.json",
                                acoustic=store / "models" / pin["acoustic"], parent=store / "models" / pin["parent"],
                                deployed=store / "model")
    for path in vars(sources).values():
        _local(root, path)
    return sources


def run_generation(root: Path, version: str, *, device: str = "auto", epochs: int = 12, train: bool = False) -> dict:
    """Audit the new corpus against the full historical parent without opening held-out features."""
    root = root.resolve()
    validate_version(version)
    if (device not in _DEVICES or type(epochs) is not int or not 1 <= epochs <= 12 or type(train) is not bool):
        raise ValueError("Choose a supported device, 1–12 epochs and an explicit training flag.")
    config = _local(root, root / "data/generation.json")
    raw = config.read_bytes()
    pin = _read_pin(raw)
    if version == pin["previous"]:
        raise ValueError("Use a new prepared version, separate from the historical baseline.")
    store = root / "artifacts"
    run = version + "-generation"
    sources = generation_sources(root, version, pin)
    output = _local(root, store / "runs" / run)
    for path in (sources.previous, sources.prepared):
        for filename in ("corpus.json", "frontend.json"):
            _local(root, path / filename)
    if train:
        sources.protect(output)
    policy = Quarantine.read(root)
    check_prepared(sources.prepared, root)
    baseline, old_hash = _verify_baseline(sources, pin)
    split = audit_splits(sources.previous, sources.prepared, sources.audit, exclude=pin["exclude"])
    if (split["previous_corpus_sha256"] != old_hash or not split["train_base"]
            or not split["train_extended"] or not split["validation"]):
        raise ValueError("The historical corpus changed or the audited training and validation pools are empty.")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if train:
        _local(root, sources.context_root / "corpus.json")
        _, _, _, identity = load_contextual_corpus(sources.prepared, sources.context_root)
        if (identity["encoder_sha256"] != baseline["encoderSha256"]
                or identity["encoder_frontend_sha256"] != baseline["encoderFrontendSha256"]):
            raise ValueError("Prepared context encoder differs from the accepted generation baseline.")
    policy.check_current()
    if (config.read_bytes() != raw or file_hash(sources.deployed / "manifest.json") != pin["manifest_sha256"]
            or file_hash(sources.prepared / "corpus.json") != split["prepared_corpus_sha256"]):
        raise ValueError("Generation inputs changed during preflight.")
    protected = set(split["excluded"])
    candidates = [row["id"] for row in split["exposure"]
                  if row["split"] == "test" and row["id"] not in protected
                  and not {"train", "validation"}.intersection(row["historical_group_splits"])]
    result = {"schema_version": 1, "status": "preflight_passed", "version": version,
              "holdout_candidates": candidates, "independent_test_verified": False,
              "baseline": pin["baseline"], "manifest_sha256": pin["manifest_sha256"],
              "previous_corpus_sha256": old_hash, "prepared_corpus_sha256": split["prepared_corpus_sha256"],
              "audit_path": str(sources.audit), "audit_sha256": file_hash(sources.audit), "output": str(output),
              "training_started": train, "installed": False, "device": device, "epochs": epochs,
              **{name: len(split.get(name, [])) for name in ("train_base", "train_extended", "validation", "regression",
                                                           "excluded", "quarantined", "removed_by_quarantine", "test")}}
    if train:
        with redirect_stdout(sys.stderr):
            summary = refine_generation(sources, output, device=device, epochs=epochs)
        result.update({name: summary[name] for name in ("status", "winner", "replicated")})
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Audit pinned generation inputs, optionally starting refinement.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--version", required=True, help="New prepared corpus version")
    parser.add_argument("--device", choices=_DEVICES, default="auto")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--train", action="store_true", help="Run refinement without publication or installation")
    try:
        result = run_generation(**vars(parser.parse_args(argv)))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(2, f"Generation workflow failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
