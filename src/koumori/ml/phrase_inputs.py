"""Read the pinned generation head without fitting it or opening a test recording."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..data.annotations import load_annotations
from ..data.quarantine import Quarantine
from .boundary_blind import resolve_blind
from .contextual_calibration import _predict_ort
from .contextual_dataset import ContextualTimingDataset
from .contextual_training import load_contextual_corpus
from .decoder import decode
from .end_head_export import _session
from .export import file_hash
from .generation_inputs import GenerationSources, check_cache, verified_frontend
from .generation_workflow import _local, _read_pin, generation_sources, run_generation


@dataclass(frozen=True)
class PhraseInputs:
    root: Path
    version: str
    directory: Path
    sources: GenerationSources
    identity: dict
    split: dict
    slots: int
    frontend: dict
    decoder: dict
    train: list[dict]
    dev: list[dict]
    regression: list[dict]
    device: str


def pool(rows, ids, split, slots):
    wanted = set(ids)
    entries = [row for row in rows if row["id"] in wanted]
    selected = {row["id"]: row for row in entries}
    if not ids or len(entries) != len(ids) or len(selected) != len(ids) or set(selected) != wanted:
        raise ValueError(f"Missing or duplicate {split} recording.")
    for row in selected.values():
        if (row["split"] != split or row.get("capacity", 0) > slots
                or any(s["label_quality"] != "checked_gold" for s in row["segments"])):
            raise ValueError("Phrase review requires verified recordings in their audited pool.")
    return [selected[key] for key in ids]


def load_inputs(root: Path, version: str, device: str = "auto") -> PhraseInputs:
    root = root.resolve()
    raw_pin = (root / "data/generation.json").read_bytes()
    preflight = run_generation(root, version, device=device)
    sources = generation_sources(root, version, _read_pin(raw_pin))
    for directory in (sources.context_root, sources.prepared):
        _local(root, directory / "corpus.json")
    if (root / "data/generation.json").read_bytes() != raw_pin or file_hash(sources.audit) != preflight["audit_sha256"]:
        raise ValueError("Generation pin or audit changed. Restart analysis.")
    split = json.loads(sources.audit.read_bytes())
    manifest = json.loads((sources.deployed / "manifest.json").read_bytes())
    _, records, prepared, context = load_contextual_corpus(sources.prepared, sources.context_root)
    if (context["prepared_corpus_sha256"] != preflight["prepared_corpus_sha256"]
            or context["encoder_sha256"] != manifest["encoderSha256"]
            or context["encoder_frontend_sha256"] != manifest["encoderFrontendSha256"]):
        raise ValueError("Context or encoder differs from the accepted generation baseline.")
    frontend = verified_frontend(json.loads((sources.deployed / "frontend.json").read_bytes()), prepared)
    decoder = json.loads((sources.deployed / "decoder.json").read_bytes())
    directory = _local(root, root / "artifacts/experiments" / (version + "-phrases"))
    identity = {k: preflight[k] for k in ("baseline", "manifest_sha256", "prepared_corpus_sha256", "audit_sha256")}
    identity["context_sha256"] = context["context_corpus_sha256"]
    slots = manifest["slots"]
    return PhraseInputs(root, version, directory, sources, identity, split, slots, frontend, decoder,
                        pool(records, split["train_extended"], "train", slots),
                        pool(records, split["validation"], "validation", slots),
                        pool(records, split["regression"], "validation", slots), preflight["device"])


def audio_source(inputs, record, *, verify=False) -> Path:
    path = _local(inputs.root, Path(record["resolved_audio"]))
    if not path.is_file() or path.suffix.lower() != ".wav" or verify and file_hash(path) != record["audio_sha256"]:
        raise ValueError(f"Prepared audio unavailable or changed: {record['id']}")
    return path


def reviewed_outputs(outputs, decoder, stats):
    """Resolve anonymous local labels once against the unchanged parent, before any candidate is trained."""
    for row, values in outputs:
        reviews = row.get("annotations", {}).get("reviews", [])
        if any("blind_window" in r for r in reviews):
            row, counts = resolve_blind(row, decode(values, decoder, row["duration_seconds"]))
            stats[row["id"]] = counts
        yield row, values


def infer(inputs: PhraseInputs, records: list[dict]):
    """Stream CPU ONNX outputs; only the small boundary branch can receive gradients."""
    split = records[0]["split"]
    if split not in ("train", "validation") or any(r["split"] != split for r in records):
        raise ValueError("Mixed or test pools cannot be inferred.")
    sources = inputs.sources
    policy = Quarantine.read(inputs.root)
    policy.check_recordings(records)
    for row in records:
        audio_source(inputs, row, verify=True)
        _local(inputs.root, Path(row["features_path"]))
        _local(inputs.root, Path(row["context_features_path"]))
        check_cache(row)
    ContextualTimingDataset(records, inputs.frontend, inputs.slots, split)
    session = _session(sources.deployed / "model.onnx", inputs.slots)
    for record in records:
        annotations = load_annotations(inputs.root, record)
        if any(s["slot"] >= inputs.slots for k in ("acoustic", "boundaries", "edges") for s in annotations.get(k, [])):
            raise ValueError("Acoustic labels exceed the model's output slots.")
        yield {**record, "annotations": annotations}, _predict_ort(session, record, inputs.frontend, inputs.slots)
    policy.check_current()
    if (file_hash(sources.deployed / "manifest.json") != inputs.identity["manifest_sha256"]
            or file_hash(sources.prepared / "corpus.json") != inputs.identity["prepared_corpus_sha256"]
            or file_hash(sources.context_root / "corpus.json") != inputs.identity["context_sha256"]):
        raise ValueError("Inputs changed during inference; run the analysis again.")
