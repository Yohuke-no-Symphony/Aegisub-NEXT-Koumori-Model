"""Bind a previously accepted dual package to a new, independently audited training view."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .contextual_dataset import ContextualTimingDataset
from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ContextualTimingModel
from .contextual_training import load_contextual_corpus, verify_contextual_parent_inference
from .export import file_hash
from .generation_snap_validation import _package_snapshot
from .initialization import load_initial_weights
from .refine import verify_parent_inference


@dataclass(frozen=True)
class GenerationSources:
    previous: Path
    prepared: Path
    context_root: Path
    audit: Path
    acoustic: Path
    parent: Path
    deployed: Path

    def paths(self):
        return {key: str(path.resolve()) for key, path in vars(self).items()}

    def protect(self, output: Path):
        for path in vars(self).values():
            if output.resolve().is_relative_to(path.resolve()) or path.resolve().is_relative_to(output.resolve()):
                raise ValueError("Generation output must be separate from all parent and data resources.")
        if output.exists() or output.is_symlink():
            raise ValueError("Use a fresh, empty output location.")


def restrict_supervision(target: np.ndarray, mask: np.ndarray, ranges: list[dict], begin: int):
    """Keep the exact checked closing edge, without extending its Gaussian into unknown audio."""
    times = (begin + np.arange(mask.shape[-1])) * .01
    known, closing = np.zeros_like(times, dtype=bool), np.zeros_like(times, dtype=bool)
    for region in ranges:
        known |= (times >= region["start"] - 1e-9) & (times < region["end"] - 1e-9)
        closing |= np.abs(times - region["end"]) <= 1e-9
    mask[:, :, ~known] = 0
    closed = closing & ~known
    mask[:, 2, closed] = target[:, 2, closed] == 1


class GenerationDataset(ContextualTimingDataset):
    def __getitem__(self, index: int):
        features, hidden, target, mask = super().__getitem__(index)
        recording, begin = self.windows[index]
        restrict_supervision(target, mask, self.recordings[recording]["known_ranges"], begin)
        return features, hidden, target, mask


def verified_frontend(deployed: dict, prepared: dict):
    """The cached features are unnormalized. Reuse them only for the same extraction contract."""
    normalization = {"normalizationMean", "normalizationStd"}
    if ({key: value for key, value in deployed.items() if key not in normalization}
            != {key: value for key, value in prepared.items() if key not in normalization}):
        raise ValueError("Acoustic feature contract changed. Regenerate raw features before refinement.")
    for key in normalization:
        values = np.asarray(deployed[key])
        if (values.shape != (82,) or not np.isfinite(values).all()
                or key == "normalizationStd" and (values <= 0).any()):
            raise ValueError("Invalid parent normalization.")
    return deployed


def check_cache(record: dict) -> str:
    """Bind the unnormalized feature payload to the run, including cache corruption checks."""
    path = Path(record["features_path"])
    values = np.load(path, mmap_mode="r", allow_pickle=False)
    if (path.is_symlink() or values.dtype != np.float32 or values.shape != (record["frame_count"], 82)
            or len(values) != (record["audio_frame_count"] + 159) // 160
            or any(not np.isfinite(values[start:start + 16384]).all() for start in range(0, len(values), 16384))):
        raise ValueError("Invalid raw feature grid or payload.")
    return file_hash(path)


def load_generation_inputs(sources: GenerationSources):
    from .split_audit import load_split_audit

    split = load_split_audit(sources.previous, sources.prepared, sources.audit)
    active, hashes = _package_snapshot(sources.deployed, dual=True)
    ancestor, _ = _package_snapshot(sources.parent, dual=False)
    old_hash = file_hash(sources.previous / "corpus.json")
    frontend_hash = file_hash(sources.previous / "frontend.json")
    if (active.get("training", {}).get("trained") is not True
            or active["training"].get("corpus_sha256") != old_hash
            or active["frontendSha256"] != frontend_hash
            or any(active[key] != ancestor[key] for key in
                   ("modelSha256", "encoderSha256", "encoderFrontendSha256", "frontendSha256", "slots"))):
        raise ValueError("Deployed generation graph, acoustic frontend or parent lineage differs.")
    _, records, prepared_frontend, context = load_contextual_corpus(sources.prepared, sources.context_root.resolve())
    frontend = verified_frontend(json.loads((sources.deployed / "frontend.json").read_bytes()), prepared_frontend)
    decoder = json.loads((sources.deployed / "decoder.json").read_bytes())
    model = ContextualTimingModel(active["slots"])
    local, initial = load_initial_weights(sources.acoustic, model.local, old_hash, frontend_hash)
    restored, identity = load_contextual_initial_weights(
        sources.parent, model, old_hash, frontend_hash, context["encoder_sha256"], context["encoder_frontend_sha256"])
    if any(not torch.equal(restored["local." + key], value) for key, value in local.items()):
        raise ValueError("Acoustic ancestor does not match the deployed generation branch.")
    model.load_state_dict(restored, strict=True)
    model.set_local_trainable(False)
    model.eval()
    by_id = {record["id"]: record for record in records}
    train = [by_id[key] for key in split["train_extended"]]
    dev = [by_id[key] for key in split["validation"]]
    if (not train or not dev or not split["train_base"]
            or any(item["split"] != "train" for item in train)
            or any(item["split"] != "validation" for item in dev)
            or any(item["capacity"] > model.slots for item in train + dev)
            or any(segment["label_quality"] != "checked_gold" for item in train for segment in item["segments"])):
        raise ValueError("Refinement requires verified train and validation labels within parent capacity.")
    features = {row["id"]: check_cache(row) for row in train + dev}
    training = GenerationDataset(train, frontend, model.slots, "train")
    validation = ContextualTimingDataset(dev, frontend, model.slots, "validation")
    if not training or not validation:
        raise ValueError("Generation refinement requires both training and validation windows.")
    example, hidden, _, _ = training[0]
    parity = {"local": verify_parent_inference(model.local, sources.acoustic, initial, example),
              "generation": verify_contextual_parent_inference(model, sources.parent, identity, example, hidden)}
    audit = {"sources": sources.paths(), "audit_sha256": file_hash(sources.audit),
             "corpus_sha256": split["prepared_corpus_sha256"], "parent_corpus_sha256": old_hash,
             "frontend_sha256": frontend_hash, "context_identity": context, "raw_features_sha256": features,
             "acoustic_manifest_sha256": file_hash(sources.acoustic / "manifest.json"),
             "parent_manifest_sha256": identity["manifestSha256"], "deployed_hashes": hashes}
    return model, training, dev, decoder, split, audit, parity
