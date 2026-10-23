"""Verified frozen-parent loading, end-only deltas and full-model folding checks."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .contextual_initialization import load_contextual_initial_weights
from .contextual_model import ContextualTimingModel
from .end_head_cache import (
    CACHE_CONTRACT,
    EXTRACTION_SOURCES,
    PAYLOAD_NAMES,
    _document_sha256,
    _expected_shapes,
    _read_json,
    _record_metadata,
    _validate_children,
)
from .export import file_hash


def _regular_hash(path: Path, checksum: str) -> None:
    if (path.is_symlink() or not path.is_file() or not isinstance(checksum, str)
            or len(checksum) != 64 or file_hash(path) != checksum):
        raise ValueError(f"Frozen end-head file SHA-256 mismatch or unsafe file: {path}")


def _record_base(record: dict) -> dict:
    return {key: value for key, value in record.items() if not key.startswith("end_cache_")}


def _delta_cpu(delta_weight: torch.Tensor, delta_bias: torch.Tensor,
               slots: int | None = None, width: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if (not isinstance(delta_weight, torch.Tensor) or not isinstance(delta_bias, torch.Tensor)
            or delta_weight.dtype != torch.float32 or delta_bias.dtype != torch.float32
            or delta_weight.ndim != 3 or delta_weight.shape[2] != 1
            or not delta_weight.shape[0] or not delta_weight.shape[1]
            or delta_bias.shape != (delta_weight.shape[0],)
            or (slots is not None and delta_weight.shape[0] != slots)
            or (width is not None and delta_weight.shape[1] != width)
            or not torch.isfinite(delta_weight).all() or not torch.isfinite(delta_bias).all()):
        raise ValueError("End-head deltas must be finite float32 [slots,width,1] weights and [slots] bias.")
    return delta_weight.detach().cpu().clone(), delta_bias.detach().cpu().clone()


def _state_cpu(model: ContextualTimingModel) -> dict[str, torch.Tensor]:
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    if any(value.dtype != torch.float32 or not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Frozen parent and candidate state must contain only finite float32 tensors.")
    return state


def _invariant_weights(parent: ContextualTimingModel, candidate: ContextualTimingModel) -> tuple[dict, dict, list[int]]:
    if (parent.slots != candidate.slots or parent.width != candidate.width
            or parent.context_width != candidate.context_width):
        raise ValueError("End-head folding cannot change the parent architecture.")
    first, second = _state_cpu(parent), _state_cpu(candidate)
    if first.keys() != second.keys():
        raise ValueError("End-head folding cannot change model state keys.")
    ends = list(range(2, parent.slots * 3, 3))
    other_rows = [index for index in range(parent.slots * 3) if index not in ends]
    for key in first:
        if first[key].shape != second[key].shape:
            raise ValueError("End-head folding cannot change model state shapes.")
        expected, actual = first[key], second[key]
        if key in ("correction.weight", "correction.bias"):
            expected, actual = expected[other_rows], actual[other_rows]
        if not torch.equal(expected, actual):
            raise ValueError(f"End-head folding changed non-end weights: {key}")
    return first, second, ends


def load_frozen_parent(cache_root: Path, prepared: Path) -> tuple[dict, ContextualTimingModel, dict]:
    """Read and verify an existing complete cache and its exact frozen parent without rewriting it."""
    if cache_root.is_symlink() or prepared.is_symlink():
        raise ValueError("Frozen end-head roots cannot be symbolic links.")
    cache_root, prepared = cache_root.resolve(), prepared.resolve()
    _validate_children(cache_root, {"configuration.json", "corpus.json", "parent-state.npz", "recordings", "extraction.lock"})
    cache = _read_json(cache_root / "corpus.json")
    if (cache.get("complete") is not True or cache.get("cache_contract") != CACHE_CONTRACT
            or cache.get("frozen_test_read") is not False or type(cache.get("schema_version")) is not int
            or cache["schema_version"] != 1):
        raise ValueError("Frozen end-head loading requires a complete identified cache without test data.")
    _regular_hash(prepared / "corpus.json", cache.get("prepared_corpus_sha256"))
    _regular_hash(prepared / "frontend.json", cache.get("frontend_sha256"))
    _regular_hash(cache_root / "configuration.json", cache.get("configuration_sha256"))
    configuration = _read_json(cache_root / "configuration.json")
    if (configuration != cache.get("extraction_identity") or configuration.get("cache_contract") != CACHE_CONTRACT
            or configuration.get("parent_initialization") != cache.get("parent_initialization")
            or configuration.get("context_identity") != cache.get("context_identity")
            or configuration.get("prepared_corpus_sha256") != cache["prepared_corpus_sha256"]
            or configuration.get("frontend_sha256") != cache["frontend_sha256"]
            or configuration.get("parent_state_sha256") != cache.get("parent_state_sha256")
            or configuration.get("frozen_test_read") is not False):
        raise ValueError("Frozen end-head configuration and corpus identities differ.")
    extraction = configuration.get("extraction_source_sha256")
    if not isinstance(extraction, dict) or set(extraction) != set(EXTRACTION_SOURCES):
        raise ValueError("Frozen feature extraction source identity is incomplete.")
    for filename, checksum in extraction.items():
        _regular_hash(Path(__file__).parent / filename, checksum)
    dimensions = [cache.get(name) for name in ("slots", "local_width", "context_width")]
    if (any(type(value) is not int or value < 1 or value > 1024 for value in dimensions)
            or dimensions[0] > 6 or any(configuration.get(name) != cache[name]
                                       for name in ("slots", "local_width", "context_width"))):
        raise ValueError("Frozen end-head model dimensions are invalid or changed.")
    model = ContextualTimingModel(dimensions[0], width=dimensions[1], context_width=dimensions[2])
    identity = cache["parent_initialization"]
    context = cache["context_identity"]
    if (not isinstance(identity, dict) or not isinstance(identity.get("packageDirectory"), str)
            or not identity.get("packageDirectory")
            or not isinstance(context, dict)):
        raise ValueError("Frozen end-head parent identity is incomplete.")
    parent_state, checked_identity = load_contextual_initial_weights(
        Path(identity["packageDirectory"]), model, cache["prepared_corpus_sha256"], cache["frontend_sha256"],
        context.get("encoder_sha256"), context.get("encoder_frontend_sha256"))
    if checked_identity != identity:
        raise ValueError("Frozen end-head parent package identity changed.")
    state_path = cache_root / "parent-state.npz"
    if cache.get("parent_state_path") != str(state_path):
        raise ValueError("Frozen end-head parent state must remain inside its cache root.")
    _regular_hash(state_path, cache.get("parent_state_sha256"))
    expected_shapes = {key: list(value.shape) for key, value in model.state_dict().items()}
    if cache.get("parent_state_shapes") != expected_shapes:
        raise ValueError("Frozen end-head parent state shapes changed.")
    with np.load(state_path, allow_pickle=False) as arrays:
        if set(arrays.files) != parent_state.keys():
            raise ValueError("Frozen end-head parent state must contain exactly all model keys.")
        restored = {}
        for key, expected in parent_state.items():
            values = arrays[key]
            if (values.dtype != np.float32 or list(values.shape) != expected_shapes[key]
                    or not np.isfinite(values).all()):
                raise ValueError(f"Frozen end-head parent state has invalid shape, dtype or values: {key}")
            actual = torch.from_numpy(np.array(values, copy=True, order="C"))
            if not torch.equal(actual, expected):
                raise ValueError(f"Frozen end-head parent state differs from its verified ONNX package: {key}")
            restored[key] = actual
    model.load_state_dict(restored, strict=True)
    model.eval().requires_grad_(False)
    originals = _read_json(prepared / "corpus.json").get("recordings")
    records, sources = cache.get("recordings"), configuration.get("inputs")
    if (not isinstance(originals, list) or not isinstance(records, list) or not records
            or not isinstance(sources, list) or len(sources) != len(records)
            or any(not isinstance(record, dict) or record.get("split") not in ("train", "validation") for record in records)):
        raise ValueError("Frozen end-head cache must contain only train and validation recordings.")
    wanted = {record["id"]: record for record in originals if record.get("split") in ("train", "validation")}
    if len({record.get("id") for record in records}) != len(records) or {record.get("id") for record in records} != wanted.keys():
        raise ValueError("Frozen end-head cache must cover exactly all prepared train and validation recordings.")
    _validate_children(cache_root / "recordings", set(wanted))
    source_groups = {}
    for record, source in zip(records, sources, strict=True):
        base = _record_base(record)
        original = wanted[record["id"]]
        if (any(base.get(key) != value for key, value in original.items())
                or any(key not in original and not key.startswith("context_") for key in base)
                or not isinstance(source, dict) or source.get("recording_id") != base["id"]
                or source.get("split") != base["split"] or source.get("metadata_sha256") != _document_sha256(base)):
            raise ValueError("Frozen end-head cache altered original recording identity or supervision.")
        source_groups.setdefault(base["source_group_id"], set()).add(base["split"])
        directory = cache_root / "recordings" / base["id"]
        _validate_children(directory, {"metadata.json", *(name + ".npy" for name in PAYLOAD_NAMES)})
        for name, field in (("features", "features_path"), ("context_features", "context_features_path")):
            _regular_hash(Path(base[field]), source.get(name + "_sha256"))
        current = _record_metadata(directory, base, source, _expected_shapes(base, model), cache["configuration_sha256"])
        if current != record:
            raise ValueError("Frozen end-head recording metadata or payload hashes changed.")
    if any(len(splits) != 1 for splits in source_groups.values()):
        raise ValueError("Frozen end-head source groups must remain exclusive to one split.")
    return cache, model, _read_json(prepared / "frontend.json")


def fold_end_delta(parent_model: ContextualTimingModel, delta_weight: torch.Tensor,
                   delta_bias: torch.Tensor) -> tuple[ContextualTimingModel, dict]:
    """Fold an independent FP32 end-only correction into a copied full deployment model."""
    weight, bias = _delta_cpu(delta_weight, delta_bias, parent_model.slots, parent_model.context_width)
    before = _state_cpu(parent_model)
    candidate = copy.deepcopy(parent_model).cpu().eval().requires_grad_(False)
    ends = list(range(2, parent_model.slots * 3, 3))
    with torch.no_grad():
        candidate.correction.weight[ends] += weight
        candidate.correction.bias[ends] += bias
    _, state, checked_ends = _invariant_weights(parent_model, candidate)
    if any(not torch.equal(before[key], value.detach().cpu()) for key, value in parent_model.state_dict().items()):
        raise ValueError("End-head folding mutated the original parent model.")
    if (not torch.equal(state["correction.weight"][ends], before["correction.weight"][ends] + weight)
            or not torch.equal(state["correction.bias"][ends], before["correction.bias"][ends] + bias)):
        raise ValueError("End-head folding did not apply exactly the declared delta.")
    return candidate, {"passed": True, "end_rows": checked_ends,
                       "delta_parameter_count": weight.numel() + bias.numel(),
                       "delta_weight_sha256": hashlib.sha256(weight.numpy().tobytes()).hexdigest(),
                       "delta_bias_sha256": hashlib.sha256(bias.numpy().tobytes()).hexdigest(),
                       "non_end_weights_unchanged": True, "parent_unchanged": True,
                       "float32_finite": True, "standalone_full_model": True,
                       "changed_end_rows": [row for row in ends if not torch.equal(
                           before["correction.weight"][row], state["correction.weight"][row]) or not torch.equal(
                           before["correction.bias"][row], state["correction.bias"][row])]}


def predict_cached_end(record: dict, delta_weight: torch.Tensor, delta_bias: torch.Tensor,
                       device: str = "cpu", batch_size: int = 32) -> np.ndarray:
    """Return trimmed probabilities for train/validation from frozen logits and an end-only delta."""
    if record.get("split") not in ("train", "validation"):
        raise ValueError("Cached end-head prediction never reads frozen test data.")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Cached end-head prediction batch size must be positive.")
    weight, bias = _delta_cpu(delta_weight, delta_bias)
    slots, width = weight.shape[:2]
    frames = record.get("frame_count")
    if (type(frames) is not int or frames < 1 or record.get("end_cache_contract") != CACHE_CONTRACT
            or not isinstance(record.get("end_cache_metadata_path"), str)):
        raise ValueError("Cached end-head recording metadata is incomplete.")
    metadata_path = Path(record["end_cache_metadata_path"])
    if metadata_path.name != "metadata.json":
        raise ValueError("Cached end-head metadata must have its canonical filename.")
    _regular_hash(metadata_path, record.get("end_cache_metadata_sha256"))
    metadata = _read_json(metadata_path)
    source = metadata.get("input_identity")
    base = _record_base(record)
    if (not isinstance(source, dict) or source.get("recording_id") != record.get("id")
            or source.get("split") != record["split"] or source.get("metadata_sha256") != _document_sha256(base)):
        raise ValueError("Cached end-head recording identity or labels changed.")
    cores = (frames + 1023) // 1024
    shapes = {"fused": [cores, width, 1024], "acoustic": [cores, slots, 3, 1024], "parent": [cores, slots, 3, 1024]}
    current = _record_metadata(metadata_path.parent, base, source, shapes, metadata.get("configuration_sha256"))
    if current != record:
        raise ValueError("Cached end-head payload metadata or hashes changed.")
    fused = np.load(record["end_cache_fused_path"], mmap_mode="r", allow_pickle=False)
    parent = np.load(record["end_cache_parent_path"], mmap_mode="r", allow_pickle=False)
    weight, bias = weight.to(device), bias.to(device)
    result = np.empty((frames, slots, 3), dtype=np.float32)
    with torch.inference_mode():
        for begin in range(0, cores, batch_size):
            end = min(cores, begin + batch_size)
            features = torch.from_numpy(np.array(fused[begin:end], dtype=np.float32, copy=True)).to(device)
            logits = torch.from_numpy(np.array(parent[begin:end], dtype=np.float32, copy=True)).to(device)
            logits[:, :, 2, :] += F.conv1d(features, weight, bias)
            if not torch.isfinite(logits).all():
                raise ValueError("Cached end-head delta produced nonfinite logits.")
            probabilities = logits.sigmoid().permute(0, 3, 1, 2).reshape(-1, slots, 3).cpu().numpy()
            first, last = begin * 1024, min(frames, end * 1024)
            result[first:last] = probabilities[:last - first]
    return result


def verify_fold_examples(parent: ContextualTimingModel, candidate: ContextualTimingModel,
                         examples: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    """Check full CPU forwards and exact coverage/start invariance on explicit real feature windows."""
    if not examples:
        raise ValueError("Fold verification requires at least one explicit full-model input example.")
    before_parent, before_candidate, ends = _invariant_weights(parent, candidate)
    reference = copy.deepcopy(parent).cpu().eval().requires_grad_(False)
    folded = copy.deepcopy(candidate).cpu().eval().requires_grad_(False)
    observations = []
    with torch.inference_mode():
        for features, context in examples:
            if (not isinstance(features, np.ndarray) or not isinstance(context, np.ndarray)
                    or features.shape != (82, 2048) or context.shape != (768, 512)
                    or features.dtype != np.float32 or context.dtype != np.float32
                    or not np.isfinite(features).all() or not np.isfinite(context).all()):
                raise ValueError("Fold examples must be finite FP32 [82,2048] and [768,512] arrays.")
            local = torch.from_numpy(np.array(features[None], copy=True))
            hidden = torch.from_numpy(np.array(context[None], copy=True))
            first, second = reference(local, hidden), folded(local, hidden)
            if not torch.isfinite(first).all() or not torch.isfinite(second).all():
                raise ValueError("Folded full-model prediction must be finite.")
            if not torch.equal(first[:, :, :2, :], second[:, :, :2, :]):
                raise ValueError("Folded full-model coverage/start logits changed.")
            parent_probability, candidate_probability = first.sigmoid(), second.sigmoid()
            if not torch.equal(parent_probability[:, :, :2, :], candidate_probability[:, :, :2, :]):
                raise ValueError("Folded full-model coverage/start probabilities changed.")
            observations.append({"coverage_start_exact": True,
                                 "maximum_end_logit_change": float((first[:, :, 2] - second[:, :, 2]).abs().max()),
                                 "maximum_end_probability_change": float((parent_probability[:, :, 2]
                                                                           - candidate_probability[:, :, 2]).abs().max()),
                                 "float32_finite": True, "full_model_forward": True})
    if (any(not torch.equal(before_parent[key], value.detach().cpu()) for key, value in parent.state_dict().items())
            or any(not torch.equal(before_candidate[key], value.detach().cpu()) for key, value in candidate.state_dict().items())):
        raise ValueError("Fold verification mutated a supplied model.")
    return {"passed": True, "provider": "pytorch_cpu_fp32", "end_rows": ends,
            "examples": observations, "example_count": len(observations), "coverage_start_exact": True,
            "non_end_weights_unchanged": True, "parent_unchanged": True, "candidate_unchanged": True,
            "mixed_probability_proxy_used": False, "full_model_forward": True,
            "onnx_or_csharp_deployment_verified": False}
