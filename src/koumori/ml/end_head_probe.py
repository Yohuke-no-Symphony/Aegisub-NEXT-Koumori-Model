"""Real-training capacity checks for an immutable-backbone terminal projection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .decoder import peaks, snap_threshold
from .end_head_core import fold_end_delta, load_frozen_parent, verify_fold_examples
from .end_head_dataset import FrozenEndDataset
from .end_head_loss import end_head_loss
from .export import file_hash
from .frontend import context_window, normalize, save_json
from .metrics import point_match_count
from .replay import replay_sampling
from .train import atomic_torch_save, set_seed


def measure_end_windows(logits: np.ndarray, targets: np.ndarray, mask: np.ndarray, decoder: dict,
                         frame_counts: list[int] | None = None) -> dict:
    """Count unique real ends and fixed nonzero capture probes inside canonical training cores."""
    profile = decoder["profiles"]["default"]
    probability = torch.from_numpy(logits).sigmoid().numpy()
    radius = min(profile.get("snapRadiusFrames", 25), 25)
    cases = []
    frame_counts = frame_counts if frame_counts is not None else [logits.shape[-1]] * len(logits)
    for values, target, valid, frame_count in zip(probability, targets, mask, frame_counts, strict=True):
        gold = np.asarray(sorted(set(np.nonzero((target >= 0.999) & (valid > 0))[1].tolist())), dtype=np.int64)
        gold = gold[(gold > 25) & (gold < frame_count - 25)]
        candidates = np.asarray(sorted({frame for slot in range(len(values)) for frame in peaks(
            values[slot, :frame_count], snap_threshold(profile, "end"), profile["peakRadiusFrames"])}), dtype=np.int64)
        known = np.any(valid > 0, axis=0)
        hit = [int(frame) for frame in gold if len(candidates) and np.min(np.abs(candidates - frame)) <= 5]
        counts = {"eligible": 0, "accepted": 0, "correct": 0, "worsened": 0}
        for frame in gold:
            for offset in (-25, -15, -10, -5, 5, 10, 15, 25):
                initial = frame + offset
                if initial < 0 or initial >= len(known) or not known[initial]:
                    continue
                counts["eligible"] += 1
                if not len(candidates):
                    continue
                chosen = candidates[np.argmin(np.abs(candidates - initial))]
                if abs(chosen - initial) > radius:
                    continue
                counts["accepted"] += 1
                error = abs(chosen - frame)
                counts["correct"] += int(error <= 5)
                counts["worsened"] += int(error > abs(offset) + 1)
        cases.append({"reference_count": len(gold), "candidate_count": len(candidates),
                      "matches_50ms": point_match_count(gold, candidates, 5), "hit_gold_frames": hit, **counts})
    keys = ("reference_count", "candidate_count", "matches_50ms", "eligible", "accepted", "correct", "worsened")
    return {**{key: sum(row[key] for row in cases) for key in keys}, "cases": cases,
            "scope": "selected_training_core_ends_more_than_250ms_from_core_edges", "independent_quality_acceptance": False}


def probe_indices(dataset: FrozenEndDataset, reviewed: dict, maximum: int = 12) -> list[int]:
    selected = []
    ranked = []
    for index, (recording_index, begin) in enumerate(dataset.windows):
        record = dataset.recordings[recording_index]
        frame_count = min(1024, record["frame_count"] - begin)
        if frame_count <= 51 or not np.any((dataset.target[index, :, 26:frame_count - 25] >= 0.999)
                                          & (dataset.mask[index, :, 26:frame_count - 25] > 0)):
            continue
        target = dataset.target[index]
        parent = dataset._parent[recording_index][begin // 1024, :, 2]
        centers = (target >= 0.999) & (dataset.mask[index] > 0)
        score = float(np.count_nonzero(dataset.capture[index])) + float(np.maximum(-parent[centers], 0).sum())
        ranked.append((score, index, dataset.domains[index], record["source_group_id"]))
    for domain in ("speech", "singing"):
        seen = set()
        for _, index, category, recording in sorted(ranked, reverse=True):
            if category == domain and recording not in seen:
                selected.append(index)
                seen.add(recording)
            if len(seen) == 2:
                break
    requested = {(item["recording_id"], item["begin_frame"]) for item in reviewed.get("selected_windows", [])}
    selected += [index for index, (recording, begin) in enumerate(dataset.windows)
                 if (dataset.recordings[recording]["id"], begin) in requested]
    if len(set(selected)) > maximum:
        raise ValueError("Capacity window budget cannot silently discard required domains or reviewed feedback.")
    selected += [item[1] for item in sorted(ranked, reverse=True)]
    return list(dict.fromkeys(selected))[:maximum]


def canonical_examples(dataset: FrozenEndDataset, indices: list[int], frontend: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    examples = []
    for index in indices:
        recording_index, begin = dataset.windows[index]
        record = dataset.recordings[recording_index]
        raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
        hidden = np.load(record["context_features_path"], mmap_mode="r", allow_pickle=False)
        left, right = max(0, begin - 512), min(len(raw), begin + 1536)
        examples.append((context_window(normalize(raw[left:right], frontend), begin - left, frontend),
                         np.array(hidden[begin // 1024], copy=True)))
    return examples


def probe_end_head(cache_root: Path, prepared: Path, output: Path, feedback_manifest: Path,
                   *, device: str = "cpu", steps: int = 200) -> dict:
    """Test train-only correction capacity before authorizing a full terminal-head matrix."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new capacity-probe output directory.")
    cache, parent, frontend = load_frozen_parent(cache_root, prepared)
    decoder = cache["parent_initialization"]["decoder"]
    dataset = FrozenEndDataset(cache, frontend, "train", decoder, output / "supervision")
    _, reviewed = replay_sampling(dataset, cache["recordings"], feedback_manifest,
                                 cache["prepared_corpus_sha256"], 0.02)
    selected = probe_indices(dataset, reviewed)
    if not selected:
        raise ValueError("Capacity probe requires real trusted train endpoints.")
    samples = [dataset[index] for index in selected]
    frame_counts = [min(1024, dataset.recordings[dataset.windows[index][0]]["frame_count"]
                        - dataset.windows[index][1]) for index in selected]
    batch = [torch.from_numpy(np.stack([item[column] for item in samples])).to(device) for column in range(7)]
    fused, _, parent_logits, target, mask, capture, protection = batch
    options = {"objective": "localized", "localization_weight": 0.05, "negative_weight": 0.0,
               "teacher_weight": 0.25, "capture_weight": 0.05,
               "capture_threshold": snap_threshold(decoder["profiles"]["default"], "end"), "capture_margin": 0.2}
    identity = {"cache_corpus_sha256": file_hash(cache_root / "corpus.json"),
                "parent_manifest_sha256": cache["parent_initialization"]["manifestSha256"],
                "supervision": dataset.supervision_identity, "loss_options": options, "steps": steps,
                "learning_rates": [0.0003, 0.001], "device": device, "thresholds_calibrated": False,
                "windows": [{"recording_id": dataset.recordings[dataset.windows[index][0]]["id"],
                             "begin_frame": dataset.windows[index][1], "domain": dataset.domains[index]}
                            for index in selected], "policy": "finite_gradients_end_changed_parent_hits_preserved_and_observed_repair"}
    save_json(output / "configuration.json", identity)
    initial = measure_end_windows(parent_logits.cpu().numpy(), target.cpu().numpy(), mask.cpu().numpy(), decoder, frame_counts)
    initial_loss = float(end_head_loss(parent_logits, target, mask, parent_logits=parent_logits,
                                       capture_negative_mask=capture, true_end_protection_mask=protection, **options))
    results = []
    for learning_rate in identity["learning_rates"]:
        set_seed(17)
        weight = torch.nn.Parameter(torch.zeros((cache["slots"], cache["context_width"], 1), device=device))
        bias = torch.nn.Parameter(torch.zeros(cache["slots"], device=device))
        optimizer = torch.optim.Adam([weight, bias], lr=learning_rate)
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            predicted = parent_logits + F.conv1d(fused, weight, bias)
            loss = end_head_loss(predicted, target, mask, parent_logits=parent_logits,
                                 capture_negative_mask=capture, true_end_protection_mask=protection, **options)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite terminal capacity loss.")
            loss.backward()
            if any(not torch.isfinite(parameter.grad).all() for parameter in (weight, bias)):
                raise ValueError("Nonfinite terminal capacity gradient.")
            torch.nn.utils.clip_grad_norm_([weight, bias], 1)
            optimizer.step()
        with torch.no_grad():
            predicted = parent_logits + F.conv1d(fused, weight, bias)
            final_loss = float(end_head_loss(predicted, target, mask, parent_logits=parent_logits,
                                             capture_negative_mask=capture, true_end_protection_mask=protection, **options))
        final = measure_end_windows(predicted.detach().cpu().numpy(), target.cpu().numpy(), mask.cpu().numpy(), decoder, frame_counts)
        preserved = all(set(old["hit_gold_frames"]).issubset(new["hit_gold_frames"])
                        for old, new in zip(initial["cases"], final["cases"], strict=True))
        observed = (final["matches_50ms"] > initial["matches_50ms"] or
                    final["correct"] > initial["correct"] and final["worsened"] <= initial["worsened"])
        candidate, fold = fold_end_delta(parent, weight.detach().cpu(), bias.detach().cpu())
        proof = verify_fold_examples(parent, candidate, canonical_examples(dataset, selected, frontend))
        passed = preserved and observed and proof["passed"] and final_loss < initial_loss
        row = {"learning_rate": learning_rate, "initial_loss": initial_loss, "final_loss": final_loss,
               "initial": initial, "final": final, "parent_hits_preserved": preserved, "observed_repair": observed,
               "fold": fold, "full_forward_proof": proof, "passed": passed}
        results.append(row)
        atomic_torch_save(output / f"delta-{learning_rate}.pt", {"delta_weight": weight.detach().cpu(),
                                                                "delta_bias": bias.detach().cpu()})
        print(json.dumps({"event": "end_head_capacity", "learning_rate": learning_rate, "passed": passed,
                          "initial_matches": initial["matches_50ms"], "final_matches": final["matches_50ms"],
                          "preserved": preserved}), flush=True)
    result = {"status": "capacity_demonstrated" if any(row["passed"] for row in results) else "insufficient_capacity",
              "passed": any(row["passed"] for row in results), "results": results,
              "configuration_sha256": file_hash(output / "configuration.json"), "independent_quality_acceptance": False,
              "frozen_test_read": False, "release_candidate": False}
    save_json(output / "capacity-summary.json", result)
    return result
