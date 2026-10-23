"""Frozen-source evaluation against trusted human subtitle intervals."""

from __future__ import annotations

import numpy as np
import torch

from .decoder import decode, peaks, snap_threshold
from .domains import evaluation_views, known_intervals, view_protocol
from .frontend import context_window, normalize
from .metrics import interval_metrics, point_match_count


def predict_recording(model, recording: dict, frontend: dict, device: str, batch_size: int = 8) -> np.ndarray:
    raw = np.load(recording["features_path"], mmap_mode="r")
    output = np.empty((len(raw), model.slots, 3), dtype=np.float32)
    starts = list(range(0, len(raw), 1024))
    model.eval()
    with torch.inference_mode():
        for batch_start in range(0, len(starts), batch_size):
            current = starts[batch_start:batch_start + batch_size]
            windows = []
            for begin in current:
                left = max(0, begin - 512)
                right = min(len(raw), begin + 1536)
                windows.append(context_window(normalize(raw[left:right], frontend), begin - left, frontend))
            inputs = torch.from_numpy(np.stack(windows)).to(device)
            predictions = model(inputs).sigmoid().permute(0, 3, 1, 2).cpu().numpy()
            for begin, prediction in zip(current, predictions):
                count = min(1024, len(raw) - begin)
                output[begin:begin + count] = prediction[:count]
    return output


def snap_metrics(reference: list[dict], probabilities: np.ndarray, decoder: dict,
                 known_ranges: list[dict] | None = None, profile: str = "default",
                 pixels_per_second: float | None = None, maximum_milliseconds: int = 250) -> dict:
    config = decoder["profiles"].get(profile, decoder["profiles"]["default"])
    frame_seconds = decoder["frameSeconds"]
    radius = min(config.get("snapRadiusFrames", 25) * frame_seconds, maximum_milliseconds / 1000)
    if pixels_per_second is not None:
        if not np.isfinite(pixels_per_second) or pixels_per_second <= 0:
            raise ValueError("Pixels per second must be finite and positive.")
        radius = min(radius, 8 / pixels_per_second)
    offsets = (0.0, 0.05, 0.1, 0.15, 0.25)
    summaries = {offset: {"count": 0, "accepted": 0, "correct_within_50ms": 0,
                          "worsened_over_10ms": 0, "errors": []} for offset in offsets}
    aggregate = {}

    def known(values):
        if known_ranges is None:
            return np.ones(values.shape, dtype=bool)
        result = np.zeros(values.shape, dtype=bool)
        for region in known_ranges:
            result |= (values >= region["start"]) & (values <= region["end"])
        return result

    for channel, name in ((1, "start"), (2, "end")):
        candidates = np.asarray(sorted({
            frame * frame_seconds for slot in range(probabilities.shape[1])
            for frame in peaks(probabilities[:, slot, channel],
                               snap_threshold(config, name),
                               config["peakRadiusFrames"])
        }))
        gold = np.asarray([segment[name] for segment in reference], dtype=np.float64)
        gold = gold[known(gold)]
        edge = {"eligible": 0, "accepted": 0, "correct": 0, "worsened": 0,
                "unique_reference_edges": len(np.unique(gold)), "candidate_count": len(candidates)}
        accepted_references = set()
        for offset in offsets:
            for sign in ((1,) if offset == 0 else (-1, 1)):
                initial = gold + sign * offset
                eligible = known(initial)
                current_gold, initial = gold[eligible], initial[eligible]
                errors = np.full(len(initial), offset, dtype=np.float64)
                accepted = np.zeros(len(initial), dtype=bool)
                if len(candidates):
                    insertion = np.searchsorted(candidates, initial)
                    left = candidates[np.clip(insertion - 1, 0, len(candidates) - 1)]
                    right = candidates[np.clip(insertion, 0, len(candidates) - 1)]
                    chosen = np.where(np.abs(left - initial) <= np.abs(right - initial), left, right)
                    accepted = np.abs(chosen - initial) <= radius + 1e-8
                    errors[accepted] = np.abs(chosen[accepted] - current_gold[accepted])
                correct = accepted & (errors <= 0.050001)
                worsened = accepted & (errors > offset + 0.010001)
                summary = summaries[offset]
                summary["count"] += len(initial)
                summary["accepted"] += int(accepted.sum())
                summary["correct_within_50ms"] += int(correct.sum())
                summary["worsened_over_10ms"] += int(worsened.sum())
                summary["errors"].extend(errors.tolist())
                if offset > 0:
                    edge["eligible"] += len(initial)
                    edge["accepted"] += int(accepted.sum())
                    edge["correct"] += int(correct.sum())
                    edge["worsened"] += int(worsened.sum())
                    accepted_references.update(current_gold[accepted].tolist())
        edge["accepted_unique_reference_edges"] = len(accepted_references)
        aggregate[name] = edge
    result = {}
    for offset, summary in summaries.items():
        errors = summary.pop("errors")
        summary["mae_ms_including_abstention"] = float(np.mean(errors) * 1000) if errors else None
        result[f"initial_offset_{round(offset * 1000)}ms"] = summary
    result["acceptance"] = aggregate
    result["protocol"] = {"offsets_ms": [-250, -150, -100, -50, 50, 100, 150, 250],
                          "radius_ms": radius * 1000, "ui_zoom_pixel_limit_applied": pixels_per_second is not None,
                          "pixels_per_second": pixels_per_second,
                          "probe_protocol": "fixed_initial_error_capture_rate",
                          "fixed_offsets_may_lie_outside_capture_radius": True,
                          "correct_within_ms": 50, "zero_offset_excluded_from_benefit": True,
                          "offset_probes_are_not_independent_reference_edges": True}
    return result


def raw_snap_metrics(reference: list[dict], probabilities: np.ndarray, decoder: dict,
                     known_ranges: list[dict], profile: str = "default") -> dict:
    """Measure every published snap peak, including false edges deep inside complete sentences."""
    config = decoder["profiles"].get(profile, decoder["profiles"]["default"])
    result = {}
    for channel, edge in ((1, "start"), (2, "end")):
        candidate = sorted({frame * decoder["frameSeconds"] for slot in range(probabilities.shape[1])
                            for frame in peaks(probabilities[:, slot, channel],
                                               snap_threshold(config, edge),
                                               config["peakRadiusFrames"])})
        candidate = [value for value in candidate if any(region["start"] <= value <= region["end"]
                                                        for region in known_ranges)]
        gold = sorted({segment[edge] for segment in reference if any(region["start"] <= segment[edge] <= region["end"]
                                                                   for region in known_ranges)})
        matches = point_match_count(gold, candidate, 0.05)
        precision = matches / len(candidate) if candidate else 0.0
        recall = matches / len(gold) if gold else 0.0
        result[edge] = {"reference_count": len(gold), "candidate_count": len(candidate), "matches_50ms": matches,
                        "precision_50ms": precision, "recall_50ms": recall,
                        "f1_50ms": 2 * matches / (len(gold) + len(candidate)) if gold or candidate else 0.0}
    return result


def evaluate_recordings(model, recordings: list[dict], frontend: dict, decoder: dict, device: str,
                        include_snap: bool = True) -> dict:
    results = []
    domain_results = []
    for recording in recordings:
        probabilities = predict_recording(model, recording, frontend, device)
        profile = "default"
        predictions = decode(probabilities, decoder, recording["duration_seconds"], profile)
        known = recording["known_ranges"]
        references = known_intervals(recording, recording["segments"])
        predictions = known_intervals(recording, predictions)
        entry = {"recording_id": recording["id"], "source_group_id": recording["source_group_id"],
                 "domain": "all", "metrics": interval_metrics(references, predictions),
                 "candidate_durations": duration_summary(predictions)}
        if include_snap:
            entry["snap"] = snap_metrics(references, probabilities, decoder, known, profile)
            entry["raw_snap"] = raw_snap_metrics(references, probabilities, decoder, known, profile)
            entry["snap_ui_zoom"] = {str(zoom): snap_metrics(references, probabilities, decoder, known, profile, zoom)
                                     for zoom in (20, 100, 400)}
        results.append(entry)
        for domain, (domain_reference, domain_prediction) in evaluation_views(recording, predictions).items():
            if not domain_reference and not domain_prediction:
                continue
            domain_entry = {"recording_id": recording["id"], "source_group_id": recording["source_group_id"],
                            "domain": domain, "metrics": interval_metrics(domain_reference, domain_prediction),
                            "candidate_durations": duration_summary(domain_prediction)}
            if include_snap:
                domain_entry["snap"] = snap_metrics(domain_reference, probabilities, decoder, known, profile)
                domain_entry["snap_ui_zoom"] = {
                    str(zoom): snap_metrics(domain_reference, probabilities, decoder, known, profile, zoom)
                    for zoom in (20, 100, 400)}
            domain_results.append(domain_entry)
    metrics = [entry["metrics"] for entry in results]
    domains = sorted({entry["domain"] for entry in domain_results})
    splits = {item.get("split", "unspecified") for item in recordings}
    return {"recordings": results, "domain_recordings": domain_results,
            "evaluated_split": next(iter(splits)) if len(splits) == 1 else "mixed",
            "source_group_count": len({item["source_group_id"] for item in recordings}),
            "deployment_profile": "default", "domain_protocol": view_protocol(),
            "macro_f1_50ms": float(np.mean([item["f1_50ms"] for item in metrics])) if metrics else 0.0,
            "macro_f1_100ms": float(np.mean([item["f1_100ms"] for item in metrics])) if metrics else 0.0,
            "domains": {domain: {"recording_count": sum(item["domain"] == domain for item in domain_results),
                                  "macro_f1_50ms": float(np.mean([item["metrics"]["f1_50ms"] for item in domain_results if item["domain"] == domain]))}
                        for domain in domains}}


def duration_summary(segments: list[dict]) -> dict:
    durations = np.asarray([item["end"] - item["start"] for item in segments])
    return {"count": len(segments), "under_100ms": int(np.count_nonzero(durations < 0.1 - 1e-8)),
            "under_200ms": int(np.count_nonzero(durations < 0.2 - 1e-8)),
            "under_500ms": int(np.count_nonzero(durations < 0.5 - 1e-8)),
            "p05_p50_p95_ms": (np.quantile(durations, [0.05, 0.5, 0.95]) * 1000).tolist() if len(durations) else []}
