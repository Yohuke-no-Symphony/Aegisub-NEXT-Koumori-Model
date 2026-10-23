"""Validation-only timing distributions and energy comparison, independent of selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .baseline import energy_probabilities, evaluate_energy_baseline
from .decoder import decode, make_decoder, peaks
from .domains import domain_at, domain_regions, evaluation_views, view_protocol
from .evaluate import predict_recording
from .frontend import save_json
from .metrics import interval_metrics
from .model import TimingModel


def matched_edge_errors(reference: list[float], predictions: list[float], radius: float = 0.5) -> np.ndarray:
    gold, candidate = np.sort(reference), np.sort(predictions)
    if not len(gold) or not len(candidate):
        return np.empty(0)
    rows, columns, costs = [], [], []
    for row, value in enumerate(gold):
        first = np.searchsorted(candidate, value - radius, side="left")
        last = np.searchsorted(candidate, value + radius, side="right")
        for column in range(first, last):
            rows.append(row)
            columns.append(column)
            costs.append(1 + abs(candidate[column] - value) / (len(gold) + 1))
    graph = csr_matrix((np.concatenate([costs, np.full(len(gold), 3.0)]),
                        (np.concatenate([rows, np.arange(len(gold))]),
                         np.concatenate([columns, len(candidate) + np.arange(len(gold))]))),
                       shape=(len(gold), len(candidate) + len(gold)))
    matched_rows, matched_columns = min_weight_full_bipartite_matching(graph)
    valid = matched_columns < len(candidate)
    return (candidate[matched_columns[valid]] - gold[matched_rows[valid]]) * 1000


def distribution(values: list[float]) -> dict:
    data = np.asarray(values)
    bins = [-500.001, -250, -100, -50, -20, -10, -0.001, 0.001, 10, 20, 50, 100, 250, 500.001]
    counts, _ = np.histogram(data, bins)
    return {"matched_count": len(data), "mean_signed_ms": float(data.mean()) if len(data) else None,
            "median_signed_ms": float(np.median(data)) if len(data) else None,
            "mae_ms": float(np.mean(np.abs(data))) if len(data) else None,
            "absolute_p50_p90_p95_ms": np.quantile(np.abs(data), [0.5, 0.9, 0.95]).tolist() if len(data) else [],
            "early_over_50ms": int((data < -50.0001).sum()), "late_over_50ms": int((data > 50.0001).sum()),
            "histogram_edges_ms": bins, "histogram_counts": counts.tolist()}


def diagnose(recordings: list[dict], outputs: list[np.ndarray], decoder: dict) -> dict:
    entries = []
    aggregate = {domain: {"reference_count": 0, "predicted_count": 0, "matched_count": 0,
                          "matches_50ms": 0, "errors": {}}
                 for domain in ("speech", "singing", "mixed", "unknown")}
    config = decoder["profiles"]["default"]
    for recording, probabilities in zip(recordings, outputs):
        predictions = decode(probabilities, decoder, recording["duration_seconds"], "default")
        regions = domain_regions(recording)
        views = evaluation_views(recording, predictions)
        for domain, (references, candidates) in views.items():
            if not references and not candidates:
                continue
            measured = interval_metrics(references, candidates)
            entries.append({"recording_id": recording["id"], "source_group_id": recording["source_group_id"],
                            "domain": domain, "metrics": measured})
            target = aggregate[domain]
            for field in ("reference_count", "predicted_count", "matched_count", "matches_50ms"):
                target[field] += measured[field]
            for channel, edge in ((1, "start"), (2, "end")):
                for kind, threshold in (("generation_peaks", config[edge + "Threshold"]),
                                        ("accepted_snap_peaks", config["snap" + edge.title() + "Threshold"])):
                    timestamps = sorted({frame * 0.01 for slot in range(probabilities.shape[1])
                                         for frame in peaks(probabilities[:, slot, channel], threshold, config["peakRadiusFrames"])
                                         if domain_at(regions, frame * 0.01) == domain})
                    errors = matched_edge_errors([item[edge] for item in references], timestamps)
                    target["errors"].setdefault(f"{kind}.{edge}", []).extend(errors.tolist())
                errors = matched_edge_errors([item[edge] for item in references], [item[edge] for item in candidates])
                target["errors"].setdefault(f"decoded.{edge}", []).extend(errors.tolist())
    for target in aggregate.values():
        target["errors"] = {key: distribution(values) for key, values in target["errors"].items()}
        target["unmatched_reference_rate"] = (target["reference_count"] - target["matched_count"]) / target["reference_count"] if target["reference_count"] else None
        target["unmatched_prediction_rate"] = (target["predicted_count"] - target["matched_count"]) / target["predicted_count"] if target["predicted_count"] else None
        target["gold_consistency_proxy"] = target["matches_50ms"] / target["predicted_count"] if target["predicted_count"] else None
    return {"domains": aggregate, "recordings": entries}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    corpus = json.loads((args.prepared / "corpus.json").read_text())["recordings"]
    recordings = [item for item in corpus if item["split"] == "validation"]
    frontend = json.loads((args.prepared / "frontend.json").read_text())
    seed_dir = args.run / f"seed-{args.seed}"
    decoder = json.loads((seed_dir / "decoder.json").read_text())
    model = TimingModel(max(3, max(item["capacity"] for item in corpus))).to(args.device)
    model.load_state_dict(torch.load(seed_dir / "best.pt", map_location=args.device, weights_only=True))
    outputs = [predict_recording(model, item, frontend, args.device) for item in recordings]
    baseline = evaluate_energy_baseline(recordings)
    energy = [energy_probabilities(np.load(item["features_path"], mmap_mode="r"), baseline["thresholds"]["default"])
              for item in recordings]
    result = {"split": "validation", "seed": args.seed, "deployment_profile": "default",
              "domain_protocol": view_protocol(),
              "boundary_distribution_protocol": "one_to_one_maximum_cardinality_then_minimum_absolute_error_within_500ms",
              "distribution_is_conditional_on_match": True,
              "test_data_read": False, "model": diagnose(recordings, outputs, decoder),
              "energy_baseline": {"threshold": baseline["thresholds"]["default"],
                                  **diagnose(recordings, energy, make_decoder())}}
    save_json(seed_dir / "validation-boundary-diagnostics.json", result)
    print(json.dumps({"output": str(seed_dir / "validation-boundary-diagnostics.json"),
                      "model": result["model"]["domains"], "energy_baseline": result["energy_baseline"]["domains"]}))


if __name__ == "__main__":
    main()
