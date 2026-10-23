"""Nine predeclared validation candidates, grounded in unmodified training ASS durations."""

from __future__ import annotations

import argparse
import copy
import json
from itertools import product
from pathlib import Path

import numpy as np
import torch

from .decoder import decode
from .diagnostics import diagnose
from .domains import evaluation_views, known_intervals, view_protocol
from .evaluate import predict_recording
from .export import export_package, file_hash
from .frontend import context_window, normalize, save_json
from .metrics import interval_metrics
from .model import TimingModel


def aggregate(measurements: list[dict]) -> dict:
    totals = {key: sum(item[key] for item in measurements) for key in
              ("reference_count", "predicted_count", "matched_count", "matches_50ms")}
    references, predictions, matched = totals["reference_count"], totals["predicted_count"], totals["matched_count"]
    totals.update(gold_consistency_proxy=totals["matches_50ms"] / predictions if predictions else None,
                  gold_consistent_recall=totals["matches_50ms"] / references if references else None,
                  unmatched_reference_rate=(references - matched) / references if references else None,
                  unmatched_prediction_rate=(predictions - matched) / predictions if predictions else None,
                  macro_recording_f1_50ms=float(np.mean([item["f1_50ms"] for item in measurements])) if measurements else 0,
                  macro_recording_iou=float(np.mean([item["mean_iou"] for item in measurements])) if measurements else 0)
    return totals


def measure(recordings: list[dict], outputs: list[np.ndarray], decoder: dict) -> dict:
    domains = {name: [] for name in ("speech", "singing", "mixed", "unknown")}
    global_metrics = []
    for recording, probabilities in zip(recordings, outputs):
        predictions = decode(probabilities, decoder, recording["duration_seconds"])
        references = known_intervals(recording, recording["segments"])
        predictions = known_intervals(recording, predictions)
        global_metrics.append(interval_metrics(references, predictions))
        for domain, (gold, candidate) in evaluation_views(recording, predictions).items():
            if gold or candidate:
                domains[domain].append(interval_metrics(gold, candidate))
    result = {"global": aggregate(global_metrics), "domains": {name: aggregate(items) for name, items in domains.items()}}
    result["macro_domain_f1_50ms"] = float(np.mean([result["domains"][name]["macro_recording_f1_50ms"] for name in ("speech", "singing")]))
    result["macro_domain_iou"] = float(np.mean([result["domains"][name]["macro_recording_iou"] for name in ("speech", "singing")]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--base-decoder", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.parent_run.resolve():
        raise ValueError("The immutable parent run cannot be the experiment output.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    corpus = json.loads((args.prepared / "corpus.json").read_text())["recordings"]
    recordings = [item for item in corpus if item["split"] == "validation"]
    training_labels = [segment for item in corpus if item["split"] == "train" for segment in item["segments"]]
    minimum_gold_ms = min(item["end"] - item["start"] for item in training_labels) * 1000
    if minimum_gold_ms < 100 - 1e-6:
        raise ValueError("The predeclared minimum-duration grid is inconsistent with the training-label lower bound.")
    selected = json.loads((args.parent_run / "selected.json").read_text())
    configuration = json.loads((args.parent_run / "configuration.json").read_text())
    seed_dir = args.parent_run / f"seed-{selected['seed']}"
    model = TimingModel(configuration["slots"]).eval()
    model.load_state_dict(torch.load(seed_dir / "best.pt", map_location="cpu", weights_only=True))
    frontend = json.loads((args.prepared / "frontend.json").read_text())
    base = json.loads(args.base_decoder.read_text())
    outputs = [predict_recording(model, item, frontend, "cpu") for item in recordings]
    results, best, chosen, best_score = [], None, None, (-1.0, -1.0)
    for minimum, gap in product((1, 5, 10), (0, 3, 5)):
        decoder = copy.deepcopy(base)
        for profile in decoder["profiles"].values():
            profile.update(minDurationFrames=minimum, maxCoverageGapFrames=gap, requirePairedInternalBoundary=True)
        measured = measure(recordings, outputs, decoder)
        measured["minDurationFrames"], measured["maxCoverageGapFrames"] = minimum, gap
        results.append(measured)
        score = (measured["macro_domain_f1_50ms"], measured["macro_domain_iou"])
        if score > best_score:
            best_score, best, chosen = score, measured, decoder
        print(json.dumps({"minDurationFrames": minimum, "maxCoverageGapFrames": gap,
                          "macro_domain_f1_50ms": score[0], "global": measured["global"]}), flush=True)
    report = {"split": "validation", "test_data_read": False, "training_gold_minimum_ms": minimum_gold_ms,
              "candidate_grid": {"minimum_frames": [1, 5, 10], "maximum_gap_frames": [0, 3, 5]},
              "paired_internal_boundary": True, "other_thresholds_sha256": file_hash(args.base_decoder),
              "selection": "macro_domain_segment_f1_50ms_then_iou",
              "domain_protocol": view_protocol(), "candidates": results, "selected": best,
              "disclosed_parent_test_is_not_an_independent_test_for_this_experiment": True}
    save_json(args.output / "validation-grid.json", report)
    save_json(args.output / "decoder.json", chosen)
    save_json(args.output / "validation-diagnostics.json", diagnose(recordings, outputs, chosen))
    raw = np.load(recordings[0]["features_path"], mmap_mode="r")
    example = context_window(normalize(raw[:1536], frontend), 0, frontend)[None]
    manifest = export_package(model, frontend, chosen, args.output / "package",
        f"koumori-tcn-v1-s{selected['seed']}-validation-microcoverage",
        {"purpose": "validation_only_candidate", "trained": True, "selectedSeed": selected["seed"],
         "parentCheckpointSha256": file_hash(seed_dir / "best.pt"), "selectionSplit": "validation",
         "validationSummary": best,
         "qualityAcceptance": {"status": "not_met", "evaluatedSplit": "validation",
            "reason": "post_v1_validation_ablation_requires_new_independent_test_for_release"}}, inputs=example)
    print(json.dumps({"output": str(args.output), "modelId": manifest["modelId"], "selected": best}))


if __name__ == "__main__":
    main()
