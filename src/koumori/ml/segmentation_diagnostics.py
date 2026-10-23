"""Validation coverage islands/gaps and training-label duration priors."""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from .decoder import decode
from .domains import known_intervals
from .evaluate import predict_recording
from .frontend import save_json
from .model import TimingModel


def duration_distribution(values: list[float]) -> dict:
    data = np.asarray(values) * 1000
    return {"count": len(data), "minimum_ms": float(data.min()) if len(data) else None,
            "p01_p05_p25_p50_p75_p95_ms": np.quantile(data, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95]).tolist() if len(data) else [],
            "at_most_ms": {str(limit): int((data <= limit + 1e-6).sum()) for limit in (10, 20, 30, 50, 100, 200, 500)}}


def slot_gaps(intervals: list[dict]) -> list[float]:
    result = []
    for slot in sorted({item["slot"] for item in intervals}):
        current = sorted((item for item in intervals if item["slot"] == slot), key=lambda item: item["start"])
        result.extend(max(0, following["start"] - previous["end"]) for previous, following in pairwise(current))
    return result


def shapes(recordings: list[dict], outputs: list[np.ndarray], decoder: dict) -> dict:
    coarse_durations, coarse_gaps, predicted_durations, predicted_gaps = [], [], [], []
    records = []
    for recording, probabilities in zip(recordings, outputs):
        coarse = []
        for slot in range(probabilities.shape[1]):
            active = probabilities[:, slot, 0] >= decoder["profiles"]["default"]["coverageThreshold"]
            edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
            coarse.extend({"start": start * 0.01, "end": min(end * 0.01, recording["duration_seconds"]), "slot": slot}
                          for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
        coarse = known_intervals(recording, coarse)
        predictions = known_intervals(recording, decode(probabilities, decoder, recording["duration_seconds"]))
        coarse_durations.extend(item["end"] - item["start"] for item in coarse)
        coarse_gaps.extend(slot_gaps(coarse))
        predicted_durations.extend(item["end"] - item["start"] for item in predictions)
        predicted_gaps.extend(slot_gaps(predictions))
        records.append({"recording_id": recording["id"], "coarse_coverage_components": len(coarse),
                        "decoded_segments": len(predictions), "net_segments_after_boundary_refinement": len(predictions) - len(coarse)})
    return {"coarse_component_duration": duration_distribution(coarse_durations),
            "coarse_same_slot_gap": duration_distribution(coarse_gaps),
            "decoded_duration": duration_distribution(predicted_durations),
            "decoded_same_slot_gap": duration_distribution(predicted_gaps), "recordings": records}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--ablation-run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    corpus = json.loads((args.prepared / "corpus.json").read_text())["recordings"]
    recordings = [item for item in corpus if item["split"] == "validation"]
    training = [item for item in corpus if item["split"] == "train"]
    selected = json.loads((args.parent_run / "selected.json").read_text())
    configuration = json.loads((args.parent_run / "configuration.json").read_text())
    seed_dir = args.parent_run / f"seed-{selected['seed']}"
    model = TimingModel(configuration["slots"]).eval()
    model.load_state_dict(torch.load(seed_dir / "best.pt", map_location="cpu", weights_only=True))
    frontend = json.loads((args.prepared / "frontend.json").read_text())
    outputs = [predict_recording(model, item, frontend, "cpu") for item in recordings]
    original = json.loads((seed_dir / "decoder.json").read_text())
    paired = json.loads((args.ablation_run / "decoder.json").read_text())
    durations = {domain: [segment["end"] - segment["start"] for item in training for segment in item["segments"]
                         if segment["domain"] == domain] for domain in ("speech", "singing")}
    result = {"model_evaluation_split": "validation", "label_prior_split": "train", "test_data_read": False,
              "training_gold_durations": {key: duration_distribution(value) for key, value in durations.items()},
              "original": shapes(recordings, outputs, original), "paired_calibrated": shapes(recordings, outputs, paired)}
    save_json(args.ablation_run / "segmentation-shapes.json", result)
    print(json.dumps({"output": str(args.ablation_run / "segmentation-shapes.json"),
                      **{key: {name: value for name, value in result[key].items() if name != "recordings"}
                         for key in ("original", "paired_calibrated")},
                      "training_gold_durations": result["training_gold_durations"]}))


if __name__ == "__main__":
    main()
