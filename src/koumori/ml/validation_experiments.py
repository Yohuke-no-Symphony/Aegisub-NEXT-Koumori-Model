"""Post-v1 validation ablations; never revisit the disclosed frozen test."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .decoder import decode
from .diagnostics import diagnose
from .domains import known_intervals
from .evaluate import predict_recording
from .export import export_package, file_hash
from .frontend import context_window, normalize, save_json
from .model import TimingModel
from .train import calibrate


def seam_statistics(recordings: list[dict], outputs: list[np.ndarray], decoder: dict) -> dict:
    result = {edge: {"gold": 0, "gold_near_seam": 0, "predictions": 0, "predictions_near_seam": 0,
                     "false_boundaries_over_50ms": 0, "false_boundaries_near_seam": 0}
              for edge in ("start", "end")}
    for recording, probabilities in zip(recordings, outputs):
        references = known_intervals(recording, recording["segments"])
        predictions = known_intervals(recording, decode(probabilities, decoder, recording["duration_seconds"]))
        for edge in ("start", "end"):
            gold = np.sort([item[edge] for item in references])
            target = result[edge]
            for value in gold:
                phase = round(value * 100) % 1024
                target["gold"] += 1
                target["gold_near_seam"] += int(phase <= 3 or phase >= 1021)
            for item in predictions:
                value = item[edge]
                phase = round(value * 100) % 1024
                near = phase <= 3 or phase >= 1021
                insertion = np.searchsorted(gold, value)
                adjacent = gold[max(0, insertion - 1):min(len(gold), insertion + 1)]
                incorrect = not len(adjacent) or np.min(np.abs(adjacent - value)) > 0.050001
                target["predictions"] += 1
                target["predictions_near_seam"] += int(near)
                target["false_boundaries_over_50ms"] += int(incorrect)
                target["false_boundaries_near_seam"] += int(incorrect and near)
    for target in result.values():
        count = target["false_boundaries_over_50ms"]
        target["false_boundary_seam_fraction"] = target["false_boundaries_near_seam"] / count if count else None
        target["uniform_grid_expected_fraction"] = 7 / 1024
    return {"center_stride_frames": 1024, "seam_radius_frames": 3, "edges": result}


def real_continuity(model, recordings: list[dict], frontend: dict, device: str) -> dict:
    cases = []
    model.eval()
    with torch.inference_mode():
        for recording in recordings:
            raw = np.load(recording["features_path"], mmap_mode="r")
            if len(raw) < 1536:
                continue
            positions = np.linspace(0, len(raw) - 1536, min(4, len(raw) // 1536), dtype=int)
            for position in positions:
                starts = (int(position), int(position) + 512)
                windows = []
                for begin in starts:
                    left, right = max(0, begin - 512), min(len(raw), begin + 1536)
                    windows.append(context_window(normalize(raw[left:right], frontend), begin - left, frontend))
                probabilities = model(torch.from_numpy(np.stack(windows)).to(device)).sigmoid().cpu().numpy()
                difference = np.abs(probabilities[0, :, :, 512:] - probabilities[1, :, :, :512])
                cases.append({"recording_id": recording["id"], "first_center_frame": int(position),
                              "shared_frames": 512, "maximum_absolute_error": float(difference.max()),
                              "mean_absolute_error": float(difference.mean())})
    maximum = max((item["maximum_absolute_error"] for item in cases), default=0.0)
    return {"signal": "real_validation_pcm", "slot_permutation_applied": False,
            "window_shift_frames": 512, "case_count": len(cases),
            "maximum_absolute_error": maximum, "absolute_tolerance": 1e-5,
            "passed": bool(cases) and maximum <= 1e-5, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.resolve() == args.parent_run.resolve():
        raise ValueError("Validation experiments must not overwrite the frozen parent run.")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    configuration = json.loads((args.parent_run / "configuration.json").read_text())
    selected = json.loads((args.parent_run / "selected.json").read_text())
    seed = selected["seed"]
    seed_dir = args.parent_run / f"seed-{seed}"
    recordings = [item for item in json.loads((args.prepared / "corpus.json").read_text())["recordings"]
                  if item["split"] == "validation"]
    frontend = json.loads((args.prepared / "frontend.json").read_text())
    model = TimingModel(configuration["slots"]).to(args.device)
    model.load_state_dict(torch.load(seed_dir / "best.pt", map_location=args.device, weights_only=True))
    original_decoder = json.loads((seed_dir / "decoder.json").read_text())
    paired_decoder = copy.deepcopy(original_decoder)
    for profile in paired_decoder["profiles"].values():
        profile["requirePairedInternalBoundary"] = True
    outputs = [predict_recording(model, item, frontend, args.device) for item in recordings]
    report = {"split": "validation", "seed": seed, "test_data_read": False,
              "disclosed_parent_test_is_not_an_independent_test_for_this_experiment": True,
              "original_thresholds_unpaired": diagnose(recordings, outputs, original_decoder),
              "original_thresholds_paired": diagnose(recordings, outputs, paired_decoder),
              "real_slot_continuity": real_continuity(model, recordings, frontend, args.device),
              "original_seam_statistics": seam_statistics(recordings, outputs, original_decoder),
              "paired_seam_statistics": seam_statistics(recordings, outputs, paired_decoder)}
    save_json(args.output / "paired-ablation.json", report)
    decoder, calibration = calibrate(model, recordings, frontend, args.device)
    save_json(args.output / "validation-calibration.json", calibration)
    save_json(args.output / "decoder.json", decoder)
    save_json(args.output / "validation-diagnostics.json", diagnose(recordings, outputs, decoder))
    example_raw = np.load(recordings[0]["features_path"], mmap_mode="r")
    example = context_window(normalize(example_raw[:1536], frontend), 0, frontend)[None]
    manifest = export_package(model, frontend, decoder, args.output / "package",
        f"koumori-tcn-v1-s{seed}-validation-paired-ablation",
        {"purpose": "validation_only_candidate", "trained": True, "selectedSeed": seed,
         "parentCheckpointSha256": file_hash(seed_dir / "best.pt"), "selectionSplit": "validation",
         "qualityAcceptance": {"status": "not_met", "evaluatedSplit": "validation",
            "reason": "post_v1_validation_ablation_requires_new_independent_test_for_release"}}, inputs=example)
    print(json.dumps({"output": str(args.output), "modelId": manifest["modelId"],
                      "qualityStatus": manifest["training"]["qualityAcceptance"]["status"],
                      "continuity": {key: value for key, value in report["real_slot_continuity"].items() if key != "cases"},
                      "calibration": calibration}))


if __name__ == "__main__":
    main()
