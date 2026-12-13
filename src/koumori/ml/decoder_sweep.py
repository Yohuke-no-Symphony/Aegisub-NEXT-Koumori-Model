"""Offline diagnosis for a frozen generation package, with no training or production decoder changes.

Run python -m koumori.ml.decoder_sweep --package ... --audio media.f32 --reference gold.json --output new_dir.
Audio is mono 16 kHz float32 PCM (.f32 little-endian or WAV). Reference and optional --postprocessed
are JSON lists of {"start": seconds, "end": seconds} intervals on the same origin. Reference intervals
should describe all evaluated activity between the first and last boundaries.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from .data import read_audio
from .decoder import decode, peaks
from .end_head_export import _session
from .export import file_hash
from .frontend import context_window, extract_features, normalize, save_json
from .generation_snap_validation import _package_snapshot
from .metrics import overlap_edges, point_match_count, tolerance_match_count
from .speech_encoder import create_encoder_session, encode_context
from .whisper_frontend import canonical_chunk, load_encoder_frontend


def predict(package: Path, audio: np.ndarray, slots: int) -> np.ndarray:
    """Only the deployed generation head produces probabilities for this sweep."""
    frontend = json.loads((package / "frontend.json").read_bytes())
    encoder_def = load_encoder_frontend(package / "encoder-frontend.json")
    encoder = create_encoder_session(package / "encoder.onnx", threads=4)
    head = _session(package / "model.onnx", slots)
    features = normalize(extract_features(audio, frontend), frontend)
    result = np.empty((len(features), slots, 3), dtype=np.float32)
    for begin in range(0, len(features), 1024):
        context = encode_context(encoder, canonical_chunk(audio, begin)[None], encoder_def)
        feed = {"context": context, "features": context_window(features, begin, frontend)[None]}
        block = head.run(["probabilities"], feed)[0][0]
        length = min(len(result) - begin, 1024)
        result[begin:begin + length] = block[:length]
    if not np.isfinite(result).all() or np.any(result < 0) or np.any(result > 1):
        raise ValueError("Invalid probabilities from the frozen package.")
    return result


def _union_seconds(intervals: list[dict], start: float, end: float) -> float:
    total, cursor = 0., start
    for interval in sorted(intervals, key=lambda x: x["start"]):
        right = min(end, interval["end"])
        total += max(0., right - max(cursor, interval["start"]))
        cursor = max(cursor, right)
    return total


def _pair(gold: np.ndarray, candidate: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> tuple:
    """Use substantial overlap for structural errors. Ignore tiny edge crossings."""
    intersection = np.minimum(gold[rows, 1], candidate[cols, 1]) - np.maximum(gold[rows, 0], candidate[cols, 0])
    union = np.maximum(gold[rows, 1], candidate[cols, 1]) - np.minimum(gold[rows, 0], candidate[cols, 0])
    shorter = np.minimum(gold[rows, 1] - gold[rows, 0], candidate[cols, 1] - candidate[cols, 0])
    eligible = intersection >= np.maximum(.2 * shorter, np.minimum(.15, .5 * shorter)) - 1e-8
    rows, cols = rows[eligible], cols[eligible]
    count = len(gold)
    cost = 1 + (1 - intersection[eligible] / union[eligible]) / (count + 1)
    graph = csr_matrix((np.r_[cost, np.full(count, 3.)],
                        (np.r_[rows, np.arange(count)], np.r_[cols, len(candidate) + np.arange(count)])),
                       shape=(count, len(candidate) + count))
    first, second = min_weight_full_bipartite_matching(graph)
    valid = second < len(candidate)
    return first[valid], second[valid], np.bincount(rows, minlength=count), np.bincount(cols, minlength=len(candidate))


def measure(reference: list[dict], predicted: list[dict]) -> dict:
    """Maximize one-to-one overlap cardinality then IoU. Tolerance hits use a separate optimal assignment."""
    gold = np.array([[x["start"], x["end"]] for x in reference], dtype=float)
    candidate = np.array([[x["start"], x["end"]] for x in predicted], dtype=float).reshape(-1, 2)
    if not len(gold) or any(not np.isfinite(a).all() or (a[:, 0] < 0).any() or (a[:, 0] >= a[:, 1]).any()
                            for a in (gold, candidate)):
        raise ValueError("Expected finite non-empty intervals and at least one reference.")
    rows, cols = overlap_edges(reference, predicted)
    first, second, n_ref, n_pred = _pair(gold, candidate, rows, cols)
    delta = (candidate[second] - gold[first]) * 1000
    errors = abs(delta)
    isolated = delta[(n_ref[first] == 1) & (n_pred[second] == 1)]
    start, end = gold[:, 0].min(), gold[:, 1].max()
    expected = _union_seconds(reference, start, end)
    observed = _union_seconds(predicted, start, end)
    outside = _union_seconds(reference + predicted, start, end) - expected
    return {
        "predicted_count": len(predicted),
        "coverage": float((observed - outside) / expected),
        "extra_seconds": float(outside),
        "matches": np.column_stack((first, second)).tolist(),
        "unmatched": np.setdiff1d(np.arange(len(gold)), first).tolist(),
        "uncovered": np.flatnonzero(np.bincount(rows, minlength=len(reference)) == 0).tolist(),
        "splits": np.flatnonzero(n_ref > 1).tolist(),
        "merges": np.flatnonzero(n_pred > 1).tolist(),
        "start_250ms": point_match_count(gold[:, 0], candidate[:, 0], .25),
        "end_250ms": point_match_count(gold[:, 1], candidate[:, 1], .25),
        "both_250ms": tolerance_match_count(gold, candidate, .25),
        "isolated_pairs": {
            "count": len(isolated),
            "median_ms": float(np.median(abs(isolated))) if len(isolated) else None,
            "p95_ms": float(np.quantile(abs(isolated), .95)) if len(isolated) else None,
            "start_p95_ms": float(np.quantile(abs(isolated[:, 0]), .95)) if len(isolated) else None,
            "end_p95_ms": float(np.quantile(abs(isolated[:, 1]), .95)) if len(isolated) else None,
            "signed_end_median_ms": float(np.median(isolated[:, 1])) if len(isolated) else None,
        },
        "median_ms": float(np.median(errors)) if errors.size else None,
        "p95_ms": float(np.quantile(errors, .95)) if errors.size else None,
    }


def _profiles(decoder: dict):
    profiles = decoder["profiles"]
    for name in ("default", "speech", "singing"):
        yield name, profiles[name]
    continuation = ((0, 0, 0), (10, 30, 20), (20, 0, 0), (20, 60, 30))
    for coverage, boundary, (gap, fragment_gap, length) in product((.50, .60, .70, .80), (.50, .55, .65), continuation):
        name = f"cov{coverage:.2f}-edge{boundary:.2f}-join{gap}-{fragment_gap}-{length}"
        yield name, {
            **profiles["default"], "coverageThreshold": coverage, "internalStartThreshold": boundary,
            "internalEndThreshold": boundary, "maxContinuationGapFrames": gap,
            "maxFragmentContinuationGapFrames": fragment_gap, "maxContinuationFragmentFrames": length,
            "maxContinuationSpanFrames": profiles["default"].get("maxContinuationSpanFrames", 2101) if gap else 0,
        }


def compare(probabilities: np.ndarray, decoder: dict, duration: float, reference: list[dict],
            postprocessed: list[dict] | None = None) -> dict:
    if decoder["algorithm"] != "coverage-boundary-slots-v2" or decoder["frameSeconds"] != .01:
        raise ValueError("The continuation grid requires the 10 ms v2 decoder.")
    if any(item["end"] > duration + 1e-8 for item in reference):
        raise ValueError("Reference extends beyond the audio.")
    profile = decoder["profiles"]["default"]
    if len(probabilities) != int(np.ceil(duration / decoder["frameSeconds"] - 1e-8)):
        raise ValueError("Prediction frame count must match the complete PCM duration.")
    raw = {"boundary_support": [{} for _ in reference]}
    for channel, edge in ((1, "start"), (2, "end")):
        points = [frame * decoder["frameSeconds"] for slot in range(probabilities.shape[1])
                  for frame in peaks(probabilities[:, slot, channel], profile[edge + "Threshold"],
                                     profile["peakRadiusFrames"])]
        for item, scores in zip(reference, raw["boundary_support"], strict=True):
            left = max(0, int(np.ceil((item[edge] - .25) / decoder["frameSeconds"] - 1e-8)))
            right = int(np.floor((item[edge] + .25) / decoder["frameSeconds"] + 1e-8)) + 1
            scores["max_" + edge] = float(np.max(probabilities[left:right, :, channel]))
        raw[edge + "_peaks"] = sorted(points)
        raw[edge + "_peaks_250ms"] = point_match_count([x[edge] for x in reference], points, .25)
    trials = {}
    for name, config in _profiles(decoder):
        segments = decode(probabilities, {**decoder, "profiles": {"default": config}}, duration)
        trials[name] = {"profile": config, "segments": segments, "metrics": measure(reference, segments)}
    return {"reference": reference, "raw": raw, "trials": trials,
            "postprocessed": measure(reference, postprocessed) if postprocessed is not None else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Frozen schema-v3 model package.")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--postprocessed", type=Path, help="Optional aligned application turns as JSON.")
    parser.add_argument("--output", type=Path, required=True, help="New directory for raw probabilities and report.")
    args = parser.parse_args()
    manifest, hashes = _package_snapshot(args.package, dual=True)
    decoder = json.loads((args.package / "decoder.json").read_bytes())
    reference = json.loads(args.reference.read_bytes())
    postprocessed = json.loads(args.postprocessed.read_bytes()) if args.postprocessed else None
    if args.audio.suffix.lower() == ".f32":
        audio = np.memmap(args.audio, mode="r", dtype="<f4")
    else:
        audio = read_audio(args.audio)
    if not len(audio):
        raise ValueError("Audio is empty.")
    args.output.mkdir(parents=True, exist_ok=False)
    values = predict(args.package, audio, manifest["slots"])
    values.flags.writeable = False
    path = args.output / "probabilities.npy"
    np.save(path, values, allow_pickle=False)
    report = compare(values, decoder, len(audio) / 16000, reference, postprocessed)
    report["source"] = {"model": manifest["modelId"], "package_sha256": hashes, "onnxruntime": ort.__version__,
                        "audio_sha256": file_hash(args.audio), "samples": len(audio), "probabilities_sha256": file_hash(path),
                        "reference_sha256": file_hash(args.reference),
                        "postprocessed_sha256": file_hash(args.postprocessed) if args.postprocessed else None}
    save_json(args.output / "report.json", report)
    print(json.dumps({"output": str(args.output), "trials": len(report["trials"])}))


if __name__ == "__main__":
    main()
