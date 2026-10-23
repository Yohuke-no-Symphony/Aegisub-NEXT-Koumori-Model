"""Real-PCM CPU pipeline benchmark; media decoding is reported separately as excluded."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .data import read_audio
from .decoder import decode
from .export import file_hash
from .frontend import context_window, extract_features, normalize, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=60)
    args = parser.parse_args()
    manifest = json.loads((args.package / "manifest.json").read_text())
    for prefix in ("model", "frontend", "decoder"):
        if file_hash(args.package / manifest[prefix + "File"]) != manifest[prefix + "Sha256"]:
            raise ValueError(f"Invalid package hash: {prefix}")
    frontend = json.loads((args.package / manifest["frontendFile"]).read_text())
    decoder = json.loads((args.package / manifest["decoderFile"]).read_text())
    started = time.perf_counter()
    audio = read_audio(args.audio)[:round(args.seconds * 16000)].copy()
    pcm_load_ms = (time.perf_counter() - started) * 1000
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    started = time.perf_counter()
    session = ort.InferenceSession(str(args.package / manifest["modelFile"]), options, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - started) * 1000
    timings = []
    for index in range(6):
        begin = time.perf_counter()
        features = normalize(extract_features(audio, frontend), frontend)
        feature_end = time.perf_counter()
        probabilities = np.empty((len(features), manifest["slots"], 3), dtype=np.float32)
        for frame in range(0, len(features), 1024):
            inputs = context_window(features, frame, frontend)[None]
            output = session.run([manifest["outputName"]], {manifest["inputName"]: inputs})[0][0]
            count = min(1024, len(features) - frame)
            probabilities[frame:frame + count] = output[:count]
        inference_end = time.perf_counter()
        segments = decode(probabilities, decoder, len(audio) / 16000)
        finished = time.perf_counter()
        timings.append({"frontend_ms": (feature_end - begin) * 1000,
                        "onnx_ms": (inference_end - feature_end) * 1000,
                        "decoder_ms": (finished - inference_end) * 1000,
                        "total_ms": (finished - begin) * 1000, "segment_count": len(segments)})
    result = {"model_id": manifest["modelId"], "architecture": platform.machine(), "onnxruntime": ort.__version__,
              "audio_file": str(args.audio), "audio_seconds": len(audio) / 16000,
              "includes_media_decode": False, "includes_frontend_and_decoder": True,
              "onnx_intra_op_threads": 1, "numpy_threads_explicitly_limited": False,
              "pcm_load_ms": pcm_load_ms, "model_load_ms": load_ms, "cold_run": timings[0], "warm_runs": timings[1:],
              "warm_median_total_ms": float(np.median([item["total_ms"] for item in timings[1:]]))}
    result["warm_real_time_factor"] = result["warm_median_total_ms"] / (len(audio) / 16)
    save_json(args.output, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
