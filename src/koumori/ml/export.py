"""Versioned, hashed ONNX packages and durable cross-language fixtures."""

from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.io import wavfile

from .data import assign_slots, make_targets
from .decoder import decode, make_decoder
from .frontend import context_window, create_signal_fixture, extract_features, normalize, save_json
from .model import ExportModel, TimingModel
from .packages import validate_version


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_package(model: TimingModel, frontend: dict, decoder: dict, output: Path,
                   model_id: str, training: dict, inputs: np.ndarray | None = None,
                   *, model_version: str | None = None) -> dict:
    if model_version is not None:
        validate_version(model_version)
    output.mkdir(parents=True, exist_ok=True)
    wrapper = ExportModel(model.cpu().eval()).eval()
    example = np.zeros((1, 82, 2048), dtype=np.float32) if inputs is None else inputs
    with torch.inference_mode():
        expected = wrapper(torch.from_numpy(example)).numpy()
    torch.onnx.export(wrapper, (torch.from_numpy(example),), str(output / "model.onnx"),
                      input_names=["features"], output_names=["probabilities"], opset_version=18,
                      dynamo=True, external_data=False, verify=True)
    onnx.checker.check_model(str(output / "model.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    load_started = time.perf_counter()
    session = ort.InferenceSession(str(output / "model.onnx"), options, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - load_started) * 1000
    actual = session.run(["probabilities"], {"features": example})[0]
    delta = float(np.max(np.abs(actual - expected)))
    if not np.allclose(expected, actual, rtol=1e-4, atol=1e-5):
        raise ValueError(f"ONNX parity failed: maximum absolute error {delta}")
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        session.run(["probabilities"], {"features": example})
        timings.append((time.perf_counter() - started) * 1000)
    save_json(output / "frontend.json", frontend)
    save_json(output / "decoder.json", decoder)
    manifest = {
        "schemaVersion": 1, "modelId": model_id,
        "modelFile": "model.onnx", "modelSha256": file_hash(output / "model.onnx"),
        "frontendFile": "frontend.json", "frontendSha256": file_hash(output / "frontend.json"),
        "decoderFile": "decoder.json", "decoderSha256": file_hash(output / "decoder.json"),
        "inputName": "features", "outputName": "probabilities",
        "inputFrames": 2048, "outputFrames": 1024, "contextFrames": 512,
        "featureCount": 82, "sampleRate": 16000, "slots": model.slots,
        "channels": ["coverage", "start", "end"], "onnxRuntimeVersion": ort.__version__,
        "onnxMaxAbsoluteError": delta, "training": training,
        "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
        "cpuBenchmark": {"architecture": platform.machine(), "intraOpThreads": 1,
                         "loadMilliseconds": load_ms, "warmRuns": 5,
                         "medianMillisecondsPer1024Frames": float(np.median(timings)),
                         "maximumMillisecondsPer1024Frames": max(timings),
                         "includesFrontend": False},
    }
    if model_version is not None:
        manifest["modelVersion"] = model_version
    save_json(output / "manifest.json", manifest)
    return manifest


def create_decoder_regression_fixture(output: Path) -> dict:
    """Write decoder-only parity cases without regenerating the frozen ONNX fixture."""
    cases = []
    probabilities = np.zeros((100, 2, 3), dtype=np.float32)
    probabilities[10:90, 0, 0] = 0.9
    probabilities[0:3, 0, 0] = 0.9
    probabilities[50:55, 0, 0] = 0
    probabilities[[10, 65], 0, 1] = 0.9
    probabilities[90, 0, 2] = 0.9
    probabilities[25:40, 1, 0] = 0.9
    probabilities[25, 1, 1] = 0.9
    probabilities[40, 1, 2] = 0.9
    decoder = make_decoder()
    cases.append({"name": "default_microcoverage_short_overlap", "probabilities": probabilities.tolist(),
                  "durationSeconds": 1, "decoder": decoder, "segments": decode(probabilities, decoder, 1)})
    for paired in (False, True):
        probabilities = np.zeros((60, 1, 3), dtype=np.float32)
        probabilities[10:50, 0, 0] = 0.9
        probabilities[[10, 20, 25], 0, 1] = 0.9
        probabilities[50, 0, 2] = 0.9
        if paired:
            probabilities[20, 0, 2] = 0.9
        decoder = make_decoder()
        decoder["profiles"]["default"]["requirePairedInternalBoundary"] = paired
        cases.append({"name": "too_close_start_peak_" + ("paired" if paired else "unpaired"),
                      "probabilities": probabilities.tolist(), "durationSeconds": 0.6,
                      "decoder": decoder, "segments": decode(probabilities, decoder, 0.6)})
    for duration in (0.561, 0.5699375, 0.57):
        probabilities = np.zeros((57, 1, 3), dtype=np.float32)
        probabilities[47:57, 0, 0] = 0.9
        probabilities[47, 0, 1] = 0.9
        decoder = make_decoder()
        cases.append({"name": f"media_end_clip_{duration}s", "probabilities": probabilities.tolist(),
                      "durationSeconds": duration, "decoder": decoder,
                      "segments": decode(probabilities, decoder, duration)})
    probabilities = np.zeros((40, 1, 3), dtype=np.float32)
    probabilities[10:13, 0, 0] = 0.9
    decoder = make_decoder()
    profile = decoder["profiles"]["default"]
    profile["minDurationFrames"] = 1
    profile.pop("requirePairedInternalBoundary")
    profile.pop("maxCoverageGapFrames")
    cases.append({"name": "legacy_explicit_short_interval", "probabilities": probabilities.tolist(),
                  "durationSeconds": 0.4, "decoder": decoder,
                  "segments": decode(probabilities, decoder, 0.4)})
    result = {"cases": cases}
    output.mkdir(parents=True, exist_ok=True)
    serialized_cases = ",\n".join("    " + json.dumps(case, separators=(",", ":")) for case in cases)
    (output / "reference_decode_regressions.json").write_text("{\n  \"cases\": [\n" + serialized_cases + "\n  ]\n}\n")
    return result


def create_fixture(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    rate = 16000
    audio, frontend, standardized = create_signal_fixture(output)
    window = context_window(standardized, 0, frontend)
    torch.manual_seed(1729)
    model = TimingModel(3)
    decoder = make_decoder()
    manifest = export_package(model, frontend, decoder, output / "package", "koumori-contract-fixture-v1",
                              {"purpose": "fixture_only", "trained": False, "seed": 1729,
                               "qualityAcceptance": {"status": "not_met", "reason": "synthetic_contract_fixture"}}, window[None])
    wavfile.write(output / "pcm.wav", rate, audio)
    segments, _ = assign_slots([{"id": str(index), "start": start, "end": end}
                               for index, (start, end) in enumerate(((0.12, 1.1), (0.75, 1.75), (1.0, 1.4), (2.1, 2.8)))])
    target, _ = make_targets(segments, [{"start": 0, "end": len(audio) / rate}], 0, len(standardized), 3)
    probabilities = target[:, :, :len(standardized)].transpose(2, 0, 1)
    save_json(output / "reference_decode.json", {"probabilities": probabilities.tolist(),
              "durationSeconds": len(audio) / rate, "segments": decode(probabilities, decoder, len(audio) / rate)})
    paired_segments, _ = assign_slots([{"start": start, "end": end} for start, end in
                                      ((0.5, 1.5), (1.5, 2.5), (0.75, 1.75), (1.0, 1.4))])
    paired_targets, _ = make_targets(paired_segments, [{"start": 0, "end": 3}], 0, 300, 3)
    paired_targets[0, 1, 100] = 1
    paired_probabilities = paired_targets[:, :, :300].transpose(2, 0, 1)
    paired_decoder = make_decoder()
    paired_decoder["profiles"]["default"]["requirePairedInternalBoundary"] = True
    save_json(output / "reference_decode_paired.json", {"probabilities": paired_probabilities.tolist(),
              "durationSeconds": 3, "decoder": paired_decoder,
              "segments": decode(paired_probabilities, paired_decoder, 3)})
    micro_cases = []
    for name, intervals, holes in (
        ("unpaired_micro_gap_and_short_island", [(0.5, 2.5)], [(0, 100, 103)]),
        ("paired_real_short_pause", [(0.5, 1.0), (1.03, 2.0)], []),
        ("touching_three_voice_overlap", [(0.5, 1.5), (1.5, 2.5), (0.75, 1.75), (1.0, 1.4)], [(1, 90, 93)]),
    ):
        gold, _ = assign_slots([{"start": start, "end": end} for start, end in intervals])
        targets, _ = make_targets(gold, [{"start": 0, "end": 3}], 0, 300, 3)
        targets[0, 0, 10:13] = 1
        for slot, begin, end in holes:
            targets[slot, 0, begin:end] = 0
        current = targets[:, :, :300].transpose(2, 0, 1)
        config = make_decoder()
        config["profiles"]["default"].update(requirePairedInternalBoundary=True, maxCoverageGapFrames=3, minDurationFrames=10)
        micro_cases.append({"name": name, "probabilities": current.tolist(), "durationSeconds": 3,
                            "decoder": config, "segments": decode(current, config, 3), "gold": gold})
    save_json(output / "reference_decode_microcoverage.json", {"cases": micro_cases})
    create_decoder_regression_fixture(output)
    session = ort.InferenceSession(str(output / "package/model.onnx"), providers=["CPUExecutionProvider"])
    expected = session.run(None, {"features": window[None]})[0]
    save_json(output / "reference_model.json", {"inputShape": [1, 82, 2048], "outputShape": list(expected.shape),
              "output": expected.flatten().tolist(), "absoluteTolerance": 1e-5, "relativeTolerance": 1e-4})
    repeated_raw = extract_features(np.tile(audio, 8), frontend)
    repeated = normalize(repeated_raw, frontend)
    probe_indices = [0, 1, 510, 511, 512, 1022, 1023, 1024, 1025, 1535, 1536, 2047, 2048, len(repeated) - 1]
    second_window = context_window(repeated, 1024, frontend)
    second_output = session.run(None, {"features": second_window[None]})[0]
    save_json(output / "reference_continuity.json", {"pcmRepetitions": 8, "totalFrames": len(repeated),
              "probeFrameIndices": probe_indices, "rawFeatures": repeated_raw[probe_indices].tolist(),
              "features": repeated[probe_indices].tolist(), "centerStartFrame": 1024,
              "outputShape": list(second_output.shape), "output": second_output.flatten().tolist()})
    return manifest
