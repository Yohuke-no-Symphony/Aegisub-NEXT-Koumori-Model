"""Self-contained schema-v2 fusion packages with numerical ONNX verification."""

from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .contextual_model import ARCHITECTURE, ContextualExportModel, ContextualTimingModel
from .export import file_hash
from .frontend import context_window, extract_features, make_frontend, normalize, save_json
from .packages import validate_version


def export_contextual_package(model: ContextualTimingModel, frontend: dict, decoder: dict,
                              encoder_package: Path, output: Path, model_id: str, training: dict,
                              *, model_version: str, example_features: np.ndarray | None = None,
                              example_context: np.ndarray | None = None) -> dict:
    validate_version(model_version)
    encoder_package = encoder_package.resolve()
    output = output.resolve()
    if output == encoder_package or output.is_relative_to(encoder_package) or encoder_package.is_relative_to(output):
        raise ValueError("Fusion package output must be separate from encoder resources.")
    for filename in ("encoder.onnx", "encoder-frontend.json", "encoder-info.json", "WHISPER-LICENSE.txt"):
        source = encoder_package / filename
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"A complete regular encoder package is required: {source}")
    from .whisper_frontend import load_encoder_frontend

    load_encoder_frontend(encoder_package / "encoder-frontend.json")
    provenance = json.loads((encoder_package / "encoder-info.json").read_text())
    encoder_hash = file_hash(encoder_package / "encoder.onnx")
    encoder_frontend_hash = file_hash(encoder_package / "encoder-frontend.json")
    if training.get("trained") is True:
        if (provenance.get("schemaVersion") != 1 or provenance.get("license") != "MIT"
                or provenance.get("encoderSha256") != encoder_hash
                or provenance.get("encoderFrontendSha256") != encoder_frontend_hash
                or provenance.get("inputName") != "mel" or provenance.get("outputName") != "hidden"
                or provenance.get("inputShape") != [1, 80, 3000]
                or provenance.get("outputShape") != [1, 1500, 768]
                or provenance.get("dtype") != "float32"):
            raise ValueError("Frozen encoder provenance or tensor identity is incomplete or changed.")
        identity = training.get("context_identity", {})
        if identity.get("encoder_sha256") != encoder_hash or identity.get("encoder_frontend_sha256") != encoder_frontend_hash:
            raise ValueError("Encoder resources differ from the frozen training cache identity.")
    if training.get("qualityAcceptance", {}).get("status") == "passed":
        raise ValueError("Validation-only fusion export cannot claim independent quality acceptance.")
    output.mkdir(parents=True, exist_ok=True)
    wrapper = ContextualExportModel(model.cpu().eval()).eval()
    features = np.zeros((1, 82, 2048), dtype=np.float32) if example_features is None else example_features
    context = np.zeros((1, 768, 512), dtype=np.float32) if example_context is None else example_context
    if (features.shape != (1, 82, 2048) or context.shape != (1, 768, 512)
            or features.dtype != np.float32 or context.dtype != np.float32
            or not np.isfinite(features).all() or not np.isfinite(context).all()):
        raise ValueError("Fusion export examples must match the finite float32 dual-input contract.")
    torch.onnx.export(wrapper, (torch.from_numpy(features), torch.from_numpy(context)), str(output / "model.onnx"),
                      input_names=["features", "context"], output_names=["probabilities"], opset_version=18,
                      dynamo=True, external_data=False, verify=True)
    onnx.checker.check_model(str(output / "model.onnx"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    started = time.perf_counter()
    session = ort.InferenceSession(str(output / "model.onnx"), options, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - started) * 1000
    expected_shapes = {"features": [1, 82, 2048], "context": [1, 768, 512]}
    if ({value.name: value.shape for value in session.get_inputs()} != expected_shapes
            or [(value.name, value.shape, value.type) for value in session.get_outputs()]
            != [("probabilities", [1, 1024, model.slots, 3], "tensor(float)")]
            or any(value.type != "tensor(float)" for value in session.get_inputs())):
        raise ValueError("Exported fusion graph does not match the schema-v2 tensor contract.")
    rng = np.random.default_rng(1729)
    probes = {"zero": (np.zeros_like(features), np.zeros_like(context)),
              "random": (rng.normal(size=features.shape).astype(np.float32),
                         rng.normal(size=context.shape).astype(np.float32)),
              "example": (features, context)}
    errors = {}
    with torch.inference_mode():
        for name, (local, hidden) in probes.items():
            expected = wrapper(torch.from_numpy(local), torch.from_numpy(hidden)).numpy()
            actual = session.run(["probabilities"], {"features": local, "context": hidden})[0]
            if not np.isfinite(actual).all() or not np.allclose(expected, actual, atol=1e-5, rtol=1e-4):
                raise ValueError(f"Fusion PyTorch/ONNX parity failed for {name}.")
            errors[name] = float(np.max(np.abs(expected - actual)))
    timings = []
    for _ in range(5):
        started = time.perf_counter()
        session.run(["probabilities"], {"features": features, "context": context})
        timings.append((time.perf_counter() - started) * 1000)
    for filename in ("encoder.onnx", "encoder-frontend.json"):
        shutil.copyfile(encoder_package / filename, output / filename)
    shutil.copyfile(encoder_package / "WHISPER-LICENSE.txt", output / "WHISPER-LICENSE.txt")
    save_json(output / "frontend.json", frontend)
    save_json(output / "decoder.json", decoder)
    manifest = {"schemaVersion": 2, "architecture": ARCHITECTURE, "modelId": model_id,
                "modelVersion": model_version, "modelFile": "model.onnx", "modelSha256": file_hash(output / "model.onnx"),
                "frontendFile": "frontend.json", "frontendSha256": file_hash(output / "frontend.json"),
                "decoderFile": "decoder.json", "decoderSha256": file_hash(output / "decoder.json"),
                "encoderFile": "encoder.onnx", "encoderSha256": file_hash(output / "encoder.onnx"),
                "encoderFrontendFile": "encoder-frontend.json",
                "encoderFrontendSha256": file_hash(output / "encoder-frontend.json"),
                "encoderLicenseFile": "WHISPER-LICENSE.txt",
                "encoderLicenseSha256": file_hash(output / "WHISPER-LICENSE.txt"),
                "inputName": "features", "contextInputName": "context", "outputName": "probabilities",
                "encoderInputName": "mel", "encoderOutputName": "hidden",
                "inputFrames": 2048, "outputFrames": 1024, "contextFrames": 512,
                "featureCount": 82, "sampleRate": 16000, "slots": model.slots,
                "channels": ["coverage", "start", "end"], "onnxRuntimeVersion": ort.__version__,
                "onnxMaxAbsoluteError": max(errors.values()), "onnxParity": errors,
                "parameterCount": sum(parameter.numel() for parameter in model.parameters()),
                "training": training, "encoderSource": provenance,
                "cpuBenchmark": {"architecture": platform.machine(), "intraOpThreads": 4,
                                 "loadMilliseconds": load_ms, "warmRuns": len(timings),
                                 "medianMillisecondsPer1024Frames": float(np.median(timings)),
                                 "maximumMillisecondsPer1024Frames": max(timings),
                                 "includesEncoder": False, "includesFrontend": False}}
    save_json(output / "manifest.json", manifest)
    return manifest


def create_contextual_contract_fixture(output: Path, encoder_frontend: dict) -> dict:
    """Export a small context-dependent graph and canonical PCM references for runtime tests."""
    from scipy.io import wavfile

    from .decoder import decode, make_decoder, peaks, snap_threshold
    from .whisper_frontend import canonical_chunk, extract_log_mel, select_context

    output.mkdir(parents=True, exist_ok=True)
    resources = output / "synthetic-encoder"
    resources.mkdir(exist_ok=True)
    graph = onnx.helper.make_graph([
        onnx.helper.make_node("ReduceMean", ["mel", "band_axis"], ["mean_mel"], keepdims=0),
        onnx.helper.make_node("Reshape", ["mean_mel", "pair_shape"], ["paired"]),
        onnx.helper.make_node("ReduceMean", ["paired", "pair_axis"], ["reduced"], keepdims=1),
        onnx.helper.make_node("Mul", ["reduced", "scale"], ["scaled"]),
        onnx.helper.make_node("Add", ["scaled", "bias"], ["hidden"]),
    ], "synthetic-context-encoder", [onnx.helper.make_tensor_value_info("mel", onnx.TensorProto.FLOAT, [1, 80, 3000])],
        [onnx.helper.make_tensor_value_info("hidden", onnx.TensorProto.FLOAT, [1, 1500, 768])], [
            onnx.numpy_helper.from_array(np.array([1], dtype=np.int64), "band_axis"),
            onnx.numpy_helper.from_array(np.array([1, 1500, 2], dtype=np.int64), "pair_shape"),
            onnx.numpy_helper.from_array(np.array([2], dtype=np.int64), "pair_axis"),
            onnx.numpy_helper.from_array(np.linspace(0.1, 0.4, 768, dtype=np.float32)[None, None], "scale"),
            onnx.numpy_helper.from_array(np.linspace(-0.1, 0.1, 768, dtype=np.float32)[None, None], "bias"),
        ])
    proto = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 18)], ir_version=10)
    onnx.checker.check_model(proto)
    onnx.save(proto, resources / "encoder.onnx")
    save_json(resources / "encoder-frontend.json", encoder_frontend)
    save_json(resources / "encoder-info.json", {"schemaVersion": 1, "source": "synthetic_contract_fixture",
                                               "trained": False, "license": "MIT"})
    (resources / "WHISPER-LICENSE.txt").write_text("Synthetic contract fixture; no pretrained weights.\n")
    torch.manual_seed(1729)
    model = ContextualTimingModel(3, width=4, context_width=4).eval()
    torch.nn.init.normal_(model.correction.weight, mean=0, std=0.05)
    torch.nn.init.constant_(model.correction.bias, 0.2)
    frontend = make_frontend()
    frontend.update(normalizationMean=np.linspace(-3, 1, 82).tolist(),
                    normalizationStd=np.linspace(0.5, 2, 82).tolist())
    decoder = make_decoder()
    encoder_session = ort.InferenceSession(str(resources / "encoder.onnx"), providers=["CPUExecutionProvider"])
    cases = []
    for name, count in (("short_zero_padding", 3237), ("cross_core", 16000 * 23 + 37)):
        time_values = np.arange(count) / 16000
        audio = (0.1 * np.sin(2 * np.pi * 220 * time_values)).astype(np.float32)
        audio[: min(160, count)] = 0
        audio[min(count - 1, 16003)] += 0.05
        audio[-1] -= 0.03
        wavfile.write(output / f"{name}.wav", 16000, audio)
        raw = extract_features(audio, frontend)
        normalized = normalize(raw, frontend)
        probabilities = np.empty((len(raw), model.slots, 3), dtype=np.float32)
        chunks = []
        with torch.inference_mode():
            for begin in range(0, len(raw), 1024):
                mel = extract_log_mel(canonical_chunk(audio, begin)[None], encoder_frontend).cpu().numpy()
                hidden = encoder_session.run(["hidden"], {"mel": mel})[0]
                context = select_context(hidden)
                features = context_window(normalized, begin, frontend)[None]
                values = ContextualExportModel(model)(torch.from_numpy(features), torch.from_numpy(context)).numpy()
                length = min(1024, len(raw) - begin)
                probabilities[begin:begin + length] = values[0, :length]
                mel_probes = [{"band": band, "frame": frame, "value": float(mel[0, band, frame])}
                              for band in (0, 1, 20, 40, 79) for frame in (0, 1, 987, 988, 989, 1499, 2011, 2999)]
                context_probes = [{"channel": channel, "frame": frame, "value": float(context[0, channel, frame])}
                                  for channel in (0, 1, 200, 400, 767) for frame in (0, 1, 255, 510, 511)]
                chunks.append({"centerStartFrame": begin, "melProbes": mel_probes, "contextProbes": context_probes,
                               "outputShape": list(values.shape), "output": values.flatten().tolist()})
        boundaries = []
        profile = decoder["profiles"]["default"]
        for slot in range(model.slots):
            for channel, edge in ((1, "start"), (2, "end")):
                for frame in peaks(probabilities[:, slot, channel], snap_threshold(profile, edge), profile["peakRadiusFrames"]):
                    boundaries.append({"timeSeconds": frame * 0.01, "kind": edge, "slot": slot,
                                       "confidence": float(probabilities[frame, slot, channel])})
        cases.append({"name": name, "pcmFile": f"{name}.wav", "pcmSampleCount": len(audio),
                      "durationSeconds": len(audio) / 16000, "chunks": chunks,
                      "segments": decode(probabilities, decoder, len(audio) / 16000), "boundaries": boundaries})
    manifest = export_contextual_package(model, frontend, decoder, resources, output / "package",
                                         "koumori-context-contract-fixture-v2",
                                         {"purpose": "fixture_only", "trained": False,
                                          "qualityAcceptance": {"status": "not_met", "reason": "synthetic_contract_fixture"}},
                                         model_version="context-fixture-v2")
    save_json(output / "context-reference.json", {"schemaVersion": 1, "absoluteTolerance": 3e-4,
                                                 "relativeTolerance": 2e-4, "cases": cases})
    return manifest
