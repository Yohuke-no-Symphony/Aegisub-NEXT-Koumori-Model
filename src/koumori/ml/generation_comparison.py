"""Blind multi-package CPU inference and separate scoring against editorial or acoustic reference intervals."""

from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort

from .data import read_audio
from .decoder import decode, validate_continuation
from .export import file_hash
from .frontend import context_window, extract_features, normalize, save_json
from .generation_scoring import score_predictions
from .initialization import _json_object, _read_regular_file, _reject_external_tensors
from .local_decoding import refine_local
from .packages import _inspect_package
from .speech_encoder import SESSION_CONFIGURATION, encode_context
from .whisper_frontend import canonical_chunk, validate_encoder_frontend

_INPUT = {"sampleRate": 16000, "inputFrames": 2048, "contextFrames": 512, "outputFrames": 1024, "featureCount": 82}
_CONTRACT = {**_INPUT, "inputName": "features", "outputName": "probabilities", "channels": ["coverage", "start", "end"]}


def _payload(package: Path, manifest: dict, key: str) -> bytes:
    data = _read_regular_file(package / manifest[key + "File"])
    if hashlib.sha256(data).hexdigest() != manifest[key + "Sha256"].lower():
        raise ValueError(f"{key} changed during package loading.")
    return data


def _session(graph: bytes, inputs: dict, output: str, shape: list[int]) -> ort.InferenceSession:
    _reject_external_tensors(onnx.load_model_from_string(graph))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    for key, value in SESSION_CONFIGURATION.items():
        options.add_session_config_entry(key, value)
    session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])
    if ({item.name: item.shape for item in session.get_inputs()} != inputs
            or any(item.type != "tensor(float)" for item in session.get_inputs())
            or [(item.name, item.shape, item.type) for item in session.get_outputs()] != [(output, shape, "tensor(float)")]):
        raise ValueError("Unexpected ONNX generation/encoder tensor contract.")
    return session


def _validate_timing(frontend: dict, decoder: dict) -> None:
    dimensions = {**_INPUT, "schemaVersion": 1, "windowSamples": 400, "fftSize": 512, "hopSamples": 160,
                  "frameCenterOffsetSamples": 0, "rightContextFrames": 512, "melBins": 80,
                  "featureOrder": ["log_mel_0_to_79", "log_rms", "positive_log_mel_flux"],
                  "missingContext": "zero_after_normalization", "frameCount": "ceil(sample_count/hop_samples)"}
    if any(frontend.get(k) != v for k, v in dimensions.items()):
        raise ValueError("Incompatible generation frontend.")
    for key, shape in (("normalizationMean", (82,)), ("normalizationStd", (82,)), ("hannWindow", (400,)),
                       ("melFilters", (80, 257)), ("powerScale", ()), ("melLogFloor", ()), ("rmsLogFloor", ())):
        value = np.asarray(frontend.get(key), dtype=np.float32)
        if (value.shape != shape or not np.isfinite(value).all() or key == "melFilters" and np.any(value < 0)
                or (key == "normalizationStd" or not shape) and np.any(value <= 0)):
            raise ValueError(f"Invalid frontend {key}.")
    if (decoder.get("schemaVersion") != 1 or decoder.get("frameSeconds") != .01
            or decoder.get("algorithm") not in {"coverage-boundary-slots-v1", "coverage-boundary-slots-v2"}
            or not isinstance(decoder.get("profiles"), dict) or "default" not in decoder["profiles"]):
        raise ValueError("Incompatible generation decoder.")
    for config in decoder["profiles"].values():
        if not isinstance(config, dict):
            raise TypeError("Invalid decoder profile.")
        for key in ("startThreshold", "endThreshold", "coverageThreshold"):
            if type(config.get(key)) not in (int, float) or not 0 <= config[key] <= 1:
                raise ValueError(f"Invalid decoder {key}.")
        for key, minimum, maximum in (("peakRadiusFrames", 0, 100), ("edgeRefinementFrames", 0, 1000),
                                      ("dedupToleranceFrames", 0, 100), ("minDurationFrames", 1, None)):
            if (type(config.get(key)) is not int or config[key] < minimum
                    or maximum is not None and config[key] > maximum):
                raise ValueError(f"Invalid decoder {key}.")
        validate_continuation(config, decoder["algorithm"])


class _Generator:
    """Load a verified generation head. For existing verified context caches, omit the encoder session pool."""

    def __init__(self, path: Path, encoders: dict | None):
        snapshot = _inspect_package(path)
        manifest = snapshot["manifest"]
        schema = manifest["schemaVersion"]
        self.slots = manifest.get("slots")
        if (type(self.slots) is not int or not 1 <= self.slots <= 64
                or any(manifest.get(k) != v for k, v in _CONTRACT.items())):
            raise ValueError("Expected 16 kHz, 10 ms coverage/start/end timing contract.")
        self.frontend = _json_object(_payload(path, manifest, "frontend"), "frontend")
        self.decoder = _json_object(_payload(path, manifest, "decoder"), "decoder")
        _validate_timing(self.frontend, self.decoder)
        self.encoder_key = None
        inputs = {"features": [1, 82, 2048]}
        if schema > 1:
            inputs["context"] = [1, 768, 512]
            self.encoder_key = (manifest["encoderSha256"], manifest["encoderFrontendSha256"])
            if encoders is None or self.encoder_key not in encoders:
                definition = _json_object(_payload(path, manifest, "encoderFrontend"), "encoder-frontend")
                validate_encoder_frontend(definition)
                if encoders is not None:
                    graph = _payload(path, manifest, "encoder")
                    encoders[self.encoder_key] = _session(graph, {"mel": [1, 80, 3000]}, "hidden", [1, 1500, 768]), definition
        self.head = _session(_payload(path, manifest, "model"), inputs, "probabilities", [1, 1024, self.slots, 3])
        self.info = {"model_id": manifest["modelId"], "schema": schema, "manifest_sha256": snapshot["manifest_sha256"],
                     "slots": self.slots, "decoder": self.decoder,
                     "hashes": {k: v for k, v in manifest.items() if k.endswith("Sha256")}}


def _predict(models: list[_Generator], encoders: dict, pcm: np.ndarray) -> list[np.ndarray]:
    """Reuse a single encoded core across every head with exactly the same encoder and frontend."""
    count = (len(pcm) + 159) // 160
    features = {}
    values = []
    for model in models:
        key = model.info["hashes"]["frontendSha256"]
        if key not in features:
            features[key] = normalize(extract_features(pcm, model.frontend), model.frontend)
        values.append(np.empty((count, model.slots, 3), dtype=np.float32))
    for begin in range(0, count, 1024):
        contexts = {key: encode_context(encoder, canonical_chunk(pcm, begin)[None], definition)
                    for key, (encoder, definition) in encoders.items()}
        for model, result in zip(models, values, strict=True):
            raw = features[model.info["hashes"]["frontendSha256"]]
            feed = {"features": context_window(raw, begin, model.frontend)[None]}
            if model.encoder_key is not None:
                feed["context"] = contexts[model.encoder_key]
            block = model.head.run(["probabilities"], feed)[0][0]
            result[begin:begin + 1024] = block[:count - begin]
    for result in values:
        if not np.all((result >= 0) & (result <= 1)):
            raise ValueError("Expected finite coverage/start/end probabilities.")
        result.flags.writeable = False
    return values


def _freeze_recording(output: Path, models: list[_Generator], encoders: dict, pcm: np.ndarray, digest: str) -> list[dict]:
    predictions = []
    for index, (model, values) in enumerate(zip(models, _predict(models, encoders, pcm), strict=True)):
        path = output / f"{digest}-{index}.npy"
        np.save(path, values, allow_pickle=False)
        segments = decode(values, model.decoder, len(pcm) / 16000)
        local, changes = refine_local(values, model.decoder, segments)
        predictions.append({"probabilities": path.name, "probabilities_sha256": file_hash(path),
                            "default": segments, "local": local, "changes": changes})
    return predictions


def freeze_predictions(packages: list[Path], audio: list[Path], output: Path) -> dict:
    """Freeze all inputs before opening any reference. Repeat a PCM path to score it against multiple references."""
    if not packages or not audio:
        raise ValueError("Supply at least one package and audio.")
    if any(output.resolve().is_relative_to(path.resolve()) for path in packages):
        raise ValueError("Output must be outside model packages.")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    encoders, predictions = {}, {}
    models = [_Generator(package, encoders) for package in packages]
    recordings = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as stage:
        for path in audio:
            pcm = np.memmap(path, mode="r", dtype="<f4") if path.suffix.lower() == ".f32" else read_audio(path)
            if not len(pcm) or not np.isfinite(pcm).all():
                raise ValueError("Expected non-empty finite 16 kHz PCM.")
            digest = hashlib.sha256(pcm.astype("<f4", copy=False)).hexdigest()
            if digest not in predictions:
                predictions[digest] = _freeze_recording(Path(stage), models, encoders, pcm, digest)
            recordings.append({"audio": path.name, "pcm_sha256": digest, "samples": len(pcm),
                               "predictions": predictions[digest]})
        frozen = {"models": [model.info for model in models], "recordings": recordings, "onnxruntime": ort.__version__}
        path = Path(stage) / "frozen.json"
        save_json(path, frozen)
        (Path(stage) / "frozen.sha256").write_text(file_hash(path) + "\n", encoding="ascii")
        Path(stage).rename(output)
    return frozen


def compare_generation(packages: list[Path], audio: list[Path], reference: list[Path], output: Path) -> dict:
    """Run the same sequence of PCM files across all packages before opening any reference."""
    if len(audio) != len(reference):
        raise ValueError("Supply one reference per audio.")
    freeze_predictions(packages, audio, output)
    return score_predictions(output, reference)
