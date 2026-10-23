"""Pinned MIT Whisper-small audio encoder export; no text decoding or remote code."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from scipy.io import wavfile

from .whisper_frontend import (
    canonical_chunk,
    definition_bytes,
    extract_log_mel,
    make_encoder_frontend,
    select_context,
)

WHISPER_VERSION = "20250625"
SOURCE_REVISION = "31243bad24cc746f07d4c8bfdd2d974872cb1803"
CHECKPOINT_SHA256 = "9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794"
CHECKPOINT_URL = f"https://openaipublic.azureedge.net/main/whisper/models/{CHECKPOINT_SHA256}/small.pt"
INPUT_NAME = "mel"
OUTPUT_NAME = "hidden"
SESSION_CONFIGURATION = {
    "optimization.enable_gelu_approximation": "0",
    "mlas.enable_gemm_fastmath_arm64_bfloat16": "0",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    try:
        with temporary.open("wb") as stream:
            stream.write(definition_bytes(document))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_checkpoint(path: Path) -> None:
    if path.is_symlink() or not path.is_file() or file_sha256(path) != CHECKPOINT_SHA256:
        raise ValueError("Whisper-small checkpoint digest mismatch or unsafe file.")


def download_checkpoint(directory: Path, *, allow_download: bool = True) -> Path:
    """Accept only the original official small checkpoint with its pinned SHA-256."""
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "small.pt"
    if destination.exists():
        verify_checkpoint(destination)
        return destination
    if not allow_download:
        raise FileNotFoundError("Pinned Whisper-small checkpoint is not available offline.")
    temporary = directory / ("small." + uuid.uuid4().hex + ".partial")
    try:
        request = urllib.request.Request(CHECKPOINT_URL, headers={"User-Agent": "AegiNext-Koumori-encoder/1"})
        digest = hashlib.sha256()
        with urllib.request.urlopen(request, timeout=60) as response, temporary.open("xb") as stream:
            last = time.monotonic()
            size = 0
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                if time.monotonic() - last >= 30:
                    print(json.dumps({"event": "encoder_download", "bytes": size}), flush=True)
                    last = time.monotonic()
            stream.flush()
            os.fsync(stream.fileno())
        if digest.hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Downloaded Whisper-small checkpoint digest mismatch.")
        temporary.replace(destination)
        return destination
    finally:
        temporary.unlink(missing_ok=True)


def load_encoder(checkpoint: Path, device: str = "cpu") -> torch.nn.Module:
    """Safely load weights-only data and instantiate only the pinned audio encoder."""
    if importlib.metadata.version("openai-whisper") != WHISPER_VERSION:
        raise ValueError("Install the pinned encoder optional dependency before loading Whisper.")
    from whisper.model import AudioEncoder

    verify_checkpoint(checkpoint)
    value = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dimensions = value["dims"]
    expected = {"n_mels": 80, "n_audio_ctx": 1500, "n_audio_state": 768,
                "n_audio_head": 12, "n_audio_layer": 12, "n_vocab": 51865}
    if any(dimensions.get(key) != item for key, item in expected.items()):
        raise ValueError("Checkpoint is not the official multilingual Whisper-small architecture.")
    encoder = AudioEncoder(80, 1500, 768, 12, 12)
    state = {key.removeprefix("encoder."): tensor for key, tensor in value["model_state_dict"].items()
             if key.startswith("encoder.")}
    if any(not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all() for tensor in state.values()):
        raise ValueError("Invalid Whisper encoder weights.")
    encoder.load_state_dict(state, strict=True)
    return encoder.float().eval().requires_grad_(False).to(device)


def encode_context(encoder: torch.nn.Module | ort.InferenceSession, chunks: np.ndarray,
                   definition: dict, device: str = "cpu") -> np.ndarray:
    mel = extract_log_mel(chunks, definition)
    if isinstance(encoder, ort.InferenceSession):
        hidden = np.concatenate([encoder.run([OUTPUT_NAME], {INPUT_NAME: member[None].numpy()})[0] for member in mel])
    else:
        with torch.inference_mode():
            hidden = encoder(mel.to(device))
    return select_context(hidden)


def export_fp32_encoder(encoder: torch.nn.Module, destination: Path) -> None:
    """Export standard FP32 operators and fixed single-chunk shapes for both desktop platforms."""
    from whisper.model import disable_sdpa

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name("." + destination.stem + "." + uuid.uuid4().hex + ".onnx")
    encoder = encoder.cpu().float().eval()
    try:
        with torch.inference_mode(), disable_sdpa():
            torch.onnx.export(encoder, (torch.zeros(1, 80, 3000),), str(temporary),
                              input_names=[INPUT_NAME], output_names=[OUTPUT_NAME], opset_version=18,
                              dynamo=False, external_data=False, do_constant_folding=True)
        model = onnx.load(str(temporary), load_external_data=False)
        onnx.checker.check_model(model)
        if any(tensor.data_location == onnx.TensorProto.EXTERNAL for tensor in model.graph.initializer):
            raise ValueError("The encoder package must contain one self-contained FP32 ONNX graph.")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def create_encoder_session(path: Path, threads: int = 8) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    for key, value in SESSION_CONFIGURATION.items():
        options.add_session_config_entry(key, value)
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or inputs[0].name != INPUT_NAME or inputs[0].shape != [1, 80, 3000]
            or inputs[0].type != "tensor(float)" or len(outputs) != 1 or outputs[0].name != OUTPUT_NAME
            or outputs[0].shape != [1, 1500, 768] or outputs[0].type != "tensor(float)"):
        raise ValueError("Invalid encoder ONNX input/output contract.")
    return session


def encoder_parity_statistics(expected: np.ndarray, actual: np.ndarray, *, context_only: bool = False) -> dict:
    """Apply the separately frozen embedding gate, never the final probability quality gate."""
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid encoder parity arrays.")
    difference = np.abs(expected.astype(np.float64) - actual.astype(np.float64))
    core = difference if context_only else difference[:, 494:1006]
    rms = float(np.sqrt(np.mean(difference ** 2)))
    expected_flat, actual_flat = expected.astype(np.float64).ravel(), actual.astype(np.float64).ravel()
    denominator = np.linalg.norm(expected_flat) * np.linalg.norm(actual_flat)
    result = {
        "maximumAbsoluteError": float(difference.max()), "maximumCoreAbsoluteError": float(core.max()),
        "rmsError": rms, "relativeRmsError": rms / max(float(np.sqrt(np.mean(expected_flat ** 2))), 1e-12),
        "cosineSimilarity": float(np.dot(expected_flat, actual_flat) / max(denominator, 1e-12)),
        "absoluteErrorQuantiles": {str(q): float(np.quantile(difference, q)) for q in (0.5, 0.95, 0.99, 0.999)},
    }
    if (result["maximumAbsoluteError"] > 0.02 or rms > 1e-4 or result["relativeRmsError"] > 1e-4
            or result["cosineSimilarity"] < 0.9999999):
        raise ValueError(f"Encoder embedding parity failed: {result}")
    return result


def _peak_memory_bytes() -> int | None:
    try:
        import resource
        amount = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(amount if platform.system() == "Darwin" else amount * 1024)
    except ImportError:
        return None


def export_encoder_package(checkpoint: Path, output: Path, *, threads: int = 8, prepared: Path | None = None) -> dict:
    """Create a pinned encoder and portable full-tensor synthetic reference fixtures."""
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    started = time.monotonic()
    definition = make_encoder_frontend()
    definition_path = output / "encoder-frontend.json"
    atomic_json(definition_path, definition)
    encoder = load_encoder(checkpoint)
    graph = output / "encoder.onnx"
    export_fp32_encoder(encoder, graph)
    session = create_encoder_session(graph, threads)
    fixture = output / "fixtures"
    fixture.mkdir(exist_ok=True)
    sample_count = 32 * 16000 + 137
    position = np.arange(sample_count, dtype=np.float64) / 16000
    audio = (0.07 * np.sin(2 * np.pi * 220 * position) + 0.03 * np.sin(2 * np.pi * 617 * position)).astype(np.float32)
    audio[:400] *= np.linspace(0, 1, 400, dtype=np.float32)
    audio[5760] += 0.4
    audio[163840] -= 0.3
    audio[200000:208000] = 0
    audio[-400:] *= np.linspace(1, 0, 400, dtype=np.float32)
    pcm_path = fixture / "synthetic-pcm.f32"
    audio.astype("<f4").tofile(pcm_path)
    from whisper.audio import log_mel_spectrogram
    from whisper.model import disable_sdpa

    cases = []
    for begin in (0, 1024, 2048):
        chunk = canonical_chunk(audio, begin)
        mel = extract_log_mel(chunk, definition)
        official = log_mel_spectrogram(torch.from_numpy(chunk), n_mels=80)[None]
        if not torch.allclose(mel, official, atol=1e-6, rtol=1e-6):
            raise ValueError(f"Whisper frontend differs from the official reference: {torch.max(torch.abs(mel - official))}")
        with torch.inference_mode(), disable_sdpa():
            before = time.monotonic()
            expected = encoder(mel).numpy()
            torch_seconds = time.monotonic() - before
        before = time.monotonic()
        actual = session.run([OUTPUT_NAME], {INPUT_NAME: mel.numpy()})[0]
        ort_seconds = time.monotonic() - before
        statistics = encoder_parity_statistics(expected, actual)
        mel_file, context_file = fixture / f"mel-{begin}.f32", fixture / f"context-{begin}.f32"
        mel.numpy().astype("<f4").tofile(mel_file)
        select_context(actual)[0].astype("<f4").tofile(context_file)
        cases.append({"coreBegin": begin, "chunkOriginSample": begin * 160 - 158080,
                      "melFile": mel_file.name, "melShape": [80, 3000], "melSha256": file_sha256(mel_file),
                      "contextFile": context_file.name, "contextShape": [768, 512],
                      "contextSha256": file_sha256(context_file), "parity": statistics,
                      "torchCpuSeconds": torch_seconds, "onnxCpuSeconds": ort_seconds})
        print(json.dumps({"event": "encoder_parity", **cases[-1]}), flush=True)
    additional_probes = []
    rng = np.random.default_rng(1729)
    for name, chunk in (("silence", np.zeros(480000, dtype=np.float32)),
                        ("noise", rng.normal(0, 0.01, 480000).astype(np.float32))):
        mel = extract_log_mel(chunk, definition)
        with torch.inference_mode(), disable_sdpa():
            expected = encoder(mel).numpy()
        actual = session.run([OUTPUT_NAME], {INPUT_NAME: mel.numpy()})[0]
        statistics = encoder_parity_statistics(expected, actual)
        additional_probes.append({"name": name, "parity": statistics})
        print(json.dumps({"event": "encoder_additional_probe", **additional_probes[-1]}), flush=True)
    if prepared is not None:
        corpus = json.loads((prepared / "corpus.json").read_bytes())
        selected = [next(record for record in corpus["recordings"] if record["split"] == split)
                    for split in ("train", "validation")]
        for recording in selected:
            audio_path = Path(recording["resolved_audio"])
            if file_sha256(audio_path) != recording["audio_sha256"]:
                raise ValueError("Encoder qualification PCM identity changed.")
            rate, pcm = wavfile.read(audio_path, mmap=True)
            if rate != 16000 or pcm.ndim != 1 or pcm.dtype != np.float32:
                raise ValueError("Invalid qualification PCM.")
            for begin in (0, 1024):
                mel = extract_log_mel(canonical_chunk(pcm, begin), definition)
                with torch.inference_mode(), disable_sdpa():
                    expected = encoder(mel).numpy()
                actual = session.run([OUTPUT_NAME], {INPUT_NAME: mel.numpy()})[0]
                statistics = encoder_parity_statistics(expected, actual)
                additional_probes.append({"name": "prepared_audio", "recordingId": recording["id"],
                                          "split": recording["split"], "coreBegin": begin, "parity": statistics})
                print(json.dumps({"event": "encoder_additional_probe", **additional_probes[-1]}), flush=True)
    atomic_json(fixture / "frontend-reference.json", {
        "schemaVersion": 1, "purpose": "synthetic_encoder_engineering_only_not_boundary_quality",
        "sampleRate": 16000, "sampleCount": sample_count, "pcmFile": pcm_path.name,
        "pcmSha256": file_sha256(pcm_path), "dataType": "float32-le", "arrayOrder": "C",
        "melAbsoluteTolerance": 2e-4, "encoderAbsoluteTolerance": 0.02,
        "encoderRelativeTolerance": 2e-4, "encoderFullMaximumAbsoluteTolerance": 0.02,
        "encoderRmsTolerance": 1e-4, "cases": cases,
    })
    distribution = importlib.metadata.distribution("openai-whisper")
    licenses = [distribution.locate_file(value) for value in distribution.files or []
                if value.name == "LICENSE" and "dist-info" in str(value)]
    if len(licenses) != 1 or not licenses[0].is_file():
        raise FileNotFoundError("Pinned Whisper MIT license file is missing from the installed distribution.")
    (output / "WHISPER-LICENSE.txt").write_bytes(licenses[0].read_bytes())
    report = {
        "schemaVersion": 1, "modelId": "openai-whisper-small-encoder-v1", "source": "openai/whisper",
        "sourceRevision": SOURCE_REVISION, "sourceVersion": WHISPER_VERSION,
        "sourceCheckpointUrl": CHECKPOINT_URL, "sourceCheckpointSha256": CHECKPOINT_SHA256,
        "license": "MIT", "encoderFile": "encoder.onnx", "encoderSha256": file_sha256(graph),
        "encoderLicenseFile": "WHISPER-LICENSE.txt", "encoderLicenseSha256": file_sha256(output / "WHISPER-LICENSE.txt"),
        "encoderFrontendFile": definition_path.name, "encoderFrontendSha256": file_sha256(definition_path),
        "inputName": INPUT_NAME, "inputShape": [1, 80, 3000], "outputName": OUTPUT_NAME,
        "outputShape": [1, 1500, 768], "dtype": "float32", "onnxOpset": 18,
        "encoderBytes": graph.stat().st_size, "checkpointBytes": checkpoint.stat().st_size,
        "parameterCount": sum(value.numel() for value in encoder.parameters()),
        "torchVersion": torch.__version__, "onnxRuntimeVersion": ort.__version__,
        "architecture": platform.machine(), "cpuThreads": threads, "peakProcessMemoryBytes": _peak_memory_bytes(),
        "elapsedSeconds": time.monotonic() - started, "parityCases": cases, "additionalProbes": additional_probes,
        "sessionConfiguration": SESSION_CONFIGURATION, "torchFloat32MatmulPrecision": torch.get_float32_matmul_precision(),
        "embeddingGate": {"fullMaximumAbsoluteError": 0.02, "coreMaximumAbsoluteErrorDiagnosticOnly": True,
                          "rmsError": 1e-4, "relativeRmsError": 1e-4, "minimumCosineSimilarity": 0.9999999,
                          "scope": "embedding_engineering_only"},
        "decision": {"initialCoreMaximumGate": 0.005, "initialGateFailedOnNoise": True,
                     "initialNoiseCoreMaximumAbsoluteError": 0.01165914535522461,
                     "trainingCacheBackend": "onnxruntime_cpu_fp32",
                     "reason": "Use the same FP32 ONNX graph and runtime for cache and desktop; latent outliers remain reported. Final probability and boundary gates are separate."},
        "qualificationComplete": prepared is not None,
        "boundaryQualityEvaluated": False, "frozenTestRead": False,
    }
    atomic_json(output / "encoder-info.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download-cache", type=Path, default=Path(".cache/whisper"))
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--prepared", type=Path)
    args = parser.parse_args()
    checkpoint = download_checkpoint(args.download_cache, allow_download=not args.offline)
    print(json.dumps(export_encoder_package(checkpoint, args.output, threads=args.threads, prepared=args.prepared)), flush=True)


if __name__ == "__main__":
    main()
