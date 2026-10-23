"""The numerical audio contract shared by training and desktop inference."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def make_frontend() -> dict:
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(400) / 400)).astype(np.float32)
    mel_edges = np.linspace(2595 * np.log10(1 + 50 / 700), 2595 * np.log10(1 + 7600 / 700), 82)
    edges = 700 * (10 ** (mel_edges / 2595) - 1)
    frequencies = np.arange(257) * 16000 / 512
    filters = np.maximum(0, np.minimum(
        (frequencies[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None],
        (edges[2:, None] - frequencies[None, :]) / np.diff(edges)[1:, None],
    )).astype(np.float32)
    return {
        "schemaVersion": 1,
        "sampleRate": 16000,
        "windowSamples": 400,
        "fftSize": 512,
        "hopSamples": 160,
        "frameCenterOffsetSamples": 0,
        "inputFrames": 2048,
        "outputFrames": 1024,
        "contextFrames": 512,
        "rightContextFrames": 512,
        "featureCount": 82,
        "melBins": 80,
        "featureOrder": ["log_mel_0_to_79", "log_rms", "positive_log_mel_flux"],
        "hannWindow": window.tolist(),
        "melFilters": filters.tolist(),
        "powerScale": float(1 / np.sum(window.astype(np.float64) ** 2)),
        "melLogFloor": 1e-10,
        "rmsLogFloor": 1e-5,
        "normalizationMean": [0.0] * 82,
        "normalizationStd": [1.0] * 82,
        "missingContext": "zero_after_normalization",
        "frameCount": "ceil(sample_count/hop_samples)",
    }


def frontend_hash(frontend: dict) -> str:
    return hashlib.sha256(json.dumps(frontend, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def extract_features(audio: np.ndarray, frontend: dict, block_frames: int = 4096) -> np.ndarray:
    """Return unnormalized float32 features [frames, 82] on the global frame grid."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not np.isfinite(audio).all():
        raise ValueError("Expected finite mono PCM.")
    hop = frontend["hopSamples"]
    width = frontend["windowSamples"]
    count = (len(audio) + hop - 1) // hop
    result = np.empty((count, frontend["featureCount"]), dtype=np.float32)
    if count == 0:
        return result
    window = np.asarray(frontend["hannWindow"], dtype=np.float32)
    filters = np.asarray(frontend["melFilters"], dtype=np.float32)
    padded = np.pad(audio, (width // 2, width // 2 + hop))
    view = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop][:count]
    previous = None
    for begin in range(0, count, block_frames):
        raw = np.asarray(view[begin:begin + block_frames], dtype=np.float32)
        spectrum = np.fft.rfft(raw * window, n=frontend["fftSize"], axis=1)
        power = (spectrum.real ** 2 + spectrum.imag ** 2) * frontend["powerScale"]
        mel = np.log(np.maximum(power @ filters.T, frontend["melLogFloor"])).astype(np.float32)
        rms = np.log(np.maximum(np.sqrt(np.mean(raw.astype(np.float64) ** 2, axis=1)),
                                frontend["rmsLogFloor"])).astype(np.float32)
        before = np.concatenate([(mel[0] if previous is None else previous)[None, :], mel[:-1]], axis=0)
        flux = np.maximum(mel - before, 0).mean(axis=1)
        result[begin:begin + len(raw), :80] = mel
        result[begin:begin + len(raw), 80] = rms
        result[begin:begin + len(raw), 81] = flux
        previous = mel[-1]
    return result


def normalize(features: np.ndarray, frontend: dict) -> np.ndarray:
    mean = np.asarray(frontend["normalizationMean"], dtype=np.float32)
    std = np.asarray(frontend["normalizationStd"], dtype=np.float32)
    return ((features - mean) / std).astype(np.float32)


def context_window(features: np.ndarray, center_start: int, frontend: dict) -> np.ndarray:
    """Return [82, 2048], padding absent standardized feature frames with zero."""
    output = np.zeros((frontend["inputFrames"], frontend["featureCount"]), dtype=np.float32)
    begin = center_start - frontend["contextFrames"]
    source_start = max(0, begin)
    source_end = min(len(features), begin + len(output))
    if source_end > source_start:
        output[source_start - begin:source_end - begin] = features[source_start:source_end]
    return output.T.copy()


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def create_signal_fixture(output: Path) -> tuple[np.ndarray, dict, np.ndarray]:
    """Persist the DSP contract without requiring a training runtime."""
    output.mkdir(parents=True, exist_ok=True)
    time = np.arange(16000 * 3 + 37, dtype=np.float64) / 16000
    audio = np.zeros(len(time), dtype=np.float32)
    for start, end, frequency in ((0.125, 1.1, 220), (0.75, 1.75, 440), (1.0, 1.4, 880), (2.1, 2.8, 330)):
        active = (time >= start) & (time < end)
        audio[active] += (0.12 * np.sin(2 * np.pi * frequency * time[active])).astype(np.float32)
    audio[16003] += 0.05
    frontend = make_frontend()
    frontend["normalizationMean"] = np.linspace(-3, 1, 82).tolist()
    frontend["normalizationStd"] = np.linspace(0.5, 2, 82).tolist()
    raw = extract_features(audio, frontend)
    standardized = normalize(raw, frontend)
    save_json(output / "reference_features.json", {"schemaVersion": 1, "pcm": audio.tolist(),
              "shape": list(raw.shape), "rawFeatures": raw.tolist(), "features": standardized.tolist(),
              "absoluteTolerance": 2e-4, "relativeTolerance": 2e-5})
    save_json(output / "package/frontend.json", frontend)
    return audio, frontend, standardized
