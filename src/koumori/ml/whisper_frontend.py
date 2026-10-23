"""Frozen Whisper-small PCM, mel and canonical core alignment contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

SAMPLE_RATE = 16000
CORE_FRAMES = 1024
CORE_HOP_SAMPLES = 163840
CHUNK_SAMPLES = 480000
LEFT_CONTEXT_SAMPLES = 158080
CONTEXT_START_FRAME = 494
CONTEXT_FRAMES = 512
HIDDEN_SIZE = 768


def definition_bytes(definition: dict) -> bytes:
    return (json.dumps(definition, ensure_ascii=False, indent=2) + "\n").encode()


def definition_sha256(definition: dict) -> str:
    return hashlib.sha256(definition_bytes(definition)).hexdigest()


def make_encoder_frontend() -> dict:
    """Capture the pinned official filterbank, not an approximation of its mel formula."""
    from whisper.audio import mel_filters

    return {
        "schemaVersion": 1,
        "algorithm": "whisper-logmel-v1",
        "sampleRate": SAMPLE_RATE,
        "windowSamples": 400,
        "fftSize": 400,
        "hopSamples": 160,
        "frameCenterOffsetSamples": 0,
        "inputSamples": CHUNK_SAMPLES,
        "inputFrames": 3000,
        "melBins": 80,
        "hiddenFrames": 1500,
        "hiddenSize": HIDDEN_SIZE,
        "encoderStrideSamples": 320,
        "coreFrames": CORE_FRAMES,
        "coreHopSamples": CORE_HOP_SAMPLES,
        "leftContextSamples": LEFT_CONTEXT_SAMPLES,
        "rightContextSamples": LEFT_CONTEXT_SAMPLES,
        "contextStartFrame": CONTEXT_START_FRAME,
        "contextFrames": CONTEXT_FRAMES,
        "padding": "zero_pcm_outside_media",
        "stftPadding": "reflect",
        "stftCenter": True,
        "dropLastStftFrame": True,
        "melLogFloor": 1e-10,
        "dynamicRange": 8.0,
        "logOffset": 4.0,
        "logScale": 4.0,
        "hannWindow": torch.hann_window(400, periodic=True, dtype=torch.float32).tolist(),
        "melFilters": mel_filters("cpu", 80).numpy().tolist(),
    }


def validate_encoder_frontend(definition: dict) -> None:
    expected = {
        "schemaVersion": 1, "algorithm": "whisper-logmel-v1", "sampleRate": SAMPLE_RATE,
        "windowSamples": 400, "fftSize": 400, "hopSamples": 160, "frameCenterOffsetSamples": 0,
        "inputSamples": CHUNK_SAMPLES, "inputFrames": 3000, "melBins": 80, "hiddenFrames": 1500,
        "hiddenSize": HIDDEN_SIZE, "encoderStrideSamples": 320, "coreFrames": CORE_FRAMES,
        "coreHopSamples": CORE_HOP_SAMPLES, "leftContextSamples": LEFT_CONTEXT_SAMPLES,
        "rightContextSamples": LEFT_CONTEXT_SAMPLES, "contextStartFrame": CONTEXT_START_FRAME,
        "contextFrames": CONTEXT_FRAMES, "padding": "zero_pcm_outside_media", "stftPadding": "reflect",
        "stftCenter": True, "dropLastStftFrame": True, "melLogFloor": 1e-10,
        "dynamicRange": 8.0, "logOffset": 4.0, "logScale": 4.0,
    }
    if any(definition.get(key) != value for key, value in expected.items()):
        raise ValueError("Unsupported Whisper frontend or alignment contract.")
    window = np.asarray(definition.get("hannWindow"), dtype=np.float32)
    filters = np.asarray(definition.get("melFilters"), dtype=np.float32)
    if (window.shape != (400,) or filters.shape != (80, 201)
            or not np.isfinite(window).all() or not np.isfinite(filters).all()
            or np.any(window < 0) or np.any(filters < 0)):
        raise ValueError("Invalid Whisper Hann window or mel filterbank.")


def load_encoder_frontend(path: Path) -> dict:
    definition = json.loads(path.read_bytes())
    validate_encoder_frontend(definition)
    return definition


def canonical_chunk(audio: np.ndarray, core_begin: int) -> np.ndarray:
    """Return the same padded 30-second PCM chunk for any request containing this core."""
    if core_begin < 0 or core_begin % CORE_FRAMES:
        raise ValueError("Whisper cores must start on the global 1024-frame grid.")
    audio = np.asarray(audio)
    if audio.ndim != 1 or audio.dtype != np.float32:
        raise ValueError("Expected mono float32 PCM.")
    start = core_begin * 160 - LEFT_CONTEXT_SAMPLES
    left, right = max(0, start), min(len(audio), start + CHUNK_SAMPLES)
    chunk = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    if right > left:
        chunk[left - start:right - start] = audio[left:right]
    if not np.isfinite(chunk).all():
        raise ValueError("Non-finite Whisper PCM chunk.")
    return chunk


def extract_log_mel(chunks: np.ndarray | torch.Tensor, definition: dict) -> torch.Tensor:
    """Compute each chunk's own global clipping maximum; batch members never share it."""
    validate_encoder_frontend(definition)
    audio = torch.as_tensor(chunks, dtype=torch.float32, device="cpu")
    if audio.ndim == 1:
        audio = audio[None]
    if audio.ndim != 2 or audio.shape[-1] != CHUNK_SAMPLES or not torch.isfinite(audio).all():
        raise ValueError("Expected finite [batch, 480000] PCM chunks.")
    window = torch.tensor(definition["hannWindow"], dtype=torch.float32)
    filters = torch.tensor(definition["melFilters"], dtype=torch.float32)
    with torch.inference_mode():
        spectrum = torch.stft(audio, n_fft=400, hop_length=160, win_length=400, window=window,
                              center=True, pad_mode="reflect", normalized=False, onesided=True,
                              return_complex=True)
        power = spectrum[..., :-1].abs().square()
        mel = filters @ power
        values = torch.clamp(mel, min=definition["melLogFloor"]).log10()
        floor = values.amax(dim=(-2, -1), keepdim=True) - definition["dynamicRange"]
        values = torch.maximum(values, floor)
        return (values + definition["logOffset"]) / definition["logScale"]


def select_context(hidden: np.ndarray | torch.Tensor) -> np.ndarray:
    """Keep the 512 canonical 20ms embeddings for one 1024-frame 10ms core."""
    if isinstance(hidden, torch.Tensor):
        hidden = hidden.detach().float().cpu().numpy()
    hidden = np.asarray(hidden)
    if hidden.ndim != 3 or hidden.shape[1:] != (1500, HIDDEN_SIZE) or not np.isfinite(hidden).all():
        raise ValueError("Expected finite Whisper hidden states [batch, 1500, 768].")
    return np.ascontiguousarray(hidden[:, CONTEXT_START_FRAME:CONTEXT_START_FRAME + CONTEXT_FRAMES].transpose(0, 2, 1),
                                dtype=np.float32)
