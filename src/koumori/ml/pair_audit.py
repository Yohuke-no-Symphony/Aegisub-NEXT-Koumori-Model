"""Read-only screen for short shared audio, including backing music, across listening splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .boundary_listening import listening_sets
from .phrase_inputs import audio_source, load_inputs

RATE = 4000
ANCHOR = 3 * RATE // 2
MIN_CORRELATION = .25


def _whiten(samples):
    x = signal.resample_poly(samples, 1, 4).astype(np.float64)
    if len(x) < ANCHOR:
        return x
    # Reduce the influence of a sustained bass note and give quieter frequencies some weight.
    frequencies, _, spectrum = signal.stft(x, RATE, nperseg=256, noverlap=192)
    spectrum[frequencies < 150] = 0
    spectrum /= (np.abs(spectrum) + np.max(np.abs(spectrum)) * .002 + 1e-12) ** .82
    _, restored = signal.istft(spectrum, RATE, nperseg=256, noverlap=192)
    return restored[:len(x)]


def _reference(samples):
    def moving_sum(x):
        sums = np.insert(np.cumsum(x, dtype=np.float64), 0, 0.)
        return sums[ANCHOR:] - sums[:-ANCHOR]
    variance = moving_sum(samples ** 2) - moving_sum(samples) ** 2 / ANCHOR
    return samples, np.sqrt(np.maximum(variance, 1e-8))


def _match(samples, reference):
    train, scale = reference
    if min(len(samples), len(train)) < ANCHOR:
        return None
    step = ANCHOR // 2
    probes = np.lib.stride_tricks.sliding_window_view(samples, ANCHOR)[::step].copy()
    probes -= probes.mean(1, keepdims=True)
    probes /= np.maximum(np.linalg.norm(probes, axis=1, keepdims=True), 1e-8)
    corr = signal.fftconvolve(train[None, :], probes[:, ::-1], mode="valid", axes=1)
    scores = np.abs(corr) / scale
    row, col = np.unravel_index(scores.argmax(), scores.shape)
    if scores[row, col] < MIN_CORRELATION:
        return None
    return float(scores[row, col]), float(row * step / RATE), float(col / RATE)


def audit_windows(inputs, payload):
    """Report one-based window numbers and absolute clip times. No reference labels or files are changed."""
    listening_sets(inputs, payload)
    rows = {r["id"]: r for r in inputs.train + inputs.dev}
    audio = {}

    def window_samples(w):
        key = w["recording_id"]
        if key not in audio:
            path = audio_source(inputs, rows[key], verify=True)
            rate, values = wavfile.read(path, mmap=True)
            if rate != 16000 or values.ndim != 1 or values.dtype != np.float32:
                raise ValueError("Expected 16 kHz mono float32 audio.")
            audio[key] = values
        first = round(w["origin"] * 16000)
        return _whiten(audio[key][first:round((w["origin"] + w["duration"]) * 16000)])

    windows = list(enumerate(payload["windows"], 1))
    references = [(i, w, _reference(window_samples(w))) for i, w in windows
                  if w["split"] == "train" and not w.get("exclude_training")]
    warnings, comparisons, short = [], 0, 0
    for i, w in windows:
        if w["split"] != "validation":
            continue
        samples = window_samples(w)
        for j, entry, ref in references:
            if min(len(samples), len(ref[0])) < ANCHOR:
                short += 1
                continue
            comparisons += 1
            hit = _match(samples, ref)
            if hit is not None:
                score, a, b = hit
                warnings.append({"validation": i, "train": j, "correlation": round(score, 6),
                                 "validation_seconds": round(w["origin"] + a, 6),
                                 "train_seconds": round(entry["origin"] + b, 6)})
    return {"version": inputs.version, "anchor_seconds": ANCHOR / RATE, "review_threshold": MIN_CORRELATION,
            "comparisons": comparisons, "too_short": short,
            "suspected": sorted(warnings, key=lambda x: -x["correlation"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--version", required=True)
    parser.add_argument("--listening", type=Path, required=True)
    args = parser.parse_args()
    payload = json.loads(args.listening.read_bytes())
    print(json.dumps(audit_windows(load_inputs(args.root, args.version, "cpu"), payload), allow_nan=False))


if __name__ == "__main__":
    main()
