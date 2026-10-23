"""Conservative audio-overlap evidence for split leakage prevention."""

from __future__ import annotations

import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np

FINGERPRINT_HOP_SECONDS = 0.128


def spectral_fingerprint(samples: np.ndarray, sample_rate: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    if sample_rate != 4000:
        raise ValueError("Fingerprint input must be 4000 Hz mono PCM")
    frame_size, hop = 1024, 512
    if len(samples) < frame_size:
        return np.empty((0, 24), dtype=np.float16), np.empty(0, dtype=np.uint32)
    edges = np.unique(np.geomspace(5, frame_size // 2 + 1, 25).astype(int))
    window = np.hanning(frame_size).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(samples, frame_size)[::hop]
    output = np.empty((len(frames), len(edges) - 1), dtype=np.float32)
    for first in range(0, len(frames), 4096):
        spectrum = np.abs(np.fft.rfft(frames[first:first + 4096] * window, axis=1)) ** 2
        for band, (left, right) in enumerate(pairwise(edges)):
            output[first:first + len(spectrum), band] = np.log1p(spectrum[:, left:right].mean(axis=1))
    if len(output) > 2:
        output[1:-1] = (output[:-2] + output[1:-1] + output[2:]) / 3
    centered = output - output.mean(axis=1, keepdims=True)
    projection = np.random.default_rng(20261023).normal(size=(centered.shape[1], 32)).astype(np.float32)
    bits = centered @ projection > 0
    hashes = (bits.astype(np.uint32) * (np.uint32(1) << np.arange(32, dtype=np.uint32))).sum(axis=1, dtype=np.uint32)
    return output.astype(np.float16), hashes


def fingerprint_media(recording: dict, workspace: Path) -> tuple[np.ndarray, np.ndarray]:
    destination = workspace / "data" / "processed" / "fingerprints" / (recording["id"] + ".npz")
    stamp = destination.with_suffix(".json")
    signature = {key: recording[key] for key in ("media_path", "size_bytes", "mtime_ns", "audio_stream_index")}
    signature["algorithm"] = "spectral-overlap-v1"
    if destination.exists() and stamp.exists() and json.loads(stamp.read_text()) == signature:
        with np.load(destination) as values:
            return values["features"], values["hashes"]
    process = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-copyts", "-start_at_zero", "-i", recording["media_path"],
        "-map", f"0:{recording['audio_stream_index']}", "-vn", "-af", "aresample=4000:async=1:first_pts=0",
        "-ac", "1", "-f", "s16le", "pipe:1",
    ], check=True, capture_output=True)
    samples = np.frombuffer(process.stdout, dtype="<i2").astype(np.float32) / 32768.0
    features, hashes = spectral_fingerprint(samples)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, features=features, hashes=hashes)
    stamp.write_text(json.dumps(signature, ensure_ascii=False, sort_keys=True) + "\n")
    return features, hashes


def overlap_evidence(first: tuple[np.ndarray, np.ndarray], second: tuple[np.ndarray, np.ndarray], minimum_seconds: float = 20.0) -> dict | None:
    left, left_hashes = first
    right, right_hashes = second
    swapped = len(left) > len(right)
    if swapped:
        left, right = right, left
        left_hashes, right_hashes = right_hashes, left_hashes
    minimum_frames = int(minimum_seconds / FINGERPRINT_HOP_SECONDS)
    if len(left) < minimum_frames:
        return None
    edge = min(int(10 / FINGERPRINT_HOP_SECONDS), len(left) // 8)
    offsets: Counter[int] = Counter()
    for shift in (0, 16):
        index: dict[int, list[int]] = defaultdict(list)
        for position, value in enumerate(right_hashes):
            index[(int(value) >> shift) & 65535].append(position)
        for position in range(edge, len(left) - edge, 4):
            candidates = index.get((int(left_hashes[position]) >> shift) & 65535, [])
            if len(candidates) > 24:
                continue
            for other in candidates:
                offsets[round((other - position) / 2)] += 1
    best = None
    for bucket, votes in offsets.most_common(8):
        if votes < 6:
            continue
        for offset in range(bucket * 2 - 2, bucket * 2 + 3):
            begin = max(edge, -offset)
            end = min(len(left) - edge, len(right) - offset)
            if end - begin < minimum_frames:
                continue
            scores = []
            window_frames = minimum_frames
            for start in range(begin, end - window_frames + 1, max(window_frames // 2, 1)):
                a = left[start:start + window_frames].astype(np.float32)
                b = right[start + offset:start + offset + window_frames].astype(np.float32)
                a -= a.mean(axis=0, keepdims=True)
                b -= b.mean(axis=0, keepdims=True)
                denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
                if denominator > 1e-4:
                    scores.append((float((a * b).sum()) / denominator, start))
            accepted = [(score, start) for score, start in scores if score >= 0.92]
            if not accepted:
                continue
            score, start = max(accepted)
            if score < 0.96 and len(accepted) < 2:
                continue
            evidence = {"offset_seconds": round(offset * FINGERPRINT_HOP_SECONDS * (-1 if swapped else 1), 4),
                        "correlation": round(score, 6), "matched_windows": len(accepted),
                        "minimum_match_seconds": minimum_seconds, "hash_votes": votes,
                        "shorter_match_start_seconds": round(start * FINGERPRINT_HOP_SECONDS, 4)}
            if best is None or evidence["correlation"] > best["correlation"]:
                best = evidence
    return best


def discover_audio_links(media: list[dict], workspace: Path, workers: int = 4, minimum_seconds: float = 20.0, progress=print) -> list[dict]:
    fingerprints: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    def build(recording: dict):
        return recording["id"], fingerprint_media(recording, workspace)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (identifier, fingerprint) in enumerate(pool.map(build, media), 1):
            fingerprints[identifier] = fingerprint
            if index % 10 == 0:
                progress(f"fingerprints {index}/{len(media)}", flush=True)
    links = []
    for index, left in enumerate(media):
        for right in media[index + 1:]:
            if left["project"] == right["project"]:
                continue
            evidence = overlap_evidence(fingerprints[left["id"]], fingerprints[right["id"]], minimum_seconds)
            if evidence:
                links.append({"left_recording_id": left["id"], "right_recording_id": right["id"],
                              "left_path": left["relative_path"], "right_path": right["relative_path"],
                              "method": "verified_spectral_overlap", **evidence})
        if index % 10 == 0:
            progress(f"source comparisons {index + 1}/{len(media)}; links={len(links)}", flush=True)
    return links


def pcm_window(recording: dict, start: float, seconds: float = 20.0, sample_rate: int = 4000) -> np.ndarray:
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0, start):.6f}",
        "-i", recording["media_path"], "-map", f"0:{recording['audio_stream_index']}", "-t", str(seconds),
        "-vn", "-ac", "1", "-ar", str(sample_rate), "-f", "s16le", "pipe:1",
    ], check=True, capture_output=True)
    return np.frombuffer(result.stdout, dtype="<i2").astype(np.float32) / 32768.0


def waveform_correlation(left: np.ndarray, right: np.ndarray, maximum_lag: int = 1024) -> float:
    length = min(len(left), len(right))
    if length < maximum_lag * 2:
        return 0.0
    left = left[:length] - left[:length].mean()
    right = right[:length] - right[:length].mean()
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator < 1e-8:
        return 0.0
    fft_length = 1 << (2 * length - 1).bit_length()
    correlation = np.fft.irfft(np.fft.rfft(left, fft_length) * np.conj(np.fft.rfft(right, fft_length)), fft_length)
    peak = max(float(np.max(correlation[:maximum_lag + 1])), float(np.max(correlation[-maximum_lag:])))
    return min(1.0, peak / denominator)


def verify_audio_links(links: list[dict], media: list[dict], project_labels: dict[str, list[dict]], workers: int = 4) -> tuple[list[dict], list[dict]]:
    """Reject common packaging and backing-track similarity before connecting source groups."""
    lookup = {item["id"]: item for item in media}
    def verify(link: dict) -> tuple[bool, dict]:
        left = lookup[link["left_recording_id"]]
        right = lookup[link["right_recording_id"]]
        if left["duration_seconds"] <= right["duration_seconds"]:
            left_start = link["shorter_match_start_seconds"]
            right_start = left_start + link["offset_seconds"]
        else:
            right_start = link["shorter_match_start_seconds"]
            left_start = right_start - link["offset_seconds"]
        seconds = link["minimum_match_seconds"]
        evidence = {**link, "left_match_start_seconds": round(left_start, 4), "right_match_start_seconds": round(right_start, 4)}
        for side, recording, start in (("left", left, left_start), ("right", right, right_start)):
            labels = project_labels.get(recording["project"], [])
            if labels:
                coverage = min(1.0, sum(max(0.0, min(item["end"], start + seconds) - max(item["start"], start)) for item in labels) / seconds)
                evidence[side + "_label_coverage"] = round(coverage, 4)
                if coverage < 0.15:
                    return False, {**evidence, "rejection": "matching_audio_outside_authored_vocal_intervals"}
        correlation = waveform_correlation(pcm_window(left, left_start, seconds), pcm_window(right, right_start, seconds))
        evidence["waveform_correlation"] = round(correlation, 6)
        if correlation < 0.96 and not (correlation >= 0.92 and link["matched_windows"] >= 3):
            return False, {**evidence, "rejection": "spectral_similarity_without_matching_waveform"}
        return True, {**evidence, "method": "authored_interval_and_pcm_verified_overlap"}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(verify, links))
    return [evidence for accepted, evidence in results if accepted], [evidence for accepted, evidence in results if not accepted]
