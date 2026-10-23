"""Content-addressed, resumable Whisper contexts for training and validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from scipy.io import wavfile

from .speech_encoder import (
    CHECKPOINT_SHA256,
    atomic_json,
    create_encoder_session,
    encode_context,
    file_sha256,
)
from .whisper_frontend import (
    CONTEXT_FRAMES,
    CORE_FRAMES,
    HIDDEN_SIZE,
    canonical_chunk,
    load_encoder_frontend,
)

CONTEXT_CONTRACT = "whisper-small-canonical-context-v1"
ALLOWED_SPLITS = frozenset(("train", "validation", "val", "dev"))


@contextmanager
def _exclusive_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream, fcntl.LOCK_UN)


def cache_identity(recording: dict, encoder_sha256: str, encoder_frontend_sha256: str) -> tuple[str, dict]:
    if recording.get("split") not in ALLOWED_SPLITS:
        raise ValueError("Context extraction never reads frozen test recordings.")
    audio_hash = recording.get("audio_sha256", "")
    if len(audio_hash) != 64 or any(character not in "0123456789abcdef" for character in audio_hash):
        raise ValueError("A verified PCM SHA-256 is required for context features.")
    value = {
        "contract": CONTEXT_CONTRACT, "audio_sha256": audio_hash,
        "audio_frame_count": recording["audio_frame_count"], "frame_count": recording["frame_count"],
        "checkpoint_sha256": CHECKPOINT_SHA256, "encoder_sha256": encoder_sha256,
        "encoder_frontend_sha256": encoder_frontend_sha256, "dtype": "float32",
        "backend": "onnxruntime_cpu_fp32", "onnxruntime_version": ort.__version__,
        "shape": [(recording["frame_count"] + CORE_FRAMES - 1) // CORE_FRAMES, HIDDEN_SIZE, CONTEXT_FRAMES],
    }
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return digest, value


def _open_payload(path: Path, shape: tuple[int, ...], mode: str = "r") -> np.memmap:
    values = np.load(path, mmap_mode=mode, allow_pickle=False)
    if values.shape != shape or values.dtype != np.dtype("float32"):
        raise ValueError("Context cache payload shape or dtype differs from its frozen identity.")
    return values


def _hash_core(core: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(core).tobytes()).hexdigest()


def validate_context_cache(path: Path, identity: str, expected: dict) -> dict:
    metadata = json.loads(path.with_suffix(".json").read_bytes())
    if metadata.get("identity") != identity or metadata.get("source") != expected:
        raise ValueError("Context cache metadata identity mismatch.")
    if metadata.get("sha256") != file_sha256(path):
        raise ValueError("Context cache payload SHA-256 mismatch.")
    values = _open_payload(path, tuple(expected["shape"]))
    for begin in range(0, len(values), 16):
        if not np.isfinite(values[begin:begin + 16]).all():
            raise ValueError("Context cache contains non-finite values.")
    return metadata


def _recording_context(recording: dict, root: Path, encoder, definition: dict, *, encoder_sha256: str,
                       encoder_frontend_sha256: str, device: str, batch_size: int,
                       maximum_cores: int | None = None) -> dict | None:
    identity, source = cache_identity(recording, encoder_sha256, encoder_frontend_sha256)
    shape = tuple(source["shape"])
    root.mkdir(parents=True, exist_ok=True)
    path = root / (identity + ".npy")
    metadata_path = path.with_suffix(".json")
    with _exclusive_lock(root / (identity + ".lock")):
        if metadata_path.exists():
            validate_context_cache(path, identity, source)
        else:
            audio_path = Path(recording["resolved_audio"])
            if file_sha256(audio_path) != recording["audio_sha256"]:
                raise ValueError(f"Prepared PCM SHA-256 changed: {recording['id']}")
            rate, audio = wavfile.read(audio_path, mmap=True)
            if (rate != 16000 or audio.ndim != 1 or audio.dtype != np.float32
                    or len(audio) != recording["audio_frame_count"]
                    or (len(audio) + 159) // 160 != recording["frame_count"]):
                raise ValueError("Prepared PCM does not match the frozen context audio contract.")
            partial = root / (identity + ".partial.npy")
            journal_path = root / (identity + ".partial.json")
            journal = json.loads(journal_path.read_bytes()) if journal_path.exists() else {
                "identity": identity, "source": source, "completed": 0, "core_sha256": [],
            }
            if journal.get("identity") != identity or journal.get("source") != source:
                raise ValueError("Context resume journal identity mismatch.")
            completed = journal["completed"]
            if not 0 <= completed <= shape[0] or len(journal["core_sha256"]) != completed:
                raise ValueError("Invalid context resume progress.")
            working = path if path.exists() else partial
            if working.exists():
                values = _open_payload(working, shape, "r+")
            elif completed:
                raise ValueError("Context resume journal has no corresponding payload.")
            else:
                values = np.lib.format.open_memmap(working, mode="w+", dtype=np.float32, shape=shape)
            for index in range(completed):
                if _hash_core(values[index]) != journal["core_sha256"][index]:
                    raise ValueError("Previously committed context core was modified.")
            started, last_progress, initial = time.monotonic(), time.monotonic(), completed
            limit = shape[0] if maximum_cores is None else min(shape[0], completed + maximum_cores)
            while completed < limit:
                end = min(limit, completed + batch_size)
                chunks = np.stack([canonical_chunk(audio, index * CORE_FRAMES) for index in range(completed, end)])
                contexts = encode_context(encoder, chunks, definition, device)
                if contexts.shape != (end - completed, HIDDEN_SIZE, CONTEXT_FRAMES) or not np.isfinite(contexts).all():
                    raise ValueError("Encoder produced invalid or unrepresentable cached contexts.")
                values[completed:end] = contexts
                values.flush()
                with working.open("rb") as stream:
                    os.fsync(stream.fileno())
                journal["core_sha256"].extend(_hash_core(value) for value in contexts)
                completed = end
                journal["completed"] = completed
                atomic_json(journal_path, journal)
                if time.monotonic() - last_progress >= 30 or completed == limit:
                    elapsed = time.monotonic() - started
                    print(json.dumps({"event": "context_features", "recording": recording["id"],
                                      "split": recording["split"], "completed_cores": completed, "total_cores": shape[0],
                                      "new_cores": completed - initial, "elapsed_seconds": elapsed,
                                      "core_audio_seconds_per_wall_second": (completed - initial) * 10.24 / max(elapsed, 1e-6),
                                      "device": device, "cache": str(path)}), flush=True)
                    last_progress = time.monotonic()
            del values
            if completed != shape[0]:
                return None
            if working != path:
                working.replace(path)
            metadata = {"schema_version": 1, "identity": identity, "source": source,
                        "sha256": file_sha256(path), "core_count": shape[0], "complete": True}
            atomic_json(metadata_path, metadata)
            journal_path.unlink(missing_ok=True)
        metadata = json.loads(metadata_path.read_bytes())
        return {**recording, "context_features_path": str(path.resolve()), "context_features_sha256": metadata["sha256"],
                "context_identity": source, "context_cache_key": identity,
                "context_shape": list(shape), "context_dtype": "float32"}


def augment_recordings(recordings: list[dict], cache_root: Path, encoder, definition: dict, *, encoder_sha256: str,
                       encoder_frontend_sha256: str, device: str = "cpu", batch_size: int = 8,
                       maximum_cores: int | None = None) -> list[dict]:
    """Exclude test metadata before opening any PCM or payload; publish only complete recordings."""
    if batch_size < 1:
        raise ValueError("Context batch size must be positive.")
    result = []
    for recording in recordings:
        if recording.get("split") not in ALLOWED_SPLITS:
            continue
        value = _recording_context(recording, cache_root / "features", encoder, definition,
                                   encoder_sha256=encoder_sha256, encoder_frontend_sha256=encoder_frontend_sha256,
                                   device=device, batch_size=batch_size, maximum_cores=maximum_cores)
        if value is not None:
            result.append(value)
    return result


def extract_context_features(prepared: Path, root: Path, *, device: str = "cpu", batch_size: int = 8,
                             threads: int = 4, workers: int = 3, maximum_recordings: int | None = None,
                             maximum_cores: int | None = None, priority_recordings: list[str] | None = None) -> dict:
    package = root / "encoder-package"
    info = json.loads((package / "encoder-info.json").read_bytes())
    if (info.get("qualificationComplete") is not True or info.get("sourceCheckpointSha256") != CHECKPOINT_SHA256
            or info["encoderSha256"] != file_sha256(package / "encoder.onnx")
            or info["encoderFrontendSha256"] != file_sha256(package / "encoder-frontend.json")):
        raise ValueError("Frozen encoder package identity changed.")
    definition = load_encoder_frontend(package / "encoder-frontend.json")
    corpus = json.loads((prepared / "corpus.json").read_bytes())
    recordings = [value for value in corpus["recordings"] if value.get("split") in ALLOWED_SPLITS]
    if device != "cpu" or workers < 1 or threads < 1 or workers * threads + 2 > 18:
        raise ValueError("Canonical contexts use ORT CPU FP32 with at most 18 extraction threads.")
    torch.set_num_threads(2)
    selected = recordings if maximum_recordings is None else recordings[:maximum_recordings]
    priorities = priority_recordings or []
    if set(priorities) - {record["id"] for record in selected}:
        raise ValueError("Priority recordings must be selected training or validation sources.")
    selected_by_id = {record["id"]: record for record in selected}
    scheduled = [selected_by_id[key] for key in dict.fromkeys(priorities)]
    scheduled.extend(record for record in selected if record["id"] not in priorities)
    header = {**{key: value for key, value in corpus.items() if key != "recordings"},
              "schema_version": 1, "context_contract": CONTEXT_CONTRACT,
              "prepared_corpus_sha256": file_sha256(prepared / "corpus.json"),
              "frontend_sha256": file_sha256(prepared / "frontend.json"),
              "encoder_sha256": info["encoderSha256"], "encoder_frontend_sha256": info["encoderFrontendSha256"],
              "encoder_package": str(package.resolve()), "cache_backend": "onnxruntime_cpu_fp32",
              "cache_dtype": "float32", "frozen_test_read": False}
    started = time.monotonic()
    with _exclusive_lock(root / "extraction.lock"):
        local = threading.local()

        def process(recording):
            if not hasattr(local, "encoder"):
                local.encoder = create_encoder_session(package / "encoder.onnx", threads)
            return _recording_context(recording, root / "features", local.encoder, definition,
                                      encoder_sha256=info["encoderSha256"],
                                      encoder_frontend_sha256=info["encoderFrontendSha256"],
                                      device="cpu", batch_size=batch_size, maximum_cores=maximum_cores)

        completed = {}
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = [pool.submit(process, recording) for recording in scheduled]
            for future in as_completed(pending):
                value = future.result()
                if value is not None:
                    completed[value["id"]] = value
                    augmented = [completed[record["id"]] for record in recordings if record["id"] in completed]
                    atomic_json(root / "engineering-progress.json", {**header, "recordings": augmented, "complete": False})
        augmented = [completed[record["id"]] for record in recordings if record["id"] in completed]
        result = {**header, "recordings": augmented, "complete": len(augmented) == len(recordings)}
        if result["complete"]:
            destination = root / "corpus.json"
            if not destination.exists() or json.loads(destination.read_bytes()) != result:
                atomic_json(destination, result)
        atomic_json(root / "extraction-report.json", {
            "elapsed_seconds": time.monotonic() - started, "device": "onnxruntime_cpu_fp32",
            "batch_size": batch_size, "workers": workers, "threads_per_session": threads,
            "complete": result["complete"], "completed_recordings": len(augmented),
            "total_recordings": len(recordings), "completed_cores": sum(record["context_shape"][0] for record in augmented),
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--maximum-recordings", type=int)
    parser.add_argument("--maximum-cores", type=int)
    parser.add_argument("--priority-recording", action="append", default=[])
    args = parser.parse_args()
    result = extract_context_features(args.prepared, args.output, device=args.device, batch_size=args.batch_size,
                                      threads=args.threads, workers=args.workers, maximum_recordings=args.maximum_recordings,
                                      maximum_cores=args.maximum_cores, priority_recordings=args.priority_recording)
    print(json.dumps({key: value for key, value in result.items() if key != "recordings"}), flush=True)


if __name__ == "__main__":
    main()
