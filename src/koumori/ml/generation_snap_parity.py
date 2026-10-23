"""Native deployment references from actual PCM, a shared encoder and two frozen head graphs."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from .contextual_model import ContextualExportModel
from .data import read_audio
from .decoder import decode, peaks, snap_threshold
from .end_head_core import fold_end_delta, load_frozen_parent
from .end_head_export import _session
from .export import file_hash
from .frontend import context_window, extract_features, normalize, save_json
from .generation_snap_validation import _package_snapshot
from .speech_encoder import create_encoder_session
from .whisper_frontend import canonical_chunk, extract_log_mel, load_encoder_frontend, select_context


def decode_generation_snap_range(generation, snap, decoder, sample_count, start, end) -> dict:
    """Use the runtime's canonical core origin while routing segments and boundary peaks separately."""
    if generation.shape != snap.shape:
        raise ValueError("Generation and snap parity arrays must have the same shape.")
    frames = (sample_count + 159) // 160
    first = start // 160 // 1024 * 1024
    last = min(frames, (((end + 159) // 160) + 1023) // 1024 * 1024)
    candidates = decode(generation[first:last], decoder, sample_count / 16000 - first * .01)
    minimum = decoder["profiles"]["default"]["minDurationFrames"] * 160
    segments, lane_ends = [], []
    for candidate in candidates:
        begin = max(start, round(candidate["start"] * 16000) + first * 160)
        finish = min(end, round(candidate["end"] * 16000) + first * 160)
        if finish - begin < minimum:
            continue
        lane = next((index for index, value in enumerate(lane_ends) if value <= begin), len(lane_ends))
        if lane == len(lane_ends):
            lane_ends.append(finish)
        else:
            lane_ends[lane] = finish
        segments.append({"startSample": begin, "endSample": finish, "slot": candidate["slot"],
                         "lane": lane, "score": candidate["confidence"]})
    boundaries = []
    profile = decoder["profiles"]["default"]
    for slot in range(snap.shape[1]):
        for channel, edge, kind in ((1, "start", 0), (2, "end", 1)):
            values = snap[first:last, slot, channel]
            for frame in peaks(values, snap_threshold(profile, edge), profile["peakRadiusFrames"]):
                sample = (first + frame) * 160
                if start <= sample <= end:
                    boundaries.append({"sample": sample, "kind": kind, "slot": slot, "score": float(values[frame])})
    boundaries.sort(key=lambda item: (item["sample"], item["kind"], item["slot"]))
    return {"startSample": start, "endSample": end, "segments": segments, "boundaries": boundaries}


def create_generation_snap_parity(package: Path, cache_root: Path, prepared: Path, output: Path, *,
                                  recording_id: str = "rec_3e5d796c6bbbfcb4") -> dict:
    """Recompute native PCM/features/context and both heads without reading the frozen test split."""
    if output.exists() or output.is_symlink():
        raise ValueError("Native parity references require a new output directory.")
    package, output = package.resolve(), output.resolve()
    for source in (package, cache_root.resolve(), prepared.resolve()):
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Native parity output must be separate from all immutable inputs.")
    manifest, hashes = _package_snapshot(package, True)
    if not manifest.get("training", {}).get("cpuOrtValidation", {}).get("passed"):
        raise ValueError("Native parity requires a package that passed full paired-head CPU verification.")
    cache, parent, frontend = load_frozen_parent(cache_root, prepared)
    if manifest["modelSha256"] != cache["parent_initialization"]["modelSha256"]:
        raise ValueError("Native parity package generation graph differs from the cache parent.")
    matches = [record for record in cache["recordings"] if record["id"] == recording_id]
    if len(matches) != 1 or matches[0]["split"] != "validation":
        raise ValueError("Native parity requires an explicit unique validation recording.")
    record = matches[0]
    audio_path = Path(record["resolved_audio"])
    if audio_path.is_symlink() or file_hash(audio_path) != record["audio_sha256"]:
        raise ValueError("Native parity audio identity changed.")
    audio = read_audio(audio_path)
    if len(audio) != record["audio_frame_count"] or len(audio) < 72 * 16000 or not np.isfinite(audio).all():
        raise ValueError("Native parity requires complete finite validation PCM at least 72 seconds long.")
    checkpoint_identity = manifest["training"]["sourceCheckpoint"]
    checkpoint_path = Path(checkpoint_identity["path"])
    if checkpoint_path.is_symlink() or file_hash(checkpoint_path) != checkpoint_identity["sha256"]:
        raise ValueError("Native parity trained snap checkpoint identity changed.")
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    snap_model, _ = fold_end_delta(parent, state["delta_weight"], state["delta_bias"])
    if any(not torch.equal(value, state["model"][key]) for key, value in snap_model.state_dict().items()):
        raise ValueError("Native parity snap checkpoint is not its exact folded full model.")
    wrappers = [ContextualExportModel(model).eval() for model in (parent, snap_model)]
    sessions = [_session(package / name, manifest["slots"]) for name in ("model.onnx", "snap-model.onnx")]
    encoder = create_encoder_session(package / "encoder.onnx", threads=4)
    definition = load_encoder_frontend(package / "encoder-frontend.json")
    decoder = json.loads((package / "decoder.json").read_text())
    cached_raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
    cached_context = np.load(record["context_features_path"], mmap_mode="r", allow_pickle=False)
    output.mkdir(parents=True)
    shutil.copytree(package, output / "package")
    audio.astype("<f4").tofile(output / "pcm.f32")
    wavfile.write(output / "validation.wav", 16000, audio)
    shutil.copyfile(output / "validation.wav", output / "native-reference.wav")
    prefix = audio[:23 * 16000 + 37].copy()
    wavfile.write(output / "validation-prefix.wav", 16000, prefix)
    cases, timings = [], {"encoder": [], "generation": [], "snap": []}
    errors = {"local_features": 0., "context": 0., "generation_probability": 0., "snap_probability": 0.}
    whole = None
    for name, samples in (("validation_prefix_23s", prefix), ("validation_full_media", audio)):
        raw = extract_features(samples, frontend)
        if name == "validation_full_media":
            if raw.shape != cached_raw.shape or not np.allclose(raw, cached_raw, atol=2e-4, rtol=2e-5):
                raise ValueError("Native parity PCM frontend differs from the training cache.")
            errors["local_features"] = float(np.max(np.abs(raw - cached_raw)))
        normalized = normalize(raw, frontend)
        probabilities = [np.empty((len(raw), manifest["slots"], 3), dtype=np.float32) for _ in range(2)]
        chunks = []
        for core, begin in enumerate(range(0, len(raw), 1024)):
            started = time.perf_counter()
            mel = extract_log_mel(canonical_chunk(samples, begin)[None], definition).cpu().numpy()
            context = select_context(encoder.run(["hidden"], {"mel": mel})[0])
            timings["encoder"].append(time.perf_counter() - started)
            expected_context = context
            if name == "validation_full_media":
                expected_context = np.asarray(cached_context[core:core + 1])
                errors["context"] = max(errors["context"], float(np.max(np.abs(context - expected_context))))
            features = context_window(normalized, begin, frontend)[None]
            values = []
            for index, key in enumerate(("generation", "snap")):
                started = time.perf_counter()
                actual = sessions[index].run(["probabilities"], {"features": features, "context": context})[0]
                timings[key].append(time.perf_counter() - started)
                with torch.inference_mode():
                    expected = wrappers[index](torch.from_numpy(features), torch.from_numpy(expected_context.copy())).numpy()
                errors[key + "_probability"] = max(errors[key + "_probability"], float(np.max(np.abs(actual - expected))))
                if not np.isfinite(actual).all() or not np.allclose(actual, expected, atol=1e-5, rtol=1e-4):
                    raise ValueError("Native parity direct encoder/ORT differs from the trained full-model probability output.")
                values.append(actual)
                length = min(1024, len(raw) - begin)
                probabilities[index][begin:begin + length] = actual[0, :length]
            if not np.array_equal(values[0][..., :2], values[1][..., :2]):
                raise ValueError("Native snap graph changed non-end outputs.")
            chunks.append({
                "centerStartFrame": begin, "outputShape": list(values[0].shape),
                "output": values[0].flatten().tolist(), "snapOutput": values[1].flatten().tolist(),
                "melProbes": [{"band": band, "frame": frame, "value": float(mel[0, band, frame])}
                              for band in (0, 1, 20, 40, 79) for frame in (0, 1, 987, 988, 989, 1499, 2011, 2999)],
                "contextProbes": [{"channel": channel, "frame": frame, "value": float(context[0, channel, frame])}
                                  for channel in (0, 1, 200, 400, 767) for frame in (0, 1, 255, 510, 511)]})
        native = decode_generation_snap_range(*probabilities, decoder, len(samples), 0, len(samples))
        cases.append({
            "name": name, "pcmFile": "validation-prefix.wav" if name.endswith("23s") else "validation.wav",
            "pcmSampleCount": len(samples), "durationSeconds": len(samples) / 16000, "chunks": chunks,
            "segments": [{"start": row["startSample"] / 16000, "end": row["endSample"] / 16000,
                          "slot": row["slot"], "lane": row["lane"], "confidence": row["score"]}
                         for row in native["segments"]],
            "boundaries": [{"timeSeconds": row["sample"] / 16000, "kind": "start" if row["kind"] == 0 else "end",
                            "slot": row["slot"], "confidence": row["score"]} for row in native["boundaries"]]})
        if name == "validation_full_media":
            whole = probabilities
    common = {"schemaVersion": 1, "purpose": "cross_language_generation_snap_parity_only", "split": "validation",
              "testDataRead": False, "usedForQualitySelection": False, "independentGeneralizationEvidence": False,
              "sourceSplitUsedForModelSelection": True, "sourceRecordingId": record["id"],
              "modelId": manifest["modelId"], "modelSha256": manifest["modelSha256"],
              "snapModelSha256": manifest["snapModelSha256"], "decoderSha256": manifest["decoderSha256"],
              "manifestSha256": hashes["manifest.json"], "checkpointSha256": checkpoint_identity["sha256"],
              "routing": {"segments": "model.onnx", "boundaries": "snap-model.onnx"}}
    save_json(output / "context-reference.json", {**common, "absoluteTolerance": 3e-4,
                                                  "relativeTolerance": 2e-4, "cases": cases})
    native_cases = [{"name": name, **decode_generation_snap_range(*whole, decoder, len(audio), start, end)}
                    for name, start, end in (("whole_media", 0, len(audio)),
                                             ("inside_second_core", 1250 * 160, 1850 * 160),
                                             ("unaligned_core_crossing", 980 * 160 + 37, 1100 * 160 + 79),
                                             ("unaligned_late", 65 * 16000 + 23, 71 * 16000 + 71),
                                             ("media_tail", len(audio) - 24017, len(audio)))]
    save_json(output / "reference.json", {**common, "sampleRate": 16000, "pcmFile": "pcm.f32",
                                          "sampleCount": len(audio), "pcmSha256": file_hash(output / "pcm.f32"),
                                          "packageDirectory": str(package), "cases": native_cases})
    if _package_snapshot(package, True)[1] != hashes or file_hash(checkpoint_path) != checkpoint_identity["sha256"]:
        raise ValueError("Native parity package/checkpoint changed while generating references.")
    proof = {**common, "passed": True, "packageUnchanged": True, "graphReexportPerformed": False,
             "maximum_errors": errors, "shared_encoder_executions": len(timings["encoder"]),
             "per_core_seconds": {key: {"median": float(np.median(values)), "maximum": max(values),
                                        "count": len(values)} for key, values in timings.items()},
             "timing_scope": "single_process_CPU_4_threads_including_cold_core_not_cross_platform_benchmark"}
    save_json(output / "python-parity-proof.json", proof)
    return proof
