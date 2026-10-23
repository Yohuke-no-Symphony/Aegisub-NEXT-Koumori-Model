"""Portable, synthetic three-session fixtures independent of private subtitle recordings."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnx
from scipy.io import wavfile

from .contextual_export import create_contextual_contract_fixture
from .decoder import peaks, snap_threshold
from .end_head_export import _session
from .export import file_hash
from .frontend import context_window, extract_features, normalize, save_json
from .generation_snap_export import ARCHITECTURE
from .speech_encoder import create_encoder_session
from .whisper_frontend import canonical_chunk, extract_log_mel, select_context


def create_generation_snap_contract_fixture(output: Path, encoder_frontend: dict) -> dict:
    """Generate distinct generation/snap graphs, shared context and cross-core PCM references."""
    if output.exists() or output.is_symlink():
        raise ValueError("Generation/snap fixture requires a new output directory.")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.with_name("." + output.name + ".fixture-" + uuid4().hex)
    try:
        manifest = create_contextual_contract_fixture(stage, encoder_frontend)
        package = stage / "package"
        graph = onnx.load(package / "model.onnx")
        for tensor in graph.graph.initializer:
            if tensor.name == "model.correction.bias":
                values = onnx.numpy_helper.to_array(tensor).copy()
                values[2::3] += np.array([.6, -.4, .8], dtype=np.float32)
                tensor.CopyFrom(onnx.numpy_helper.from_array(values, tensor.name))
                break
        else:
            raise ValueError("Synthetic fusion graph has no correction bias initializer.")
        onnx.checker.check_model(graph)
        onnx.save(graph, package / "snap-model.onnx")
        manifest.update(schemaVersion=3, architecture=ARCHITECTURE,
                        modelId="koumori-generation-snap-contract-fixture-v3", modelVersion="generation-snap-fixture-v3",
                        snapModelFile="snap-model.onnx", snapModelSha256=file_hash(package / "snap-model.onnx"))
        decoder = json.loads((package / "decoder.json").read_text())
        decoder["profiles"]["default"]["snapEndThreshold"] = .25
        save_json(package / "decoder.json", decoder)
        manifest["decoderSha256"] = file_hash(package / "decoder.json")
        save_json(package / "manifest.json", manifest)
        frontend = json.loads((package / "frontend.json").read_text())
        reference = json.loads((stage / "context-reference.json").read_text())
        encoder = create_encoder_session(package / "encoder.onnx", threads=4)
        generation, snap = _session(package / "model.onnx", 3), _session(package / "snap-model.onnx", 3)
        changed = False
        for case in reference["cases"]:
            sample_rate, audio = wavfile.read(stage / case["pcmFile"])
            if sample_rate != 16000 or audio.dtype != np.float32:
                raise ValueError("Synthetic fixture PCM contract changed.")
            raw = extract_features(audio, frontend)
            normalized = normalize(raw, frontend)
            probabilities = np.empty((len(raw), 3, 3), dtype=np.float32)
            for chunk in case["chunks"]:
                begin = chunk["centerStartFrame"]
                mel = extract_log_mel(canonical_chunk(audio, begin)[None], encoder_frontend).cpu().numpy()
                context = select_context(encoder.run(["hidden"], {"mel": mel})[0])
                inputs = {"features": context_window(normalized, begin, frontend)[None], "context": context}
                first, second = generation.run(None, inputs)[0], snap.run(None, inputs)[0]
                if not np.array_equal(first[..., :2], second[..., :2]):
                    raise ValueError("Synthetic snap graph changed coverage/start outputs.")
                changed |= not np.array_equal(first[..., 2], second[..., 2])
                chunk["snapOutput"] = second.flatten().tolist()
                length = min(1024, len(raw) - begin)
                probabilities[begin:begin + length] = second[0, :length]
            profile = decoder["profiles"]["default"]
            case["boundaries"] = [
                {"timeSeconds": frame * .01, "kind": edge, "slot": slot,
                 "confidence": float(probabilities[frame, slot, channel])}
                for slot in range(3) for channel, edge in ((1, "start"), (2, "end"))
                for frame in peaks(probabilities[:, slot, channel], snap_threshold(profile, edge),
                                   profile["peakRadiusFrames"])]
        if not changed:
            raise ValueError("Synthetic fixture must exercise distinct snap probabilities.")
        reference["routing"] = {"segments": "model.onnx", "boundaries": "snap-model.onnx"}
        save_json(stage / "context-reference.json", reference)
        if output.exists() or output.is_symlink():
            raise ValueError("Generation/snap fixture output appeared while generating references.")
        stage.rename(output)
        return manifest
    finally:
        if stage.exists():
            shutil.rmtree(stage)
