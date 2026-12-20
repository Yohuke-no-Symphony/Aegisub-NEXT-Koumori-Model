"""Compare a candidate encoder against the frozen CPU package on complete audio recordings."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .coreml_native_export import compiled_encoder_digest
from .data import read_audio
from .end_head_export import _session
from .evaluate import raw_snap_metrics, snap_metrics
from .export import file_hash
from .frontend import context_window, extract_features, normalize
from .generation_snap_parity import decode_generation_snap_range
from .generation_snap_validation import _package_snapshot
from .metrics import interval_metrics, point_match_count
from .speech_encoder import create_encoder_session
from .whisper_frontend import canonical_chunk, extract_log_mel, load_encoder_frontend, select_context


def _intervals(rows: list[dict]) -> list[dict]:
    return [{"start": row["startSample"] / 16000, "end": row["endSample"] / 16000} for row in rows]


def _keys(rows: list[dict], keys: tuple[str, ...]) -> list[tuple]:
    return [tuple(row[key] for key in keys) for row in rows]


def _compare_predictions(base: dict, variant: dict, labels: list[dict] | None) -> dict:
    baseline, candidate = _intervals(base["segments"]), _intervals(variant["segments"])
    edges = {}
    for kind, edge in ((0, "start"), (1, "end")):
        original = [row["sample"] / 16000 for row in base["boundaries"] if row["kind"] == kind]
        actual = [row["sample"] / 16000 for row in variant["boundaries"] if row["kind"] == kind]
        edges[edge] = {"cpuCount": len(original), "candidateCount": len(actual),
                       "matches10ms": point_match_count(original, actual, .01),
                       "matches50ms": point_match_count(original, actual, .05)}
    comparison = {
        "segmentCoordinatesIdentical": _keys(base["segments"], ("startSample", "endSample", "slot", "lane"))
        == _keys(variant["segments"], ("startSample", "endSample", "slot", "lane")),
        "boundaryCoordinatesIdentical": _keys(base["boundaries"], ("sample", "kind", "slot"))
        == _keys(variant["boundaries"], ("sample", "kind", "slot")),
        "pairedIntervals": interval_metrics(baseline, candidate),
        "pairedSnapEdges": edges,
    }
    if labels is not None:
        comparison["cpuLabelMetrics"] = interval_metrics(labels, baseline)
        comparison["candidateLabelMetrics"] = interval_metrics(labels, candidate)
    return comparison


def _candidate_session(path: Path, provider: str, cache: Path, profiling: bool) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.add_session_config_entry("optimization.enable_gelu_approximation", "0")
    options.add_session_config_entry("mlas.enable_gemm_fastmath_arm64_bfloat16", "0")
    if provider == "coreml":
        if "CoreMLExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("This ONNX Runtime does not provide CoreML.")
        cache.mkdir(parents=True, exist_ok=True)
        providers = [("CoreMLExecutionProvider", {"MLComputeUnits": "CPUAndNeuralEngine",
                                                   "ModelFormat": "MLProgram", "RequireStaticInputShapes": "1",
                                                   "ModelCacheDirectory": str(cache),
                                                   "ProfileComputePlan": "1" if profiling else "0"}),
                     "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    if profiling:
        options.enable_profiling = True
        cache.mkdir(parents=True, exist_ok=True)
        options.profile_file_prefix = str(cache / "variant")
        options.log_severity_level = 0
    return ort.InferenceSession(str(path), sess_options=options, providers=providers)


def _verify_variant_files(path: Path, identity: dict) -> None:
    if path.is_symlink():
        raise ValueError("Encoder variant must not be a symbolic link.")
    if identity.get("backend") == "coreml-native":
        digest, files = compiled_encoder_digest(path)
        if files != identity.get("files"):
            raise ValueError("Compiled encoder files do not match the variant manifest.")
    else:
        digest = file_hash(path)
    if digest != identity["encoderSha256"]:
        raise ValueError("Encoder variant checksum mismatch.")


def _native_compute_plan(path: Path, ct) -> dict:
    plan = ct.models.compute_plan.MLComputePlan.load_from_path(str(path), ct.ComputeUnit.CPU_AND_NE)
    operations = {}
    costs = {}
    for operation in plan.model_structure.program.functions["main"].block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        if usage is None:
            continue
        device = type(usage.preferred_compute_device).__name__
        operations[device] = operations.get(device, 0) + 1
        cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
        if cost is not None:
            costs[device] = costs.get(device, 0.0) + float(cost.weight)
    return {"preferredOperationCounts": operations, "estimatedCostWeights": costs}


def compare_encoder_variant(package: Path, variant: Path, audio_paths: list[Path], *, provider: str,
                            cache: Path, segments: Path | None = None, recordings: Path | None = None,
                            profiling: bool = False) -> dict:
    manifest, hashes = _package_snapshot(package, True)
    identity_path = variant / "variant.json"
    identity_bytes = identity_path.read_bytes()
    identity = json.loads(identity_bytes)
    if (identity.get("baseModelId") != manifest["modelId"]
            or identity.get("baseEncoderSha256") != manifest["encoderSha256"]):
        raise ValueError("Encoder variant does not correspond to this base model.")
    variant_name = identity["encoderFile"]
    model_path = variant / variant_name
    if Path(variant_name).name != variant_name:
        raise ValueError("Invalid encoder variant file name.")
    native = identity.get("backend") == "coreml-native"
    if native != (provider == "coreml-native"):
        raise ValueError("A compiled Core ML encoder requires the coreml-native provider.")
    _verify_variant_files(model_path, identity)
    if not audio_paths:
        raise ValueError("At least one complete audio recording is required.")
    labels_by_id = {}
    if segments is not None:
        with segments.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("label_quality") == "checked_gold":
                    labels_by_id.setdefault(row["recording_id"], []).append(row)
    recording_metadata = {}
    if recordings is not None:
        with recordings.open() as stream:
            for line in stream:
                row = json.loads(line)
                recording_metadata[row["id"]] = row

    torch.set_num_threads(4)
    started = time.perf_counter()
    baseline = create_encoder_session(package / manifest["encoderFile"], 4)
    cpu_init = time.perf_counter() - started
    input_name, output_name = manifest["encoderInputName"], manifest["encoderOutputName"]

    def run_baseline(mel):
        return baseline.run([output_name], {input_name: mel})[0]

    compute_plan = None
    if native:
        try:
            import coremltools as ct
        except ImportError as error:
            raise RuntimeError("Install optional coremltools==9.0 to validate a native Core ML encoder.") from error

        started = time.perf_counter()
        candidate = ct.models.CompiledMLModel(str(model_path.resolve()), compute_units=ct.ComputeUnit.CPU_AND_NE)
        candidate_init = time.perf_counter() - started

        def run_candidate(mel):
            return candidate.predict({input_name: mel})[output_name]

        actual_providers = ["CoreMLNative"]
        if profiling:
            compute_plan = _native_compute_plan(model_path.resolve(), ct)
    else:
        started = time.perf_counter()
        candidate = _candidate_session(model_path, provider, cache, profiling)
        candidate_init = time.perf_counter() - started
        expected = [([1, 80, 3000], "tensor(float)"), ([1, 1500, 768], "tensor(float)")]
        actual = [(info.shape, info.type) for info in (*candidate.get_inputs(), *candidate.get_outputs())]
        if actual != expected:
            raise ValueError("Variant did not preserve the runtime encoder tensors.")

        def run_candidate(mel):
            return candidate.run([output_name], {input_name: mel})[0]

        actual_providers = candidate.get_providers()
    print(f"Candidate session ready ({candidate_init:.3f}s): {actual_providers}", flush=True)
    heads = [_session(package / manifest[key], manifest["slots"]) for key in ("modelFile", "snapModelFile")]
    frontend = json.loads((package / manifest["frontendFile"]).read_text())
    decoder = json.loads((package / manifest["decoderFile"]).read_text())
    definition = load_encoder_frontend(package / manifest["encoderFrontendFile"])

    records = []
    for audio_path in audio_paths:
        audio_hash = file_hash(audio_path)
        known_recording = recording_metadata.get(audio_path.stem)
        if recordings is not None and (known_recording is None or known_recording.get("audio_sha256") != audio_hash):
            raise ValueError(f"Recording identity or hash differs from the index: {audio_path.stem}")
        audio = read_audio(audio_path)
        local = normalize(extract_features(audio, frontend), frontend)
        outputs = [[], []]
        timings = [[], []]
        maximum_context = 0.0
        maximum_probabilities = [0.0, 0.0]
        minimum_cosine = 1.0
        for begin in range(0, len(local), 1024):
            mel = extract_log_mel(canonical_chunk(audio, begin), definition).numpy()
            features = context_window(local, begin, frontend)[None]
            contexts = []
            for index, encode in enumerate((run_baseline, run_candidate)):
                started = time.perf_counter()
                hidden = encode(mel)
                timings[index].append(time.perf_counter() - started)
                if hidden.dtype != np.float32 or hidden.shape != (1, 1500, 768) or not np.isfinite(hidden).all():
                    raise ValueError("Encoder did not return a finite Float32 hidden tensor.")
                contexts.append(select_context(hidden))
            difference = np.abs(contexts[0] - contexts[1])
            maximum_context = max(maximum_context, float(difference.max()))
            left = contexts[0].astype(np.float64).ravel()
            right = contexts[1].astype(np.float64).ravel()
            denominator = np.linalg.norm(left) * np.linalg.norm(right)
            minimum_cosine = min(minimum_cosine, float(np.dot(left, right) / denominator) if denominator else 0.0)
            size = min(1024, len(local) - begin)
            for index, context in enumerate(contexts):
                pair = [head.run([manifest["outputName"]], {manifest["inputName"]: features,
                                                            manifest["contextInputName"]: context})[0][0, :size]
                        for head in heads]
                if not all(np.isfinite(value).all() for value in pair):
                    raise ValueError("Candidate contains non-finite head probabilities.")
                outputs[index].append(pair)
            for head in range(2):
                maximum_probabilities[head] = max(maximum_probabilities[head], float(np.max(
                    np.abs(outputs[0][-1][head] - outputs[1][-1][head]))))
        whole = [[np.concatenate([pair[head] for pair in chunks]) for head in range(2)] for chunks in outputs]
        predictions = [decode_generation_snap_range(*pair, decoder, len(audio), 0, len(audio)) for pair in whole]
        labels = labels_by_id.get(audio_path.stem)
        comparison = _compare_predictions(*predictions, labels)
        if labels is not None and known_recording is not None:
            ranges = known_recording["known_ranges"]
            for name, pair in zip(("cpu", "candidate"), whole, strict=True):
                comparison[name + "SnapQuality"] = snap_metrics(labels, pair[1], decoder, ranges)
                comparison[name + "RawSnapQuality"] = raw_snap_metrics(labels, pair[1], decoder, ranges)
        result = {
            "recordingId": audio_path.stem, "audioSha256": audio_hash, "seconds": len(audio) / 16000,
            "split": known_recording.get("split") if known_recording is not None else None,
            "encoderMaximumContextError": maximum_context, "encoderMinimumContextCosine": minimum_cosine,
            "maximumGenerationProbabilityError": maximum_probabilities[0], "maximumSnapProbabilityError": maximum_probabilities[1],
            "timing": {"chunks": len(timings[0]), "cpuMedianSeconds": float(np.median(timings[0])),
                       "candidateMedianSeconds": float(np.median(timings[1])), "cpuTotalSeconds": sum(timings[0]),
                       "candidateTotalSeconds": sum(timings[1])},
            "comparison": comparison,
        }
        records.append(result)
        print(f"Compared {audio_path.stem}: {result['seconds']:.2f}s, "
              f"CPU {result['timing']['cpuTotalSeconds']:.2f}s, candidate {result['timing']['candidateTotalSeconds']:.2f}s, "
              f"segment parity {result['comparison']['segmentCoordinatesIdentical']}", flush=True)

    if _package_snapshot(package, True)[1] != hashes or identity_path.read_bytes() != identity_bytes:
        raise ValueError("Encoder package changed during validation.")
    _verify_variant_files(model_path, identity)
    return {"schemaVersion": 1, "modelId": manifest["modelId"], "variant": identity,
            "provider": provider, "actualProviders": actual_providers,
            "cpuSessionSeconds": cpu_init, "candidateSessionSeconds": candidate_init,
            "profile": candidate.end_profiling() if profiling and not native else None,
            "coremlComputeUnits": "CPUAndNeuralEngine" if native else None, "computePlan": compute_plan,
            "recordings": records,
            "scope": "paired_numerical_and_audio_regression", "independentReleaseAcceptance": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--variant", type=Path, required=True)
    parser.add_argument("--audio", type=Path, action="append", required=True)
    parser.add_argument("--provider", choices=("cpu", "coreml", "coreml-native"), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--segments-index", type=Path)
    parser.add_argument("--recordings-index", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    report = compare_encoder_variant(args.package, args.variant, args.audio, provider=args.provider,
                                     cache=args.cache, segments=args.segments_index,
                                     recordings=args.recordings_index, profiling=args.profile)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
