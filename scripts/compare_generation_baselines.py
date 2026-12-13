"""Reproduce generation quality from exported CPU ONNX heads and audited validation caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean

import numpy as np
import onnxruntime as ort

from koumori.ml.context_features import validate_context_cache
from koumori.ml.contextual_calibration import _predict_ort
from koumori.ml.contextual_training import load_contextual_corpus
from koumori.ml.export import file_hash
from koumori.ml.frontend import context_window, normalize
from koumori.ml.generation_comparison import _Generator
from koumori.ml.generation_inputs import check_cache, verified_frontend
from koumori.ml.prediction_outputs import validate_prediction_outputs
from koumori.ml.refinement_calibration import generation_report
from koumori.ml.split_audit import load_split_audit


def _predict(model: _Generator, record: dict) -> np.ndarray:
    if record["split"] != "validation":
        raise ValueError("Baseline verification can only read validation features.")
    if model.encoder_key is not None:
        return _predict_ort(model.head, record, model.frontend, model.slots)
    raw = np.load(record["features_path"], mmap_mode="r", allow_pickle=False)
    result = np.empty((len(raw), model.slots, 3), dtype=np.float32)
    for begin in range(0, len(raw), 1024):
        left, right = max(0, begin - 512), min(len(raw), begin + 1536)
        features = context_window(normalize(raw[left:right], model.frontend), begin - left, model.frontend)
        core = model.head.run(["probabilities"], {"features": features[None]})[0][0]
        result[begin:begin + 1024] = core[:len(raw) - begin]
    return result


def _summary(rows: list[dict]) -> dict:
    results = [{"recording_id": row["recording_id"], **{key: row["metrics"][key] for key in
                ("reference_count", "predicted_count", "matches_50ms", "f1_50ms", "mean_iou")}} for row in rows]
    return {"recordings": results, "macro_f1_50ms": mean(r["f1_50ms"] for r in results),
            "mean_iou": mean(r["mean_iou"] for r in results)}


def _view(report: dict, ids: list[str]) -> dict:
    rows = [r for r in report["recordings"] if r["recording_id"] in ids]
    domains = [r for r in report["domain_recordings"] if r["recording_id"] in ids]
    if {r["recording_id"] for r in rows} != set(ids):
        raise ValueError("Requested audit view is not covered by the frozen validation outputs.")
    return {**_summary(rows), "domains": {d: _summary([row for row in domains if row["domain"] == d])
                                          for d in sorted({row["domain"] for row in domains})}}


def compare(previous: Path, prepared: Path, audit: Path, context_root: Path, packages: list[Path]) -> dict:
    pools = load_split_audit(previous, prepared, audit)
    _, cached, frontend, identity = load_contextual_corpus(prepared, context_root)
    records = sorted((r for r in cached if r["split"] == "validation"), key=lambda r: r["id"])
    if [r["id"] for r in records] != pools["regression"] or not records:
        raise ValueError("Expected the complete audited validation subset.")
    inputs = {}
    for record in records:
        metadata = validate_context_cache(Path(record["context_features_path"]), record["context_cache_key"],
                                          record["context_identity"])
        if metadata["sha256"] != record["context_features_sha256"]:
            raise ValueError("Validation cache differs from context corpus.")
        inputs[record["id"]] = {"raw_sha256": check_cache(record), "context_sha256": metadata["sha256"]}
    results = []
    for package in packages:
        model = _Generator(package, None)
        verified_frontend(model.frontend, frontend)
        if model.encoder_key and model.encoder_key != (identity["encoder_sha256"], identity["encoder_frontend_sha256"]):
            raise ValueError("Cached context belongs to a different encoder.")
        outputs = [(r, _predict(model, r)) for r in records]
        validate_prediction_outputs(outputs, "validation")
        report = generation_report(outputs, model.decoder)
        views = {name: _view(report, pools[name])
                 for name in ("validation", "regression_previously_trained", "regression") if pools[name]}
        results.append({**model.info, "views": views,
                        "probabilities_sha256": {r["id"]: hashlib.sha256(values).hexdigest() for r, values in outputs}})
        print(json.dumps({"model": model.info["model_id"],
                          "f1_50ms": {name: v["macro_f1_50ms"] for name, v in views.items()}}), flush=True)
    return {"schema_version": 1, "purpose": "historical_generation_regression", "independent_test_verified": False,
            "execution_provider": "CPUExecutionProvider", "onnxruntime": ort.__version__, "profile": "default",
            "split_audit_sha256": file_hash(audit), "context": identity, "inputs": inputs, "models": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "prepared", "audit", "context-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--package", type=Path, required=True, action="append")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve())
                              for path in (args.previous, args.prepared, args.context_root, *args.package)):
        raise ValueError("Use a new report file outside model and data directories.")
    result = compare(args.previous, args.prepared, args.audit, args.context_root, args.package)
    result["invocation"] = [sys.executable, *sys.argv]
    result["script_sha256"] = file_hash(Path(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
