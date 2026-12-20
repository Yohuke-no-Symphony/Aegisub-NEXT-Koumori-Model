"""Evaluate acoustic corrections independently from subtitle layout and replayable diagnostics."""

from __future__ import annotations

import numpy as np

from .boundary_candidates import acoustic_evidence
from .boundary_decode import decode_boundaries
from .boundary_model import predict_boundaries
from .decoder import decode
from .domains import EVALUATION_PROTOCOL, known_intervals
from .phrase_experiment import SEEDS, THRESHOLD
from .phrase_metrics import _hits, _metrics, compare_scores, score_phrases
from .phrase_model import predict_phrases
from .phrase_review import reviewed_predictions

LEARNED = ("B1", "B2", "B3")
ARMS = ("A0", "A1", "B0", *LEARNED)
PRIOR_PROTOCOL = "contained-v1"


def inspect_ranges(record, predictions):
    """Count range-related errors without ever training on an unknown interval."""
    gold = known_intervals(record, record["segments"])
    revised, uncertain = reviewed_predictions(record, gold, predictions)
    original = known_intervals(record, predictions)
    return {"recording_id": record["id"], "raw": len(predictions),
            PRIOR_PROTOCOL: _metrics(gold, original),
            EVALUATION_PROTOCOL: _metrics(gold, revised, ranges=record["known_ranges"], uncertain=len(uncertain))}


def assess(baseline, candidate):
    """Acoustic improvement is necessary. A tie on editorial F1 is acceptable, a regression is not."""
    checks = compare_scores(baseline, candidate)
    failures = [row for row in checks["failures"] if row["metric"] != "strict_improvement"]

    def counts(scores):
        return [scores["acoustic_positive_only"]["matches_250ms"],
                *(sum(edge[f"matches_{ms}ms"] for edge in scores["acoustic_edges"].values())
                  for ms in (250, 100, 50))]

    gain = [b - a for a, b in zip(counts(baseline), counts(candidate), strict=True)]
    if not any(x > 0 for x in gain):
        failures.append({"scope": "acoustic", "metric": "strict_improvement"})
    return {"eligible": not failures, "failures": failures, "acoustic_gain": gain}


def passes(arm):
    return arm["parity"] and not arm["weak_only"] and arm["comparison"]["eligible"]


def choose(trials, learned=LEARNED):
    """Select on validation only by the weakest replicate, preferring the simpler branch on ties."""
    if tuple(t["seed"] for t in trials) != SEEDS:
        return None
    ranked = {}
    for arm in learned:
        rows = [t["arms"][arm] for t in trials]
        if all(passes(r) for r in rows):
            ranked[arm] = min(tuple(r["comparison"].get("acoustic_gain", ())) for r in rows)
    return max(ranked, key=ranked.get, default=None)


def compact(scores):
    return {key: {k: v for k, v in data.items() if k != "recordings"}
            for key, data in scores["editorial"].items()}


def _times(segments):
    return [(s["slot"], s["start"], s["end"]) for s in segments]


def raw_features(record):
    return np.load(record["features_path"], mmap_mode="r", allow_pickle=False)


def predict(inputs, values, duration, raw, models, *, reference=None):
    """Run selected arms on the same features. The predictor receives no labels or recording identity."""
    decoder = inputs.decoder
    predictions, changes, available, parity = {}, {}, {}, {}
    evidence = acoustic_evidence(raw) if "base" in models or "both" in models else None
    if "base" in models:
        predictions["A0"] = decode(values, decoder, duration)
        path = decode_boundaries(values, raw, decoder, duration, evidence=evidence)
        predictions["B0"], changes["B0"], available["B0"] = path.segments, path.changes, path.available
    if "phrase" in models:
        predictions["A1"], changes["A1"] = predict_phrases(
            models["phrase"], values, decoder, duration, threshold=THRESHOLD)
    for mode, name in (("end", "B1"), ("both", "B2")):
        if mode not in models:
            continue
        corrected = predict_boundaries(models[mode], raw, values, inputs.frontend)
        predictions[name] = decode(corrected, decoder, duration)
        if mode == "both":
            path = decode_boundaries(corrected, raw, decoder, duration, evidence=evidence)
            predictions["B3"], changes["B3"], available["B3"] = path.segments, path.changes, path.available
        if reference is None:
            continue
        expected = predict_boundaries(reference[mode], raw, values, inputs.frontend)
        error = float(np.max(np.abs(expected - corrected)))
        if error > 1e-5:
            raise ValueError("ONNX boundary predictions differ on validation.")
        for arm in (("B2", "B3") if mode == "both" else (name,)):
            spans = (decode_boundaries(expected, raw, decoder, duration, evidence=evidence).segments
                     if arm == "B3" else decode(expected, decoder, duration))
            parity[arm] = {"max_absolute_error": error, "same_intervals": _times(spans) == _times(predictions[arm])}
    return {"segments": predictions, "changes": changes, "available": available, "parity": parity}


def score_saved(records, saved, arms):
    if (len(saved) != len(records) or {r["id"] for r in records} != set(saved)
            or any(set(row) != set(arms) for row in saved.values())):
        raise ValueError("Frozen boundary recordings or experiment arms changed.")
    return {arm: score_phrases([(r, saved[r["id"]][arm]) for r in records]) for arm in arms}


def availability(record, prediction):
    """Optimistic, one-to-one diagnostic. Mutually exclusive alternatives may both be present."""
    editorial = known_intervals(record, record["segments"])
    acoustic = record.get("annotations", {}).get("acoustic", [])
    output = {}
    for arm, options in prediction["available"].items():
        actual = prediction["segments"][arm]
        unique = {(round(s["start"], 8), round(s["end"], 8), s["slot"]) for s in options + actual}
        expanded = [{"start": a, "end": b, "slot": slot} for a, b, slot in sorted(unique)]
        output[arm] = {"editorial": {"reference_count": len(editorial), "actual_250ms": _hits(editorial, actual),
                                      "upper_bound_250ms": _hits(editorial, expanded)}, "acoustic": None}
        if acoustic:
            output[arm]["acoustic"] = {"reference_count": len(acoustic), "actual_250ms": 0, "upper_bound_250ms": 0}
            for slot in {r["slot"] for r in acoustic}:
                target = [r for r in acoustic if r["slot"] == slot]
                for metric, candidates in (("actual_250ms", actual), ("upper_bound_250ms", expanded)):
                    output[arm]["acoustic"][metric] += _hits(target, [s for s in candidates if s["slot"] == slot])
    return output


def evaluate(inputs, outputs, models, *, reference=None, diagnostics=None):
    predictions, changes, parity = {}, {}, {}
    for record, values in outputs:
        key = record["id"]
        result = predict(inputs, values, record["duration_seconds"], raw_features(record), models, reference=reference)
        predictions[key] = result["segments"]
        changes[key] = result["changes"]
        if diagnostics is not None:
            diagnostics[key] = availability(record, result)
        for arm, check in result["parity"].items():
            stats = parity.setdefault(arm, {"max_absolute_error": 0., "same_intervals": True})
            stats["max_absolute_error"] = max(check["max_absolute_error"], stats["max_absolute_error"])
            stats["same_intervals"] &= check["same_intervals"]
    records = [r for r, _ in outputs]
    scores = score_saved(records, predictions, tuple(next(iter(predictions.values()))))
    return scores, predictions, changes, parity
