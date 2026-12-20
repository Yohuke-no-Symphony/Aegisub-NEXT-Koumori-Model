"""Train only the pause decision. Both frozen parents and the detector must remain reproducible."""

from __future__ import annotations

import json
from collections import Counter
from functools import partial

import numpy as np

from . import vocal_experiment as vocal
from .boundary_evaluation import choose, raw_features, score_saved
from .boundary_experiment import (
    _listening_input,
    _listening_summary,
    _log,
    _retained,
    _summary,
    _write,
    feedback_for_predictions,
    load_trial,
    replay_records,
    run_trial,
)
from .boundary_listening import check_sources, listening_sets
from .boundary_ranking import LOG_ODDS, THRESHOLD, propose
from .boundary_reachability import diagnose_pauses
from .domains import EVALUATION_PROTOCOL, known_intervals
from .export import file_hash
from .generation_workflow import _local
from .pair_model import calibrate, export_classifier, fit_classifier, score_pairs
from .pair_pauses import apply_breaks, candidates, describe
from .pair_samples import prepare_pairs, training_evidence
from .phrase_experiment import SEEDS, _check_snapshot, _feedback_paths
from .phrase_inputs import PhraseInputs, infer, reviewed_outputs
from .vocal_model import export_detector, fit_detector, score_frames
from .vocal_proposals import PEAK_THRESHOLD
from .vocal_samples import prepare_events

ARMS = ("P1", "P2", "P3")
CONTROLS = ("A0", "R2")
ALL_ARMS = (*CONTROLS, *ARMS)
POLICY = "paired-pauses-v1"


def _root(inputs):
    return _local(inputs.root, inputs.root / "artifacts/experiments" / (inputs.version + "-pairs"))


def _source(inputs, trial):
    folder, source, control, _, _ = load_trial(inputs, vocal._root(inputs), trial)
    if (source.get("decoder_policy") != vocal.POLICY or source["threshold"] != PEAK_THRESHOLD
            or source["primary_seed"] != SEEDS[0] or source["trials"][0]["seed"] != SEEDS[0]):
        raise ValueError("Incompatible vocal experiment.")
    rank_dir, rank, _, prior = vocal._source(inputs, source["rank_trial"])
    if (file_hash(rank_dir / "report.json") != source["rank_sha256"]
            or source["rank_onnx_sha256"] != rank["trials"][0]["onnx"]["sha256"]):
        raise ValueError("Vocal ranking parent changed.")
    payload = json.loads((folder / "listening.json").read_bytes()) if source["listening"] else None
    return folder, source, control, payload, rank, prior


def _restore(inputs, outputs, source, payload, rank, prior):
    ranker, rank_raw = vocal._reconstruct(inputs, outputs, rank, prior)
    _log("Reconstructing frozen vocal detector")
    original = listening_sets(inputs, payload)["train"] if payload else {}
    data = prepare_events(vocal.parent_training(outputs, source), inputs.frontend, original)
    if data.summary != source["training"]:
        raise ValueError("Vocal detector training evidence changed.")
    trial = source["trials"][0]
    model, _ = fit_detector(data, seed=SEEDS[0], epochs=trial["training"]["epochs"], device=inputs.device)
    detector, raw, stats = export_detector(model, data)
    if stats["sha256"] != trial["onnx"]["sha256"]:
        raise ValueError("Cannot reproduce the frozen detector. Check the original device and toolchain.")
    return (ranker, detector), {"ranker.onnx": rank_raw, "vocal.onnx": raw}


def _prepare(inputs, frozen, values, raw, duration, control=None):
    ranker, detector = frozen
    table = propose(values, raw, inputs.decoder, duration)
    parents = {"A0": table.baseline, "R2": vocal._score(table, ranker).segments}
    if control is not None and any(parents[k] != control[k] for k in CONTROLS):
        raise ValueError("Frozen pause controls changed.")
    scores = score_frames(detector, raw, inputs.frontend)
    options = {k: candidates(values, raw, scores, spans) for k, spans in parents.items()}
    keys = sorted({(a, b) for pairs in options.values() for _, a, b in pairs})
    index = {key: i for i, key in enumerate(keys)}
    indices = {k: [index[a, b] for _, a, b in rows] for k, rows in options.items()}
    return values, parents, options, describe(raw, keys), indices


def _decisions(cutoff):
    return (("P1", "A0", LOG_ODDS), ("P2", "R2", LOG_ODDS), ("P3", "A0", cutoff))


def _predict(prepared, model, cutoff, reference=None):
    values, parents, options, features, indices = prepared
    logits = score_pairs(model, features)

    def decode(scores):
        selected = dict(parents)
        for arm, base, threshold in _decisions(cutoff):
            selected[arm] = parents[base] if threshold is None else apply_breaks(
                values, parents[base], options[base], scores[indices[base]], cutoff=threshold)
        return selected

    selected = decode(logits)
    error = 0.
    if reference is not None:
        expected = score_pairs(reference, features)
        error = float(np.abs(expected - logits).max(initial=0.))
        if not np.allclose(expected, logits, atol=1e-5, rtol=1e-5) or decode(expected) != selected:
            raise ValueError("ONNX pause decision changed.")
    traces = {k: [[*op, float(z)] for op, z in zip(options[k], logits[indices[k]], strict=True)] for k in CONTROLS}
    return selected, traces, error


def _evaluate(pool, model, cutoff, reference=None):
    predictions, traces, worst = {}, {}, 0.
    for row, prepared in pool:
        selected, options, error = _predict(prepared, model, cutoff, reference)
        predictions[row["id"]] = selected
        traces[row["id"]] = options
        worst = max(worst, error)
    return score_saved([r for r, _ in pool], predictions, ALL_ARMS), predictions, traces, worst


def _diagnose(records, saved, traces, cutoff, listening):
    totals = {arm: {} for arm in ARMS}
    for row in records:
        key = row["id"]
        refs = {"editorial": known_intervals(row, row["segments"]),
                "listening": listening.get(key, {}).get("phrases", []),
                "acoustic": row.get("annotations", {}).get("acoustic", [])}
        for arm, base, threshold in _decisions(cutoff):
            for name, gold in refs.items():
                if gold:
                    reasons = diagnose_pauses(saved[key][base], traces[key][base], threshold, gold,
                                              saved[key][arm], by_slot=name == "acoustic")
                    totals[arm].setdefault(name, Counter()).update(reasons)
    return totals


def _experiment(inputs, epochs, stage, replay, listening, *, trial):
    check_sources(inputs.train, inputs.dev)
    folder, source, control, original, rank, prior = _source(inputs, trial)
    digest = file_hash(folder / "report.json")
    paths = _feedback_paths(inputs.root, None, None)
    payload = _listening_input(inputs, listening)
    if payload is None:
        payload = original
    sets = listening_sets(inputs, payload) if payload is not None else None
    evidence = training_evidence(payload["windows"]) if sets else {}
    listening_hash = _write(stage / "listening.json", payload) if sets else None
    revisions, blind = {}, {}

    def snapshot(records):
        for row, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[row["id"]] = row["annotations"]["revision"]
            yield row, values

    _log(f"Reading {len(inputs.train)} frozen training recordings")
    outputs = list(snapshot(inputs.train))
    data = prepare_pairs(outputs, inputs.frontend, evidence)
    frozen, weights = _restore(inputs, outputs, source, original, rank, prior)
    del outputs
    _log(f"Pause training evidence: {data.summary}")
    weak_only = data.summary["weak_only"]

    def prepare(records):
        for row, values in snapshot(records):
            view = _prepare(inputs, frozen, values, raw_features(row), row["duration_seconds"], control[row["id"]])
            yield row, view

    dev = list(prepare(inputs.dev))
    validation, trials = {}, []
    for seed in SEEDS:
        _log(f"Training pause classifier, seed {seed}")
        calibration = calibrate(data, seed=seed, epochs=epochs, device=inputs.device)
        model, stats = fit_classifier(data, seed=seed, epochs=epochs, device=inputs.device)
        network, raw, exported = export_classifier(model, data)
        scores, outputs, _, error = _evaluate(dev, network, calibration["cutoff"], model)
        validation[str(seed)] = {"predictions": outputs, "calibration": calibration}
        trials.append({"seed": seed, "training": stats, "onnx": exported, "calibration": calibration,
                       "validation_max_error": error, "scores": scores, "arms": vocal._arms(scores, weak_only)})
        if seed == SEEDS[0]:
            primary, cutoff = network, calibration["cutoff"]
            weights["pause.onnx"] = raw
    selected = choose(trials, ARMS)
    _log("Validation selection complete. Replaying all arms with the fixed primary seed")
    cache = {r["id"]: (r, view) for r, view in dev}
    missing = [r for r in inputs.regression if r["id"] not in cache]
    if missing:
        cache.update({r["id"]: (r, view) for r, view in prepare(missing)})
    history = [cache[r["id"]] for r in inputs.regression]
    scores, saved, traces, _ = _evaluate(history, primary, cutoff)
    reachability = _diagnose((row for row, _ in history), saved, traces, cutoff, sets["validation"] if sets else {})
    comparisons = vocal._comparisons(scores)

    def predict(row, values):
        view = _prepare(inputs, frozen, values, raw_features(row), row["duration_seconds"])
        return _predict(view, primary, cutoff)[0]

    feedback = feedback_for_predictions(inputs, paths, predict, ALL_ARMS)
    keep = _retained(selected, comparisons, feedback)
    if keep:
        for name, blob in weights.items():
            (stage / name).write_bytes(blob)
    replay_hash = None
    if replay is not None:
        extra = {}
        for key, duration, values, raw in replay():
            if not isinstance(key, str) or not key or key in extra:
                raise ValueError("Expected distinct pause replay keys.")
            view = _prepare(inputs, frozen, values, raw, duration)
            predictions, options, _ = _predict(view, primary, cutoff)
            extra[key] = {"segments": predictions, "candidates": options}
        if not extra:
            raise ValueError("No pause replay recordings.")
        replay_hash = _write(stage / "replay.json", extra)
    _check_snapshot(inputs, revisions)
    if file_hash(folder / "report.json") != digest:
        raise ValueError("Frozen vocal source changed.")
    return {"schema_version": 1, "version": inputs.version, "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "primary_seed": SEEDS[0], "annotations": revisions,
            "vocal_trial": folder.name, "vocal_sha256": digest, "rank_trial": source["rank_trial"],
            "rank_onnx_sha256": source["rank_onnx_sha256"], "vocal_onnx_sha256": source["trials"][0]["onnx"]["sha256"],
            "status": "validation_candidate" if keep else "parent_retained", "selected": selected,
            "installed": False, "independent_test_verified": False, "decoder_policy": POLICY,
            "threshold": THRESHOLD, "training": data.summary, "weak_only": weak_only, "blind": blind,
            "trials": trials, "feedback": feedback, "regression": scores, "comparisons": comparisons,
            "reachability": reachability, "replay_sha256": replay_hash,
            "traces_sha256": _write(stage / "candidates.json", traces),
            "listening": _listening_summary(sets, saved, listening_hash) if sets else None,
            "predictions_sha256": _write(stage / "predictions.json", saved),
            "validation_sha256": _write(stage / "validation.json", validation)}


def train_pairs(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """The input trial identifies a completed vocal experiment. No production model is installed."""
    result = run_trial(inputs, _root(inputs), partial(_experiment, trial=trial), ARMS, epochs, replay, listening)
    report = json.loads((_root(inputs) / result["trial"] / "report.json").read_bytes())
    return {**result, "vocal_trial": report["vocal_trial"]}


def evaluate_pairs(inputs: PhraseInputs, *, trial=None):
    """Verify all control intervals, decision thresholds and seed scores from a completed pause trial."""
    directory, report, saved, diagnostics, listening = load_trial(inputs, _root(inputs), trial)
    folder, source, control, _, _, _ = _source(inputs, report["vocal_trial"])
    path = _local(inputs.root, directory / "validation.json")
    if (report.get("decoder_policy") != POLICY or report["threshold"] != THRESHOLD
            or report["installed"] or report["independent_test_verified"] or report["primary_seed"] != SEEDS[0]
            or tuple(t["seed"] for t in report["trials"]) != SEEDS
            or report["weak_only"] != report["training"]["weak_only"]
            or file_hash(folder / "report.json") != report["vocal_sha256"]
            or report["rank_trial"] != source["rank_trial"] or report["rank_onnx_sha256"] != source["rank_onnx_sha256"]
            or report["vocal_onnx_sha256"] != source["trials"][0]["onnx"]["sha256"]
            or file_hash(_local(inputs.root, directory / "candidates.json")) != report["traces_sha256"]
            or file_hash(path) != report["validation_sha256"]):
        raise ValueError("Pause trial configuration, parent or predictions changed.")
    validation = json.loads(path.read_bytes())

    def recompute(rows, predictions):
        if any(row[k] != control[key][k] for key, row in predictions.items() for k in CONTROLS):
            raise ValueError("Frozen pause controls changed.")
        reviewed = replay_records(inputs, rows, predictions, report)
        return score_saved(reviewed, predictions, ALL_ARMS), reviewed

    for record in report["trials"]:
        data = validation[str(record["seed"])]
        scores, _ = recompute(inputs.dev, data["predictions"])
        if (scores != record["scores"] or record["arms"] != vocal._arms(scores, report["weak_only"])
                or data["calibration"] != record["calibration"] or record["training"]["seed"] != record["seed"]
                or record["training"]["weak_only"] != report["weak_only"]):
            raise ValueError("Pause validation or calibration changed.")
    scores, rows = recompute(inputs.regression, saved)
    traces = json.loads((directory / "candidates.json").read_bytes())
    cutoff = report["trials"][0]["calibration"]["cutoff"]
    reachability = _diagnose(rows, saved, traces, cutoff, listening)
    if "reachability" in report and reachability != report["reachability"]:
        raise ValueError("Pause diagnostics changed.")
    _check_snapshot(inputs, report["annotations"])
    comparisons = vocal._comparisons(scores)
    selected = choose(report["trials"], ARMS)
    keep = _retained(selected, comparisons, report["feedback"])
    primary = validation[str(SEEDS[0])]["predictions"]
    if (scores != report["regression"] or comparisons != report["comparisons"] or selected != report["selected"]
            or report["status"] != ("validation_candidate" if keep else "parent_retained")
            or any(saved[k] != primary[k] for k in saved.keys() & primary.keys())):
        raise ValueError("Pause regression or selection changed.")
    models = {"ranker.onnx": report["rank_onnx_sha256"], "vocal.onnx": report["vocal_onnx_sha256"],
              "pause.onnx": report["trials"][0]["onnx"]["sha256"]}
    expected = models if keep else {}
    if {p.name: file_hash(_local(inputs.root, p)) for p in directory.glob("*.onnx")} != expected:
        raise ValueError("Pause weights changed.")
    return {**_summary(report, directory, ARMS), **diagnostics, "reachability": reachability,
            "vocal_trial": folder.name, "recomputed": True}
