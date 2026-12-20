"""Source-isolated candidate ranking. Validation decisions precede any historical or external replay."""

from __future__ import annotations

import json

import numpy as np

from .boundary_candidates import acoustic_evidence
from .boundary_decode import decode_boundaries
from .boundary_evaluation import assess, availability, choose, raw_features, score_saved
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
from .boundary_preferences import prepare_preferences
from .boundary_ranker import export_ranker, fit_ranker, rank_scores
from .boundary_ranking import THRESHOLD, propose, select
from .boundary_reachability import explain_regression
from .boundary_stability import stability_report
from .domains import EVALUATION_PROTOCOL
from .export import file_hash
from .generation_workflow import _local
from .phrase_experiment import SEEDS, _check_snapshot, _feedback_paths
from .phrase_inputs import PhraseInputs, infer, reviewed_outputs

RANKED = ("R1", "R2")
ARMS = ("A0", "B0", *RANKED)
POLICY = "pairwise-phrase-ranking-v1"


def _root(inputs):
    return _local(inputs.root, inputs.root / "artifacts/experiments" / (inputs.version + "-ranking"))


def _controls(inputs, values, duration, raw):
    evidence = acoustic_evidence(raw)
    table = propose(values, raw, inputs.decoder, duration, evidence=evidence)
    base = decode_boundaries(values, raw, inputs.decoder, duration, evidence=evidence)
    return table, base


def _predict(table, base, network, reference=None):
    scores = rank_scores(network, table.features)
    parity = {}
    if reference is not None:
        expected = rank_scores(reference, table.features)
        if not np.allclose(expected, scores, atol=1e-5, rtol=1e-5):
            raise ValueError("ONNX ranking scores differ on validation.")
        parity["max_absolute_error"] = float(np.abs(expected - scores).max(initial=0.))
    segments = {"A0": table.baseline, "B0": base.segments}
    changes, options = {"B0": base.changes}, {"B0": base.available}
    for arm in RANKED:
        result = select(table, scores, expanded=arm == "R2")
        if reference is not None:
            checked = select(table, expected, expanded=arm == "R2")
            if checked.segments != result.segments:
                raise ValueError("ONNX ranker changed the selected validation intervals.")
        segments[arm], changes[arm], options[arm] = result.segments, result.changes, result.available
    extra = sum(op.extra for op in table.options)
    counts = {"original": len(scores) - extra, "additional": extra, "supported": int(table.supported.sum())}
    return {"segments": segments, "changes": changes, "available": options, "parity": parity, "counts": counts}


def _evaluate(pool, network, reference=None):
    predictions, changes, diagnostics = {}, {}, {}
    error = 0.
    for row, table, base in pool:
        result = _predict(table, base, network, reference)
        key = row["id"]
        predictions[key], changes[key] = result["segments"], result["changes"]
        diagnostics[key] = {"counts": result["counts"], **availability(row, result)}
        error = max(error, result["parity"].get("max_absolute_error", 0.))
    scores = score_saved([r for r, *_ in pool], predictions, ARMS)
    return scores, predictions, changes, diagnostics, error


def _comparisons(scores):
    return {arm: assess(scores["A0"], scores[arm]) for arm in RANKED}


def _arms(scores, weak_only):
    return {key: {"comparison": comparison, "weak_only": weak_only, "parity": True}
            for key, comparison in _comparisons(scores).items()}


def _experiment(inputs, epochs, stage, replay, listening):
    check_sources(inputs.train, inputs.dev)
    paths = _feedback_paths(inputs.root, None, None)
    payload = _listening_input(inputs, listening)
    sets = listening_sets(inputs, payload) if payload is not None else None
    if sets:
        if set(sets["validation"]) - {r["id"] for r in inputs.regression}:
            raise ValueError("Missing validation sources in ranking regression.")
        digest = _write(stage / "listening.json", payload)
    revisions, blind = {}, {}

    def snapshot(records):
        for row, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[row["id"]] = row["annotations"]["revision"]
            yield row, values

    def training():
        for row, values in snapshot(inputs.train):
            yield row, propose(values, raw_features(row), inputs.decoder, row["duration_seconds"])

    def tables(records):
        for row, values in snapshot(records):
            yield row, *_controls(inputs, values, row["duration_seconds"], raw_features(row))

    _log(f"Reading {len(inputs.train)} frozen training recordings")
    data = prepare_preferences(training(), listening=sets and sets["train"])
    _log(f"Ranking evidence: {data.summary}")
    weak_only = data.summary["weak_only"]
    trials, validation = [], {}
    dev = list(tables(inputs.dev))
    for seed in SEEDS:
        _log(f"Training phrase ranker, seed {seed}")
        model, training_stats = fit_ranker(data, seed=seed, epochs=epochs, device=inputs.device)
        network, raw, exported = export_ranker(model, data)
        scores, validation[str(seed)], _, _, error = _evaluate(dev, network, model)
        trials.append({"seed": seed, "training": training_stats, "onnx": exported,
                       "validation_max_error": error, "scores": scores, "arms": _arms(scores, weak_only)})
        if seed == SEEDS[0]:
            primary, weights = network, raw
    selected = choose(trials, RANKED)
    _log("Validation selection complete. Replaying all arms with the fixed primary seed")
    cache = {item[0]["id"]: item for item in dev}
    missing = [row for row in inputs.regression if row["id"] not in cache]
    if missing:
        cache.update({item[0]["id"]: item for item in tables(missing)})
    history = [cache[row["id"]] for row in inputs.regression]
    scores, saved, changes, diagnostic, _ = _evaluate(history, primary)
    explain_regression(history, saved, diagnostic, sets["validation"] if sets else {}, RANKED)
    comparisons = _comparisons(scores)

    def predict(values, duration, raw):
        return _predict(*_controls(inputs, values, duration, raw), primary)

    feedback = feedback_for_predictions(
        inputs, paths, lambda row, values: predict(values, row["duration_seconds"], raw_features(row))["segments"],
        ARMS)
    keep = _retained(selected, comparisons, feedback)
    if keep:
        (stage / "ranker.onnx").write_bytes(weights)
    replay_hash = None
    if replay is not None:
        records = {}
        for key, duration, values, raw in replay():
            if not isinstance(key, str) or not key or key in records:
                raise ValueError("Ranking replay requires unique recording keys.")
            records[key] = predict(values, duration, raw)
        if not records:
            raise ValueError("No recordings supplied for ranking replay.")
        replay_hash = _write(stage / "replay.json", records)
    _check_snapshot(inputs, revisions)
    return {"schema_version": 1, "version": inputs.version, "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "primary_seed": SEEDS[0], "annotations": revisions,
            "status": "validation_candidate" if keep else "parent_retained", "selected": selected,
            "installed": False, "independent_test_verified": False, "decoder_policy": POLICY,
            "weak_only": weak_only, "training": data.summary, "threshold": THRESHOLD, "blind": blind,
            "trials": trials, "feedback": feedback, "regression": scores, "comparisons": comparisons,
            "availability": diagnostic, "changes": changes, "replay_sha256": replay_hash,
            "listening": _listening_summary(sets, saved, digest) if sets else None,
            "predictions_sha256": _write(stage / "predictions.json", saved),
            "validation_sha256": _write(stage / "validation.json", validation)}


def train_ranking(inputs: PhraseInputs, *, epochs=12, replay=None, listening=None):
    """Fit the same scoring function for original and augmented alternatives, then freeze all predictions."""
    return run_trial(inputs, _root(inputs), _experiment, RANKED, epochs, replay, listening)


def evaluate_ranking(inputs: PhraseInputs, *, trial=None):
    """Recompute every seed's validation and the primary seed's historical results without any model."""
    directory, report, saved, diagnostics, references = load_trial(inputs, _root(inputs), trial)
    path = _local(inputs.root, directory / "validation.json")
    if (report["decoder_policy"] != POLICY or report["threshold"] != THRESHOLD or report["installed"]
            or report["independent_test_verified"] or report["primary_seed"] != SEEDS[0]
            or tuple(t["seed"] for t in report["trials"]) != SEEDS
            or report["weak_only"] != report["training"]["weak_only"]
            or file_hash(path) != report["validation_sha256"]):
        raise ValueError("Ranking trial configuration or validation predictions changed.")
    validation = json.loads(path.read_bytes())
    for record in report["trials"]:
        outputs = validation[str(record["seed"])]
        dev = replay_records(inputs, inputs.dev, outputs, report)
        scores = score_saved(dev, outputs, ARMS)
        if (scores != record["scores"] or record["arms"] != _arms(scores, report["weak_only"])
                or record["training"]["seed"] != record["seed"]
                or record["training"]["weak_only"] != report["weak_only"]):
            raise ValueError("Ranking seed evidence changed.")
    primary = validation[str(SEEDS[0])]
    history = replay_records(inputs, inputs.regression, saved, report)
    scores = score_saved(history, saved, ARMS)
    _check_snapshot(inputs, report["annotations"])
    comparisons = _comparisons(scores)
    selected = choose(report["trials"], RANKED)
    keep = _retained(selected, comparisons, report["feedback"])
    status = "validation_candidate" if keep else "parent_retained"
    if (scores != report["regression"] or comparisons != report["comparisons"] or selected != report["selected"]
            or report["status"] != status or any(saved[k] != primary[k] for k in saved.keys() & primary.keys())):
        raise ValueError("Ranking selection or regression changed.")
    weights = _local(inputs.root, directory / "ranker.onnx")
    expected = {weights} if keep else set()
    if (set(directory.glob("*.onnx")) != expected
            or keep and file_hash(weights) != report["trials"][0]["onnx"]["sha256"]):
        raise ValueError("Ranking weights changed.")
    diagnostics["stability"] = stability_report(dev, validation, RANKED, references)
    return {**_summary(report, directory, RANKED), **diagnostics, "recomputed": True}
