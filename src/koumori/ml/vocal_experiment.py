"""Train only the vocal event detector. Reconstruct the frozen ranking control from its own snapshot."""

from __future__ import annotations

import json
from collections import Counter
from functools import partial

import numpy as np

from ..data.annotations import original_annotations
from . import boundary_rank_experiment as ranking
from .boundary_candidates import acoustic_evidence
from .boundary_evaluation import assess, choose, raw_features, score_saved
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
from .boundary_reachability import diagnose
from .domains import EVALUATION_PROTOCOL, known_intervals
from .export import file_hash
from .generation_workflow import _local
from .phrase_experiment import SEEDS, _check_snapshot, _feedback_paths
from .phrase_inputs import PhraseInputs, infer, reviewed_outputs
from .vocal_model import export_detector, fit_detector, score_frames
from .vocal_proposals import ARMS, PEAK_THRESHOLD, event_tables
from .vocal_samples import prepare_events

ALL_ARMS = ("A0", "R2", *ARMS)
POLICY = "directional-vocal-events-v2"


def _root(inputs):
    return _local(inputs.root, inputs.root / "artifacts/experiments" / (inputs.version + "-vocal"))


def _source(inputs, trial):
    folder, report, saved, _, _ = load_trial(inputs, ranking._root(inputs), trial)
    if (report.get("decoder_policy") != ranking.POLICY or report["threshold"] != THRESHOLD
            or report["primary_seed"] != SEEDS[0] or report["trials"][0]["seed"] != SEEDS[0]):
        raise ValueError("Incompatible ranking source.")
    payload = json.loads((folder / "listening.json").read_bytes()) if report["listening"] else None
    return folder, report, saved, payload


def parent_training(outputs, source):
    """Restore a pre-review parent only when its saved revision proves the labels were empty."""
    for row, values in outputs:
        expected = source["annotations"][row["id"]]
        if row["annotations"]["revision"] != expected:
            original = original_annotations(row)
            if original["revision"] != expected:
                raise ValueError("Frozen annotations unavailable. Rebuild the parent from the reviewed data.")
            row = {**row, "annotations": original}
        yield row, values


def _reconstruct(inputs, outputs, source, prior):
    _log("Reconstructing frozen ranker")
    previous = listening_sets(inputs, prior)["train"] if prior else {}
    examples = ((row, propose(values, raw_features(row), inputs.decoder, row["duration_seconds"]))
                for row, values in parent_training(outputs, source))
    data = prepare_preferences(examples, listening=previous)
    trial = source["trials"][0]
    if data.summary != source["training"]:
        raise ValueError("Ranking training evidence changed.")
    model, _ = fit_ranker(data, seed=SEEDS[0], epochs=trial["training"]["epochs"], device=inputs.device)
    network, raw, stats = export_ranker(model, data)
    if stats["sha256"] != trial["onnx"]["sha256"]:
        raise ValueError("Frozen ranker differs. Use its original training device and toolchain.")
    return network, raw


def _score(table, ranker):
    return select(table, rank_scores(ranker, table.features))


def _predict(inputs, values, duration, raw, ranker, detector, reference=None):
    evidence = acoustic_evidence(raw)
    control = propose(values, raw, inputs.decoder, duration, evidence=evidence)
    scores = score_frames(detector, raw, inputs.frontend)
    def proposals(events):
        return event_tables(values, raw, inputs.decoder, duration, events, evidence=evidence, control=control)

    tables = {"R2": control, **proposals(scores)}
    selected = {arm: _score(table, ranker) for arm, table in tables.items()}
    segments = {"A0": control.baseline, **{arm: r.segments for arm, r in selected.items()}}
    error = 0.
    if reference is not None:
        expected = score_frames(reference, raw, inputs.frontend)
        error = float(np.max(np.abs(expected - scores)))
        if not np.allclose(expected, scores, atol=1e-5, rtol=1e-5):
            raise ValueError("Vocal model ONNX validation parity failed.")
        for arm, table in proposals(expected).items():
            if _score(table, ranker).segments != segments[arm]:
                raise ValueError("ONNX changed the selected vocal intervals.")
    return segments, tables, scores, error


def _diagnose(row, tables, segments, refs):
    references = {"editorial": known_intervals(row, row["segments"]),
                  "listening": refs.get(row["id"], {}).get("phrases", []),
                  "acoustic": row.get("annotations", {}).get("acoustic", [])}
    return {arm: {k: dict(Counter(diagnose(table, gold, segments[arm], by_slot=k == "acoustic")))
                  for k, gold in references.items() if gold} for arm, table in tables.items()}


def _evaluate(inputs, pool, ranker, detector, control, reference=None, refs=None):
    predictions, diagnostic, worst = {}, {}, 0.
    for row, values in pool:
        segments, tables, _, error = _predict(inputs, values, row["duration_seconds"], raw_features(row),
                                              ranker, detector, reference)
        key = row["id"]
        if any(segments[arm] != control[key][arm] for arm in ("A0", "R2")):
            raise ValueError("Frozen ranking predictions changed.")
        predictions[key] = segments
        if refs is not None:
            diagnostic[key] = _diagnose(row, tables, segments, refs)
        worst = max(worst, error)
    return score_saved([r for r, _ in pool], predictions, ALL_ARMS), predictions, diagnostic, worst


def _comparisons(scores):
    result = {}
    for arm in scores:
        if arm in ("R2", "A0"):
            continue
        base, prior = (assess(scores[control], scores[arm]) for control in ("A0", "R2"))
        result[arm] = {**base, "eligible": base["eligible"] and prior["eligible"], "against_ranker": prior}
    return result


def _arms(scores, weak_only):
    return {key: {"comparison": comparison, "weak_only": weak_only, "parity": True}
            for key, comparison in _comparisons(scores).items()}


def _experiment(inputs, epochs, stage, replay, listening, *, trial, observer):
    check_sources(inputs.train, inputs.dev)
    folder, source, control, prior = _source(inputs, trial)
    digest = file_hash(folder / "report.json")
    paths = _feedback_paths(inputs.root, None, None)
    payload = _listening_input(inputs, listening)
    if payload is None:
        payload = prior
    sets = listening_sets(inputs, payload) if payload is not None else {"train": {}, "validation": {}}
    if payload is not None:
        listening_hash = _write(stage / "listening.json", payload)
    if set(sets["validation"]) - set(control):
        raise ValueError("Missing validation sources in historical replay.")
    revisions, blind = {}, {}

    def snapshot(records):
        for row, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[row["id"]] = row["annotations"]["revision"]
            yield row, values

    _log(f"Reading {len(inputs.train)} frozen training recordings")
    outputs = list(snapshot(inputs.train))
    data = prepare_events(outputs, inputs.frontend, sets["train"])
    _log(f"Vocal training evidence: {data.summary}")
    ranker, rank_raw = _reconstruct(inputs, outputs, source, prior)
    del outputs
    dev = list(snapshot(inputs.dev))
    trials, validation = [], {}
    weak_only = data.summary["weak_only"]
    for seed in SEEDS:
        _log(f"Training vocal detector, seed {seed}")
        model, stats = fit_detector(data, seed=seed, epochs=epochs, device=inputs.device)
        detector, raw, exported = export_detector(model, data)
        scores, validation[str(seed)], _, error = _evaluate(inputs, dev, ranker, detector, control, model)
        trials.append({"seed": seed, "training": stats, "onnx": exported, "validation_max_error": error,
                       "scores": scores, "arms": _arms(scores, weak_only)})
        if seed == SEEDS[0]:
            primary, weights = detector, raw
    selected = choose(trials, ARMS)
    _log("Validation selection complete. Replaying all arms with the fixed primary seed")
    cache = {row["id"]: (row, values) for row, values in dev}
    missing = [row for row in inputs.regression if row["id"] not in cache]
    if missing:
        cache.update({row["id"]: (row, values) for row, values in snapshot(missing)})
    history = [cache[row["id"]] for row in inputs.regression]
    scores, saved, diagnostics, _ = _evaluate(inputs, history, ranker, primary, control, refs=sets["validation"])
    comparisons = _comparisons(scores)

    def predict(row, values):
        return _predict(inputs, values, row["duration_seconds"], raw_features(row), ranker, primary)[0]

    feedback = feedback_for_predictions(inputs, paths, predict, ALL_ARMS)
    keep = _retained(selected, comparisons, feedback)
    if keep:
        (stage / "vocal.onnx").write_bytes(weights)
        (stage / "ranker.onnx").write_bytes(rank_raw)
    replay_hash = None
    if replay is not None:
        records = {}
        for key, duration, values, features in replay():
            if not isinstance(key, str) or not key or key in records:
                raise ValueError("Expected distinct vocal replay keys.")
            segments, tables, events, _ = _predict(inputs, values, duration, features, ranker, primary)
            records[key] = {"segments": segments, "candidates": {
                arm: {"count": len(t.options), "supported": int(t.supported.sum())} for arm, t in tables.items()}}
            if observer is not None:
                observer(key, segments, tables, events)
        if not records:
            raise ValueError("No vocal replay recordings.")
        replay_hash = _write(stage / "replay.json", records)
    _check_snapshot(inputs, revisions)
    if file_hash(folder / "report.json") != digest:
        raise ValueError("Frozen ranking source changed.")
    return {"schema_version": 1, "version": inputs.version, "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "primary_seed": SEEDS[0], "annotations": revisions,
            "rank_trial": folder.name, "rank_sha256": digest, "rank_onnx_sha256": source["trials"][0]["onnx"]["sha256"],
            "status": "validation_candidate" if keep else "parent_retained", "selected": selected,
            "installed": False, "independent_test_verified": False, "decoder_policy": POLICY,
            "weak_only": weak_only, "training": data.summary, "threshold": PEAK_THRESHOLD, "blind": blind,
            "trials": trials, "feedback": feedback, "regression": scores, "comparisons": comparisons,
            "reachability": diagnostics, "replay_sha256": replay_hash,
            "listening": _listening_summary(sets, saved, listening_hash) if payload is not None else None,
            "predictions_sha256": _write(stage / "predictions.json", saved),
            "validation_sha256": _write(stage / "validation.json", validation)}


def train_vocal(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None, observer=None):
    """Fit the detector using training sources only. A supplied trial pins the ranking experiment."""
    if observer is not None and replay is None:
        raise ValueError("An external observer requires a post-selection replay.")
    run = partial(_experiment, trial=trial, observer=observer)
    result = run_trial(inputs, _root(inputs), run, ARMS, epochs, replay, listening)
    path = _local(inputs.root, _root(inputs) / result["trial"] / "report.json")
    return {**result, "rank_trial": json.loads(path.read_bytes())["rank_trial"]}


def evaluate_vocal(inputs: PhraseInputs, *, trial=None):
    """Recompute all validation metrics and the final decision without loading or fitting any model."""
    directory, report, saved, diagnostics, _ = load_trial(inputs, _root(inputs), trial)
    folder, source, control, _ = _source(inputs, report["rank_trial"])
    path = _local(inputs.root, directory / "validation.json")
    protocols = {"directional-vocal-events-v1": ("V1", "V2"), POLICY: ARMS}
    learned = protocols.get(report["decoder_policy"])
    if (not learned or report["threshold"] != PEAK_THRESHOLD or report["installed"]
            or report["independent_test_verified"] or report["primary_seed"] != SEEDS[0]
            or tuple(t["seed"] for t in report["trials"]) != SEEDS
            or report["weak_only"] != report["training"]["weak_only"]
            or file_hash(folder / "report.json") != report["rank_sha256"]
            or source["trials"][0]["onnx"]["sha256"] != report["rank_onnx_sha256"]
            or file_hash(path) != report["validation_sha256"]):
        raise ValueError("Vocal trial configuration, ranking source or validation predictions changed.")
    validation = json.loads(path.read_bytes())
    for record in report["trials"]:
        outputs = validation[str(record["seed"])]
        dev = replay_records(inputs, inputs.dev, outputs, report)
        scores = score_saved(dev, outputs, ("A0", "R2", *learned))
        if (scores != record["scores"] or record["arms"] != _arms(scores, report["weak_only"])
                or record["training"]["seed"] != record["seed"]
                or record["training"]["weak_only"] != report["weak_only"]
                or any(row[a] != control[k][a] for k, row in outputs.items() for a in ("A0", "R2"))):
            raise ValueError("Vocal validation or control changed.")
    history = replay_records(inputs, inputs.regression, saved, report)
    scores = score_saved(history, saved, ("A0", "R2", *learned))
    _check_snapshot(inputs, report["annotations"])
    comparisons = _comparisons(scores)
    selected = choose(report["trials"], learned)
    keep = _retained(selected, comparisons, report["feedback"])
    status = "validation_candidate" if keep else "parent_retained"
    primary = validation[str(SEEDS[0])]
    if (scores != report["regression"] or comparisons != report["comparisons"] or selected != report["selected"]
            or report["status"] != status or any(saved[k] != primary[k] for k in saved.keys() & primary.keys())
            or any(row[a] != control[k][a] for k, row in saved.items() for a in ("A0", "R2"))):
        raise ValueError("Vocal selection or regression changed.")
    models = {"vocal.onnx": report["trials"][0]["onnx"]["sha256"], "ranker.onnx": report["rank_onnx_sha256"]}
    expected = models if keep else {}
    if {p.name: file_hash(_local(inputs.root, p)) for p in directory.glob("*.onnx")} != expected:
        raise ValueError("Vocal weights changed.")
    return {**_summary(report, directory, learned), **diagnostics, "rank_trial": folder.name, "recomputed": True}
