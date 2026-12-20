"""Shared frozen-control training and replay for local edits to a deployed segmentation."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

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
from .domains import EVALUATION_PROTOCOL
from .export import file_hash
from .generation_workflow import _local
from .phrase_experiment import SEEDS, _check_snapshot, _feedback_paths
from .phrase_inputs import PhraseInputs, infer, reviewed_outputs


@dataclass(frozen=True)
class Transition:
    name: str
    parent: str
    policy: str
    arms: tuple[str, ...]
    options: dict
    source: Callable
    prepare: Callable
    fit: Callable
    export: Callable
    predict: Callable
    changes: Callable
    verify: Callable | None = None
    diagnostic: Callable | None = None
    score: Callable = score_saved
    display: Callable | None = None
    verify_trace: Callable | None = None

    def root(self, inputs):
        return _local(inputs.root, inputs.root / "artifacts/experiments" / f"{inputs.version}-{self.name}s")


def _blocked(payload):
    windows = payload["windows"] if payload else []
    return {(r["recording_id"], r["origin"], r["duration"]) for r in windows
            if r.get("reason") == "possible_shared_audio" and r.get("exclude_training")}


def _comparisons(scores):
    return {k: assess(scores["A0"], scores[k]) for k in scores if k != "A0"}


def _arms(scores, weak_only):
    return {k: {"comparison": c, "weak_only": weak_only, "parity": True} for k, c in _comparisons(scores).items()}


def _evaluate(spec, inputs, pool, model, control, reference=None):
    saved, traces, worst = {}, {}, 0.
    for row, values in pool:
        key = row["id"]
        saved[key], traces[key], error = spec.predict(
            inputs, model, values, raw_features(row), row["duration_seconds"], reference)
        if saved[key]["A0"] != control[key]["A0"]:
            raise ValueError("Frozen transition control changed.")
        if spec.verify_trace is not None:
            spec.verify_trace(saved[key], traces[key])
        worst = max(worst, error)
    return spec.score([r for r, _ in pool], saved, ("A0", *spec.arms)), saved, traces, worst


def _experiment(inputs, epochs, stage, replay, listening, *, trial, spec):
    check_sources(inputs.train, inputs.dev)
    folder, control, original = spec.source(inputs, trial)
    digest = file_hash(folder / "report.json")
    paths = _feedback_paths(inputs.root, None, None)
    payload = _listening_input(inputs, listening)
    if payload is None:
        payload = original
    sets = listening_sets(inputs, payload) if payload is not None else None
    if _blocked(original) - _blocked(payload):
        raise ValueError("Cannot remove shared audio exclusions from the parent.")
    windows = payload["windows"] if sets else []
    listening_hash = _write(stage / "listening.json", payload) if sets else None
    revisions, blind = {}, {}

    def snapshot(records):
        for row, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[row["id"]] = row["annotations"]["revision"]
            yield row, values

    _log(f"Reading {len(inputs.train)} frozen training recordings")
    data = spec.prepare(snapshot(inputs.train), inputs.frontend, inputs.decoder, windows)
    _log(f"{spec.name} evidence: {data.summary}")
    weak_only = data.summary["weak_only"]
    dev = list(snapshot(inputs.dev))
    validation, trials = {}, []
    for seed in SEEDS:
        _log(f"Training {spec.name} model, seed {seed}")
        model, stats = spec.fit(data, seed=seed, epochs=epochs, device=inputs.device)
        network, raw, exported = spec.export(model, data)
        scores, validation[str(seed)], _, error = _evaluate(spec, inputs, dev, network, control, model)
        trials.append({"seed": seed, "training": stats, "onnx": exported, "validation_max_error": error,
                       "scores": scores, "arms": _arms(scores, weak_only)})
        if seed == SEEDS[0]:
            primary, weights = network, raw
    selected = choose(trials, spec.arms)
    _log("Validation selection complete. Replaying all arms with the fixed primary seed")
    cache = {r["id"]: (r, values) for r, values in dev}
    missing = [r for r in inputs.regression if r["id"] not in cache]
    if missing:
        cache.update({r["id"]: (r, values) for r, values in snapshot(missing)})
    history = [cache[r["id"]] for r in inputs.regression]
    scores, saved, traces, _ = _evaluate(spec, inputs, history, primary, control)
    comparisons = _comparisons(scores)

    def predict(row, values):
        spans = spec.predict(inputs, primary, values, raw_features(row), row["duration_seconds"])[0]
        return spec.display(spans) if spec.display is not None else spans

    feedback = feedback_for_predictions(inputs, paths, predict, ("A0", *spec.arms))
    keep = _retained(selected, comparisons, feedback)
    if keep:
        (stage / f"{spec.name}.onnx").write_bytes(weights)
    replay_hash = None
    if replay is not None:
        extra = {}
        for key, duration, values, raw in replay():
            if not isinstance(key, str) or not key or key in extra:
                raise ValueError("Expected distinct transition replay keys.")
            segments, trace, _ = spec.predict(inputs, primary, values, raw, duration)
            if spec.verify_trace is not None:
                spec.verify_trace(segments, trace)
            extra[key] = {"segments": segments, "candidates": trace}
        if not extra:
            raise ValueError("No transition replay recordings.")
        replay_hash = _write(stage / "replay.json", extra)
    _check_snapshot(inputs, revisions)
    if file_hash(folder / "report.json") != digest:
        raise ValueError("Parent report changed.")
    return {"schema_version": 1, "version": inputs.version, "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "primary_seed": SEEDS[0], "annotations": revisions,
            f"{spec.parent}_trial": folder.name, f"{spec.parent}_sha256": digest, "decoder_policy": spec.policy,
            "status": "validation_candidate" if keep else "parent_retained", "selected": selected,
            "installed": False, "independent_test_verified": False, **spec.options,
            "training": data.summary, "weak_only": weak_only, "blind": blind, "trials": trials, "feedback": feedback,
            "regression": scores, "comparisons": comparisons, "replay_sha256": replay_hash,
            "traces_sha256": _write(stage / "candidates.json", traces),
            "listening": _listening_summary(sets, saved, listening_hash) if sets else None,
            "predictions_sha256": _write(stage / "predictions.json", saved),
            "validation_sha256": _write(stage / "validation.json", validation)}


def train_transition(spec: Transition, inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """Use only the original A0 intervals and listening manifest from the named parent trial."""
    task = partial(_experiment, trial=trial, spec=spec)
    result = run_trial(inputs, spec.root(inputs), task, spec.arms, epochs, replay, listening)
    report = json.loads((spec.root(inputs) / result["trial"] / "report.json").read_bytes())
    return {**result, f"{spec.parent}_trial": report[f"{spec.parent}_trial"]}


def evaluate_transition(spec: Transition, inputs: PhraseInputs, *, trial=None):
    """Recompute all seed scores and compare the primary replay against the archived control."""
    directory, report, saved, diagnostics, references = load_trial(inputs, spec.root(inputs), trial)
    folder, control, _ = spec.source(inputs, report[f"{spec.parent}_trial"])
    path = _local(inputs.root, directory / "validation.json")
    if (report.get("decoder_policy") != spec.policy or any(report.get(k) != v for k, v in spec.options.items())
            or report["installed"] or report["independent_test_verified"] or report["primary_seed"] != SEEDS[0]
            or tuple(t["seed"] for t in report["trials"]) != SEEDS
            or report["weak_only"] != report["training"]["weak_only"]
            or file_hash(folder / "report.json") != report[f"{spec.parent}_sha256"]
            or file_hash(_local(inputs.root, directory / "candidates.json")) != report["traces_sha256"]
            or file_hash(path) != report["validation_sha256"]):
        raise ValueError("Transition configuration, parent or predictions changed.")
    validation = json.loads(path.read_bytes())
    if set(validation) != {str(seed) for seed in SEEDS}:
        raise ValueError("Validation seeds changed.")

    def recompute(rows, predictions):
        if (set(predictions) != {r["id"] for r in rows}
                or any(set(row) != {"A0", *spec.arms} for row in predictions.values())
                or any(row["A0"] != control[key]["A0"] for key, row in predictions.items())):
            raise ValueError("Frozen transition controls changed.")
        if spec.verify is not None:
            for spans in predictions.values():
                spec.verify(spans)
        return spec.score(replay_records(inputs, rows, predictions, report), predictions, ("A0", *spec.arms))

    for record in report["trials"]:
        if "rounds" in spec.options:
            rounds = record["training"].get("rounds")
            if (not isinstance(rounds, list) or not all(isinstance(item, dict) for item in rounds)
                    or [item.get("name") for item in rounds] != spec.options["rounds"]):
                raise ValueError("Transition training rounds changed.")
        scores = recompute(inputs.dev, validation[str(record["seed"])])
        if (scores != record["scores"] or record["arms"] != _arms(scores, report["weak_only"])
                or record["training"]["seed"] != record["seed"]
                or record["training"]["weak_only"] != report["weak_only"]):
            raise ValueError("Transition validation changed.")
    scores = recompute(inputs.regression, saved)
    changes = spec.changes(saved, json.loads((directory / "candidates.json").read_bytes()), scores)
    if report["replay_sha256"] is not None and spec.verify is not None:
        replay = json.loads(_local(inputs.root, directory / "replay.json").read_bytes())
        for item in replay.values():
            spec.verify(item["segments"])
            if spec.verify_trace is not None:
                spec.verify_trace(item["segments"], item["candidates"])
    _check_snapshot(inputs, report["annotations"])
    comparisons = _comparisons(scores)
    selected = choose(report["trials"], spec.arms)
    keep = _retained(selected, comparisons, report["feedback"])
    primary = validation[str(SEEDS[0])]
    if (scores != report["regression"] or comparisons != report["comparisons"] or selected != report["selected"]
            or report["status"] != ("validation_candidate" if keep else "parent_retained")
            or any(saved[k] != primary[k] for k in saved.keys() & primary.keys())):
        raise ValueError("Transition regression or selection changed.")
    expected = {f"{spec.name}.onnx": report["trials"][0]["onnx"]["sha256"]} if keep else {}
    if {p.name: file_hash(_local(inputs.root, p)) for p in directory.glob("*.onnx")} != expected:
        raise ValueError("Transition weights changed.")
    if spec.diagnostic is not None:
        diagnostics.update(spec.diagnostic(references, validation))
    return {**_summary(report, directory, spec.arms), **diagnostics, "changes": changes,
            f"{spec.parent}_trial": folder.name, "recomputed": True}
