"""Reproducible, offline boundary comparison with an immutable parent and separate reference tracks."""

from __future__ import annotations

import json
import re
import sys
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..data.annotations import load_annotations
from ..data.quarantine import Quarantine
from .boundary_blind import resolve_blind
from .boundary_evaluation import (
    ARMS,
    LEARNED,
    PRIOR_PROTOCOL,
    assess,
    choose,
    compact,
    evaluate,
    inspect_ranges,
    passes,
    predict,
    raw_features,
    score_saved,
)
from .boundary_listening import listening_scores, listening_sets, listening_tails
from .boundary_model import export_boundary_model, prepare_boundary_training, train_boundary_model
from .contextual_calibration import _predict_ort
from .decoder import decode
from .domains import EVALUATION_PROTOCOL
from .end_head_export import _session
from .export import file_hash
from .feedback import feedback_report
from .generation_candidate import _historical_sets
from .generation_workflow import _local
from .phrase_experiment import SEEDS, THRESHOLD, _branch, _check_snapshot, _feedback_paths
from .phrase_inputs import PhraseInputs, infer, reviewed_outputs
from .phrase_metrics import score_phrases
from .phrase_model import export_phrase_model, prepare_phrase_training, train_phrase_model


def _log(message):
    print(message, file=sys.stderr, flush=True)


def _directory(inputs):
    return _local(inputs.root, inputs.root / "artifacts/experiments" / (inputs.version + "-boundaries"))


def _write(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return file_hash(path)


def _legacy(outputs, predictions):
    scores = score_phrases([(r, predictions[r["id"]]["A0"]) for r, _ in outputs], protocol=PRIOR_PROTOCOL)
    return compact(scores)


def _partial(inputs, outputs):
    result = []
    for row, values in outputs:
        duration = row["duration_seconds"]
        if sum(r["end"] - r["start"] for r in row["known_ranges"]) < duration - 1e-8:
            result.append(inspect_ranges(row, decode(values, inputs.decoder, duration)))
    return result


def _listening_input(inputs, override=None):
    if override is not None:
        return override
    path = _local(inputs.root, inputs.root / "data/listening" / (inputs.version + ".json"))
    if not path.exists():
        return None
    payload = json.loads(path.read_bytes())
    if payload is None:
        raise ValueError(f"Expected an AI listening manifest in {path}.")
    return payload


def _listening_summary(sets, predictions, digest):
    return {"sha256": digest, "kind": "ai_listening", "used_for_selection": False,
            "training_recordings": len(sets["train"]), "validation_recordings": len(sets["validation"]),
            "validation": listening_scores(sets["validation"], predictions)}


def audit_boundaries(inputs: PhraseInputs):
    """Audit the training and selection pools only. No weights, labels or files are written."""
    _log("Auditing frozen training probabilities and reviewed ranges")
    payload = _listening_input(inputs)
    sets = listening_sets(inputs, payload) if payload is not None else None
    blind, availability = {}, {}
    train = list(reviewed_outputs(infer(inputs, inputs.train), inputs.decoder, blind))
    training = prepare_boundary_training(train, inputs.frontend, listening=sets and sets["train"]).summary
    partial = _partial(inputs, train)
    del train
    dev = list(reviewed_outputs(infer(inputs, inputs.dev), inputs.decoder, blind))
    validation = prepare_boundary_training(dev, inputs.frontend, split="validation").summary
    scores, predictions, _, _ = evaluate(inputs, dev, {"base": None}, diagnostics=availability)
    return {"version": inputs.version, "status": "audited", "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "training": training, "validation": validation,
            "ai_listening": sets is not None,
            "partial_training": partial, PRIOR_PROTOCOL: _legacy(dev, predictions),
            "partial_validation": _partial(inputs, dev), "blind": blind, "availability": availability,
            "editorial": {k: compact(v) for k, v in scores.items()}, "acoustic_edges": scores["A0"]["acoustic_edges"],
            "independent_test_verified": False}


def _feedback(inputs, paths, models):
    def segments(record, values):
        return predict(inputs, values, record["duration_seconds"], raw_features(record), models)["segments"]

    return feedback_for_predictions(inputs, paths, segments, ARMS)


def feedback_for_predictions(inputs, paths, segments, arms):
    if paths is None:
        return None
    _, rows, spec, provenance = _historical_sets(inputs.sources, *paths, inputs.split, inputs.frontend, inputs.slots)
    policy = Quarantine.read(inputs.root)
    policy.check_recordings(rows)

    def frozen(filename):
        session = _session(inputs.sources.deployed / filename, inputs.slots)
        return [(r, _predict_ort(session, r, inputs.frontend, inputs.slots)) for r in rows]

    outputs, snaps = frozen("model.onnx"), frozen("snap-model.onnx")
    by_array = {id(v): segments(r, v) for r, v in outputs}

    def check(arm):
        return feedback_report(outputs, inputs.decoder, spec, snap_outputs=snaps,
                               segment_decoder=lambda v, *_: by_array[id(v)][arm])

    results = {arm: check(arm) for arm in arms}
    policy.check_current()
    return {"provenance": provenance, "arms": results}


def _train_seed(inputs, train, validation, dev, baseline, stage, epochs, seed):
    models, exports, training, originals = {}, {}, {}, {}
    for mode in ("end", "both"):
        _log(f"Training {mode} boundary correction, seed {seed}")
        model, summary = train_boundary_model(train, mode=mode, seed=seed, epochs=epochs, device=inputs.device,
                                              validation=validation)
        path = stage / f"{mode}-{seed}.onnx"
        exports[mode] = export_boundary_model(model, train, path)
        training[mode] = summary
        models[mode], originals[mode] = _branch(path), model
    scores, _, _, parity = evaluate(inputs, dev, models, reference=originals)
    arms = {}
    for key, candidate in scores.items():
        mode = "end" if key == "B1" else "both"
        arms[key] = {"comparison": assess(baseline, candidate), "scores": candidate,
                     "parity": parity[key]["same_intervals"], "weak_only": training[mode]["weak_only"]}
    if seed != SEEDS[0]:
        for mode in models:
            (stage / f"{mode}-{seed}.onnx").unlink()
    return {"seed": seed, "training": training, "onnx": exports, "validation_parity": parity, "arms": arms}


def _replay(inputs, stage, models, replay):
    predictions = {}
    for key, duration, values, raw in replay():
        if not isinstance(key, str) or not key or key in predictions:
            raise ValueError("Frozen boundary replay requires unique recording keys.")
        predictions[key] = predict(inputs, values, duration, raw, models)
    if not predictions:
        raise ValueError("Frozen boundary replay has no recordings.")
    return _write(stage / "replay.json", predictions)


def _retained(selected, comparisons, feedback):
    return (selected is not None and comparisons[selected]["eligible"] and feedback is not None
            and feedback["arms"][selected]["passed"])


def _verify_weights(directory, trials, retained):
    weights = set(directory.glob("*.onnx"))
    if retained is not None:
        mode = "end" if retained == "B1" else "both"
        path = _local(directory, directory / f"{mode}-{SEEDS[0]}.onnx")
        if path not in weights or not path.is_file() or file_hash(path) != trials[0]["onnx"][mode]["sha256"]:
            raise ValueError("Retained model changed or missing.")
        weights.remove(path)
    if weights:
        raise ValueError("Unexpected weights in changed boundary trial.")


def _verify_decision(report, scores, directory):
    trials = report["trials"]
    if (tuple(t["seed"] for t in trials) != SEEDS or report["primary_seed"] != SEEDS[0]
            or report["weak_only"] != report["training"]["weak_only"] or report["installed"]
            or report["independent_test_verified"]):
        raise ValueError("Boundary training evidence changed.")
    for trial in trials:
        for arm in LEARNED:
            data = trial["arms"][arm]
            mode = "end" if arm == "B1" else "both"
            training = trial["training"][mode]
            if (data["comparison"] != assess(report["controls"]["A0"], data["scores"])
                    or data["parity"] != trial["validation_parity"][arm]["same_intervals"]
                    or data["weak_only"] != training["weak_only"] or training["evidence"] != report["training"]
                    or training["seed"] != trial["seed"] or training["mode"] != mode):
                raise ValueError("Validation decision changed.")
    selected = choose(trials)
    comparisons = {arm: assess(scores["A0"], scores[arm]) for arm in LEARNED}
    keep = _retained(selected, comparisons, report["feedback"])
    status = "validation_candidate" if keep else "parent_retained"
    if report["selected"] != selected or report["comparisons"] != comparisons or report["status"] != status:
        raise ValueError("Boundary selection or historical decision changed.")
    _verify_weights(directory, trials, selected if keep else None)


def _experiment(inputs, epochs, stage, replay, listening):
    paths = _feedback_paths(inputs.root, None, None)
    revisions, blind, availability = {}, {}, {}
    payload = _listening_input(inputs, listening)
    sets = listening_sets(inputs, payload) if payload is not None else None
    if sets:
        if set(sets["validation"]) - {r["id"] for r in inputs.regression}:
            raise ValueError("Listening validation needs replayable development recordings.")
        listening_hash = _write(stage / "listening.json", payload)

    def snapshot(records):
        for record, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[record["id"]] = record["annotations"]["revision"]
            yield record, values

    _log(f"Reading {len(inputs.train)} frozen training recordings")
    samples = list(snapshot(inputs.train))
    train = prepare_boundary_training(samples, inputs.frontend, listening=sets and sets["train"])
    _log(f"Training evidence: {train.summary}")
    partial = _partial(inputs, samples)
    phrases = prepare_phrase_training(samples, inputs.decoder)
    del samples
    dev = list(snapshot(inputs.dev))
    validation = prepare_boundary_training(dev, inputs.frontend, split="validation")
    _log(f"Validation evidence: {validation.summary}")
    phrase, fit = train_phrase_model(phrases, seed=SEEDS[0], epochs=epochs, device=inputs.device)
    phrase_path = stage / "phrase.onnx"
    a1_export = export_phrase_model(phrase, phrases, phrase_path)
    models = {"base": None, "phrase": _branch(phrase_path)}
    controls, predictions, _, _ = evaluate(inputs, dev, models)
    legacy = _legacy(dev, predictions)
    trials = [_train_seed(inputs, train, validation, dev, controls["A0"], stage, epochs, seed) for seed in SEEDS]
    selected = choose(trials)

    # All historical material is opened after the configuration and seed are locked.
    _log("Validation selection complete. Replaying all arms with the fixed primary seed")
    paths_by_mode = {mode: stage / f"{mode}-{SEEDS[0]}.onnx" for mode in ("end", "both")}
    models.update({k: _branch(p) for k, p in paths_by_mode.items()})
    cache = {r["id"]: (r, v) for r, v in dev}
    missing = [row for row in inputs.regression if row["id"] not in cache]
    if missing:
        cache.update({r["id"]: (r, values) for r, values in snapshot(missing)})
    history = [cache[row["id"]] for row in inputs.regression]
    scores, saved, changes, _ = evaluate(inputs, history, models, diagnostics=availability)
    comparisons = {arm: assess(scores["A0"], scores[arm]) for arm in LEARNED}
    feedback = _feedback(inputs, paths, models)
    digest = _write(stage / "predictions.json", saved)
    diagnostic = _listening_summary(sets, saved, listening_hash) if sets else None
    replay_hash = _replay(inputs, stage, models, replay) if replay is not None else None
    keep = _retained(selected, comparisons, feedback)
    models.clear()
    phrase_path.unlink()
    for mode, path in paths_by_mode.items():
        if not keep or mode != ("end" if selected == "B1" else "both"):
            path.unlink()
    _verify_weights(stage, trials, selected if keep else None)
    _check_snapshot(inputs, revisions)
    return {"schema_version": 1, "version": inputs.version, "identity": inputs.identity,
            "evaluation_protocol": EVALUATION_PROTOCOL, "primary_seed": SEEDS[0], "annotations": revisions,
            "status": "validation_candidate" if keep else "parent_retained", "selected": selected,
            "installed": False, "independent_test_verified": False, "snap_branch": "unchanged",
            "weak_only": train.summary["weak_only"], "training": train.summary, "validation": validation.summary,
            "listening": diagnostic, "decoder_policy": "corroborated-edges-v4",
            "partial_training": partial, "partial_validation": _partial(inputs, dev), "availability": availability,
            "blind": blind, "controls": controls, "trials": trials, "feedback": feedback,
            "A1": {"training": fit, "onnx": a1_export, "threshold": THRESHOLD},
            "regression": scores, "comparisons": comparisons, "changes": changes,
            PRIOR_PROTOCOL: {"validation": legacy, "regression": _legacy(history, saved)},
            "predictions_sha256": digest, "replay_sha256": replay_hash}


def _summary(report, directory, learned=LEARNED):
    return {**{k: report[k] for k in ("version", "status", "primary_seed", "selected", "weak_only",
                                       "evaluation_protocol", "installed", "independent_test_verified")},
            "trial": directory.name, "output": str(directory), "feedback_checked": report["feedback"] is not None,
            "listening": report.get("listening"),
            "seeds_passed": {arm: sum(passes(row["arms"][arm]) for row in report["trials"])
                             for arm in learned},
            "regression": {key: compact(scores)["all"] for key, scores in report["regression"].items()}}


def train_boundaries(inputs: PhraseInputs, *, epochs=12, replay=None, listening=None) -> dict:
    """Save an atomic report, interval predictions and at most one qualifying validation branch."""
    return run_trial(inputs, _directory(inputs), _experiment, LEARNED, epochs, replay, listening)


def run_trial(inputs, root, experiment, learned, epochs, replay, listening):
    if type(epochs) is not int or not 1 <= epochs <= 12:
        raise ValueError("Require 1–12 training epochs.")
    root.mkdir(exist_ok=True, parents=True)
    directory = _local(inputs.root, root / uuid.uuid4().hex)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 3))
        with TemporaryDirectory(dir=root, prefix=".experiment-") as work:
            stage = Path(work) / "results"
            stage.mkdir()
            report = experiment(inputs, epochs, stage, replay, listening)
            _write(stage / "report.json", report)
            stage.rename(directory)
    finally:
        torch.set_num_threads(threads)
    return _summary(report, directory, learned)


def load_trial(inputs, root, trial):
    if trial is None:
        completed = [p for p in root.glob("*") if re.fullmatch("[a-f0-9]{32}", p.name)
                     and not p.is_symlink() and (p / "report.json").is_file()]
        if not completed:
            raise ValueError("No completed boundary trial.")
        trial = max(completed, key=lambda p: p.stat().st_mtime_ns).name
    if not isinstance(trial, str) or not re.fullmatch("[a-f0-9]{32}", trial):
        raise ValueError("Invalid boundary trial ID.")
    directory = _local(inputs.root, root / trial)
    report = json.loads(_local(inputs.root, directory / "report.json").read_bytes())
    if (report["schema_version"] != 1 or report["version"] != inputs.version or report["identity"] != inputs.identity
            or report["evaluation_protocol"] != EVALUATION_PROTOCOL):
        raise ValueError("Boundary inputs or evaluation protocol changed.")
    path = _local(inputs.root, directory / "predictions.json")
    if (file_hash(path) != report["predictions_sha256"] or report["replay_sha256"] is not None
            and file_hash(_local(inputs.root, directory / "replay.json")) != report["replay_sha256"]):
        raise ValueError("Frozen boundary predictions changed.")
    saved = json.loads(path.read_bytes())
    diagnostics = {}
    references = {}
    if report.get("listening") is not None:
        snapshot = _local(inputs.root, directory / "listening.json")
        if not snapshot.is_file() or file_hash(snapshot) != report["listening"]["sha256"]:
            raise ValueError("Archived AI listening snapshot changed.")
        sets = listening_sets(inputs, json.loads(snapshot.read_bytes()))
        if _listening_summary(sets, saved, report["listening"]["sha256"]) != report["listening"]:
            raise ValueError("AI listening reference or evaluation changed.")
        references = sets["validation"]
        diagnostics["listening_tails"] = listening_tails(references, saved)
    elif (directory / "listening.json").exists() or "listening_start" in report["training"]:
        raise ValueError("Missing AI listening metadata.")
    return directory, report, saved, diagnostics, references


def replay_records(inputs, records, saved, report):
    rows = []
    for record in records:
        key = record["id"]
        row = {**record, "annotations": load_annotations(inputs.root, record)}
        if any("blind_window" in r for r in row["annotations"].get("reviews", [])):
            row, stats = resolve_blind(row, saved[key]["A0"])
            if stats != report["blind"].get(key):
                raise ValueError("Anonymous voice alignment changed.")
        rows.append(row)
    return rows


def evaluate_boundaries(inputs: PhraseInputs, *, trial=None) -> dict:
    """Rescore the immutable primary intervals, including rejected arms, without retraining."""
    directory, report, saved, diagnostics, _ = load_trial(inputs, _directory(inputs), trial)
    rows = replay_records(inputs, inputs.regression, saved, report)
    scores = score_saved(rows, saved, ARMS)
    _check_snapshot(inputs, report["annotations"])
    if scores != report["regression"]:
        raise ValueError("Reference annotations or regression scoring changed.")
    _verify_decision(report, scores, directory)
    return {**_summary(report, directory), **diagnostics, "recomputed": True}
