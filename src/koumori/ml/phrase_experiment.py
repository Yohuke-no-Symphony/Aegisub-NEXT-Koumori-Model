"""Paired, repeated trials of the optional correction branch with the deployed models frozen."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from tempfile import TemporaryDirectory

import onnxruntime as ort

from ..data.annotations import load_annotations
from ..data.quarantine import Quarantine
from .contextual_calibration import _predict_ort
from .decoder import decode
from .end_head_export import _session
from .feedback import feedback_report
from .generation_candidate import _historical_sets
from .generation_workflow import _local
from .phrase_inputs import PhraseInputs, infer, load_inputs, reviewed_outputs
from .phrase_metrics import compare_scores, proposal_diagnostics, score_phrases
from .phrase_model import export_phrase_model, predict_phrases, prepare_phrase_training, train_phrase_model

SEEDS = (17, 29, 43)
THRESHOLD = .90


def _feedback_paths(root, previous, manifest):
    if (previous is None) != (manifest is None):
        raise ValueError("Historical context and feedback manifest must be supplied together.")
    if previous is None:
        path = _local(root, root / "data/phrase-feedback.json")
        if not path.exists():
            return None
        config = json.loads(path.read_bytes())
        if (not isinstance(config, dict) or set(config) != {"schema_version", "previous_context", "feedback_manifest"}
                or type(config["schema_version"]) is not int or config["schema_version"] != 1
                or any(not isinstance(config[k], str) or not config[k].strip() or Path(config[k]).is_absolute()
                       for k in ("previous_context", "feedback_manifest"))):
            raise ValueError("Invalid local data/phrase-feedback.json.")
        previous, manifest = config["previous_context"], config["feedback_manifest"]
    context = _local(root, root / previous)
    path = _local(root, root / manifest)
    if not _local(root, context / "corpus.json").is_file() or not path.is_file():
        raise ValueError("Historical context or feedback manifest unavailable.")
    return context, path


def _review_feedback(inputs, paths, branch):
    if not paths:
        return None
    _, records, spec, provenance = _historical_sets(inputs.sources, *paths, inputs.split, inputs.frontend, inputs.slots)
    Quarantine.read(inputs.root).check_recordings(records)

    def predict(filename):
        session = _session(inputs.sources.deployed / filename, inputs.slots)
        return [(record, _predict_ort(session, record, inputs.frontend, inputs.slots)) for record in records]

    def corrected(values, decoder, duration):
        return predict_phrases(branch, values, decoder, duration, threshold=THRESHOLD)[0]

    generation = predict("model.onnx")
    snaps = predict("snap-model.onnx")
    return {"provenance": provenance,
            "baseline": feedback_report(generation, inputs.decoder, spec, snap_outputs=snaps),
            "candidate": feedback_report(generation, inputs.decoder, spec, snap_outputs=snaps,
                                         segment_decoder=corrected)}


def _check_snapshot(inputs, revisions):
    current = load_inputs(inputs.root, inputs.version, inputs.device)
    if current.identity != inputs.identity:
        raise ValueError("Frozen experiment inputs changed. Restart the trial.")
    for row in [*current.train, *current.dev, *current.regression]:
        if load_annotations(inputs.root, row)["revision"] != revisions[row["id"]]:
            raise ValueError("Training or evaluation annotations changed. Restart the trial.")


def _branch(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def _evaluate(outputs, decoder, branch=None, *, reference_model=None):
    results, changes = [], {}
    for record, values in outputs:
        duration = record["duration_seconds"]
        if branch is None:
            segments = decode(values, decoder, duration)
        else:
            segments, edits = predict_phrases(branch, values, decoder, duration, threshold=THRESHOLD)
            if reference_model is not None:
                expected, _ = predict_phrases(reference_model, values, decoder, duration, threshold=THRESHOLD)
                if expected != segments:
                    raise ValueError("ONNX changes the phrase intervals produced by PyTorch.")
            if edits:
                changes[record["id"]] = edits
        results.append((record, segments))
    return score_phrases(results), changes


def accepted(trials, regression, feedback):
    return (len(trials) == len(SEEDS) and all(t["comparison"]["eligible"] for t in trials)
            and regression["eligible"] and feedback is not None and feedback["candidate"]["passed"])


def _experiment(inputs, epochs, paths, stage, replay):
    revisions = {}
    blind = {}

    def snapshot(records):
        for record, values in reviewed_outputs(infer(inputs, records), inputs.decoder, blind):
            revisions[record["id"]] = record["annotations"]["revision"]
            yield record, values

    print(f"Extracting training examples from {len(inputs.train)} recordings", file=sys.stderr, flush=True)
    data = prepare_phrase_training(snapshot(inputs.train), inputs.decoder)
    print(f"Training evidence: {data.summary}", file=sys.stderr, flush=True)
    dev = list(snapshot(inputs.dev))
    baseline, _ = _evaluate(dev, inputs.decoder)
    trials = []
    for seed in SEEDS:
        print(f"Training and verifying ONNX for seed {seed}", file=sys.stderr, flush=True)
        model, training = train_phrase_model(data, seed=seed, epochs=epochs, device=inputs.device)
        path = stage / ("phrase.onnx" if seed == SEEDS[0] else f"replica-{seed}.onnx")
        onnx = export_phrase_model(model, data, path)
        scores, changes = _evaluate(dev, inputs.decoder, _branch(path), reference_model=model)
        trials.append({"training": training, "onnx": onnx, "scores": scores, "changes": changes,
                       "comparison": compare_scores(baseline, scores)})
        if seed != SEEDS[0]:
            path.unlink()

    # The primary seed and decision threshold were fixed before any historical data was opened.
    print("Replaying historical checks with the frozen primary branch", file=sys.stderr, flush=True)
    path = stage / "phrase.onnx"
    branch = _branch(path)
    cache = {r["id"]: (r, values) for r, values in dev}
    missing = [row for row in inputs.regression if row["id"] not in cache]
    if missing:
        cache.update({r["id"]: (r, values) for r, values in snapshot(missing)})
    history = [cache[row["id"]] for row in inputs.regression]
    parent, _ = _evaluate(history, inputs.decoder)
    result, changes = _evaluate(history, inputs.decoder, branch)
    regression = {"baseline": parent, "candidate": result, "changes": changes,
                  "comparison": compare_scores(parent, result)}
    feedback = _review_feedback(inputs, paths, branch)
    keep = accepted(trials, regression["comparison"], feedback)
    diagnostics = proposal_diagnostics(list(cache.values()), inputs.decoder)
    if replay is not None:
        predictions = {}
        for key, duration, values in replay():
            if not isinstance(key, str) or not key or key in predictions:
                raise ValueError("Frozen replay requires unique recording keys.")
            segments, edits = predict_phrases(branch, values, inputs.decoder, duration, threshold=THRESHOLD)
            predictions[key] = {"baseline": decode(values, inputs.decoder, duration), "candidate": segments,
                                "changes": edits}
        (stage / "replay.json").write_text(json.dumps(predictions, allow_nan=False), encoding="utf-8")
    del branch
    if not keep:
        path.unlink()
    _check_snapshot(inputs, revisions)
    status = "validation_candidate" if keep else "parent_retained"
    return {"schema_version": 1, "version": inputs.version, "status": status, "identity": inputs.identity,
            "installed": False, "independent_test_verified": False, "primary_seed": SEEDS[0], "threshold": THRESHOLD,
            "replicated": all(t["comparison"]["eligible"] for t in trials), "annotations": revisions,
            "evidence": data.summary, "blind": blind, "baseline": baseline, "trials": trials, "regression": regression,
            "feedback": feedback, "snap_branch": "unchanged", "proposal_diagnostics": diagnostics}


def run_experiment(inputs: PhraseInputs, *, epochs: int = 12, previous_context: Path | None = None,
                   feedback_manifest: Path | None = None, replay=None) -> dict:
    """Retain one diagnostic report per completed run and no rejected model weights."""
    if type(epochs) is not int or epochs <= 0:
        raise ValueError("Positive integer epochs required.")
    paths = _feedback_paths(inputs.root, previous_context, feedback_manifest)
    inputs.directory.mkdir(parents=True, exist_ok=True)
    output = _local(inputs.root, inputs.directory / uuid.uuid4().hex)
    with TemporaryDirectory(dir=inputs.directory, prefix=".experiment-") as work:
        stage = Path(work) / "results"
        stage.mkdir()
        report = _experiment(inputs, epochs, paths, stage, replay)
        (stage / "report.json").write_text(json.dumps(report, allow_nan=False, ensure_ascii=False), encoding="utf-8")
        stage.rename(output)
    summary = {k: report[k] for k in ("version", "status", "installed", "independent_test_verified",
                                      "primary_seed", "threshold", "replicated", "evidence")}
    return {**summary, "trial": output.name, "output": str(output), "feedback_checked": paths is not None,
            "regression_passed": report["regression"]["comparison"]["eligible"],
            "seeds_passed": sum(t["comparison"]["eligible"] for t in report["trials"])}
