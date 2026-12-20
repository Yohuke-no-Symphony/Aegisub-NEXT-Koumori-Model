"""Reproduce the three offline context probes from an archived internal-gap trial."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from koumori.ml.boundary_evaluation import compact, raw_features, score_saved
from koumori.ml.boundary_experiment import load_trial
from koumori.ml.boundary_listening import check_sources, listening_scores
from koumori.ml.dual_experiment import CONFIG as DUAL
from koumori.ml.export import file_hash
from koumori.ml.internal_context import ContextTraining, project
from koumori.ml.internal_decode import ARMS, predict_internal
from koumori.ml.internal_display import fit_display
from koumori.ml.internal_experiment import CONFIG, evaluate_internal
from koumori.ml.internal_listening import read_supplement
from koumori.ml.internal_review import evaluate_short
from koumori.ml.internal_short import prepare_short
from koumori.ml.internal_training import export_internal, fit_internal, prepare_internal
from koumori.ml.internal_voice import fit_voice, preserve_voice
from koumori.ml.phrase_experiment import SEEDS, _check_snapshot
from koumori.ml.phrase_inputs import infer, load_inputs, reviewed_outputs

ROOT = Path(__file__).resolve().parents[1]
LABELS = dict(zip(ARMS, ("I4", "I5", "I6"), strict=True))


def probe(inputs, trial, *, verify_short=False, micro_listening=None):
    verified = evaluate_internal(inputs, trial=trial)
    folder, source, control, _, references = load_trial(inputs, CONFIG.root(inputs), verified["trial"])
    digest = file_hash(folder / "report.json")
    check_sources(inputs.train, inputs.dev)
    windows = json.loads((folder / "listening.json").read_bytes())["windows"] if source["listening"] else []
    supplement = []
    extra = {}
    if micro_listening is not None:
        verify_short = True
        raw = micro_listening.read_bytes()
        payload = json.loads(raw)
        supplement = read_supplement(inputs, windows, payload)
        extra["supplement"] = {"sha256": hashlib.sha256(raw).hexdigest(),
                               "windows": len(payload["windows"]), "eligible": len(supplement)}
    revisions = {}

    def snapshot(records):
        for row, values in reviewed_outputs(infer(inputs, records), inputs.decoder, {}):
            revisions[row["id"]] = row["annotations"]["revision"]
            yield row, values

    context = ContextTraining()
    training = list(snapshot(inputs.train)) if verify_short else snapshot(inputs.train)
    data = prepare_internal(training, inputs.frontend, inputs.decoder, windows, context=context)
    if data.summary != source["training"]:
        raise ValueError("Training evidence differs from the original experiment.")
    data, fit = context.augment(data)
    if verify_short:
        dual, _, timelines, _, _ = load_trial(inputs, DUAL.root(inputs), source["dual_trial"])
        if file_hash(dual / "report.json") != source["dual_sha256"]:
            raise ValueError("Dual timeline reference changed.")
        support = ContextTraining()
        short = prepare_short(training, inputs.frontend, windows, context=support, supplement=supplement)
        if supplement and not short.summary["under_minimum"]:
            raise ValueError("No supplemental sub-grid gaps survived acoustic review.")
        short, projection = support.augment(short)
        if not np.array_equal(fit[0], projection[0]) or fit[1] != projection[1]:
            raise ValueError("Short verification and original gap evidence differ.")
        display = fit_display(training, inputs.decoder, windows=windows)
        extra.update(short_training=short.summary, display_training=display.summary)
        if supplement:
            voice = fit_voice(training, inputs.frontend, windows, supplement, support)
            extra["voice_training"] = voice.summary
    del training
    trials = []
    pool = None
    for seed, baseline in zip(SEEDS, source["trials"], strict=True):
        model, stats = fit_internal(data, seed=seed, epochs=baseline["training"]["epochs"], device="cpu")
        network, _, metadata = export_internal(model, data)
        review = {}
        if verify_short:
            verifier, details = fit_internal(short, seed=seed, epochs=baseline["training"]["epochs"], device="cpu")
            branch, _, check = export_internal(verifier, short)
            review = {"verification": {"training": details, "export": check, "traces": {}, "worst_logit_error": 0.}}
        if pool is None:
            rows = {r["id"]: r for r in [*inputs.regression, *inputs.dev]}
            pool = [(r, x, project(r, fit)) for r, x in snapshot(list(rows.values()))]
        predictions, traces, worst = {}, {}, 0.
        for row, values, curve in pool:
            key = row["id"]
            raw = raw_features(row)
            spans, cuts, error = predict_internal(inputs, network, values, raw,
                                                  row["duration_seconds"], model, context=curve)
            if spans["A0"] != control[key]["A0"]:
                raise ValueError("Frozen baseline predictions changed.")
            predictions[key] = {LABELS.get(k, k): v for k, v in spans.items()}
            traces[key] = {LABELS[k]: v for k, v in cuts.items()}
            if verify_short:
                more, trace, delta = evaluate_short(branch, verifier, display, values, spans["A0"],
                                                    traces[key]["I5"], raw, curve, timelines[key]["D2"],
                                                    supplemented=bool(supplement))
                if more["I5"] != predictions[key]["I5"]:
                    raise ValueError("Short verifier changed its I5 control.")
                if supplement:
                    more["voice_D2_I5"], trace["voice"] = preserve_voice(
                        voice, values, raw, curve, spans["A0"], traces[key]["I5"], timelines[key]["D2"])
                predictions[key].update(more)
                result = review["verification"]
                result["traces"][key] = trace
                result["worst_logit_error"] = max(result["worst_logit_error"], delta)
            worst = max(worst, error)
        history = {r["id"] for r in inputs.regression}
        records = [r for r, _, _ in pool if r["id"] in history]
        scores = score_saved(records, {k: predictions[k] for k in history}, tuple(predictions[records[0]["id"]]))
        if scores["A0"] != source["regression"]["A0"]:
            raise ValueError("Historical reference or scoring order changed.")
        trials.append({"training": stats, "export": metadata, "worst_logit_error": worst,
                       "history": {a: compact(s) for a, s in scores.items()},
                       "listening": listening_scores(references, predictions) if references else None,
                       "cuts": traces, **review})
    _check_snapshot(inputs, revisions)
    if micro_listening is not None and file_hash(micro_listening) != extra["supplement"]["sha256"]:
        raise ValueError("Supplement changed during analysis.")
    if revisions != source["annotations"] or file_hash(folder / "report.json") != digest:
        raise ValueError("Training annotations or parent trial changed.")
    return {"version": inputs.version, "parent": folder.name, "parent_sha256": digest,
            "status": "diagnostic_only", "installed": False, "independent_test_verified": False,
            "training": data.summary, "trials": trials, **extra}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--trial", help="Completed internal-gap trial ID. Defaults to the latest.")
    parser.add_argument("--verify-short", action="store_true", help="Also test I7–I9, D2 releases and display cuts.")
    parser.add_argument("--micro-listening", type=Path,
                        help="Use additional training-only listening windows to test I10–I12 and guarded cuts.")
    args = parser.parse_args()
    torch.set_num_threads(3)
    result = probe(load_inputs(ROOT, args.version, "cpu"), args.trial, verify_short=args.verify_short,
                   micro_listening=args.micro_listening)
    print(json.dumps(result, allow_nan=False))
