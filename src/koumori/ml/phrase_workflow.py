"""Shared analysis, human review and offline training commands for the tools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from ..data.annotations import load_annotations, save_review
from .boundary_review import blind_windows, control_cases, representative_cases
from .domains import EVALUATION_PROTOCOL
from .generation_workflow import _local
from .phrase_candidates import alternatives
from .phrase_inputs import PhraseInputs, audio_source, infer, load_inputs
from .phrase_review import find_cases


def _digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _queue(inputs: PhraseInputs) -> Path:
    return _local(inputs.root, inputs.directory / "cases.json")


def analyze(inputs: PhraseInputs, summary_only: bool = False) -> dict:
    cases = []
    for record, values in infer(inputs, inputs.train):
        predictions, proposals, _ = alternatives(values, inputs.decoder, record["duration_seconds"])
        issues = find_cases(record, predictions, proposals)
        if record.get("features_path") and issues:
            from .boundary_candidates import suggest_boundaries

            suggest_boundaries(record, values, inputs.decoder, inputs.frontend, issues)
        cases.extend(issues)
        cases.extend(control_cases(record, predictions))
    cases = representative_cases(inputs.train, cases)
    data = {"identity": inputs.identity, "cases": cases, "schema_version": 1,
            "evaluation_protocol": EVALUATION_PROTOCOL}
    data["sha256"] = _digest(data)
    path = _queue(inputs)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete_on_close=False) as tmp:
        tmp.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode())
        tmp.close()
        os.replace(tmp.name, path)
    if summary_only:
        return {"version": inputs.version, "status": "analyzed", "case_count": len(cases),
                "evaluation_protocol": EVALUATION_PROTOCOL,
                "representatives": dict(Counter(r["selection_reason"] for r in cases if r["representative"])),
                "recordings": len(inputs.train), "kinds": dict(Counter(r["kind"] for r in cases)),
                "actions": dict(Counter(r["action"] for r in cases)),
                "domains": dict(Counter(r["domain"] for r in cases))}
    return list_cases(inputs)


def _snapshot(inputs):
    path = _queue(inputs)
    if not path.exists():
        raise ValueError(f"No training review queue for {inputs.version}. Run phrase-analyze first.")
    data = json.loads(path.read_bytes())
    checksum = data.pop("sha256", None)
    if data["schema_version"] != 1 or data["identity"] != inputs.identity or checksum != _digest(data):
        raise ValueError("Stale or changed review queue. Run phrase-analyze again.")
    records = {r["id"]: r for r in inputs.train if r["split"] == "train"}
    if (len(records) != len(inputs.train) or len({c["id"] for c in data["cases"]}) != len(data["cases"])
            or any(c["recording_id"] not in records for c in data["cases"])):
        raise ValueError("Review cases outside the audited training pool.")
    return data["cases"], records, data.get("evaluation_protocol", "contained-v1")


def _records(inputs, blind):
    if not blind:
        return _snapshot(inputs)
    if (any(r["split"] != "train" for r in inputs.train) or any(r["split"] != "validation" for r in inputs.dev)
            or {r["source_group_id"] for r in inputs.train}.intersection(r["source_group_id"] for r in inputs.dev)):
        raise ValueError("Blind review requires disjoint training and validation sources.")
    records = {r["id"]: r for r in [*inputs.dev, *inputs.train]}
    if len(records) != len(inputs.train) + len(inputs.dev):
        raise ValueError("Duplicate recording in blind review.")
    return [], records, "blind-v1"


def _counts(labels, rows, blind):
    if blind:
        whole = sum(row["decision"] == "acoustic" for row in rows)
        singles = sum(row["decision"] in ("start", "end") for row in rows)
        decisions = sum(row["decision"] == "overlap" for row in rows)
    else:
        whole, singles, decisions = len(labels["acoustic"]), len(labels["edges"]), len(labels["boundaries"])
    return whole + singles + decisions, whole * 2 + singles


def list_cases(inputs: PhraseInputs, *, blind: bool = False) -> dict:
    cases, records, protocol = _records(inputs, blind)
    meta, edits = {}, {}
    annotations, endpoints = Counter(), Counter()
    current_ids = {row["id"] for row in cases}
    for key, record in records.items():
        labels = load_annotations(inputs.root, record)
        rows = [r for r in labels["reviews"] if ("blind_window" in r) == blind]
        if blind:
            cases.extend(blind_windows(record, rows))
        else:
            cases.extend({"id": r["case_id"], "recording_id": key, "kind": "reviewed", "predicted": [],
                          "domain": "unknown", "action": "interval", "slot": r["slot"], "time": r["time"],
                          "start": r["start"], "end": r["end"]} for r in rows if r["case_id"] not in current_ids)
        group = record["source_group_id"]
        count, edges = _counts(labels, rows, blind)
        annotations[group] += count
        endpoints[group] += edges
        meta[key] = {"project": record["project"], "source_group_id": group, "split": record["split"],
                     "blind": blind, "audio_path": str(audio_source(inputs, record)),
                     "duration": record["duration_seconds"], "slots": inputs.slots, "revision": labels["revision"]}
        edits[key] = {r["case_id"]: r for r in rows}
    for case in cases:
        key = case["recording_id"]
        group = meta[key]["source_group_id"]
        case.update(meta[key], decision=None, original_start=case["start"], original_end=case["end"],
                    annotation_count=annotations[group], usable_edges=endpoints[group])
        case.setdefault("representative", False)
        case.setdefault("evidence", [])
        case.setdefault("suggested_start", None)
        case.setdefault("suggested_end", None)
        if saved := edits[key].get(case["id"]):
            case.update({k: saved[k] for k in ("start", "end", "slot", "time", "decision")})
    return {"version": inputs.version, "evaluation_protocol": protocol, "cases": cases}


def review(inputs: PhraseInputs, *, case_id: str, decision: str, revision: str,
           start: float, end: float, time: float, slot: int, blind: bool = False) -> dict:
    cases = list_cases(inputs, blind=blind)["cases"]
    match = next((row for row in cases if row["id"] == case_id), None)
    if match is None:
        raise ValueError("Unknown training case. Reload the current queue.")
    if type(slot) is not int or not 0 <= slot < inputs.slots:
        raise ValueError("Selected slot is outside model capacity.")
    records = [*inputs.dev, *inputs.train] if blind else inputs.train
    record = next(r for r in records if r["id"] == match["recording_id"])
    audio_source(inputs, record, verify=True)
    save_review(inputs.root, record, case_id=case_id, decision=decision, revision=revision,
                start=start, end=end, time=time, slot=slot, blind_window=match.get("blind_window") if blind else None)
    return list_cases(inputs, blind=blind)


def _execute(args):
    inputs = load_inputs(args.root, args.version, getattr(args, "device", "auto"))
    if args.command == "analyze":
        return analyze(inputs, args.summary_only)
    if args.command == "list":
        return list_cases(inputs, blind=args.blind)
    if args.command == "review":
        return review(inputs, case_id=args.case_id, decision=args.decision, start=args.start, end=args.end,
                      time=args.time, revision=args.revision, slot=args.slot, blind=args.blind)
    if args.command.startswith("internal-"):
        from .internal_experiment import evaluate_internal, train_internal

        if args.command == "internal-evaluate":
            return evaluate_internal(inputs, trial=args.trial)
        return train_internal(inputs, trial=args.trial)
    if args.command.startswith("dual-"):
        from .dual_experiment import evaluate_dual, train_dual

        if args.command == "dual-evaluate":
            return evaluate_dual(inputs, trial=args.trial)
        return train_dual(inputs, trial=args.trial)
    if args.command.startswith("release-"):
        from .release_experiment import evaluate_releases, train_releases

        if args.command == "release-evaluate":
            return evaluate_releases(inputs, trial=args.trial)
        return train_releases(inputs, trial=args.trial)
    if args.command.startswith("repair-"):
        from .repair_experiment import evaluate_repairs, train_repairs

        if args.command == "repair-evaluate":
            return evaluate_repairs(inputs, trial=args.trial)
        return train_repairs(inputs, trial=args.trial)
    if args.command.startswith("pair-"):
        from .pair_experiment import evaluate_pairs, train_pairs

        if args.command == "pair-evaluate":
            return evaluate_pairs(inputs, trial=args.trial)
        return train_pairs(inputs, trial=args.trial)
    if args.command.startswith("vocal-"):
        from .vocal_experiment import evaluate_vocal, train_vocal

        if args.command == "vocal-evaluate":
            return evaluate_vocal(inputs, trial=args.trial)
        return train_vocal(inputs, trial=args.trial)
    if args.command.startswith("rank-"):
        from .boundary_rank_experiment import evaluate_ranking, train_ranking

        if args.command == "rank-evaluate":
            return evaluate_ranking(inputs, trial=args.trial)
        return train_ranking(inputs)
    if args.command.startswith("boundary-"):
        from .boundary_experiment import audit_boundaries, evaluate_boundaries, train_boundaries

        if args.command == "boundary-audit":
            return audit_boundaries(inputs)
        if args.command == "boundary-evaluate":
            return evaluate_boundaries(inputs, trial=args.trial)
        return train_boundaries(inputs)
    from .phrase_experiment import run_experiment

    return run_experiment(inputs, epochs=args.epochs, previous_context=args.previous_context,
                          feedback_manifest=args.feedback_manifest)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--version", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("analyze").add_argument("--summary-only", action="store_true")
    commands.add_parser("list").add_argument("--blind", action="store_true")
    edit = commands.add_parser("review")
    edit.add_argument("--blind", action="store_true")
    edit.add_argument("--case-id", required=True)
    edit.add_argument("--revision", required=True)
    decisions = ("acoustic", "start", "end", "join", "split", "overlap", "ignore")
    edit.add_argument("--decision", choices=decisions, required=True)
    for name in ("start", "end", "time"):
        edit.add_argument("--" + name, type=float, required=True)
    edit.add_argument("--slot", type=int, required=True)
    train = commands.add_parser("train")
    train.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--previous-context", type=Path)
    train.add_argument("--feedback-manifest", type=Path)
    commands.add_parser("boundary-audit")
    boundary = commands.add_parser("boundary-train")
    boundary.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    commands.add_parser("boundary-evaluate").add_argument("--trial")
    rank = commands.add_parser("rank-train")
    rank.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    commands.add_parser("rank-evaluate").add_argument("--trial")
    vocal = commands.add_parser("vocal-train")
    vocal.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    vocal.add_argument("--trial")
    commands.add_parser("vocal-evaluate").add_argument("--trial")
    pair = commands.add_parser("pair-train")
    pair.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="cpu")
    pair.add_argument("--trial")
    commands.add_parser("pair-evaluate").add_argument("--trial")
    for kind in ("repair", "release", "dual", "internal"):
        train = commands.add_parser(kind + "-train")
        train.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="cpu")
        train.add_argument("--trial")
        commands.add_parser(kind + "-evaluate").add_argument("--trial")
    try:
        with redirect_stdout(sys.stderr):
            result = _execute(parser.parse_args(argv))
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        parser.exit(1, f"{error}{os.linesep}")


if __name__ == "__main__":
    main()
