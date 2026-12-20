"""Training-only review cases with stable media-relative identifiers."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from itertools import pairwise

import numpy as np

from .decoder_sweep import _pair
from .domains import domain_at, domain_regions, known_intervals
from .metrics import overlap_edges


def _overlap(a, b):
    return min(a["end"], b["end"]) - max(a["start"], b["start"])


def _substantial(a, b):
    shorter = min(a["end"] - a["start"], b["end"] - b["start"])
    return _overlap(a, b) >= max(.2 * shorter, min(.15, .5 * shorter)) - 1e-8


def assignments(gold, predicted):
    """Match once, then attach unpaired fragments to their best intersecting phrase.

    Two simultaneous voices with their own matches must not create spurious splits.
    Only unmatched fragments may introduce additional links.
    """
    refs = [[] for _ in gold]
    outputs = [[] for _ in predicted]
    if not gold or not predicted:
        return refs, outputs
    rows, cols = overlap_edges(gold, predicted)
    pairs = _pair(np.array([[x["start"], x["end"]] for x in gold]),
                  np.array([[x["start"], x["end"]] for x in predicted]), rows, cols)
    for i, j in zip(pairs[0].tolist(), pairs[1].tolist(), strict=True):
        refs[i].append(j)
        outputs[j].append(i)
    choices = []
    for i, j in zip(rows.tolist(), cols.tolist(), strict=True):
        if (not refs[i] or not outputs[j]) and _substantial(gold[i], predicted[j]):
            choices.append((-_overlap(gold[i], predicted[j]), i, j))
    for _, i, j in sorted(choices):
        if refs[i] and outputs[j]:
            continue
        if any(_substantial(predicted[j], predicted[k]) for k in refs[i]):
            continue
        if any(_substantial(gold[i], gold[k]) for k in outputs[j]):
            continue
        refs[i].append(j)
        outputs[j].append(i)
    return refs, outputs


def reviewed_predictions(view, gold, predictions):
    """Keep full endpoints for matched crossings. Unknown audio is never evidence of a false alarm."""
    known = view["known_ranges"]
    fully_known = {id(item) for item in known_intervals(view, predictions)}
    if len(fully_known) == len(predictions):
        return predictions, []
    _, indices = overlap_edges(known, predictions)
    inside = set(indices.tolist())
    eligible = [row for i, row in enumerate(predictions) if i in inside]
    _, links = assignments(gold, eligible)
    selected, uncertain = [], []
    for row, linked in zip(eligible, links, strict=True):
        (selected if linked or id(row) in fully_known else uncertain).append(row)
    return selected, uncertain


def _case(record, kind, slot, start, end, time, predicted):
    key = [record["media_sha256"], record["audio_sha256"], kind, slot, start, end, time]
    return {"id": hashlib.sha256(json.dumps(key, allow_nan=False).encode()).hexdigest(),
            "recording_id": record["id"], "kind": kind, "slot": slot, "start": start, "end": end,
            "time": time, "predicted": [{"start": t["start"], "end": t["end"]} for t in predicted]}


def _midpoint(left, right):
    return (left["end"] + right["start"]) / 2


def find_cases(record: dict, predictions: list[dict], proposals=()) -> list[dict]:
    """Collect editorial mismatches for listening, never create labels from them."""
    if record["split"] != "train":
        raise ValueError("Only training recordings may enter the review queue.")
    gold = known_intervals(record, record["segments"])
    pred, uncertain = reviewed_predictions(record, gold, predictions)
    refs, outputs = assignments(gold, pred)
    result = [_case(record, "range_uncertain", x["slot"], x["start"], x["end"],
                    (x["start"] + x["end"]) / 2, [x]) for x in uncertain]
    for expected, indices in zip(gold, refs, strict=True):
        start, end = expected["start"], expected["end"]
        if not indices:
            result.append(_case(record, "miss", expected["slot"], start, end, (start + end) / 2, []))
        elif len(indices) > 1:
            parts = sorted((pred[j] for j in indices), key=lambda x: x["start"])
            for left, right in pairwise(parts):
                result.append(_case(record, "split", left["slot"], start, end, _midpoint(left, right), [left, right]))
        elif len(outputs[indices[0]]) == 1:
            actual = pred[indices[0]]
            late = {k: actual[k] - expected[k] for k in ("start", "end")}
            edge = max(late, key=lambda k: abs(late[k]))
            if abs(late[edge]) > .25 + 1e-8:
                kind = ("early_" if late[edge] < 0 else "late_") + edge
                result.append(_case(record, kind, actual["slot"], start, end, expected[edge], [actual]))
            elif actual.get("confidence", 1.) < .7:
                result.append(_case(record, "weak", actual["slot"], start, end, (start + end) / 2, [actual]))
    for actual, indices in zip(pred, outputs, strict=True):
        if not indices:
            result.append(_case(record, "extra", actual["slot"], actual["start"], actual["end"],
                                (actual["start"] + actual["end"]) / 2, [actual]))
        elif len(indices) > 1:
            parts = sorted((gold[i] for i in indices), key=lambda x: x["start"])
            for left, right in pairwise(parts):
                result.append(_case(record, "merge", actual["slot"], left["start"], right["end"],
                                    _midpoint(left, right), [actual]))
    for i, j in zip(*overlap_edges(pred, pred), strict=True):
        if i >= j or pred[i]["slot"] == pred[j]["slot"] or not _substantial(pred[i], pred[j]):
            continue
        start = max(pred[i]["start"], pred[j]["start"])
        end = min(pred[i]["end"], pred[j]["end"])
        result.append(_case(record, "overlap", pred[i]["slot"], start, end, (start + end) / 2, [pred[i], pred[j]]))
    regions = domain_regions(record)
    usable = defaultdict(list)
    for row in proposals:
        _, left, right, _ = row.seconds
        if not row.protected:
            usable[row.slot].append((left - .1, right + .1))
    for case in result:
        case["domain"] = domain_at(regions, case["time"])
        if case["kind"] == "overlap":
            case["action"] = "overlap"
        elif case["kind"] == "range_uncertain":
            case["action"] = "interval"
        elif any(a <= case["time"] <= b for a, b in usable[case["slot"]]):
            case["action"] = "boundary"
        else:
            case["action"] = "interval"
    return sorted({case["id"]: case for case in result}.values(), key=lambda case: (case["time"], case["id"]))
