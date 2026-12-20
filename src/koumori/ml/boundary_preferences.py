"""Training-only preferences. Reviewed labels take precedence over positive-only listening evidence."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from .domains import known_intervals
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_supervision import _Intervals, _reference_target


@dataclass(frozen=True)
class Preferences:
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray
    pairs: np.ndarray
    summary: dict


def _edge_label(op, edges):
    old, new = (op.left, op.right) if op.kind == "end" else (op.right, op.left)
    matches = [t * FPS for t in edges[op.kind] if min(abs(old - t * FPS), abs(new - t * FPS)) <= 15]
    if len(matches) != 1:
        return None
    t = matches[0]
    if abs(old - t) <= 10 and abs(new - t) >= abs(old - t) + 10:
        return False
    if abs(new - t) <= 10 and abs(old - t) >= abs(new - t) + 10:
        return True
    return None


def _acoustic(op, references, edges):
    if op.kind in ("start", "end"):
        return _edge_label(op, edges)
    a, b = op.left / FPS, op.right / FPS
    single = any(x["start"] <= a - .15 and x["end"] >= b + .15 for x in references)
    release = [t for t in edges["end"] if abs(t - a) <= .2]
    attack = [t for t in edges["start"] if abs(t - b) <= .2]
    separate = len(release) == len(attack) == 1 and release[0] <= attack[0]
    if single == separate:
        return None
    return separate == (op.kind == "split")


def _preference(op, labels, reviewed, editorial, allowed, listening):
    first = min(op.first, op.left) / FPS
    last = max(op.last, op.right) / FPS
    if any(r["start"] < last and r["end"] > first for r in labels.get("unresolved_blind_ranges", [])):
        return None
    spans = reviewed.overlapping(first, last)
    markers = [m for m in labels.get("boundaries", []) if first <= m["time"] <= last]
    manual = [m for m in labels.get("edges", []) if first - .15 <= m["time"] <= last + .15]
    if (any(m["decision"] == "overlap" for m in markers)
            or any(t["slot"] != op.slot for t in spans + manual + markers)):
        return None
    if op.kind in ("join", "split"):
        choices = {m["decision"] for m in markers if op.left / FPS - .1 <= m["time"] <= op.right / FPS + .1}
        if choices:
            return ("human", op.kind in choices) if len(choices) == 1 and choices <= {"split", "join"} else None
    protected = any(r["start"] < last and r["end"] > first for r in labels.get("known_ranges", []))
    if spans or markers or manual or protected:
        sides = {k: [s[k] for s in spans] + [e["time"] for e in manual if e["edge"] == k] for k in ("start", "end")}
        decision = _acoustic(op, spans, sides)
        return ("human", decision) if decision is not None else None
    if listening:
        decision = _acoustic(op, listening["phrases"], listening)
        if decision is not None:
            return "listening", decision
        if any(first <= t <= last for k in ("start", "end") for t in listening[k]):
            return None
    if op.kind not in ("split", "join") or not any(r["start"] <= first and last <= r["end"] for r in allowed):
        return None
    spans = editorial.overlapping(first, last)
    if any(a["end"] > b["start"] for a, b in pairwise(spans)):
        return None
    target = _reference_target(op, spans, "editorial")
    if target and target[1] >= 0:
        return "editorial", bool(target[1]) == (op.kind == "split")
    return None


def prepare_preferences(outputs, *, listening=None):
    """Build edit-vs-keep comparisons and within-phrase winner/loser pairs from train only."""
    features, targets, keys, sources, kinds, groups = [], [], [], [], [], []
    seen = set()
    for record, table in outputs:
        key = record["id"]
        if (key in seen or record["split"] != "train"
                or any(s["label_quality"] != "checked_gold" for s in record["segments"])):
            raise ValueError("Expected distinct verified training recordings for preference learning.")
        seen.add(key)
        labels = record.get("annotations", {})
        reviewed = _Intervals(labels.get("acoustic", []))
        editorial = _Intervals(known_intervals(record, record["segments"]))
        observations = (listening or {}).get(key)
        for op, vector in zip(table.options, table.features, strict=True):
            preference = _preference(op, labels, reviewed, editorial, record["known_ranges"], observations)
            if preference is None:
                continue
            source, decision = preference
            features.append(vector)
            targets.append(int(decision))
            sources.append(source)
            kinds.append(op.kind)
            groups.append(record["source_group_id"])
            keys.append((key, op.index, op.kind, source))
    if not features or listening and set(listening) - seen:
        raise ValueError("No matching training preferences or listening evidence from another pool.")
    # Voices with many near-identical alternatives must not dominate the training loss.
    by_key = defaultdict(lambda: ([], []))
    for i, key in enumerate(keys):
        by_key[key][targets[i]].append(i)
    pairs = []
    for negative, positive in by_key.values():
        if negative and positive:
            for i, loser in enumerate(negative):
                pairs.append((positive[i % len(positive)], loser))
    volume = Counter(groups)
    actions = Counter(kinds)
    reliability = {"human": 1., "listening": .5, "editorial": .1}
    weights = np.array([reliability[s] / volume[g] ** .5 for s, g in zip(sources, groups, strict=True)], np.float32)
    categories = defaultdict(list)
    for i, key in enumerate(zip(kinds, targets, strict=True)):
        categories[key].append(i)
    # Partially balance edit and keep within each action without letting rare edits dominate.
    for (action, _), indices in categories.items():
        weights[indices] *= actions[action] ** .25 / weights[indices].sum() ** .8
    summary = {"recordings": len(seen), "source_groups": len(volume), "preferences": len(targets),
               "pairs": len(pairs), "weak_only": "human" not in sources, "sources": dict(Counter(sources)),
               "positive": dict(Counter(k for k, t in zip(kinds, targets, strict=True) if t)),
               "negative": dict(Counter(k for k, t in zip(kinds, targets, strict=True) if not t))}
    return Preferences(np.stack(features), np.array(targets, np.float32), weights / weights.mean(),
                       np.array(pairs, np.int64).reshape(-1, 2), summary)
