"""Agreement between two unaided AI listening passes. No human annotation is created or updated."""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict

from .metrics import point_match_count
from .phrase_metrics import _hits

TOLERANCE = .1
MARGIN = .15
_EDGES = ("start", "end")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _check_pass(items, duration):
    if not isinstance(items, list):
        raise TypeError("Expected a list of listening intervals.")
    for item in items:
        if not isinstance(item, list) or len(item) != 2 or item == [None, None]:
            raise ValueError("Expected two nullable endpoints with at least one observation.")
        a, b = item
        if (any(t is not None and (not _number(t) or not 0 <= t <= duration) for t in item)
                or a is not None and b is not None and a >= b):
            raise ValueError("Invalid local listening time.")


def agreement(window):
    """Match unambiguous edges one-to-one, preserving a phrase only if both passes paired its two edges."""
    start, length = window["origin"], window["duration"]
    readings = window["readings"]
    if not isinstance(readings, list) or len(readings) != 2:
        raise ValueError("Two independent listening passes are required.")
    for items in readings:
        _check_pass(items, length)
    result = {"start": [], "end": [], "phrases": []}
    pairs = {}
    for side, name in enumerate(_EDGES):
        a, b = [[(i, r[side]) for i, r in enumerate(items)
                 if r[side] is not None and MARGIN <= r[side] <= length - MARGIN] for items in readings]
        for i, x in a:
            matches = [(j, y) for j, y in b if abs(x - y) <= TOLERANCE + 1e-8]
            if len(matches) != 1:
                continue
            j, y = matches[0]
            if sum(abs(v - y) <= TOLERANCE + 1e-8 for _, v in a) != 1:
                continue
            time = round(start + (x + y) / 2, 6)
            result[name].append(time)
            pairs.setdefault((i, j), {})[name] = time
    result["phrases"] = [s for s in pairs.values() if len(s) == 2 and s["end"] - s["start"] >= MARGIN - 1e-8]
    return result


def _combine(parts):
    # Overlapping listening windows can expose the same onset more than once.
    data = {"start": [], "end": [], "phrases": []}
    for side in _EDGES:
        for t in sorted(x for p in parts for x in p[side]):
            if not data[side] or t - data[side][-1] > TOLERANCE + 1e-8:
                data[side].append(t)
    for row in sorted((s for p in parts for s in p["phrases"]), key=lambda s: s["start"]):
        if any(any(abs(s[k] - row[k]) <= TOLERANCE + 1e-8 for k in _EDGES) for s in data["phrases"]):
            continue
        data["phrases"].append(row)
    return data


def check_sources(train, validation):
    """Keep the optimization pool disjoint from development, even when IDs have changed."""
    for key in ("id", "source_group_id", "audio_sha256"):
        if {r[key] for r in train}.intersection(r[key] for r in validation):
            raise ValueError("Recording sources overlap between training and validation.")


def listening_sets(inputs, payload):
    """Validate identities against the active split and disallow historical-only and held-out sources."""
    if (not isinstance(payload, dict) or type(payload.get("schema_version")) is not int
            or payload["schema_version"] != 1 or payload.get("version") != inputs.version
            or payload.get("kind") != "ai_listening" or not isinstance(payload.get("windows"), list)
            or not payload["windows"]):
        raise ValueError("Invalid AI listening manifest or version.")
    pools = {"train": inputs.train, "validation": inputs.dev}
    lookup = {role: {r["id"]: r for r in rows} for role, rows in pools.items()}
    check_sources(inputs.train, inputs.dev)
    records = {role: defaultdict(list) for role in pools}
    seen = set()
    for window in payload["windows"]:
        if not isinstance(window, dict):
            raise TypeError("Expected an AI listening window.")
        role, key = window.get("split"), window.get("recording_id")
        if role not in ("train", "validation") or not isinstance(key, str):
            raise ValueError("Expected a split and recording ID in AI listening evidence.")
        record = lookup[role].get(key)
        a, duration = window.get("origin"), window.get("duration")
        if (not record or record["split"] != role or record["audio_sha256"] != window.get("audio_sha256")
                or not _number(a) or not _number(duration) or a < 0 or duration <= 0
                or a + duration > record["duration_seconds"] + 1 / 16000 or "readings" not in window):
            raise ValueError("Unverified audio, split or range in AI listening evidence.")
        identity = (key, a, duration)
        if identity in seen:
            raise ValueError("Duplicate listening window.")
        seen.add(identity)
        observed = agreement(window)
        excluded = window.get("exclude_training", False)
        if type(excluded) is not bool or (excluded and role != "train"):
            raise ValueError("Only training windows may be withheld from weak supervision.")
        if not excluded:
            records[role][record["id"]].append(observed)
    return {role: {k: _combine(parts) for k, parts in rows.items()} for role, rows in records.items()}


def listening_scores(references, predictions):
    """Positive-only diagnostic measured after selection. Do not infer false positives from unreviewed audio."""
    result = {}
    for key, gold in references.items():
        for arm, spans in predictions[key].items():
            stats = result.setdefault(arm, defaultdict(int))
            stats["phrases"] += len(gold["phrases"])
            stats["matches_250ms"] += _hits(gold["phrases"], spans)
            for side in _EDGES:
                stats[side + "s"] += len(gold[side])
                for ms in (100, 250):
                    stats[f"{side}_{ms}ms"] += point_match_count(gold[side], [s[side] for s in spans], ms / 1000)
    return {k: dict(v) for k, v in result.items()}


def listening_tails(references, predictions):
    """Diagnose offset direction on replay, using only mutually unique onset matches."""
    result = {}
    tolerance = .25 + 1e-8
    for key, gold in references.items():
        starts = sorted(gold["start"])
        for arm, spans in predictions[key].items():
            stats = result.setdefault(arm, dict.fromkeys(
                ("missing_start", "ambiguous", "on_time", "early", "late", "crossed_onset"), 0))
            ordered = sorted(spans, key=lambda x: x["start"])
            points = [s["start"] for s in ordered]
            for phrase in gold["phrases"]:
                left = bisect_left(points, phrase["start"] - tolerance)
                right = bisect_right(points, phrase["start"] + tolerance)
                if left == right:
                    stats["missing_start"] += 1
                    continue
                t = points[left]
                owners = bisect_right(starts, t + tolerance) - bisect_left(starts, t - tolerance)
                if right - left != 1 or owners != 1:
                    stats["ambiguous"] += 1
                    continue
                end = ordered[left]["end"]
                delta = end - phrase["end"]
                if abs(delta) <= tolerance:
                    stats["on_time"] += 1
                elif delta < 0:
                    stats["early"] += 1
                else:
                    stats["late"] += 1
                    # Ignore onsets indistinguishable from either edge of the overhang.
                    i = bisect_right(starts, phrase["end"] + TOLERANCE / 2)
                    if i < len(starts) and starts[i] < end - TOLERANCE / 2:
                        stats["crossed_onset"] += 1
    return result
