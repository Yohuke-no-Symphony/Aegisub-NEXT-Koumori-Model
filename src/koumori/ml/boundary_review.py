"""Training review sampling and audio-only windows for unaided labels."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict, deque

from ..data.annotations import BLIND_WINDOW_SECONDS
from .domains import known_intervals
from .metrics import overlap_edges
from .phrase_review import _case

_SINGING = {"early_end": "weak_tail", "weak": "weak_tail", "late_end": "late_end",
            "merge": "phrase_gap", "split": "fragmentation", "miss": "onset", "late_start": "onset",
            "early_start": "onset", "control": "singing_control"}


def control_cases(record, predictions):
    """Offer clean one-to-one matches for listening. No interval here becomes a label."""
    if record["split"] != "train":
        raise ValueError("Controls require training audio.")
    refs = known_intervals(record, record["segments"])
    ii, jj = overlap_edges(refs, predictions)
    refs_count, pred_count = Counter(ii.tolist()), Counter(jj.tolist())
    result = []
    for i, j in zip(ii, jj, strict=True):
        expected, actual = refs[i], predictions[j]
        if (refs_count[i] != 1 or pred_count[j] != 1 or actual.get("confidence", 1.) < .7
                or any(abs(actual[key] - expected[key]) > .1 + 1e-8 for key in ("start", "end"))):
            continue
        a, b = expected["start"], expected["end"]
        case = _case(record, "control", actual["slot"], a, b, (a + b) / 2, [actual])
        result.append({**case, "domain": expected.get("domain", record["domain"]), "action": "interval",
                       "suggested_start": actual["start"], "suggested_end": actual["end"],
                       "evidence": ["editorial_agreement"]})
    return result


def _reason(case):
    kind = case["kind"]
    if kind == "range_uncertain":
        return None
    if kind == "overlap":
        return "overlap"
    if case["domain"] == "singing":
        return _SINGING.get(kind)
    if case["domain"] == "speech":
        if case["end"] - case["start"] <= 1.:
            return "short_reply"
        return "speech"
    return None


def _sample(buckets, size, by_source):
    total_group, total_kind, total_pair = Counter(), Counter(), Counter()
    seen, chosen = set(), []
    while buckets and len(chosen) < size:
        def priority(pair):
            group, kind = pair
            if by_source:
                return total_group[group], total_pair[pair], total_kind[kind], group, kind
            return total_kind[kind], total_group[group], total_pair[pair], kind, group

        pair = min(buckets, key=priority)
        group, kind = pair
        case = buckets[pair].popleft()
        if not buckets[pair]:
            del buckets[pair]
        anchor = case["recording_id"], case["start"], case["end"]
        if anchor in seen:
            continue
        seen.add(anchor)
        chosen.append({**case, "selection_reason": kind})
        total_group[group] += 1
        total_kind[kind] += 1
        total_pair[pair] += 1
    return chosen


def representative_cases(records, cases):
    """Balance 72 singing reviews by source and six issue types, then 24 speech and overlap checks."""
    sources = {r["id"]: r["source_group_id"] for r in records if r["split"] == "train"}
    if len(sources) != len(records) or any(row["recording_id"] not in sources for row in cases):
        raise ValueError("Representatives require distinct audited training recordings.")
    singing, protection = defaultdict(deque), defaultdict(deque)
    by_id = {c["id"]: c for c in cases}
    for case in sorted(by_id.values(), key=lambda c: (c["kind"] != "control", c["id"])):
        reason = _reason(case)
        if reason is None:
            continue
        bucket = singing if reason in _SINGING.values() else protection
        bucket[sources[case["recording_id"]], reason].append(case)
    chosen = _sample(singing, 72, True) + _sample(protection, 24, False)
    result = []
    for index, case in enumerate(chosen, start=1):
        result.append({**case, "representative": True, "representative_rank": index})
        del by_id[case["id"]]
    for case in sorted(by_id.values(), key=lambda c: (c["recording_id"], c["time"], c["id"])):
        if case["kind"] != "control":
            result.append({**case, "representative": False, "representative_rank": None, "selection_reason": None})
    return result


def blind_windows(record, reviews):
    """Construct a deterministic time grid from audio identity, independent of ASS and model output."""
    if record["split"] not in ("train", "validation"):
        raise ValueError("Blind review requires training or validation audio.")
    existing = defaultdict(list)
    for row in reviews:
        if "blind_window" in row:
            existing[row["blind_window"]].append(row)
    result = []
    for window in range(math.ceil(record["duration_seconds"] / BLIND_WINDOW_SECONDS)):
        start = window * BLIND_WINDOW_SECONDS
        end = min(start + BLIND_WINDOW_SECONDS, record["duration_seconds"])
        item = {"recording_id": record["id"], "kind": "blind", "domain": "unknown", "action": "interval",
                "start": start, "end": end, "time": (start + end) / 2, "slot": 0, "blind_window": window,
                "predicted": []}
        previous = existing[window]
        for saved in previous:
            result.append({**item, "id": saved["case_id"]})
        if any(row["decision"] == "ignore" for row in previous):
            continue
        key = ["blind-v1", record["id"], record["media_sha256"], record["audio_sha256"], window, len(previous)]
        identifier = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        result.append({**item, "id": identifier})
    return result
