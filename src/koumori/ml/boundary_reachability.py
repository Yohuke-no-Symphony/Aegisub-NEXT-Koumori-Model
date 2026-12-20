"""Post-selection diagnostics. Each reference is considered in isolation, never as a ranking input."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from operator import itemgetter

from .domains import known_intervals
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import SHORT_REPLY

TOLERANCE = .25 + 1e-8


def _original_edges(baseline, minimum):
    starts, ends = [], []
    for i, span in enumerate(baseline):
        first, last = (round(span[e] * FPS) for e in ("start", "end"))
        # Short replies cannot be edited but keeping them is always possible.
        starts.append((span["start"], span["slot"], i, min(last, first + minimum), True))
        ends.append((span["end"], span["slot"], i, last, True))
    return starts, ends


def _index(table, expanded):
    starts, ends = _original_edges(table.baseline, table.minimum)
    for op, supported in zip(table.options, table.supported, strict=True):
        if op.extra and not expanded:
            continue
        if op.kind == "join":
            # A join is indivisible. Neither side can be combined with edits to either original.
            key = -1 - op.index
            starts.append((op.first / FPS, op.slot, key, op.first, supported))
            ends.append((min(table.duration, op.last / FPS), op.slot, key, op.last, supported))
            continue
        if op.kind in ("start", "split"):
            start = op.left if op.kind == "start" else op.right
            starts.append((start / FPS, op.slot, op.index, op.occupied[1] + table.minimum, supported))
        if op.kind in ("end", "split"):
            end = op.right if op.kind == "end" else op.left
            ends.append((min(table.duration, end / FPS), op.slot, op.index, op.occupied[0], supported))
    return sorted(starts), sorted(ends)


def _near(entries, time, slot):
    lo = bisect_left(entries, time - TOLERANCE, key=itemgetter(0))
    hi = bisect_right(entries, time + TOLERANCE, key=itemgetter(0))
    return [entry for entry in entries[lo:hi] if slot is None or entry[1] == slot]


def _matched(entries, ref, slot):
    return any(abs(end - ref["end"]) <= TOLERANCE for _, _, end in _near(entries, ref["start"], slot))


def _diagnosis(ref, slot, selected, starts, ends):
    if _matched(selected, ref, slot):
        return "matched"
    left = _near(starts, ref["start"], slot)
    right = _near(ends, ref["end"], slot)
    if not left:
        return "missing_start" if right else "missing_both"
    if not right:
        return "missing_end"
    reason = "incompatible"
    for _, _, row, minimum, start_ok in left:
        for _, _, other, stop, end_ok in right:
            if row == other and minimum <= stop:
                if start_ok and end_ok:
                    return "not_selected"
                reason = "acoustic_filter"
    return reason


def diagnose(table, references, predictions, *, expanded=True, by_slot=False):
    """Check compatible edits, including middle phrases between two breaks, without enumerating paths."""
    starts, ends = _index(table, expanded)
    selected = sorted((s["start"], s["slot"], s["end"]) for s in predictions)
    return [_diagnosis(r, r["slot"] if by_slot else None, selected, starts, ends) for r in references]


def diagnose_pauses(parents, candidates, cutoff, references, predictions, *, by_slot=False):
    """Distinguish a missing pair from a rejected pair or an unnecessary cut after selection."""
    starts, ends = _original_edges(parents, SHORT_REPLY)
    for i, release, onset, logit in candidates:
        supported = cutoff is not None and logit > cutoff
        slot = parents[i]["slot"]
        starts.append((onset / FPS, slot, i, onset + SHORT_REPLY, supported))
        ends.append((release / FPS, slot, i, release, supported))
    starts.sort()
    ends.sort()
    selected = sorted((s["start"], s["slot"], s["end"]) for s in predictions)
    original = sorted((s["start"], s["slot"], s["end"]) for s in parents)
    result = []
    for ref in references:
        slot = ref["slot"] if by_slot else None
        reason = _diagnosis(ref, slot, selected, starts, ends)
        if reason == "acoustic_filter":
            reason = "uncalibrated" if cutoff is None else "below_cutoff"
        elif reason == "not_selected" and _matched(original, ref, slot):
            reason = "split_original"
        result.append(reason)
    return result


def explain_regression(history, saved, diagnostics, listening, arms):
    """Report where targets became unavailable after selection. Keep the two annotation types separate."""
    for row, table, _ in history:
        key = row["id"]
        targets = {"editorial": known_intervals(row, row["segments"]),
                   "acoustic": row.get("annotations", {}).get("acoustic", []),
                   "listening": listening.get(key, {}).get("phrases", [])}
        for arm in arms:
            diagnostics[key][arm]["reachability"] = {
                name: dict(Counter(diagnose(table, refs, saved[key][arm], expanded=arm == "R2",
                                            by_slot=name == "acoustic")))
                for name, refs in targets.items() if refs}
