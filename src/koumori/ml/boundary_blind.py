"""Resolve anonymous voice labels against the frozen baseline, never against a challenger."""

from collections import Counter, defaultdict

_GRID_HZ = 100

_EDGE_SECONDS = .25
_MIN_CONFIDENCE = .5


def _span(row):
    decision = row["decision"]
    if decision == "start":
        return row["start"], row["start"] + _EDGE_SECONDS
    if decision == "end":
        return row["end"] - _EDGE_SECONDS, row["end"]
    return row["start"], row["end"]


def _overlaps(a, b, span):
    return min(b, span["end"]) - max(a, span["start"]) > 1e-9


def _owner(row, baseline, overlaps):
    a, b = _span(row)
    if any(a <= t <= b for t in overlaps):
        return None
    active = [s for s in baseline if _overlaps(a, b, s)]
    slots = {s["slot"] for s in active}
    if len(slots) != 1:
        return None
    covered, last = 0., a
    for s in sorted(active, key=lambda s: s["start"]):
        if s.get("confidence", 1.) >= _MIN_CONFIDENCE:
            end = min(b, s["end"])
            covered += max(0., end - max(last, s["start"]))
            last = max(end, last)
    return slots.pop() if covered + 1e-9 >= (b - a) / 2 else None


def _merged_ranges(rows):
    ranges = []
    for row in sorted(rows, key=lambda r: r["start"]):
        if ranges and row["start"] <= ranges[-1]["end"]:
            ranges[-1]["end"] = max(ranges[-1]["end"], row["end"])
        else:
            ranges.append({"start": row["start"], "end": row["end"]})
    return ranges


def _key(row):
    decision = row.get("decision", row.get("edge", "acoustic"))
    if decision == "acoustic":
        return decision, row["slot"], row["start"], row["end"]
    return decision, row["slot"], row[decision] if decision in row else row["time"]


def _edge_frames(key, slot):
    decision, _, *points = key
    sides = ("start", "end") if decision == "acoustic" else (decision,)
    return [(side, slot, round(t * _GRID_HZ)) for side, t in zip(sides, points, strict=True)]


def resolve_blind(record: dict, baseline_segments: list[dict]) -> tuple[dict, dict]:
    """Build an in-memory supervision view from a fresh annotation snapshot and frozen A0 intervals.

    Blind voice numbers are local to a listening window. Require unique majority support on the
    verified interval or the voiced side of a single endpoint, then enforce a one-to-one mapping.
    The original reviews, annotation revision and editorial timeline remain untouched.
    """
    labels = record.get("annotations", {})
    blind = {_key(r): r for r in labels.get("reviews", [])
             if "blind_window" in r and r["decision"] in {"acoustic", "start", "end"}}
    stats = {"reviewed": len(blind), "resolved": 0, "remapped": 0, "unresolved": 0}
    if not blind:
        return record, stats

    acoustic, edges = labels.get("acoustic", []), labels.get("edges", [])
    originals = {_key(s): s for s in (*acoustic, *edges)}
    if not blind.keys() <= originals.keys():
        raise ValueError("Blind review does not match the original annotation snapshot.")
    fixed = [s for s in acoustic if _key(s) not in blind]
    fixed_edges = [s for s in edges if _key(s) not in blind]
    frames = Counter(f for key in originals.keys() - blind.keys() for f in _edge_frames(key, key[1]))
    markers = [s["time"] for s in labels.get("boundaries", []) if s["decision"] == "overlap"]
    owners, local, frozen = {}, defaultdict(set), defaultdict(set)
    for key, row in blind.items():
        slot = _owner(row, baseline_segments, markers)
        if slot is None:
            continue
        window = row["blind_window"]
        local[window, row["slot"]].add(slot)
        frozen[window, slot].add(row["slot"])
        owners[key] = slot
        frames.update(_edge_frames(key, slot))

    unresolved = []
    resolved = {**labels, "acoustic": fixed, "edges": fixed_edges}
    for key, row in blind.items():
        slot, window = owners.get(key), row["blind_window"]
        full = row["decision"] == "acoustic"
        a, b = _span(row)
        conflict = (slot is None or len(local[window, row["slot"]]) != 1 or len(frozen[window, slot]) != 1
                    or any(_overlaps(a, b, s) for s in acoustic if _key(s) != key)
                    or (full and any(a < s["time"] < b for s in edges))
                    or any(frames[f] > 1 for f in _edge_frames(key, slot)))
        if conflict:
            unresolved.append(row)
            continue
        resolved["acoustic" if full else "edges"].append({**originals[key], "slot": slot})
        stats["remapped"] += int(slot != row["slot"])
        stats["resolved"] += 1

    resolved["acoustic"].sort(key=lambda s: (s["start"], s["slot"]))
    resolved["edges"].sort(key=lambda s: (s["time"], s["slot"], s["edge"]))
    if unresolved:
        # A dropped positive must never become silence inside an exhaustively checked range.
        stats["unresolved"] = len(unresolved)
        blocked = _merged_ranges(unresolved)
        resolved["unresolved_blind_ranges"] = blocked
        resolved["known_ranges"] = [s for s in labels.get("known_ranges", [])
                                    if not any(s["start"] <= r["end"] and r["start"] < s["end"] for r in blocked)]
    return {**record, "annotations": resolved}, stats
