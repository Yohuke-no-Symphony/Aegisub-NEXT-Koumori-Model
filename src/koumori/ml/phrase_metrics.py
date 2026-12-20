"""One-to-one scoring for two independent kinds of annotation on a fixed timeline."""

from __future__ import annotations

import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import defaultdict

import numpy as np

from .candidate_comparison import COMPARISON_TOLERANCE, MAXIMUM_RECORDING_IOU_DROP
from .decoder_sweep import _union_seconds
from .domains import EVALUATION_PROTOCOL, domain_regions, evaluation_views, known_intervals
from .metrics import interval_metrics, overlap_edges, point_match_count, tolerance_match_count
from .phrase_candidates import alternatives
from .phrase_review import assignments, reviewed_predictions


def _hits(gold, pred):
    def times(items):
        return np.asarray([[s["start"], s["end"]] for s in items], dtype=float).reshape(-1, 2)

    return tolerance_match_count(times(gold), times(pred), .25)


def _seconds(items):
    return _union_seconds(items, 0, float("inf"))


def proposal_limit(gold, baseline, options, *, view=None):
    """Optimistic ceiling before learned offsets. Mutually exclusive edits may coexist only in this diagnostic."""
    extra = []
    for row in options:
        if row.protected:
            continue
        item = baseline[row.index]
        if row.split:
            extra.append({**item, "end": baseline[row.index + 1]["end"]})
        else:
            _, left, right, _ = row.seconds
            extra.extend([{**item, "end": left}, {**item, "start": right}])
    if view is not None:
        baseline, _ = reviewed_predictions(view, gold, baseline)
        _, intersecting = overlap_edges(gold, extra)
        extra = [extra[i] for i in sorted(set(intersecting.tolist()))]
    expanded = sorted(baseline + extra, key=lambda span: span["start"])
    starts = [span["start"] for span in expanded]
    ends = sorted(span["end"] for span in expanded)
    radius = .25 + 1e-8
    no_span, no_start, no_end = [], [], []
    for i, target in enumerate(gold):
        start, end = target["start"], target["end"]
        left, right = bisect_left(starts, start - radius), bisect_right(starts, start + radius)
        if left == right:
            no_start.append(i)
        if bisect_left(ends, end - radius) == bisect_right(ends, end + radius):
            no_end.append(i)
        if not any(abs(span["end"] - end) <= radius for span in expanded[left:right]):
            no_span.append(i)
    return {"reference_count": len(gold), "baseline_250ms": _hits(gold, baseline),
            "upper_bound_250ms": _hits(gold, expanded), "no_matching_span": no_span,
            "no_start": no_start, "no_end": no_end}


def proposal_diagnostics(outputs, decoder):
    """Inspect candidate availability only after training. Never use annotations to generate candidates."""
    editorial, acoustic = {}, {}
    for record, values in outputs:
        if record["split"] != "validation" or record["id"] in editorial:
            raise ValueError("Expected distinct validation recordings for proposal diagnostics.")
        baseline, options, _ = alternatives(values, decoder, record["duration_seconds"])
        targets = known_intervals(record, record["segments"])
        editorial[record["id"]] = proposal_limit(targets, baseline, options, view=record)
        if labels := record.get("annotations", {}).get("acoustic"):
            acoustic[record["id"]] = proposal_limit(labels, baseline, options)
    return {"editorial": editorial, "acoustic": acoustic or None, "position_correction": False,
            "mutually_exclusive_edits_counted": True, "used_for_selection": False}


def _isolated(gold, pred):
    rows, cols = overlap_edges(gold, pred)
    unique = (np.bincount(rows)[rows] == 1) & (np.bincount(cols)[cols] == 1)
    pairs = zip(rows[unique], cols[unique], strict=True)
    delta = np.asarray([[abs(gold[i][k] - pred[j][k]) * 1000 for k in ("start", "end")] for i, j in pairs])
    return {"count": len(delta), "median_ms": float(np.median(delta)) if len(delta) else None,
            "p95_ms": float(np.quantile(delta, .95)) if len(delta) else None,
            **{k + "_p95_ms": float(np.quantile(delta[:, i], .95)) if len(delta) else None
               for i, k in enumerate(("start", "end"))}}


def _intersections(items, ranges):
    rows, cols = overlap_edges(items, ranges)
    return [{"start": max(items[i]["start"], ranges[j]["start"]),
             "end": min(items[i]["end"], ranges[j]["end"])} for i, j in zip(rows, cols, strict=True)]


def _metrics(gold, pred, *, ranges=None, uncertain=0):
    metrics = interval_metrics(gold, pred)
    hits = _hits(gold, pred)
    refs, outputs = assignments(gold, pred)
    splits = sum(max(0, len(x) - 1) for x in refs)
    merges = sum(max(0, len(x) - 1) for x in outputs)
    missing = sum(not x for x in refs)
    extra = sum(not x for x in outputs)
    shifted = 0
    for target, links in zip(gold, refs, strict=True):
        if len(links) == 1 and len(outputs[links[0]]) == 1:
            shifted += sum(abs(target[edge] - pred[links[0]][edge]) > .1 + 1e-8 for edge in ("start", "end"))
    # Endpoints stay intact for matching. Only duration integrals exclude unreviewed audio.
    timed = pred if ranges is None else _intersections(pred, ranges)
    expected = _seconds(gold)
    surplus = max(0., _seconds(gold + timed) - expected)
    return {**{k: v for k, v in metrics.items() if k != "boundaries"},
            "isolated_pairs": _isolated(gold, pred),
            "matches_250ms": hits, "f1_250ms": 2 * hits / max(1, len(gold) + len(pred)),
            "splits": splits, "merges": merges, "missing": missing, "extra": extra, "shifted_edges": shifted,
            "edits": missing + extra + splits + merges + shifted, "extra_seconds": surplus,
            "range_uncertain": uncertain, "reference_seconds": expected,
            "covered_seconds": max(0., _seconds(timed) - surplus)}


def _summarize(records):
    totals = {key: sum(row[key] for row in records.values()) for key in
              ("reference_count", "predicted_count", "matched_count", "matches_50ms", "matches_100ms", "matches_250ms",
               "splits", "merges", "missing", "extra", "shifted_edges", "edits", "extra_seconds", "reference_seconds",
               "covered_seconds", "range_uncertain")}
    counts = totals["reference_count"]
    return {**totals, **{key: float(np.mean([row[key] for row in records.values()]))
                         for key in ("mean_iou", "f1_50ms", "f1_100ms", "f1_250ms")},
            "coverage": totals["covered_seconds"] / totals["reference_seconds"] if counts else None,
            "edits_per_100": totals["edits"] * 100 / counts if counts else None, "recordings": records}


def _score_edges(labels, predictions, result):
    for edge, counts in result.items():
        references = {(s["slot"], s[edge]) for s in labels.get("acoustic", [])}
        references.update((s["slot"], s["time"]) for s in labels.get("edges", []) if s["edge"] == edge)
        counts["references"] += len(references)
        for slot in {slot for slot, _ in references}:
            expected = [t for s, t in references if s == slot]
            actual = [p[edge] for p in predictions if p["slot"] == slot]
            for ms in (50, 100, 250):
                counts[f"matches_{ms}ms"] += point_match_count(expected, actual, ms / 1000)


def _blind_recall(labels, predictions, result):
    """Include every blinded reference, even if the parent missed the voice or its slot was ambiguous."""
    rows = [r for r in labels.get("reviews", []) if "blind_window" in r]
    phrases = [r for r in rows if r["decision"] == "acoustic"]
    result["phrases"]["references"] += len(phrases)
    result["phrases"]["matches_250ms"] += _hits(phrases, predictions)
    for edge in ("start", "end"):
        expected = [r[edge] for r in rows if r["decision"] in (edge, "acoustic")]
        if expected:
            result[edge]["references"] += len(expected)
            actual = [p[edge] for p in predictions]
            for ms in (50, 100, 250):
                result[edge][f"matches_{ms}ms"] += point_match_count(expected, actual, ms / 1000)


def score_phrases(outputs: list[tuple[dict, list[dict]]], *, protocol: str = EVALUATION_PROTOCOL) -> dict:
    """Score only validation recordings. Sparse positive labels have recall but no negative supervision."""
    if not outputs or any(r["split"] != "validation" for r, _ in outputs):
        raise ValueError("A non-empty validation pool is required.")
    if protocol not in (EVALUATION_PROTOCOL, "contained-v1"):
        raise ValueError("Unknown phrase evaluation protocol.")
    revised = protocol == EVALUATION_PROTOCOL
    tracks = {"editorial": defaultdict(dict), "acoustic": defaultdict(dict)}
    edges = {k: {"references": 0, "matches_50ms": 0, "matches_100ms": 0, "matches_250ms": 0}
             for k in ("start", "end")}
    positives = {"references": 0, "matches_250ms": 0}
    blind = {"phrases": positives.copy(), **{name: data.copy() for name, data in edges.items()}}
    identity = {}
    for record, predictions in outputs:
        identifier = record["id"]
        if identifier in identity:
            raise ValueError("Duplicate recording in evaluation.")
        labels = record.get("annotations", {})
        _blind_recall(labels, predictions, blind)
        _score_edges(labels, predictions, edges)
        payload = [record["media_sha256"], record["segments"], record["known_ranges"], labels]
        identity[identifier] = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if labels.get("acoustic"):
            positives["references"] += len(labels["acoustic"])
            for slot in {r["slot"] for r in labels["acoustic"]}:
                positives["matches_250ms"] += _hits([r for r in labels["acoustic"] if r["slot"] == slot],
                                                    [r for r in predictions if r["slot"] == slot])
        for key, track in tracks.items():
            view = record
            if key == "acoustic":
                if not labels.get("known_ranges"):
                    continue
                view = {**record, "known_ranges": labels["known_ranges"], "segments": labels["acoustic"],
                        "domain": "unknown"}
            gold = known_intervals(view, view["segments"])
            if revised:
                pred, uncertain = reviewed_predictions(view, gold, predictions)
            else:
                pred, uncertain = known_intervals(view, predictions), []
            track["all"][identifier] = _metrics(gold, pred, ranges=view["known_ranges"], uncertain=len(uncertain))
            regions = domain_regions(view) if revised else []
            for domain, (expected, generated) in evaluation_views(view, pred, scoped=revised).items():
                if expected or generated:
                    ranges = [s for s in regions if s["domain"] == domain] if revised else None
                    track[domain][identifier] = _metrics(expected, generated, ranges=ranges)
    return {"evaluation_protocol": protocol, "reference_hashes": identity, "acoustic_positive_only": positives,
            **({"blind_recall": blind} if any(x["references"] for x in blind.values()) else {}),
            "acoustic_edges": edges,
            **{name: {scope: _summarize(data) for scope, data in track.items()} or None
               for name, track in tracks.items()}}


def compare_scores(parent: dict, candidate: dict) -> dict:
    """Preserve the deployed segmentation gates and protect manual acoustic evidence separately."""
    if parent.get("evaluation_protocol", "contained-v1") != candidate.get("evaluation_protocol", "contained-v1"):
        raise ValueError("Mismatched phrase evaluation protocol.")
    if parent["reference_hashes"] != candidate["reference_hashes"]:
        raise ValueError("Mismatched phrase evaluation references.")
    failures = []

    def protect(scope, key, a, b, allowed=0.):
        if b < a - allowed - COMPARISON_TOLERANCE:
            failures.append({"scope": scope, "metric": key, "baseline": a, "candidate": b})

    for track in ("editorial", "acoustic"):
        if not parent[track]:
            continue
        for scope in ("all", "speech", "singing"):
            if scope not in parent[track]:
                continue
            base = parent[track][scope]
            current = candidate[track].get(scope)
            if current is None and not base["reference_count"]:
                continue
            if not current or base["reference_count"] != current["reference_count"]:
                raise ValueError("Mismatched evaluation domain.")
            for key in ("f1_50ms", "mean_iou", "matches_50ms", "matched_count"):
                protect(f"{track}.{scope}", key, base[key], current[key])
            if scope == "all":
                for identifier, original in base["recordings"].items():
                    protect(f"{track}.{identifier}", "mean_iou", original["mean_iou"],
                            current["recordings"][identifier]["mean_iou"], MAXIMUM_RECORDING_IOU_DROP)
                for key in ("matches_250ms", "f1_100ms", "f1_250ms"):
                    protect(track, key, base[key], current[key])
                if base["coverage"] is not None:
                    protect(track, "coverage", base["coverage"], current["coverage"])
                if current["edits"] > base["edits"]:
                    failures.append({"scope": track, "metric": "edits",
                                     "baseline": base["edits"], "candidate": current["edits"]})
    key = "acoustic_positive_only"
    protect(key, "matches_250ms", parent[key]["matches_250ms"], candidate[key]["matches_250ms"])
    for track in ("acoustic_edges", "blind_recall"):
        for edge, counts in parent.get(track, {}).items():
            for metric, value in counts.items():
                protect(f"{track}.{edge}", metric, value, candidate[track][edge][metric])
    if candidate["editorial"]["all"]["f1_50ms"] <= parent["editorial"]["all"]["f1_50ms"]:
        failures.append({"scope": "editorial.all", "metric": "strict_improvement"})
    return {"eligible": not failures, "failures": failures}
