"""Join/split targets, keeping weak editorial segmentation separate from acoustic timing."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import dataclass
from itertools import accumulate, pairwise

import numpy as np
import torch

from .domains import known_intervals
from .phrase_candidates import FRAMES_PER_SECOND, LOCATION_RADIUS, Alternative, alternatives
from .prediction_outputs import validate_prediction_outputs


@dataclass(frozen=True)
class PhraseDataset:
    features: torch.Tensor
    split: torch.Tensor
    utility: torch.Tensor
    location: torch.Tensor
    location_mask: torch.Tensor
    scene: torch.Tensor
    weights: torch.Tensor
    summary: dict
    side_mask: torch.Tensor | None = None

    def __len__(self):
        return len(self.features)


class _Intervals:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda x: x["start"])
        self.starts = [r["start"] for r in self.rows]
        self.ends = list(accumulate((r["end"] for r in self.rows), max))

    def overlapping(self, start, end):
        first, stop = bisect_right(self.ends, start), bisect_left(self.starts, end)
        return [r for r in self.rows[first:stop] if r["end"] > start]


def _iou(first, last, ref):
    intersection = max(0., min(last, ref["end"]) - max(first, ref["start"]))
    return intersection / (max(last, ref["end"]) - min(first, ref["start"]))


def _offset(label, key, time):
    if label is not None:
        delta = (label[key] - time) * FRAMES_PER_SECOND / LOCATION_RADIUS
        if abs(delta) <= 1 + 1e-8:
            return delta
    return None


def _reference_target(row: Alternative, labels, source):
    first, left, right, last = row.seconds
    # Match the two flanks in time. PIT slot numbers in an ASS do not identify decoded speakers.
    flanks = [(max(first, left - .5), left), (right, min(last, right + .5))]
    matches = []
    for start, end in flanks:
        matching = [ref for ref in labels
                    if min(end, ref["end"]) - max(start, ref["start"]) >= .5 * (end - start)]
        if len(matching) > 1:
            return None
        matches.append(matching[0] if matching else None)
    a, b = matches
    split = a is not b
    offsets = None
    if source == "acoustic" and split:
        delta = (_offset(a, "end", left), _offset(b, "start", right))
        if any(value is not None for value in delta):
            offsets = delta
    if a is None or b is None:
        # A reviewed edge alone says nothing about a second phrase or an unreviewed pause.
        return (source, -1, (0., 0.), offsets, None) if offsets else None
    if split and a["end"] > b["start"]:
        return None
    joined = max(_iou(first, last, a), _iou(first, last, b)) / (1 + split)
    halves = [_iou(first, left, a), _iou(right, last, b)]
    divided = (sum(halves) if split else max(halves)) / 2
    scene = a.get("domain") if a.get("domain") == b.get("domain") else None
    return source, int(split), (joined, divided), offsets, scene


def _target(row, record, acoustic, editorial, exclusions):
    first, left, right, last = row.seconds
    metadata = record.get("annotations", {})
    reviews = [edge for edge in metadata.get("boundaries", []) if left - .1 <= edge["time"] <= right + .1]
    near = {edge["decision"] for edge in reviews if edge["slot"] == row.slot}
    offsets = []
    for edge, point in (("end", left), ("start", right)):
        labels = {item["time"] for item in metadata.get("edges", [])
                  if item["slot"] == row.slot and item["edge"] == edge and abs(item["time"] - point) <= .1 + 1e-8}
        if len(labels) > 1:
            exclusions["ambiguous"] += 1
            return None
        offsets.append((labels.pop() - point) * FRAMES_PER_SECOND / LOCATION_RADIUS if labels else None)
    single = any(v is not None for v in offsets)
    references = acoustic.overlapping(first, last)
    kind = "acoustic"
    if not references and not near and not single and not any(
            r["start"] < last and r["end"] > first for r in metadata.get("known_ranges", [])):
        if any(r["start"] < last and r["end"] > first for r in metadata.get("unresolved_blind_ranges", [])):
            exclusions["ambiguous"] += 1
            return None
        if not any(r["start"] <= first + 1e-8 and r["end"] >= last - 1e-8 for r in record["known_ranges"]):
            exclusions["unknown"] += 1
            return None
        references = editorial.overlapping(first, last)
        kind = "editorial"
    if (any(edge["decision"] == "overlap" for edge in reviews)
            or any(a["end"] > b["start"] for a, b in pairwise(references))):
        exclusions["overlap_veto"] += 1
        return None
    if len(near) > 1:
        exclusions["ambiguous"] += 1
        return None
    if kind == "acoustic":
        # All slots can veto an overlap, only the reviewed voice can supply an endpoint.
        references = [r for r in references if r["slot"] == row.slot]
    ref = _reference_target(row, references, kind)
    if single:
        prior = ref[3] if ref and ref[3] else (None, None)
        delta = tuple(v if v is not None else old for v, old in zip(offsets, prior, strict=True))
        if not ref or ref[1] == 0:
            ref = ("acoustic", -1, (0., 0.), delta, None)
        else:
            ref = (*ref[:3], delta, ref[4])
    if near:
        split = int("split" in near)
        offsets = ref[3] if ref and split else None
        return "manual", split, (1 - split, split), offsets, None
    if ref is None:
        exclusions["ambiguous"] += 1
    return ref


def prepare_phrase_training(outputs, decoder: dict) -> PhraseDataset:
    """Extract supervised alternatives once. Validation, test and unreviewed labels are never eligible."""
    features, targets, groups = [], [], []
    exclusions, seen, used = Counter(), set(), set()
    for record, values in outputs:
        validate_prediction_outputs([(record, values)], "train")
        key = record["id"]
        if key in seen or any(t.get("label_quality") != "checked_gold" for t in record["segments"]):
            raise ValueError("Require unique training recordings with verified editorial labels.")
        seen.add(key)
        acoustic = _Intervals(record.get("annotations", {}).get("acoustic", []))
        editorial = _Intervals(known_intervals(record, record["segments"]))
        _, candidates, inputs = alternatives(values, decoder, record["duration_seconds"])
        for row, vector in zip(candidates, inputs, strict=True):
            target = _target(row, record, acoustic, editorial, exclusions)
            if target:
                features.append(vector)
                targets.append(target)
                groups.append(record["source_group_id"])
                used.add(key)
    if not targets:
        raise ValueError("No reviewed, unambiguous training examples for phrase prediction.")
    sources, labels, utilities, locations, domains = zip(*targets, strict=True)
    by_source, volume = Counter(sources), Counter(groups)
    summary = {
        "examples": len(targets), "recordings": len(used), "source_groups": len(volume),
        "editorial": by_source["editorial"], "manual": by_source["manual"], "acoustic": by_source["acoustic"],
        "split": labels.count(1), "join": labels.count(0), "overlap_veto": exclusions["overlap_veto"],
        "skipped_unknown": exclusions["unknown"], "skipped_ambiguous": exclusions["ambiguous"],
        "localized": sum(d is not None for d in locations),
    }
    # Square-root discount for related windows and extra weight for independently reviewed evidence.
    weights = np.array([{"editorial": 1., "acoustic": 2., "manual": 4.}[source] / np.sqrt(volume[group])
                        for source, group in zip(sources, groups, strict=True)])
    edges = [d or (None, None) for d in locations]
    side_mask = torch.tensor([[v is not None for v in pair] for pair in edges])
    return PhraseDataset(features=torch.tensor(features, dtype=torch.float32),
                         split=torch.tensor(labels, dtype=torch.float32),
                         utility=torch.tensor(utilities, dtype=torch.float32),
                         location=torch.tensor([[v or 0. for v in pair] for pair in edges], dtype=torch.float32),
                         location_mask=side_mask.any(1), side_mask=side_mask,
                         scene=torch.tensor([{"singing": 1., "speech": 0.}.get(d, -1.) for d in domains]),
                         weights=torch.tensor(weights / weights.mean(), dtype=torch.float32), summary=summary)
