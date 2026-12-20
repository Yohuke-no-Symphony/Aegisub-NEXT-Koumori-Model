"""Local examples with disjoint label masks for true acoustic edges and weak segmentation decisions."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from math import ceil, sqrt
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import maximum_filter1d

from .domains import domain_at, domain_regions, known_intervals
from .frontend import normalize
from .prediction_outputs import validate_prediction_outputs

RATE = 100
CORE = 160
CONTEXT = 40
WINDOW = CORE + 2 * CONTEXT
ACOUSTIC = 82
CHANNELS = ACOUSTIC + 4


@dataclass(frozen=True)
class BoundaryDataset:
    features: torch.Tensor
    targets: torch.Tensor
    masks: torch.Tensor
    bags: torch.Tensor
    peaks: torch.Tensor
    weights: torch.Tensor
    split: str
    groups: frozenset[str]
    recordings: frozenset[str]
    summary: dict

    def __len__(self):
        return len(self.features)


@dataclass(frozen=True)
class _Sample:
    frame: int
    slot: int
    kind: str
    domain: str
    begin: int = 0
    end: int = 0


def validate_features(raw, probabilities, frontend):
    if (frontend.get("featureCount") != ACOUSTIC or frontend.get("sampleRate") != 16000
            or frontend.get("hopSamples") != 160 or not isinstance(raw, np.ndarray)
            or raw.shape != (len(probabilities), ACOUSTIC) or raw.dtype != np.float32
            or not len(raw) or any(not np.isfinite(raw[k:k + 16384]).all() for k in range(0, len(raw), 16384))):
        raise ValueError("Require the original finite 82-channel acoustic feature grid at 10 ms.")
    for key in ("normalizationMean", "normalizationStd"):
        values = np.asarray(frontend[key])
        if (values.shape != (ACOUSTIC,) or not np.isfinite(values).all()
                or key == "normalizationStd" and np.any(values <= 0)):
            raise ValueError("Invalid frozen boundary feature normalization.")


def edit_mask(probabilities):
    """Bind the same function to each anonymous voice, keeping silence and competing voices fixed."""
    coverage = np.ascontiguousarray(probabilities[:, :, 0])
    nearby = maximum_filter1d(coverage, CORE + 1, axis=0, mode="constant")
    competing = maximum_filter1d(coverage, 11, axis=0, mode="constant") >= .5
    return (nearby >= .5) & (competing.sum(axis=1, keepdims=True) == competing)


def input_window(raw, probabilities, frontend, editable, start, slot):
    left, right = max(0, start - CONTEXT), min(len(raw), start + CORE + CONTEXT)
    output = np.zeros((CHANNELS, WINDOW), dtype=np.float32)
    region = slice(left - start + CONTEXT, right - start + CONTEXT)
    output[:ACOUSTIC, region] = normalize(raw[left:right], frontend).T
    output[ACOUSTIC:ACOUSTIC + 3, region] = probabilities[left:right, slot].T
    output[-1, region] = editable[left:right, slot]
    return output


def _frame(seconds, length):
    return min(length, max(0, round(seconds * RATE)))


def _reviewed(labels, length, slots):
    spans, masks, edges = [], [], set()
    for item in labels.get("known_ranges", []):
        masks.append((_frame(item["start"], length), _frame(item["end"], length)))
    for item in labels.get("acoustic", []):
        slot = item["slot"]
        a, b = (_frame(item[key], length) for key in ("start", "end"))
        spans.append((a, b, slot))
        edges.update(((a, slot, 1), (b, slot, 2)))
    for item in labels.get("edges", []):
        channel = {"start": 1, "end": 2}[item["edge"]]
        edges.add((_frame(item["time"], length), item["slot"], channel))
    if any(not 0 <= slot < slots for _, slot, _ in edges):
        raise ValueError("Human endpoint lies outside the available voice slots.")
    return spans, masks, sorted(edges)


def _protect_reviewed(labels, reviewed, editable, counts):
    length = len(editable)
    spans, _, edges = reviewed
    for first, last, owner in spans:
        for slot in range(editable.shape[1]):
            if owner != slot:
                editable[first:last, slot] = False
    for item in labels.get("boundaries", []):
        if item["decision"] == "overlap":
            frame = _frame(item["time"], length)
            editable[max(0, frame - 10):frame + 11] = False
    for t, slot, channel in edges:
        if editable[min(t, length - 1), slot]:
            counts["usable_start" if channel == 1 else "usable_end"] += 1


def _human_samples(labels, reviewed, values):
    spans, masks, edges = reviewed
    length, slots, _ = values.shape
    samples = []
    anchors = {(min(t, length - 1), slot) for t, slot, _ in edges}
    for a, b, slot in spans:
        anchors.update((t, slot) for t in range(a + CORE // 2, b, CORE))
    for a, b in masks:
        for t in range(a, b, CORE):
            for slot in range(slots):
                if np.any(values[t:min(b, t + CORE), slot, 0] >= .5):
                    anchors.add(((t + min(b, t + CORE)) // 2, slot))
    for frame, slot in sorted(anchors):
        samples.append(_Sample(frame, slot, "acoustic", "reviewed"))
    boundaries = labels.get("boundaries", [])
    for item in boundaries:
        decision, slot = item["decision"], item["slot"]
        if not 0 <= slot < slots:
            raise ValueError("Review decision outside the available voice slots.")
        if decision not in ("split", "join"):
            continue
        if any(abs(other["time"] - item["time"]) <= .1 and
               (other["decision"] == "overlap" or other["slot"] == slot and other["decision"] != decision)
               for other in boundaries):
            continue
        center = _frame(item["time"], length)
        samples.append(_Sample(center, slot, "manual_" + decision, "reviewed",
                               max(0, center - 40), min(length, center + 40)))
    return samples


def _mask_targets(reviewed, start, length, slot):
    targets = np.zeros((3, CORE), dtype=np.float32)
    masks = np.zeros_like(targets)
    spans, regions, edges = reviewed
    for a, b in regions:
        if b > start and a < start + CORE:
            masks[:, max(0, a - start):b - start] = 1
    for a, b, owner in spans:
        if owner == slot and b > start and a < start + CORE:
            inside = slice(max(0, a - start), b - start)
            targets[0, inside] = 1
            masks[:, inside] = 1
    for frame, owner, channel in edges:
        index = min(frame, length - 1) - start
        if owner == slot and 0 <= index < CORE:
            masks[channel, index] = targets[channel, index] = 1
    return targets, masks


def _weak_samples(record, values, editable, reviewed):
    """A wide bag can say 'a break exists' without assigning either acoustic endpoint to an ASS timestamp."""
    length = len(values)
    references = sorted(known_intervals(record, record["segments"]), key=lambda item: item["start"])
    ranges = [(_frame(r["start"], length), _frame(r["end"], length)) for r in record["known_ranges"]]
    spans, regions, edges = reviewed
    protected = regions + [(a, b) for a, b, _ in spans]
    protected.extend((_frame(r["start"], length), _frame(r["end"], length))
                     for r in record.get("annotations", {}).get("unresolved_blind_ranges", []))
    protected.extend((t - 10, t + 11) for t, _, _ in edges)
    for item in record.get("annotations", {}).get("boundaries", []):
        t = _frame(item["time"], length)
        protected.append((t - 10, t + 11))
    groups = defaultdict(list)

    def offer(a, b, decision, domain):
        if (b - a < 30 or not any(left <= a and b <= right for left, right in ranges)
                or any(left < b and right > a for left, right in protected)):
            return
        confidence = values[a:b, :, 0].mean(axis=0)
        owner = np.flatnonzero(confidence >= .35)
        if len(owner) != 1 or not editable[a:b, owner[0]].all():
            return
        slot = int(owner[0])
        groups[domain, decision].append(_Sample((a + b) // 2, slot, "weak_" + decision, domain, a, b))

    rows = [(_frame(row["start"], length), _frame(row["end"], length), row.get("domain", "unknown"))
            for row in references]
    # Avoid assigning a mixed editorial window to one voice based on its PIT number.
    overlap = set()
    last, index = -1, -1
    for i, (a, b, _) in enumerate(rows):
        if a < last:
            overlap.update((i, index))
        if b > last:
            last, index = b, i
    for i, (a, b, domain) in enumerate(rows):
        if i in overlap:
            continue
        center = (a + b) // 2
        offer(max(a + 35, center - CORE // 2), min(b - 35, center + CORE // 2), "join", domain)
    for i, ((a, b, domain), (c, d, other)) in enumerate(pairwise(rows)):
        if i in overlap or i + 1 in overlap or c - b > 80:
            continue
        offer(max(a, b - 40), min(d, c + 40), "split", domain if other == domain else "mixed")
    # Keep a time-stratified square-root sample from each recording, domain and decision.
    for candidates in groups.values():
        size = min(len(candidates), ceil(1.5 * sqrt(len(candidates))))
        for i in np.linspace(0, len(candidates) - 1, size, dtype=int):
            yield candidates[i]


def _listening_samples(record, entries, values, editable, reviewed, counts):
    """Keep local positive bags separate from verified frame masks, abstaining on competing voices."""
    labels = record.get("annotations", {})
    spans, masks, edges = reviewed
    length = len(values)
    regions = domain_regions(record)
    protected = masks + [(a, b) for a, b, _ in spans]
    protected.extend((_frame(r["start"], length), _frame(r["end"], length))
                     for r in labels.get("unresolved_blind_ranges", []))
    markers = [t for t, _, _ in edges] + [_frame(r["time"], length) for r in labels.get("boundaries", [])]
    for side in ("start", "end"):
        for seconds in entries.get(side, []):
            t = _frame(seconds, length)
            a, b = max(t - 5, 0), min(t + 6, length)
            low, high = (t, min(length, t + 25)) if side == "start" else (max(0, t - 25), t)
            if (high - low < 15 or any(left < b and right > a for left, right in protected)
                    or any(abs(t - m) <= 25 for m in markers)):
                counts["listening_skipped"] += 1
                continue
            active = values[low:high, :, 0] >= .5
            owners = np.flatnonzero(active.any(axis=0))
            if (len(owners) != 1 or active[:, owners[0]].mean() < .5 or not editable[a:b, owners[0]].all()):
                counts["listening_skipped"] += 1
                continue
            yield _Sample(t, int(owners[0]), "listening_" + side, domain_at(regions, seconds), a, b)


def prepare_boundary_training(outputs, frontend, *, split="train", listening=None) -> BoundaryDataset:
    """Materialize only local windows. The frozen features and model outputs remain unchanged."""
    if split not in ("train", "validation"):
        raise ValueError("Boundary examples require training or validation data.")
    if listening and split != "train":
        raise ValueError("AI listening targets are restricted to training recordings.")
    seen, groups, domains, peaks = set(), [], [], []
    features, targets, masks, bags, kinds = [], [], [], [], []
    counts = Counter()
    for record, values in outputs:
        validate_prediction_outputs([(record, values)], split)
        if (record["id"] in seen or any(t.get("label_quality") != "checked_gold" for t in record["segments"])
                or record["frame_count"] != len(values)):
            raise ValueError("Expected distinct checked recordings and matching frozen frames.")
        seen.add(record["id"])
        path = Path(record["features_path"])
        if path.is_symlink() or not path.is_file():
            raise ValueError("Expected a regular acoustic feature cache.")
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
        validate_features(raw, values, frontend)
        labels = record.get("annotations", {})
        reviewed = _reviewed(labels, len(values), values.shape[1])
        counts["manual_edges"] += len(reviewed[2])
        counts["manual_intervals"] += len(reviewed[0])
        counts["known_ranges"] += len(reviewed[1])
        editable = edit_mask(values)
        _protect_reviewed(labels, reviewed, editable, counts)
        samples = _human_samples(labels, reviewed, values)
        samples.extend(_weak_samples(record, values, editable, reviewed))
        if listening and record["id"] in listening:
            samples.extend(_listening_samples(record, listening[record["id"]], values, editable, reviewed, counts))
        for sample in samples:
            slot, center = sample.slot, sample.frame
            start = center - CORE // 2
            inputs = input_window(raw, values, frontend, editable, start, slot)
            y, mask = _mask_targets(reviewed, start, len(values), slot)
            mask *= inputs[-1, CONTEXT:-CONTEXT]
            y *= mask
            bag = np.zeros(CORE, np.float32)
            peak = np.zeros((2, CORE), np.float32)
            if sample.kind in ("listening_start", "listening_end"):
                channel = int(sample.kind == "listening_end")
                peak[channel, sample.begin - start:sample.end - start] = 1.
            elif sample.kind != "acoustic":
                bag[sample.begin - start:sample.end - start] = 1 if sample.kind.endswith("split") else -1
                bag *= inputs[-1, CONTEXT:-CONTEXT]
            if not np.any(mask) and not np.any(bag) and not np.any(peak):
                counts["protected_windows"] += 1
                continue
            features.append(inputs)
            targets.append(y)
            masks.append(mask)
            bags.append(bag)
            peaks.append(peak)
            kinds.append(sample.kind)
            groups.append(record["source_group_id"])
            domains.append(sample.domain)
            counts[sample.kind] += 1
    if listening and set(listening) - seen:
        raise ValueError("AI listening entries outside the audited training records.")
    if not features:
        raise ValueError(f"No usable {split} boundary windows.")
    volumes = Counter(zip(groups, domains, strict=True))
    weights = np.array([(4 if category in ("acoustic", "manual_split", "manual_join") else 1)
                        / sqrt(volumes[group, domain])
                        for group, domain, category in zip(groups, domains, kinds, strict=True)])
    strata = np.asarray(domains)
    if "speech" in domains and "singing" in domains:
        mass = weights[np.isin(strata, ("speech", "singing"))].sum() / 2
        for domain in ("speech", "singing"):
            subset = strata == domain
            weights[subset] *= mass / weights[subset].sum()
    summary = {k: counts[k] for k in ("manual_edges", "manual_intervals", "known_ranges", "manual_split", "manual_join",
                                      "weak_split", "weak_join", "protected_windows", "usable_start", "usable_end")}
    if listening:
        summary.update({k: counts[k] for k in ("listening_start", "listening_end", "listening_skipped")})
    summary.update(windows=len(features), recordings=len(seen), source_groups=len(set(groups)),
                   weak_only=not any(np.any(t[1:]) for t in targets), has_masks=any(np.any(m) for m in masks),
                   domains=dict(Counter(domains)))
    return BoundaryDataset(torch.from_numpy(np.stack(features)), torch.from_numpy(np.stack(targets)),
                           torch.from_numpy(np.stack(masks)), torch.from_numpy(np.stack(bags)),
                           torch.from_numpy(np.stack(peaks)),
                           torch.as_tensor(weights / weights.mean(), dtype=torch.float32), split,
                           frozenset(groups), frozenset(seen), summary)
