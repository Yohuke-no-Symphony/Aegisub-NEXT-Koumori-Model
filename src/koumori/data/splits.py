"""Deterministic source-group splitting; no window-level random partitioning."""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from .media import stable_id


def source_groups(media: list[dict], audio_links: list[dict], overrides: list[list[str]]) -> dict[str, str]:
    parents = {item["project"]: item["project"] for item in media}
    projects = {item["id"]: item["project"] for item in media}
    def find(value: str) -> str:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value
    def union(left: str, right: str) -> None:
        a, b = sorted((find(left), find(right)))
        parents[b] = a
    for link in audio_links:
        union(projects[link["left_recording_id"]], projects[link["right_recording_id"]])
    for group in overrides:
        for project in group:
            if project not in parents:
                raise ValueError(f"Unknown source group override project: {project}")
            union(group[0], project)
    members: dict[str, list[str]] = defaultdict(list)
    for project in parents:
        members[find(project)].append(project)
    identifiers = {root: stable_id("source", "\n".join(sorted(values))) for root, values in members.items()}
    return {item["id"]: identifiers[find(item["project"])] for item in media}


def training_sources(project: Path) -> frozenset[str]:
    path = project / "data/training-sources.json"
    if path.is_symlink():
        raise ValueError("Training source selection must be a local file.")
    if not path.exists():
        return frozenset()
    obj = json.loads(path.read_bytes())
    if (not isinstance(obj, dict) or type(obj.get("schema_version")) is not int or obj["schema_version"] != 1
            or not isinstance(obj.get("media_sha256"), list)
            or any(not isinstance(key, str) or not re.fullmatch("[0-9a-f]{64}", key) for key in obj["media_sha256"])):
        raise ValueError("Invalid training-sources.json; expected a list of complete media SHA-256 values.")
    return frozenset(obj["media_sha256"])


def _training_groups(records: list[dict], required: frozenset[str]) -> set[str]:
    if not required:
        return set()
    groups = {r["media_sha256"]: r["source_group_id"] for r in records if r.get("media_sha256") in required}
    if missing := required - groups.keys():
        raise ValueError(f"Missing training-only media: {sorted(missing)}")
    return set(groups.values())


def verify_training_sources(records: list[dict], required: frozenset[str]) -> None:
    groups = _training_groups(records, required)
    if groups and any(row["split"] != "train" and row["source_group_id"] in groups for row in records):
        raise ValueError("Prepared split conflicts with a training-only source group. Prepare a new version.")


def split_groups(recordings: list[dict], segments: list[dict], ratios: dict[str, float], seed: int,
                 *, minimum_holdout_groups: int = 1, minimum_train_singing_fraction: float = 0.0,
                 train_only: frozenset[str] = frozenset()) -> dict[str, str]:
    """Balance whole sources across duration and authored domain intervals without model outcomes."""
    names = ("train", "validation", "test")
    if abs(sum(ratios.values()) - 1.0) > 1e-9 or set(ratios) != set(names) or any(value <= 0 for value in ratios.values()):
        raise ValueError("Split ratios must contain positive train, validation, test and sum to one")
    if minimum_holdout_groups < 1 or not 0 <= minimum_train_singing_fraction < 1:
        raise ValueError("Invalid group/domain split constraints")
    record_groups = {recording["id"]: recording["source_group_id"] for recording in recordings}
    features: dict[str, list[float]] = {}
    for recording in recordings:
        vector = features.setdefault(recording["source_group_id"], [0.0] * 5 + [1.0])
        coverage = sum(interval["end"] - interval["start"] for interval in recording["known_ranges"])
        vector[0] = max(vector[0], coverage)
    for segment in segments:
        vector = features[record_groups[segment["recording_id"]]]
        domain = segment["domain"]
        if domain in ("speech", "singing"):
            index = 1 if domain == "speech" else 2
            vector[index] += segment["end"] - segment["start"]
            vector[index + 2] += 1
    keys = sorted(features)
    if len(keys) < 1 + 2 * minimum_holdout_groups:
        raise ValueError(f"At least {1 + 2 * minimum_holdout_groups} independent source groups are required")
    fixed = _training_groups(recordings, train_only)
    movable = [key for key in keys if key not in fixed]
    if len(movable) < 2 * minimum_holdout_groups:
        raise ValueError("Training-only groups leave too few independent holdout sources.")
    totals = [sum(features[key][index] for key in keys) for index in range(6)]
    weights = (4.0, 2.0, 3.0, 1.0, 1.0, 0.15)
    required_domains = [index for index in (3, 4) if sum(features[key][index] > 0 for key in keys) >= 3]
    targets = [[totals[index] * ratios[name] for index in range(6)] for name in names]
    minimum_groups = (1, minimum_holdout_groups, minimum_holdout_groups)

    def row_score(row: list[float], split: int, constrained: bool) -> float:
        result = sum(weights[index] * ratios[names[split]] * ((row[index] - targets[split][index]) / max(targets[split][index], 1.0)) ** 2
                     for index in range(6) if totals[index] > 0)
        if constrained:
            result += 1000.0 * max(0.0, minimum_groups[split] - row[5]) ** 2
            result += 1000.0 * sum(row[index] < 1 for index in required_domains)
            if split == 0 and totals[4] > 0:
                for index in (2, 4):
                    result += 1000.0 * max(0.0, minimum_train_singing_fraction - row[index] / totals[index]) ** 2
        return result

    def changed(row: list[float], remove: list[float] | None = None, add: list[float] | None = None) -> list[float]:
        return [value - (remove[index] if remove else 0.0) + (add[index] if add else 0.0) for index, value in enumerate(row)]

    rng = random.Random(seed)
    best: tuple[float, tuple[int, ...]] | None = None
    importance = {key: sum(features[key][index] / max(totals[index], 1.0) for index in range(5)) for key in keys}
    for restart in range(12):
        priorities = {key: importance[key] * (1.0 if restart == 0 else rng.uniform(0.65, 1.35)) for key in keys}
        order = sorted(keys, key=lambda key: (key not in fixed, -priorities[key], hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()))
        rows = [[0.0] * 6 for _ in names]
        assignment: dict[str, int] = {}
        for key in order:
            vector = features[key]
            choice = 0 if key in fixed else min(range(3), key=lambda split: (row_score(changed(rows[split], add=vector), split, False) - row_score(rows[split], split, False), split))
            assignment[key] = choice
            rows[choice] = changed(rows[choice], add=vector)
        for _ in range(50):
            scores = [row_score(row, split, True) for split, row in enumerate(rows)]
            improvement = 1e-12
            operation = None
            for key in movable:
                source = assignment[key]
                for target in range(3):
                    if target == source:
                        continue
                    left = changed(rows[source], remove=features[key])
                    right = changed(rows[target], add=features[key])
                    gain = scores[source] + scores[target] - row_score(left, source, True) - row_score(right, target, True)
                    if gain > improvement:
                        improvement, operation = gain, (key, None, source, target, left, right)
            for position, key in enumerate(movable):
                source = assignment[key]
                for other in movable[position + 1:]:
                    target = assignment[other]
                    if target == source:
                        continue
                    left = changed(rows[source], remove=features[key], add=features[other])
                    right = changed(rows[target], remove=features[other], add=features[key])
                    gain = scores[source] + scores[target] - row_score(left, source, True) - row_score(right, target, True)
                    if gain > improvement:
                        improvement, operation = gain, (key, other, source, target, left, right)
            if operation is None:
                break
            key, other, source, target, left, right = operation
            assignment[key] = target
            if other is not None:
                assignment[other] = source
            rows[source], rows[target] = left, right
        candidate = (sum(row_score(row, split, True) for split, row in enumerate(rows)), tuple(assignment[key] for key in keys))
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    assigned = {key: names[index] for key, index in zip(keys, best[1])}
    for split, name in enumerate(names):
        members = [key for key in keys if assigned[key] == name]
        if len(members) < minimum_groups[split] or any(not any(features[key][index] > 0 for key in members) for index in required_domains):
            raise ValueError("Whole-source constraints cannot be satisfied by the available source groups")
    if totals[4] > 0:
        for index in (2, 4):
            if sum(features[key][index] for key in keys if assigned[key] == "train") + 1e-9 < totals[index] * minimum_train_singing_fraction:
                raise ValueError("Available singing source groups cannot meet the requested training fraction")
    return assigned


def merge_ranges(ranges: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for item in sorted(ranges, key=lambda interval: (interval["start"], interval["end"])):
        if item["end"] <= item["start"]:
            continue
        if merged and item["start"] <= merged[-1]["end"] + 1e-8:
            merged[-1]["end"] = max(merged[-1]["end"], item["end"])
        else:
            merged.append({"start": item["start"], "end": item["end"]})
    return merged
