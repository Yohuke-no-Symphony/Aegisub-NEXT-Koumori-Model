"""Sparse one-to-one subtitle and boundary metrics for long recordings."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, min_weight_full_bipartite_matching


def point_match_count(reference, predicted, tolerance: float) -> int:
    gold, candidate = sorted(reference), sorted(predicted)
    left, right, matches = 0, 0, 0
    while left < len(gold) and right < len(candidate):
        difference = candidate[right] - gold[left]
        if abs(difference) <= tolerance + 1e-8:
            matches += 1
            left += 1
            right += 1
        elif difference < 0:
            right += 1
        else:
            left += 1
    return matches


def overlap_edges(reference: list[dict], predicted: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    events = []
    for source, intervals in enumerate((reference, predicted)):
        for index, interval in enumerate(intervals):
            events.append((interval["start"], 1, source, index))
            events.append((interval["end"], 0, source, index))
    active = (set(), set())
    rows, columns = [], []
    for _, begins, source, index in sorted(events):
        if not begins:
            active[source].discard(index)
            continue
        for other in sorted(active[1 - source]):
            rows.append(index if source == 0 else other)
            columns.append(other if source == 0 else index)
        active[source].add(index)
    return np.asarray(rows, dtype=np.int64), np.asarray(columns, dtype=np.int64)


def tolerance_match_count(reference: np.ndarray, predicted: np.ndarray, tolerance: float) -> int:
    if not len(reference) or not len(predicted):
        return 0
    ordering = np.argsort(predicted[:, 0], kind="stable")
    ordered_starts = predicted[ordering, 0]
    rows, columns = [], []
    for row, (start, end) in enumerate(reference):
        first = np.searchsorted(ordered_starts, start - tolerance - 1e-8, side="left")
        last = np.searchsorted(ordered_starts, start + tolerance + 1e-8, side="right")
        candidates = ordering[first:last]
        for column in candidates[np.abs(predicted[candidates, 1] - end) <= tolerance + 1e-8]:
            rows.append(row)
            columns.append(column)
    graph = csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(reference), len(predicted)))
    return int(np.count_nonzero(maximum_bipartite_matching(graph, perm_type="column") >= 0))


def boundary_metrics(reference: list[dict], predicted: list[dict]) -> dict:
    result = {}
    for edge in ("start", "end"):
        gold = sorted(item[edge] for item in reference)
        candidate = sorted(item[edge] for item in predicted)
        current = {"reference_count": len(gold), "predicted_count": len(candidate)}
        for tolerance in (0.02, 0.05, 0.1):
            left, right, matches = 0, 0, 0
            while left < len(gold) and right < len(candidate):
                difference = candidate[right] - gold[left]
                if abs(difference) <= tolerance + 1e-8:
                    matches += 1
                    left += 1
                    right += 1
                elif difference < 0:
                    right += 1
                else:
                    left += 1
            precision = matches / len(candidate) if candidate else 0.0
            recall = matches / len(gold) if gold else 0.0
            suffix = f"{round(tolerance * 1000)}ms"
            current.update({f"matches_{suffix}": matches, f"precision_{suffix}": precision,
                            f"recall_{suffix}": recall,
                            f"f1_{suffix}": 2 * precision * recall / max(precision + recall, 1e-9)})
        result[edge] = current
    return result


def interval_metrics(reference: list[dict], predicted: list[dict]) -> dict:
    gold = np.asarray([[item["start"], item["end"]] for item in reference], dtype=np.float64).reshape(-1, 2)
    candidate = np.asarray([[item["start"], item["end"]] for item in predicted], dtype=np.float64).reshape(-1, 2)
    rows, columns = overlap_edges(reference, predicted)
    matched_rows, matched_columns = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    if len(rows):
        intersection = np.minimum(gold[rows, 1], candidate[columns, 1]) - np.maximum(gold[rows, 0], candidate[columns, 0])
        union = np.maximum(gold[rows, 1], candidate[columns, 1]) - np.minimum(gold[rows, 0], candidate[columns, 0])
        iou = intersection / np.maximum(union, 1e-9)
        distance = np.abs(gold[rows] - candidate[columns]).sum(1)
        secondary = ((1 - iou) + np.minimum(distance, 100) * 1e-8) / (len(reference) + 1)
        costs = csr_matrix((np.concatenate([1 + secondary, np.full(len(reference), 3.0)]),
                           (np.concatenate([rows, np.arange(len(reference))]),
                            np.concatenate([columns, len(predicted) + np.arange(len(reference))]))),
                          shape=(len(reference), len(predicted) + len(reference)))
        matched_rows, matched_columns = min_weight_full_bipartite_matching(costs)
        valid = matched_columns < len(predicted)
        matched_rows, matched_columns = matched_rows[valid], matched_columns[valid]
    start_errors = candidate[matched_columns, 0] - gold[matched_rows, 0]
    end_errors = candidate[matched_columns, 1] - gold[matched_rows, 1]
    absolute_errors = np.concatenate([np.abs(start_errors), np.abs(end_errors)])
    intersection = np.minimum(gold[matched_rows, 1], candidate[matched_columns, 1]) - np.maximum(gold[matched_rows, 0], candidate[matched_columns, 0])
    union = np.maximum(gold[matched_rows, 1], candidate[matched_columns, 1]) - np.minimum(gold[matched_rows, 0], candidate[matched_columns, 0])
    result = {"reference_count": len(reference), "predicted_count": len(predicted), "matched_count": len(matched_rows),
              "mean_iou": float(np.mean(intersection / union)) if len(matched_rows) else 0.0,
              "boundary_mae_ms": float(absolute_errors.mean() * 1000) if len(matched_rows) else None,
              "boundary_p95_ms": float(np.quantile(absolute_errors, 0.95) * 1000) if len(matched_rows) else None,
              "mean_signed_start_ms": float(start_errors.mean() * 1000) if len(matched_rows) else None,
              "mean_signed_end_ms": float(end_errors.mean() * 1000) if len(matched_rows) else None,
              "diagnostic_assignment": "maximum_overlap_cardinality_then_iou",
              "boundaries": boundary_metrics(reference, predicted)}
    for tolerance in (0.02, 0.05, 0.1):
        matches = tolerance_match_count(gold, candidate, tolerance)
        precision = matches / len(predicted) if predicted else 0.0
        recall = matches / len(reference) if reference else 0.0
        suffix = f"{round(tolerance * 1000)}ms"
        result.update({f"precision_{suffix}": precision, f"recall_{suffix}": recall,
                       f"matches_{suffix}": matches,
                       f"f1_{suffix}": 2 * precision * recall / max(precision + recall, 1e-9)})
    return result
