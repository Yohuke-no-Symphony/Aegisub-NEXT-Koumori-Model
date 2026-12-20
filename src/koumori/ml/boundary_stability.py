"""Report cross-seed stability on frozen development intervals. This never selects a model."""

from __future__ import annotations

from collections import Counter

from .boundary_decode import assign_lanes
from .boundary_evaluation import compact
from .boundary_listening import listening_scores, listening_tails
from .phrase_experiment import SEEDS
from .phrase_metrics import score_phrases


def _components(tracks):
    ordered = sorted(((s, i) for i, track in enumerate(tracks) for s in track),
                     key=lambda x: (x[0]["slot"], x[0]["start"], x[0]["end"]))
    current, slot, end = None, None, 0.
    for s, i in ordered:
        if slot != s["slot"] or s["start"] >= end:
            if current is not None:
                yield current
            current = [[] for _ in tracks]
            slot, end = s["slot"], s["end"]
        end = max(end, s["end"])
        current[i].append(s)
    if current is not None:
        yield current


def consensus(original, predictions):
    """Vote on whole sets of overlapping intervals within one voice, never on unpaired endpoints."""
    if len(predictions) != len(SEEDS):
        raise ValueError("Expected the three frozen seed predictions.")
    majority, unanimous = [], []
    stats = dict.fromkeys(("unanimous_edit", "majority_edit", "majority_keep", "conflict"), 0)
    for group in _components([original, *predictions]):
        if any(not track for track in group):
            raise ValueError("Ranking cannot create or remove an entire voice component.")
        keys = [tuple((s["start"], s["end"]) for s in track) for track in group]
        winner, count = Counter(keys[1:]).most_common(1)[0]
        if count == len(predictions) and winner == keys[0]:
            decision = "unchanged"
        elif count == len(predictions):
            decision = "unanimous_edit"
        elif count == 1:
            decision = "conflict"
        else:
            decision = "majority_keep" if winner == keys[0] else "majority_edit"
        if decision in stats:
            stats[decision] += 1
        chosen = group[keys.index(winner)] if count > 1 else group[0]
        majority.extend(dict(s) for s in chosen)
        unanimous.extend(dict(s) for s in (chosen if count == len(predictions) else group[0]))
    return assign_lanes(majority), assign_lanes(unanimous), stats


def stability_report(dev, validation, arms, listening):
    """Compare two prespecified agreement rules using only development data after selection."""
    result = {}
    seeds = [validation[str(k)] for k in SEEDS]
    for arm in arms:
        totals, voted = Counter(), {}
        for record in dev:
            key = record["id"]
            original = seeds[0][key]["A0"]
            if any(seed[key]["A0"] != original for seed in seeds):
                raise ValueError("Ranking baseline changed between seeds.")
            majority, unanimous, stats = consensus(original, [seed[key][arm] for seed in seeds])
            voted[key] = {"majority": majority, "unanimous": unanimous}
            totals.update(stats)
        scores = {rule: compact(score_phrases([(row, voted[row["id"]][rule]) for row in dev]))["all"]
                  for rule in ("majority", "unanimous")}
        result[arm] = {"counts": dict(totals), "editorial": scores, "listening": listening_scores(listening, voted),
                       "tails": listening_tails(listening, voted)}
    return {"used_for_selection": False, "validation": result}
