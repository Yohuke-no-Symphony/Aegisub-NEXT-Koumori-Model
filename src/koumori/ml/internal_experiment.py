"""Evaluate three successive gap scorers on the same frozen single-speaker intervals."""

from __future__ import annotations

import json

from . import dual_experiment as dual
from .boundary_experiment import load_trial
from .boundary_ranking import THRESHOLD
from .internal_decode import ARMS, predict_internal, verify_internal, verify_trace
from .internal_features import STRIDE
from .internal_training import ROUNDS, export_internal, fit_internal, prepare_internal
from .pair_pauses import CONTEXT, MAX_GAP
from .phrase_candidates import MINIMUM_SIDE
from .phrase_inputs import PhraseInputs
from .transition_experiment import Transition, evaluate_transition, train_transition


def _source(inputs, trial):
    verified = dual.evaluate_dual(inputs, trial=trial)
    folder, source, control, _, _ = load_trial(inputs, dual.CONFIG.root(inputs), verified["trial"])
    payload = json.loads((folder / "listening.json").read_bytes()) if source["listening"] else None
    return folder, control, payload


def _changes(saved, traces, scores):
    if set(traces) != set(saved):
        raise ValueError("Internal trace coverage changed.")
    for key, spans in saved.items():
        verify_trace(spans, traces[key])
    base = scores["A0"]["editorial"]["all"]
    results = {}
    for arm in ARMS:
        current = scores[arm]["editorial"]["all"]
        cuts = [item for record in traces.values() for item in record[arm]]
        results[arm] = {
            "cuts": len(cuts), "split_parents": sum(len({c[0] for c in r[arm]}) for r in traces.values()),
            "gap_frames": sum(b - a for _, a, b, _ in cuts),
            "matches_delta": current["matches_250ms"] - base["matches_250ms"],
            "edits_delta": current["edits"] - base["edits"],
            "splits_delta": current["splits"] - base["splits"],
            "merges_delta": current["merges"] - base["merges"],
        }
    return results


CONFIG = Transition(
    name="internal", parent="dual", policy="internal-gap-ranking-v1", arms=ARMS,
    options={"rounds": list(ROUNDS), "stride": STRIDE, "min_side": CONTEXT,
             "gap_frames": [MINIMUM_SIDE, MAX_GAP], "threshold": THRESHOLD},
    source=_source, prepare=prepare_internal, fit=fit_internal, export=export_internal,
    predict=predict_internal, changes=_changes, verify=verify_internal, verify_trace=verify_trace)


def train_internal(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """Fit three checkpoints per seed using only the verified training pool."""
    return train_transition(CONFIG, inputs, trial=trial, epochs=epochs, replay=replay, listening=listening)


def evaluate_internal(inputs: PhraseInputs, *, trial=None):
    """Recompute all checkpoint comparisons without installing weights or changing project files."""
    return evaluate_transition(CONFIG, inputs, trial=trial)
