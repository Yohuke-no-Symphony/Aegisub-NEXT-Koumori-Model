"""An offline, reproducible comparison of internal joins, competing attacks and offset repairs."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

from . import pair_experiment as pair
from .boundary_experiment import load_trial
from .boundary_ranking import THRESHOLD
from .pair_samples import training_evidence
from .phrase_experiment import SEEDS
from .phrase_inputs import PhraseInputs
from .repair_decode import ARMS, MIN_MARGIN, repair
from .repair_training import fit_repair, prepare_repair
from .transition_experiment import Transition, evaluate_transition, train_transition
from .vocal_model import export_detector, score_frames

ALL_ARMS = ("A0", *ARMS)
POLICY = "local-transition-repair-v1"


def _source(inputs, trial):
    folder, source, control, _, _ = load_trial(inputs, pair._root(inputs), trial)
    if (source.get("decoder_policy") != pair.POLICY or source["primary_seed"] != SEEDS[0]
            or source["threshold"] != THRESHOLD or source["installed"]):
        raise ValueError("Incompatible paired pause experiment.")
    payload = json.loads((folder / "listening.json").read_bytes()) if source["listening"] else None
    return folder, control, payload


def _predict(inputs, model, values, raw, duration, reference=None):
    scores = score_frames(model, raw, inputs.frontend)
    segments, trace = repair(values, raw, inputs.decoder, duration, scores)
    error = 0.
    if reference is not None:
        expected = score_frames(reference, raw, inputs.frontend)
        error = float(np.max(np.abs(scores - expected)))
        if (not np.allclose(scores, expected, rtol=1e-5, atol=1e-5)
                or segments != repair(values, raw, inputs.decoder, duration, expected)[0]):
            raise ValueError("ONNX repair scores or intervals changed.")
    return segments, trace, error


def _changes(saved, traces, scores):
    """Count actual boundary edits separately from their effect on the editorial score."""
    if set(traces) != set(saved):
        raise ValueError("Repair trace coverage changed.")
    counts = Counter()

    def edges(spans):
        return Counter((s["slot"], side, s[side]) for s in spans for side in ("start", "end"))

    for key, spans in saved.items():
        original, joined, divided, final = (edges(spans[k]) for k in ALL_ARMS)
        cuts = len(spans["J2"]) - len(spans["J1"])
        trace = traces[key]
        if (joined - original or joined - divided or cuts > len(trace["pairs"])
                or (original - joined).total() != 2 * len(trace["joins"])
                or (divided - final).total() != len(trace["tails"])
                or (final - divided).total() != len(trace["tails"])
                or any(edge[1] != "end" for edge in divided - final)):
            raise ValueError("Repair trace and actual boundary changes disagree.")
        counts.update(J1=2 * len(trace["joins"]), J2=2 * cuts, J3=len(trace["tails"]))
    result = {}
    for before, arm in zip(ALL_ARMS[:-1], ARMS, strict=True):
        a, b = (scores[k]["editorial"]["all"] for k in (before, arm))
        result[arm] = {"changed_edges": counts[arm], "matches_delta": b["matches_250ms"] - a["matches_250ms"],
                       "edits_delta": b["edits"] - a["edits"], "splits_delta": b["splits"] - a["splits"],
                       "merges_delta": b["merges"] - a["merges"]}
    return result


def _prepare(pool, frontend, decoder, windows):
    return prepare_repair(pool, frontend, decoder, training_evidence(windows))


CONFIG = Transition(name="repair", parent="pair", policy=POLICY, arms=ARMS,
                    options={"threshold": THRESHOLD, "margin": MIN_MARGIN},
                    source=_source, prepare=_prepare, fit=fit_repair, export=export_detector,
                    predict=_predict, changes=_changes)


def train_repairs(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """Use only the original A0 intervals and listening manifest from the named pair trial."""
    return train_transition(CONFIG, inputs, trial=trial, epochs=epochs, replay=replay, listening=listening)


def evaluate_repairs(inputs: PhraseInputs, *, trial=None):
    """Recompute all repair scores and compare the primary replay against the archived control."""
    return evaluate_transition(CONFIG, inputs, trial=trial)
