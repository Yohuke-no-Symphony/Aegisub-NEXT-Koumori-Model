"""Train an isolated release scorer while keeping all interval starts and identities frozen."""

from __future__ import annotations

import json

import numpy as np

from . import repair_experiment as repair
from .boundary_experiment import load_trial
from .export import file_hash
from .generation_workflow import _local
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_experiment import SEEDS
from .phrase_inputs import PhraseInputs
from .release_decode import ARMS, THRESHOLDS, apply_releases, proposals, verify_intervals
from .release_evaluation import release_errors
from .release_training import fit_release, prepare_releases
from .transition_experiment import Transition, evaluate_transition, train_transition
from .vocal_model import _logits, export_logits

POLICY = "local-release-ranking-v1"


def _source(inputs, trial):
    folder, source, control, _, _ = load_trial(inputs, repair.CONFIG.root(inputs), trial)
    if (source.get("decoder_policy") != repair.POLICY or source["primary_seed"] != SEEDS[0]
            or source["installed"] or any(source.get(k) != v for k, v in repair.CONFIG.options.items())
            or file_hash(_local(inputs.root, folder / "validation.json")) != source["validation_sha256"]
            or file_hash(_local(inputs.root, folder / "candidates.json")) != source["traces_sha256"]):
        raise ValueError("Incompatible repair experiment.")
    payload = json.loads((folder / "listening.json").read_bytes()) if source["listening"] else None
    return folder, control, payload


def export_release(model, data):
    return export_logits(model, data.features[data.mask])


def predict_release(inputs, model, values, raw, duration, reference=None, *, decode=apply_releases, transform=None):
    table = proposals(values, raw, inputs.frontend, inputs.decoder, duration)
    if transform is not None:
        transform(table.features)
    scores = _logits(model, table.features) if len(table.frames) else np.empty(0, np.float32)
    segments, trace = decode(table, scores)
    error = 0.
    if reference is not None and len(table.frames):
        expected = _logits(reference, table.features)
        error = float(np.max(np.abs(scores - expected)))
        if (not np.allclose(scores, expected, rtol=1e-5, atol=1e-5)
                or segments != decode(table, expected)[0]):
            raise ValueError("ONNX release scores or intervals changed.")
    return segments, trace, error


def _verify(spans):
    for arm in ARMS:
        verify_intervals(spans["A0"], spans[arm])
    for original, main, conservative in zip(spans["A0"], spans["E1"], spans["E2"], strict=True):
        if conservative != original and conservative != main:
            raise ValueError("Conservative release changes must be a subset of the main changes.")


def _changes(saved, traces, scores):
    if set(traces) != set(saved):
        raise ValueError("Release trace coverage changed.")
    result = {}
    for arm in ARMS:
        shifts = []
        for key, spans in saved.items():
            original, candidate = spans["A0"], spans[arm]
            expected = [(i, old, end) for i, old, end, _, _, strong in traces[key] if arm == "E1" or strong]
            actual = [(i, round(a["end"] * FPS), round(b["end"] * FPS))
                      for i, (a, b) in enumerate(zip(original, candidate, strict=True)) if a != b]
            if expected != actual:
                raise ValueError("Release trace and actual changes disagree.")
            shifts.extend((end - old) * 1000 / FPS for _, old, end in actual)
        a, b = (scores[k]["editorial"]["all"] for k in ("A0", arm))
        result[arm] = {"earlier": sum(x < 0 for x in shifts), "later": sum(x > 0 for x in shifts),
                       "changed_edges": len(shifts), "median_shift_ms": float(np.median(shifts)) if shifts else None,
                       "p95_absolute_shift_ms": float(np.quantile(np.abs(shifts), .95)) if shifts else None,
                       "matches_delta": b["matches_250ms"] - a["matches_250ms"], "edits_delta": b["edits"] - a["edits"]}
    return result


def release_diagnostic(references, validation):
    return {"release_errors": {seed: release_errors(references, spans) for seed, spans in validation.items()},
            "release_by_onset": {seed: release_errors(references, spans, by_start=True)
                                 for seed, spans in validation.items()}}


CONFIG = Transition(name="release", parent="repair", policy=POLICY, arms=ARMS,
                    options={"thresholds": list(THRESHOLDS)}, source=_source, prepare=prepare_releases,
                    fit=fit_release, export=export_release, predict=predict_release, changes=_changes, verify=_verify,
                    diagnostic=release_diagnostic)


def train_releases(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """Use only the original A0 intervals and listening manifest from the named repair trial."""
    return train_transition(CONFIG, inputs, trial=trial, epochs=epochs, replay=replay, listening=listening)


def evaluate_releases(inputs: PhraseInputs, *, trial=None):
    """Verify comparisons, frozen controls, interval topology and the actual number of shifted releases."""
    return evaluate_transition(CONFIG, inputs, trial=trial)
