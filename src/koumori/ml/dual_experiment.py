"""Learn releases without an explicit distance prior and audit subtitle display independently."""

from __future__ import annotations

import json
from functools import partial

import numpy as np

from . import release_experiment as release
from .boundary_evaluation import compact, score_saved
from .boundary_experiment import load_trial
from .dual_decode import ARMS, LATER_MASS, LATER_SUPPORT, PROMINENCE, apply_dual, display_tracks, verify_dual
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS
from .phrase_inputs import PhraseInputs
from .release_decode import DIMENSION, MINIMUM_SUPPORT, THRESHOLDS
from .release_training import fit_release, prepare_releases
from .transition_experiment import Transition, evaluate_transition, train_transition


def _source(inputs, trial):
    verified = release.evaluate_releases(inputs, trial=trial)
    folder, source, control, _, _ = load_trial(inputs, release.CONFIG.root(inputs), verified["trial"])
    payload = json.loads((folder / "listening.json").read_bytes()) if source["listening"] else None
    return folder, control, payload


def remove_distance(features):
    """Mask the distance and Gaussian columns in training and inference, preserving initial weights."""
    if features.shape[-1] != DIMENSION:
        raise ValueError("Unexpected release feature layout.")
    features[..., -2:] = 0


def prepare_dual(outputs, frontend, decoder, windows):
    data = prepare_releases(outputs, frontend, decoder, windows)
    remove_distance(data.features)
    return data


def score_dual(records, saved, arms):
    """Use releases for human acoustic evidence and display intervals for editorial scoring."""
    display = {key: display_tracks(spans) for key, spans in saved.items()}
    scores = score_saved(records, saved, arms)
    subtitles = score_saved(records, display, arms)
    for arm in ARMS:
        scores[arm]["acoustic_as_display"] = compact(scores[arm])
        scores[arm]["editorial"] = subtitles[arm]["editorial"]
    return scores


def _verify_trace(spans, trace):
    for item in trace:
        if (not isinstance(item, dict) or "review" not in item or "later_frame" not in item
                or any(type(item.get(k)) is not int for k in ("index", "original_frame", "proposed_frame"))
                or item["later_frame"] is not None and type(item["later_frame"]) is not int
                or any(type(item.get(k)) not in (int, float) for k in ("mass", "spectral_support"))):
            raise ValueError("Invalid dual release trace.")
    changed = [i for i, (a, s) in enumerate(zip(spans["A0"], spans["D1"], strict=True)) if a["end"] != s["end"]]
    if changed != [item["index"] for item in trace]:
        raise ValueError("Dual release trace does not cover the actual edits.")
    for item in trace:
        s = spans["D1"][item["index"]]
        old, proposed, later = item["original_frame"], item["proposed_frame"], item["later_frame"]
        if (old != round(s["display_end"] * FPS) or proposed != round(s["end"] * FPS)
                or item["review"] != s["review"] or (later is not None) != (s["review"] == "competing_release")
                or later is not None and not proposed + 2 * LOCATION_RADIUS < later <= old - LOCATION_RADIUS
                or not THRESHOLDS[0] <= item["mass"] <= 1. + 1e-8
                or not MINIMUM_SUPPORT <= item["spectral_support"] <= 1.):
            raise ValueError("Dual release evidence changed.")


def _changes(saved, traces, scores):
    if set(traces) != set(saved):
        raise ValueError("Dual release trace coverage changed.")
    for key, spans in saved.items():
        _verify_trace(spans, traces[key])
    baseline = scores["A0"]["editorial"]["all"]
    results = {}
    for arm in ARMS:
        rows = [s for z in saved.values() for s in z[arm]]
        shifted = [(s["end"] - s["display_end"]) * 1000 for s in rows if s["end"] != s["display_end"]]
        display = scores[arm]["editorial"]["all"]
        raw = scores[arm]["acoustic_as_display"]["all"]
        results[arm] = {
            "changed_edges": len(shifted), "earlier": sum(t < 0 for t in shifted), "later": sum(t > 0 for t in shifted),
            "competing_release": sum(s["review"] == "competing_release" for s in rows),
            "after_display": sum(s["review"] == "after_display" for s in rows),
            "median_shift_ms": round(float(np.median(shifted)), 3) if shifted else None,
            "display_changes": sum(a["end"] != b["display_end"] for z in saved.values()
                                   for a, b in zip(z["A0"], z[arm], strict=True)),
            "matches_delta": display["matches_250ms"] - baseline["matches_250ms"],
            "edits_delta": display["edits"] - baseline["edits"],
            "replace_matches_delta": raw["matches_250ms"] - baseline["matches_250ms"],
            "replace_edits_delta": raw["edits"] - baseline["edits"],
        }
    return results


CONFIG = Transition(
    name="dual", parent="release", policy="acoustic-release-and-display-v1", arms=ARMS,
    options={"display_policy": "frozen_a0", "distance_features": False, "thresholds": list(THRESHOLDS),
             "later_mass": LATER_MASS, "later_support": LATER_SUPPORT, "prominence": PROMINENCE},
    source=_source, prepare=prepare_dual, fit=fit_release, export=release.export_release,
    predict=partial(release.predict_release, decode=apply_dual, transform=remove_distance),
    changes=_changes, verify=verify_dual, verify_trace=_verify_trace, diagnostic=release.release_diagnostic,
    score=score_dual, display=display_tracks)


def train_dual(inputs: PhraseInputs, *, trial=None, epochs=12, replay=None, listening=None):
    """Run a separate trial without modifying the parent release trial or any project."""
    return train_transition(CONFIG, inputs, trial=trial, epochs=epochs, replay=replay, listening=listening)


def evaluate_dual(inputs: PhraseInputs, *, trial=None):
    """Recheck acoustic decisions, review flags and the immutable subtitle timeline."""
    return evaluate_transition(CONFIG, inputs, trial=trial)
