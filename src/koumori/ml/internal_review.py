"""Evaluate minimum-width evidence separately from subtitle layout and acoustic release."""

from __future__ import annotations

import numpy as np

from .boundary_ranking import LOG_ODDS
from .internal_context import describe_context
from .internal_decode import _edits, split_parent
from .internal_display import display_tiers
from .internal_short import ARMS, SUPPLEMENT_ARMS, review_short, short_features
from .pair_pauses import CONTEXT
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import MINIMUM_SIDE
from .vocal_model import _logits


def split_track(base, values, cuts, releases=None):
    """Apply a verified subset of saved gaps, optionally adjusting only each final fragment's release."""
    groups = [[] for _ in base]
    for i, a, b, score in cuts:
        if (any(type(t) is not int for t in (i, a, b)) or not 0 <= i < len(base)
                or not np.isfinite(score) or score <= LOG_ODDS):
            raise ValueError("Invalid reviewed cut.")
        groups[i].append((a, b, score))
    output, tails = [], []
    for parent, points in zip(base, groups, strict=True):
        output.extend(split_parent(parent, values, points))
        tails.append(len(output) - 1)
    if _edits(base, output) != [list(row[:3]) for row in cuts]:
        raise ValueError("Reviewed edits do not reproduce the requested cuts.")
    if releases is not None:
        for i, parent, release in zip(tails, base, releases, strict=True):
            if (release["display_end"] != parent["end"] or not np.isfinite(release["end"])
                    or any(release[k] != parent[k] for k in ("start", "slot", "lane"))):
                raise ValueError("Incompatible dual timeline.")
            if release["end"] - output[i]["start"] >= CONTEXT / FPS - 1e-8:
                output[i]["end"] = release["end"]
    return output


def evaluate_short(network, reference, display, values, base, proposed, raw, context, releases, *, supplemented=False):
    """Compare I5 with three learned filters without ever using subtitles during inference."""
    points = [(a, b) for _, a, b, _ in proposed if b - a == MINIMUM_SIDE]
    error = 0.
    z = np.empty((0, len(ARMS)))
    if points:
        if context.shape != (len(values),) or not np.isfinite(context).all():
            raise ValueError("Invalid context projection.")
        x = np.column_stack((short_features(raw, points), describe_context(context, points)))
        z = _logits(network, x, columns=len(ARMS))
        check = _logits(reference, x, columns=len(ARMS))
        if (not np.allclose(z, check, atol=1e-5, rtol=1e-5)
                or review_short(proposed, z, supplemented=supplemented)
                != review_short(proposed, check, supplemented=supplemented)):
            raise ValueError("Export changed short gap decisions.")
        error = float(np.max(np.abs(z - check)))
    choices = {"I5": proposed, **review_short(proposed, z, supplemented=supplemented)}
    predictions = {"A0": base, "D2": releases}
    subtitles, suggestions = {}, {}
    for name, kept in choices.items():
        selected, optional = display_tiers(display, values, base, kept)
        subtitles[name] = selected
        suggestions[name] = optional
        predictions[name] = split_track(base, values, kept)
        predictions["D2_" + name] = split_track(base, values, kept, releases)
        predictions["display_" + name] = split_track(base, values, selected)
        predictions["suggested_" + name] = split_track(base, values, sorted(selected + optional))
    final = SUPPLEMENT_ARMS[-1] if supplemented else ARMS[-1]
    retained = {tuple(cut[:3]) for cut in choices[final]}
    trace = {"acoustic": choices, "display": subtitles, "suggestions": suggestions, "short_logits": z.tolist(),
             "review_short": [cut for cut in proposed if tuple(cut[:3]) not in retained]}
    return predictions, trace, error
