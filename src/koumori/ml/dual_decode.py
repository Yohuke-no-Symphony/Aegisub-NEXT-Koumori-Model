"""Paired acoustic and editorial timelines for one frozen segmentation."""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from scipy.special import softmax

from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_candidates import LOCATION_RADIUS
from .release_decode import apply_releases, release_sections, verify_intervals

ARMS = ("D1", "D2")
LATER_MASS = .15
LATER_SUPPORT = .15
PROMINENCE = .05


def _later_release(table, logits, section, primary, original):
    """Distinguish a separate late spectral fall from the shoulder of a single broad peak."""
    if original - primary <= 3 * LOCATION_RADIUS:
        return None
    frames = table.frames[section]
    probabilities = softmax(logits[section].astype(np.float64))
    kernel = np.ones(2 * LOCATION_RADIUS + 1)
    mass = np.convolve(probabilities, kernel, mode="full")[LOCATION_RADIUS:LOCATION_RADIUS + len(frames)]
    # Equal windows can differ by one rounding step. Let find_peaks center the whole plateau.
    peaks = find_peaks(mass.round(10), height=LATER_MASS, prominence=PROMINENCE)[0]
    eligible = peaks[(frames[peaks] > primary + 2 * LOCATION_RADIUS)
                     & (frames[peaks] <= original - LOCATION_RADIUS)
                     & (table.support[section][peaks] >= LATER_SUPPORT)]
    if not len(eligible):
        return None
    return int(frames[eligible[mass[eligible].argmax()]])


def _track(segments, base):
    return [dict(s, display_end=a["end"], review="after_display" if s["end"] > a["end"] else None)
            for s, a in zip(segments, base, strict=True)]


def apply_dual(table, logits):
    """D1 exposes the release proposal. D2 withholds disputed cuts, preserving display ends in both arms."""
    raw, edits = apply_releases(table, logits)
    base = raw["A0"]
    main = _track(raw["E1"], base)
    protected = [dict(s) for s in main]
    sections = {region.index: section for region, section in release_sections(table)}
    trace = []
    for i, original, frame, mass, strength, _ in edits:
        later = _later_release(table, logits, sections[i], frame, original)
        if later is not None:
            main[i]["review"] = "competing_release"
            protected[i] = dict(base[i], display_end=base[i]["end"], review="competing_release")
        trace.append({"index": i, "original_frame": original, "proposed_frame": frame, "later_frame": later,
                      "mass": mass, "spectral_support": strength, "review": main[i]["review"]})
    spans = {"A0": base, "D1": main, "D2": protected}
    verify_dual(spans)
    return spans, trace


def verify_dual(tracks):
    """Reject changed display positions, hidden overruns and unreported or unrelated release edits."""
    if set(tracks) != {"A0", *ARMS}:
        raise ValueError("Dual timeline arms changed.")
    base = tracks["A0"]
    for arm in ARMS:
        acoustic = [{k: v for k, v in span.items() if k not in ("display_end", "review")} for span in tracks[arm]]
        verify_intervals(base, acoustic)
    for a, first, second in zip(base, tracks["D1"], tracks["D2"], strict=True):
        if first.get("display_end") != a["end"] or "review" not in first:
            raise ValueError("Frozen subtitle display time or review data changed.")
        if first["review"] == "competing_release":
            if ((a["end"] - first["end"]) * FPS <= 3 * LOCATION_RADIUS
                    or second != dict(a, display_end=a["end"], review=first["review"])):
                raise ValueError("Disputed release must be held for review.")
        elif first != second or first["review"] != ("after_display" if first["end"] > a["end"] else None):
            raise ValueError("Unreported dual timeline conflict.")


def display_tracks(tracks):
    """Project the archived subtitle ends onto their original starts, slots, lanes and confidence."""
    verify_dual(tracks)
    base = tracks["A0"]
    result = {"A0": base}
    for arm in ARMS:
        result[arm] = [dict(a, end=s["display_end"]) for a, s in zip(base, tracks[arm], strict=True)]
    return result
