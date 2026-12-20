"""Training-only, two-pass evidence for the diagnostic short-gap verifier."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from itertools import pairwise

import numpy as np
from scipy.io import wavfile

from .boundary_listening import TOLERANCE, agreement, listening_sets
from .pair_audit import audit_windows
from .pair_pauses import MAX_GAP
from .pair_samples import Evidence
from .phrase_candidates import FRAMES_PER_SECOND as FPS
from .phrase_inputs import audio_source


def _validate(window):
    if window["split"] != "train":
        raise ValueError("Additional listening windows must be training-only.")
    flags = window.get("flags")
    if not isinstance(flags, list) or len(flags) != 2 or any(type(x) is not bool for x in flags):
        raise ValueError("Both listeners must indicate uncertainty.")
    for reading in window["readings"]:
        if any(end is None or start is None or end > start for (_, end), (start, _) in pairwise(reading)):
            raise ValueError("Expected ordered, non-overlapping voices.")


def read_supplement(inputs, parent, payload):
    """Validate waveforms, provenance and temporal isolation before consuming supplemental observations."""
    listening_sets(inputs, payload)
    rows = {r["id"]: r for r in inputs.train}
    intervals = defaultdict(list)
    for w in parent:
        intervals[w["recording_id"]].append((w["origin"], w["origin"] + w["duration"]))
    audio = {}
    selected = []
    for w in payload["windows"]:
        _validate(w)
        key = w["recording_id"]
        a, b = w["origin"], w["origin"] + w["duration"]
        if any(a < hi and lo < b for lo, hi in intervals[key]):
            raise ValueError("Supplement overlaps an existing or reserved listening window.")
        intervals[key].append((a, b))
        if w.get("exclude_training") or any(w["flags"]) or w.get("reason") == "possible_shared_audio":
            continue
        if key not in audio:
            rate, x = wavfile.read(audio_source(inputs, rows[key], verify=True), mmap=True)
            if rate != 16000 or x.ndim != 1 or x.dtype != np.float32:
                raise ValueError("Expected verified mono float32 audio at 16 kHz.")
            audio[key] = x
        first, stop = round(a * 16000), round(b * 16000)
        if stop > len(audio[key]) or stop <= first:
            raise ValueError("Supplement outside the waveform.")
        if "window_sha256" in w and hashlib.sha256(audio[key][first:stop]).hexdigest() != w["window_sha256"]:
            raise ValueError("Supplement waveform changed.")
        selected.append(w)
    if not selected:
        raise ValueError("No usable supplemental training windows.")
    validation = [w for w in parent if w["split"] == "validation"]
    if validation:
        audit = audit_windows(inputs, dict(payload, windows=selected + validation))
        if audit["suspected"] or audit["too_short"]:
            raise ValueError("Possible shared or unauditable validation audio.")
    return selected


def _intersection(first, second, duration):
    left = [(a if a is not None else 0., b if b is not None else duration) for a, b in first]
    right = [(a if a is not None else 0., b if b is not None else duration) for a, b in second]
    for a, b in left:
        for x, y in right:
            if max(abs(x - a), abs(y - b)) <= TOLERANCE + 1e-8 and max(a, x) < min(b, y):
                yield max(a, x), min(b, y)


def _shared_gap(readings, a, b):
    gaps = []
    for spans in readings:
        options = [(x, y) for (_, x), (y, _) in pairwise(spans)
                   if x < y and max(abs(x - a), abs(y - b)) <= TOLERANCE / 2 + 1e-8]
        if len(options) != 1:
            return False
        gaps.append(options[0])
    return max(x for x, _ in gaps) < min(y for _, y in gaps)


def additional_evidence(windows):
    """Accept an interruption only when both passes hear a common gap between adjacent voices."""
    results = defaultdict(Evidence)
    for w in windows:
        _validate(w)
        if w.get("exclude_training") or any(w["flags"]) or w.get("reason") == "possible_shared_audio":
            continue
        mutual = agreement(w)
        item = results[w["recording_id"]]
        t = w["origin"]
        for a, b in _intersection(*w["readings"], w["duration"]):
            first, last = round((t + a) * FPS), round((t + b) * FPS)
            if first < last:
                item.phrases.append((first, last))
        for a in mutual["end"]:
            for b in mutual["start"]:
                first, last = round(a * FPS), round(b * FPS)
                if 0 < last - first <= MAX_GAP and _shared_gap(w["readings"], a - t, b - t):
                    item.pauses.append((first, last))
    return dict(results)
