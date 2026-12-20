"""Only audio lost to an earlier decision may be restored by the frame check."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from koumori.ml.internal_voice import _frame_labels, _pause, preserve_voice


def test_disjoint_negative_options_and_conflicting_labels_are_not_filled():
    voice = (((50, 65), False, "listening", [(50, 65), (55, 70), (90, 105)], None), True)
    gap = (((50, 65), True, "listening", [], (50, 65)), True)
    observed = _frame_labels([voice, gap])
    assert 95 in observed and observed[95] == 0
    assert 53 not in observed and all(frame < 70 or frame >= 90 for frame in observed)


def test_pause_can_only_shrink_to_a_contiguous_region():
    logits = np.array([-4., -3., 1., 5., -4., 3., -4., -4.])
    assert _pause(logits, 0, len(logits)) == (2, 6)
    assert _pause(logits, 0, 2) == (2, 2)
    assert _pause(logits, 1, 4) == (2, 4)
    with pytest.raises(ValueError):
        _pause(np.array([np.nan]), 0, 1)


def test_protection_keeps_outer_bounds_and_changes_only_verified_audio():
    raw = np.zeros((500, 82), np.float32)
    values = np.full((500, 1, 3), .9, np.float32)
    projection = np.zeros(500)
    base = [{"start": .0, "end": 4.5, "slot": 0, "lane": 0, "confidence": .9}]
    release = [dict(base[0], end=3.5, display_end=4.5)]
    cuts = [[0, 100, 115, 3.], [0, 220, 245, 3.5]]
    before = deepcopy((base, cuts, release))
    model = SimpleNamespace(scores=lambda f: np.full(len(f), -4.))
    restored, trace = preserve_voice(model, values, raw, projection, base, cuts, release)
    assert (base, cuts, release) == before and restored == base
    assert len(trace["pause"]) == 2 and trace["release"] == [[0, 350, 450, 450]]
    model.scores = lambda f: np.full(len(f), 4.)
    retained, trace = preserve_voice(model, values, raw, projection, base, cuts, release)
    assert [s["end"] for s in retained] == [1., 2.2, 3.5]
    assert not trace["pause"] and not trace["release"]
    model.scores = lambda f: np.full(len(f), np.inf)
    with pytest.raises(ValueError):
        preserve_voice(model, values, raw, projection, base, cuts, release)
    model.scores = lambda f: np.full(len(f), -4.)
    release[0]["end"] = 2.6
    restored, trace = preserve_voice(model, values, raw, projection, base, cuts, release)
    assert restored == base and not trace["release"]


def test_no_op_never_synthesizes_speech_or_overwrites_a_later_release():
    raw = np.zeros((500, 82), np.float32)
    values = np.zeros((500, 1, 3), np.float32)
    base = [{"start": .1, "end": 4., "slot": 0, "lane": 0, "confidence": .9}]
    release = [dict(base[0], end=4.2, display_end=4.)]
    pred, trace = preserve_voice(None, values, raw, np.zeros(500), base, [], release)
    assert pred == [dict(base[0], end=4.2)] and not trace["release"]
    with pytest.raises(ValueError):
        preserve_voice(None, values, raw, np.zeros(500), base, [[0, 420, 435, 3.]], release)
