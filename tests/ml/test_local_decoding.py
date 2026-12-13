"""Diagnostic decoding must never consume the reference or alter deployed predictions."""

import copy

import numpy as np
import pytest

from koumori.ml.decoder import decode, make_decoder
from koumori.ml.local_decoding import refine_local


def _example():
    decoder = make_decoder()
    decoder["profiles"]["default"].update(coverageThreshold=.7, minDurationFrames=15)
    values = np.zeros((400, 2, 3), dtype=np.float32)
    values[10:260, 0, 0] = .9
    values[10, 0, 1] = values[260, 0, 2] = .85
    return values, decoder


def _refine(values, decoder):
    values.flags.writeable = False
    original = decode(values, decoder, 4)
    baseline = copy.deepcopy(original)
    segments, changes = refine_local(values, decoder, original)
    assert original == baseline
    return segments, changes


@pytest.mark.parametrize("gap", [20, 33, 60])
def test_join_requires_an_anchored_soft_coverage_trough(gap):
    values, decoder = _example()
    values[100:100 + gap, 0, 0] = .43
    segments, changes = _refine(values, decoder)
    assert len(segments) == 1
    assert (segments[0]["start"], segments[0]["end"]) == (.1, 2.6)
    assert [item["reason"] for item in changes] == ["anchored_dropout"]


@pytest.mark.parametrize("guard", ["short", "long", "silence", "turn", "end", "start", "overlap", "no_anchor"])
def test_unsafe_joins_are_protected(guard):
    values, decoder = _example()
    gap = {"short": 19, "long": 61}.get(guard, 33)
    values[100:100 + gap, 0, 0] = .43 if guard != "silence" else 0
    if guard in ("turn", "end"):
        values[100, 0, 2] = .8
    if guard in ("turn", "start"):
        values[133, 0, 1] = .8
    if guard == "overlap":
        values[112:114, 1, 0] = .8
    if guard == "no_anchor":
        values[10, 0, 1] = 0
    assert _refine(values, decoder) == (decode(values, decoder, 4), [])


def test_paired_peaks_in_continuous_activity_protect_a_real_break():
    values, decoder = _example()
    values[109, 0, 2] = values[145, 0, 1] = .8
    segments, changes = _refine(values, decoder)
    assert len(segments) == 2
    assert (segments[0]["end"], segments[1]["start"]) == (1.09, 1.45)
    assert changes[0]["reason"] == "paired_internal_boundary"


@pytest.mark.parametrize("guard", ["no_start", "overlap", "tiny_answer"])
def test_internal_split_requires_two_strong_uncontested_peaks(guard):
    values, decoder = _example()
    values[109 if guard != "tiny_answer" else 17, 0, 2] = .9
    if guard != "no_start":
        values[145 if guard != "tiny_answer" else 53, 0, 1] = .9
    if guard == "overlap":
        values[109:140, 1, 0] = .8
    assert _refine(values, decoder) == (decode(values, decoder, 4), [])


@pytest.mark.parametrize("guard", ["missing", "anchored", "overlap", "next", "silent", "none"])
def test_weak_tail_needs_an_uncontested_end_peak_and_acoustic_support(guard):
    values, decoder = _example()
    values[260, 0, 2] = .9 if guard == "anchored" else 0
    if guard != "silent":
        values[260:282, 0, 0] = .44
    if guard != "missing":
        values[282, 0, 2] = .82
    if guard == "overlap":
        values[262:271, 1, 0] = .83
    if guard == "next":
        values[271, 0, 1] = .9
    segments, changes = _refine(values, decoder)
    if guard == "none":
        assert segments[0]["end"] == pytest.approx(2.82)
        assert changes[0]["reason"] == "supported_weak_tail"
    else:
        assert not changes
