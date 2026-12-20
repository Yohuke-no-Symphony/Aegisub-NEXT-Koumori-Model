"""Additional blinded audio must never alter the original gap or validation labels."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from koumori.ml.export import file_hash
from koumori.ml.internal_listening import additional_evidence, read_supplement
from koumori.ml.pair_samples import training_evidence


def _window():
    return {
        "recording_id": "clip",
        "split": "train",
        "origin": 1.0,
        "duration": 4.0,
        "flags": [False, False],
        "readings": [[[None, 1.0], [1.09, 2.0], [2.4, None]], [[None, 1.02], [1.11, 2.02], [2.42, None]]],
    }


def test_only_common_audible_gaps_teach_the_extra_verifier():
    window = _window()
    before = deepcopy(window)
    old = training_evidence([window])["clip"]
    extra = additional_evidence([window])["clip"]
    assert old.pauses == [(301, 341)]
    assert extra.pauses == [(201, 210), (301, 341)]
    assert extra.phrases == [(100, 200), (211, 300), (342, 500)]
    assert before == window
    window["readings"][1][0][1] = 1.10
    assert additional_evidence([window])["clip"].pauses == [(301, 341)]
    for bad in (dict(window, flags=[True, False]), dict(window, exclude_training=True)):
        assert not additional_evidence([bad])
    with pytest.raises(ValueError):
        additional_evidence([dict(window, split="test")])


def test_distinct_training_only_windows_are_bound_to_actual_sources(tmp_path):
    arr = np.random.default_rng(16).standard_normal(96000, dtype=np.float32)
    path = tmp_path / "voice.wav"
    wavfile.write(path, 16000, arr)
    digest = file_hash(path)
    row = {
        "id": "clip",
        "source_group_id": "g",
        "split": "train",
        "audio_sha256": digest,
        "resolved_audio": str(path),
        "duration_seconds": 6.0,
    }
    inputs = SimpleNamespace(train=[row], dev=[], version="v", root=tmp_path)
    w = dict(_window(), audio_sha256=digest)
    payload = {"version": "v", "kind": "ai_listening", "schema_version": 1, "windows": [w]}
    assert read_supplement(inputs, [], payload) == [w]
    for bad in (
        dict(w, split="validation"),
        dict(w, audio_sha256="wrong"),
        dict(w, flags=[1, 0]),
        dict(w, flags=[False]),
        dict(w, recording_id="different"),
        dict(w, readings=[[[None, 1.5], [1.0, 2.0]], []]),
        dict(w, window_sha256="wrong"),
    ):
        with pytest.raises(ValueError):
            read_supplement(inputs, [], dict(payload, windows=[bad]))
    with pytest.raises(ValueError):
        read_supplement(inputs, [dict(w, origin=0.1, exclude_training=True)], payload)
    with pytest.raises(ValueError):
        read_supplement(inputs, [], dict(payload, windows=[w, dict(w, origin=1.5)]))
    path.write_bytes(b"changed")
    with pytest.raises(ValueError):
        read_supplement(inputs, [], payload)


def test_shared_music_in_parent_validation_blocks_supplement(tmp_path):
    wave = np.random.default_rng(22).standard_normal(96000, dtype=np.float32)
    records, windows = [], []
    for split in ("train", "validation"):
        path = tmp_path / (split + ".wav")
        wavfile.write(path, 16000, wave)
        digest = file_hash(path)
        records.append(
            {
                "id": split,
                "source_group_id": split,
                "split": split,
                "audio_sha256": digest,
                "resolved_audio": str(path),
                "duration_seconds": 6.0,
            }
        )
        windows.append(dict(_window(), recording_id=split, split=split, audio_sha256=digest))
        wave = wave + 0.01
    inputs = SimpleNamespace(train=records[:1], dev=records[1:], version="v", root=tmp_path)
    payload = {"version": "v", "kind": "ai_listening", "schema_version": 1, "windows": windows[:1]}
    with pytest.raises(ValueError, match="shared"):
        read_supplement(inputs, windows[1:], payload)
