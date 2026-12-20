"""Audio reuse across listening windows is evidence for review, not a labeling decision."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from koumori.ml.export import file_hash
from koumori.ml.pair_audit import audit_windows


def test_audit_locates_offset_reuse_without_reading_endpoints_into_training(tmp_path):
    random = np.random.default_rng(42)
    audio = random.normal(0., .1, 96000).astype(np.float32)
    other = random.normal(0., .1, 96000).astype(np.float32)
    other[16000:56000] += audio[40000:80000]
    rows = []
    windows = []
    for split, samples in (("train", audio), ("validation", other)):
        path = tmp_path / (split + ".wav")
        wavfile.write(path, 16000, samples)
        row = {"id": split, "split": split, "source_group_id": split, "audio_sha256": file_hash(path),
               "duration_seconds": 6., "resolved_audio": str(path)}
        rows.append(row)
        windows.append({"recording_id": split, "split": split, "audio_sha256": row["audio_sha256"], "origin": .25,
                        "duration": 5., "readings": [[], []]})
    inputs = SimpleNamespace(root=tmp_path, version="v", train=rows[:1], dev=rows[1:])
    payload = {"version": "v", "schema_version": 1, "kind": "ai_listening", "windows": windows}
    original = deepcopy(payload)
    report = audit_windows(inputs, payload)
    assert report["comparisons"] == 1 and len(report["suspected"]) == 1
    match = report["suspected"][0]
    assert match["train"] == 1 and match["validation"] == 2
    assert match["train_seconds"] - match["validation_seconds"] == pytest.approx(1.5, abs=.001)
    assert payload == original
    windows[0]["exclude_training"] = True
    assert audit_windows(inputs, payload)["comparisons"] == 0
    windows[0]["exclude_training"] = False
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="audio"):
        audit_windows(inputs, payload)


def test_silence_never_counts_as_shared_audio():
    from koumori.ml.pair_audit import _match, _reference

    assert _match(np.zeros(10000), _reference(np.zeros(10000))) is None
    assert _match(np.ones(100), _reference(np.ones(200))) is None
