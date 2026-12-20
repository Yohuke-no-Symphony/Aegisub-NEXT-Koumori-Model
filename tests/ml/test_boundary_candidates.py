import numpy as np
import pytest

from koumori.ml.boundary_candidates import acoustic_evidence, suggest_boundaries
from koumori.ml.decoder import make_decoder


def audio():
    raw = np.zeros((500, 82), dtype=np.float32)
    raw[:, 80] = -9
    for start, end in [(45, 196), (245, 431)]:
        raw[start:end, :80] = 4
        raw[start:end, 80] = -1.
        raw[start, 81] = 2.
    return raw


def test_new_edges_have_direction_and_no_block_seam():
    features = audio()
    scores = acoustic_evidence(features)
    assert scores.shape == (500, 2)
    for frame, head in [(45, 0), (196, 1), (245, 0), (431, 1)]:
        assert scores[frame, head] > .8
        assert scores[frame, 1 - head] < .25
    assert np.max(scores[100:150]) < .02
    assert np.max(acoustic_evidence(np.full((70001, 82), -3., np.float32))) == 0
    assert not scores[0].any()


def test_nearby_suggestions_do_not_invent_acoustic_labels(tmp_path):
    p = tmp_path / "features.npy"
    np.save(p, audio())
    record = {"split": "train", "features_path": str(p), "duration_seconds": 5.}
    signals = np.zeros((500, 2, 3), dtype=np.float32)
    signals[45:221, 1, 0] = .95
    case = {"start": .4, "end": 1.99, "time": 1.99, "kind": "late_end", "slot": 1,
            "predicted": [{"start": .45, "end": 2.21}]}
    suggest_boundaries(record, signals, make_decoder(), {}, [case])
    assert case["suggested_end"] == pytest.approx(1.96, abs=.05)
    assert case["evidence"] and case["end"] == 1.99 and "decision" not in case
    assert "annotations" not in record
    with pytest.raises(ValueError):
        suggest_boundaries({**record, "split": "validation"}, signals, make_decoder(), {}, [case])


def test_nonfinite_or_misaligned_inputs_cannot_generate_new_edges():
    with pytest.raises(ValueError):
        acoustic_evidence(np.ones((100, 8), np.float32))
    raw = audio()
    raw[12, 4] = np.nan
    with pytest.raises(ValueError):
        acoustic_evidence(raw)
