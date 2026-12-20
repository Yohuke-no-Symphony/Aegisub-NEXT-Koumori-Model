import numpy as np
import pytest

from koumori.ml.boundary_preferences import Preferences
from koumori.ml.boundary_ranker import export_ranker, fit_ranker, rank_scores
from koumori.ml.boundary_ranking import FEATURES


def _data():
    x = np.zeros((128, FEATURES), dtype=np.float32)
    x[:, 0] = 1.
    x[1::2, 8] = 1.
    y = x[:, 8].copy()
    pairs = np.arange(len(y)).reshape(-1, 2)[:, ::-1].copy()
    return Preferences(x, y, np.ones_like(y), pairs, {"weak_only": True})


def test_pairwise_model_learns_relative_preference_with_seeded_replay_and_parity():
    data = _data()
    model, stats = fit_ranker(data, seed=17, epochs=8)
    repeat, _ = fit_ranker(data, seed=17, epochs=8)
    assert stats["final_loss"] < stats["initial_loss"]
    assert stats["weak_only"]
    logits = rank_scores(model, data.features)
    assert logits[1] > logits[0]
    unseen = data.features[:2].copy()
    unseen[:, 0], unseen[:, 2] = 0., 1.
    np.testing.assert_array_equal(rank_scores(model, unseen), np.zeros(2))
    np.testing.assert_array_equal(logits, rank_scores(repeat, data.features))
    branch, _, info = export_ranker(model, data)
    assert info["supported_actions"] == ["split"]
    np.testing.assert_array_equal(rank_scores(branch, unseen), np.zeros(2))
    assert info["max_absolute_error"] < 1e-5
    np.testing.assert_allclose(rank_scores(branch, data.features[:1]), logits[:1], atol=1e-5)
    assert rank_scores(branch, data.features[:0]).shape == (0,)
    with pytest.raises(ValueError):
        fit_ranker(data, seed=17, epochs=0)
