import numpy as np
import pytest
import torch

from koumori.ml.generation_objective import (
    BOUNDARY,
    CONFIDENT_BOUNDARY,
    SENTENCE,
    generation_loss,
    sampling_distribution,
    window_difficulty,
)
from koumori.ml.model import pit_loss


@pytest.mark.parametrize("objective", [BOUNDARY, SENTENCE])
def test_vector_pit_matches_existing_training_and_gradients(objective):
    torch.manual_seed(29)
    predicted = torch.randn(3, 3, 3, 80, requires_grad=True)
    target = torch.rand_like(predicted).round()
    target[:, 2] = 0
    target[:, 0, 1, 0] = 0.3
    mask = torch.ones_like(predicted)
    mask[..., 70:] = 0
    original = pit_loss(predicted, target, mask, objective, hard_weight=0.05)
    result = generation_loss(predicted, target, mask, objective, 0.05)
    torch.testing.assert_close(original, result)
    torch.testing.assert_close(torch.autograd.grad(original, predicted)[0], torch.autograd.grad(result, predicted)[0])


def test_trusted_protection_is_slot_independent_and_ignores_wrong_teacher_and_padding():
    target = torch.zeros(2, 3, 3, 64)
    target[:, 0, 0, :30] = 1
    mask = torch.ones_like(target)
    mask[..., 40:] = 0
    teacher = (target * 12 - 6).requires_grad_()
    student = (target * 4 - 2).requires_grad_()
    loss = generation_loss(student, target, mask, CONFIDENT_BOUNDARY, 0.05, teacher)
    plain = generation_loss(student, target, mask, BOUNDARY, 0.05)
    assert loss > plain
    torch.testing.assert_close(loss, generation_loss(student.flip(1), target, mask, CONFIDENT_BOUNDARY,
                                                     0.05, teacher.flip(1)))
    empty = torch.zeros_like(target)
    torch.testing.assert_close(generation_loss(student, empty, mask, BOUNDARY, 0.05),
                               generation_loss(student, empty, mask, CONFIDENT_BOUNDARY, 0.05, empty + 6))
    loss.backward()
    assert teacher.grad is None and student.grad[..., 40:].abs().sum() == 0
    with pytest.raises(ValueError, match="teacher"):
        generation_loss(student, target, mask, CONFIDENT_BOUNDARY, 0.05)


def test_difficulty_ignores_unknown_and_anonymous_lane_order():
    target = torch.zeros(2, 3, 3, 60)
    target[:, 0, 0, :30] = 1
    mask = torch.ones_like(target)
    mask[..., 30:] = 0
    logits = target * 20 - 10
    logits[0, :, :, 30:] = 20
    logits[1, 0, 2, 10:15] = 20
    scores = window_difficulty(logits.flip(1), target, mask)
    assert scores[0] < scores[1]
    mask.zero_()
    assert not window_difficulty(logits, target, mask).any()


def test_sampling_protects_singing_and_source_mass_and_never_replays_unlabelled_windows():
    strata = ["speech"] * 5 + ["singing", "mixed"]
    groups = ["a"] * 4 + ["b", "c", "d"]
    difficulty = np.asarray([0, 1, 3, 5, 0, 1, 0], dtype=float)
    weights = sampling_distribution(strata, groups, [1.] * 7, difficulty, fraction=0.1)
    ordinary = sampling_distribution(strata, groups, [1.] * 7, difficulty, fraction=0)
    assert weights.sum() == pytest.approx(1)
    assert sum(weights[:5]) == pytest.approx(weights[5])
    assert weights[3] > ordinary[3]
    assert weights[0] < ordinary[0] < ordinary[4]
    np.testing.assert_allclose(ordinary[5:], weights[5:])
    assert np.isfinite(weights).all()


def test_extension_draws_only_replace_dialogue_and_preserve_randomized_non_speech():
    from types import SimpleNamespace

    from koumori.ml.generation_training import paired_sampling

    dataset = SimpleNamespace(
        recordings=[{"id": k, "source_group_id": k} for k in ("existing", "new")],
        windows=[(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)],
        weights=[1., 1., 1., 1., 1., 1.],
        domains=["speech", "singing", "mixed", "unknown", "speech", "unknown"])
    kwargs = {"training": dataset, "base_ids": ["existing"], "scores": np.ones(6), "seed": 17,
              "epochs": 4, "budget": 500}
    _, base = paired_sampling(**kwargs, extended=False)
    _, extended = paired_sampling(**kwargs, extended=True)
    assert base.shape == extended.shape == (4, 500)
    assert np.all(base < 4) and not (extended == 5).any() and (extended == 4).any()
    assert np.array_equal(base[base != 0], extended[base != 0])
    assert np.array_equal(extended, paired_sampling(**kwargs, extended=True)[1])


def test_extension_can_sample_new_singing_without_swapping_domain_or_inventing_unknown_audio():
    from types import SimpleNamespace

    from koumori.ml.generation_training import paired_sampling

    dataset = SimpleNamespace(
        recordings=[{"id": k, "source_group_id": k} for k in ("existing", "live")],
        windows=[(j, k) for j in (0, 1) for k in range(4)],
        weights=[1.] * 8, domains=["speech", "singing", "mixed", "unknown"] * 2)
    kwargs = {"training": dataset, "base_ids": ["existing"], "scores": np.ones(8),
              "seed": 17, "epochs": 4, "budget": 500}
    _, base = paired_sampling(**kwargs, extended=False)
    weights, extended = paired_sampling(**kwargs, extended=True)
    assert np.array_equal(base, extended % 4)
    assert all((extended == index).any() for index in (4, 5, 6))
    assert weights[7] == 0 and not (extended == 7).any()
    assert np.isclose(weights.sum(), 1)


def test_boundary_shoulders_cannot_enable_unknown_frames():
    from koumori.ml.data import make_targets
    from koumori.ml.generation_inputs import restrict_supervision

    ranges = [{"start": .3, "end": .6}]
    events = [{"start": .3, "end": .6, "slot": 0}]
    target, mask = make_targets(events, ranges, 0, 100, 3)
    assert mask[0, 2, 63] and mask[0, 1, 27]
    restrict_supervision(target, mask, ranges, 0)
    assert not mask[:, :, :30].any() and not mask[:, :, 61:].any()
    assert mask[0, 2, 60] == 1 and mask[:, :, 60].sum() == 1
    assert mask[:, :, 30:60].all()
