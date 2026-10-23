"""Sparse edge supervision must not disappear beneath known background frames."""

import pytest
import torch

from koumori.ml.data import make_targets
from koumori.ml.model import (
    BALANCED_EDGE_OBJECTIVE,
    BALANCED_TEACHER_SENTENCE_OBJECTIVE,
    CONFIDENT_TEACHER_SENTENCE_OBJECTIVE,
    LOSS_OBJECTIVE,
    REGULARIZED_SENTENCE_OBJECTIVE,
    SENTENCE_EDGE_OBJECTIVE,
    SPARSE_BOUNDARY_OBJECTIVE,
    TEACHER_SENTENCE_OBJECTIVE,
    pit_loss,
    sentence_hard_loss,
    sparse_boundary_hard_loss,
    trusted_teacher_loss,
)


def positive_edge_gradient(frame_count):
    logits = torch.zeros((1, 1, 3, frame_count), requires_grad=True)
    target = torch.zeros_like(logits)
    target[:, :, 1:, 2] = 1
    pit_loss(logits, target, torch.ones_like(logits), BALANCED_EDGE_OBJECTIVE).backward()
    return logits.grad[0, 0, 1]


def test_edge_positive_gradient_is_not_diluted_by_longer_background():
    short, long = positive_edge_gradient(20), positive_edge_gradient(200)
    assert short[2].item() == pytest.approx(long[2].item(), rel=1e-5)
    assert -short[2].item() == pytest.approx(short.sum().item() - short[2].item(), rel=1e-5)


def test_no_edge_slot_learns_background_and_unknown_frames_are_ignored():
    logits = torch.zeros((1, 1, 3, 20), requires_grad=True)
    target = torch.zeros_like(logits)
    mask = torch.ones_like(logits)
    mask[:, :, :, 10:] = 0
    loss = pit_loss(logits, target, mask, BALANCED_EDGE_OBJECTIVE)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.all(logits.grad[:, :, :, :10] > 0)
    assert torch.all(logits.grad[:, :, :, 10:] == 0)


def test_unlabelled_window_has_zero_loss_and_finite_zero_gradient():
    logits = torch.randn((1, 3, 3, 20), requires_grad=True)
    loss = pit_loss(logits, torch.zeros_like(logits), torch.zeros_like(logits), BALANCED_EDGE_OBJECTIVE)
    loss.backward()
    assert loss.item() == 0
    assert torch.all(logits.grad == 0)


def test_sentence_loss_emphasizes_internal_false_edges_and_coverage_holes():
    target = torch.zeros((1, 1, 3, 200))
    target[:, :, 0, 20:180] = 1
    target[:, :, 1, 20] = 1
    target[:, :, 2, 180] = 1
    initial = torch.full_like(target, -4)
    initial[:, :, 0, 20:180] = 4
    initial[:, :, 0, 90:95] = -4
    initial[:, :, 1:, 100] = 4
    gradients = []
    for objective in (BALANCED_EDGE_OBJECTIVE, SENTENCE_EDGE_OBJECTIVE):
        logits = initial.clone().requires_grad_()
        pit_loss(logits, target, torch.ones_like(target), objective).backward()
        gradients.append(logits.grad)
    assert gradients[1][0, 0, 1, 100] > gradients[0][0, 0, 1, 100] * 5
    assert gradients[1][0, 0, 2, 100] > gradients[0][0, 0, 2, 100] * 5
    assert -gradients[1][0, 0, 0, 92] > -gradients[0][0, 0, 0, 92] * 5
    assert gradients[1][0, 0, 1, 20] < 0
    assert gradients[1][0, 0, 2, 180] < 0


def test_sentence_loss_preserves_soft_boundary_support_and_unknown_padding():
    target = torch.zeros((1, 1, 3, 200))
    target[:, :, 0, :100] = 1
    target[:, :, 1, 20] = 0.5
    target[:, :, 1, 21] = 0.1
    target[:, :, 2, 100] = 1
    mask = torch.ones_like(target)
    mask[:, :, :, 120:] = 0
    logits = torch.zeros_like(target, requires_grad=True)
    pit_loss(logits, target, mask, SENTENCE_EDGE_OBJECTIVE).backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 0, 1, 20] < 0
    assert logits.grad[0, 0, 1, 21] < 0
    assert torch.all(logits.grad[:, :, :, 120:] == 0)


@pytest.mark.parametrize("objective", [BALANCED_EDGE_OBJECTIVE, SENTENCE_EDGE_OBJECTIVE, SPARSE_BOUNDARY_OBJECTIVE])
def test_sentence_objective_remains_invariant_to_target_slot_permutation(objective):
    torch.manual_seed(1729)
    logits = torch.randn((2, 3, 3, 200))
    target = torch.zeros_like(logits)
    target[:, 0, 0, 10:90] = 1
    target[:, 0, 1, 10] = 1
    target[:, 0, 2, 90] = 1
    target[:, 1, 0, 50:160] = 1
    target[:, 1, 1, 50] = 1
    target[:, 1, 2, 160] = 1
    mask = torch.ones_like(target)
    original = pit_loss(logits, target, mask, objective)
    permuted = pit_loss(logits, target[:, [2, 0, 1]], mask[:, [2, 0, 1]], objective)
    assert torch.equal(original, permuted)


def test_sentence_objective_ignores_unknown_extension_without_diluting_trusted_errors():
    torch.manual_seed(1729)
    logits = torch.randn((1, 1, 3, 100))
    target = torch.zeros_like(logits)
    target[:, :, 0, 10:80] = 1
    target[:, :, 1, 10] = 1
    target[:, :, 2, 80] = 1
    original = logits.clone().requires_grad_()
    loss = pit_loss(original, target, torch.ones_like(target), SENTENCE_EDGE_OBJECTIVE)
    loss.backward()
    extended = torch.cat((logits, torch.full_like(logits, 50)), dim=-1).requires_grad_()
    extended_target = torch.cat((target, torch.zeros_like(target)), dim=-1)
    extended_mask = torch.cat((torch.ones_like(target), torch.zeros_like(target)), dim=-1)
    extended_loss = pit_loss(extended, extended_target, extended_mask, SENTENCE_EDGE_OBJECTIVE)
    extended_loss.backward()
    assert loss.item() == pytest.approx(extended_loss.item())
    assert torch.allclose(original.grad, extended.grad[..., :100])
    assert torch.all(extended.grad[..., 100:] == 0)


def test_sentence_objective_has_finite_zero_gradient_without_any_trusted_frames():
    logits = torch.randn((1, 3, 3, 200), requires_grad=True)
    loss = pit_loss(logits, torch.zeros_like(logits), torch.zeros_like(logits), SENTENCE_EDGE_OBJECTIVE)
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(logits.grad).all()
    assert torch.all(logits.grad == 0)


def test_regularized_objective_preserves_parent_loss_outside_gold_sentence_interiors():
    torch.manual_seed(1729)
    logits = torch.randn((1, 2, 3, 200), requires_grad=True)
    target = torch.zeros_like(logits)
    mask = torch.ones_like(logits)
    baseline = pit_loss(logits, target, mask, LOSS_OBJECTIVE)
    regularized = pit_loss(logits, target, mask, REGULARIZED_SENTENCE_OBJECTIVE)
    assert torch.equal(baseline, regularized)


def test_regularized_objective_adds_directional_sentence_error_gradients_without_changing_unknown_frames():
    target = torch.zeros((1, 1, 3, 200))
    target[:, :, 0, 20:180] = 1
    target[:, :, 1, 20] = 1
    target[:, :, 2, 180] = 1
    initial = torch.zeros_like(target)
    initial[:, :, 0, 100] = -4
    initial[:, :, 1:, 100] = 4
    mask = torch.ones_like(target)
    mask[:, :, :, 190:] = 0
    gradients = []
    for objective in (LOSS_OBJECTIVE, REGULARIZED_SENTENCE_OBJECTIVE):
        logits = initial.clone().requires_grad_()
        pit_loss(logits, target, mask, objective).backward()
        gradients.append(logits.grad)
    assert gradients[1][0, 0, 1, 100] > gradients[0][0, 0, 1, 100]
    assert gradients[1][0, 0, 2, 100] > gradients[0][0, 0, 2, 100]
    assert gradients[1][0, 0, 0, 100] < gradients[0][0, 0, 0, 100]
    assert torch.all(gradients[1][..., 190:] == 0)


def test_adjacent_sentence_gaussian_support_is_never_mined_as_an_internal_false_edge():
    targets, masks = make_targets([{"start": 1.0, "end": 2.0, "slot": 0},
                                   {"start": 2.0, "end": 3.0, "slot": 0}],
                                  [{"start": 0, "end": 10.24}], 0, 1024, 1)
    target, mask = torch.from_numpy(targets[None, 0]), torch.from_numpy(masks[None, 0])
    logits = torch.zeros_like(target)
    logits[:, 1:, 150] = 4
    logits[:, 1:, 197:204] = 6
    logits.requires_grad_()
    sentence_hard_loss(logits, target, mask).sum().backward()
    assert torch.all(logits.grad[:, 1:, 197:204] == 0)
    assert logits.grad[0, 1, 150] > 0
    assert logits.grad[0, 2, 150] > 0


@pytest.mark.parametrize("objective", [SENTENCE_EDGE_OBJECTIVE, REGULARIZED_SENTENCE_OBJECTIVE,
                                       SPARSE_BOUNDARY_OBJECTIVE])
def test_prediction_slot_permutation_preserves_loss_and_gradient_with_overlap_and_different_masks(objective):
    torch.manual_seed(29)
    initial = torch.randn((2, 3, 3, 200))
    target = torch.zeros_like(initial)
    target[:, 0, 0, 20:120] = 1
    target[:, 0, 1, 20] = 1
    target[:, 0, 2, 120] = 1
    target[:, 1, 0, 60:180] = 1
    target[:, 1, 1, 60] = 1
    target[:, 1, 2, 180] = 1
    mask = torch.ones_like(initial)
    mask[:, 1, :, 160:] = 0
    mask[:, 2, :, ::3] = 0
    prediction = initial.clone().requires_grad_()
    original = pit_loss(prediction, target, mask, objective)
    original.backward()
    order = [2, 0, 1]
    moved = initial[:, order].clone().requires_grad_()
    permuted = pit_loss(moved, target, mask, objective)
    permuted.backward()
    assert original.item() == pytest.approx(permuted.item(), rel=1e-6)
    assert torch.allclose(moved.grad, prediction.grad[:, order], atol=1e-7)


def test_teacher_anchor_preserves_correct_edges_without_protecting_known_internal_false_peaks():
    target = torch.zeros((1, 1, 3, 100))
    target[:, :, 0, 10:90] = 1
    target[:, :, 1, 10] = 1
    target[:, :, 2, 90] = 1
    teacher = torch.full_like(target, -4)
    teacher[:, :, 0, 10:90] = 4
    teacher[:, :, 1, 10] = 4
    teacher[:, :, 2, 90] = 4
    teacher[:, :, 1:, 50] = 4
    initial = teacher.clone()
    initial[:, :, 1, 10] = 2
    initial[:, :, 1:, 50] = 2
    gradients = []
    for anchor in (0, 10):
        student = initial.clone().requires_grad_()
        parent = teacher.clone().requires_grad_()
        pit_loss(student, target, torch.ones_like(target), TEACHER_SENTENCE_OBJECTIVE,
                 teacher_logits=parent, hard_weight=1, teacher_weight=anchor).backward()
        gradients.append(student.grad)
        assert parent.grad is None
    assert gradients[1][0, 0, 1, 10] < gradients[0][0, 0, 1, 10]
    assert gradients[1][0, 0, 1, 50] == gradients[0][0, 0, 1, 50]
    assert gradients[1][0, 0, 2, 50] == gradients[0][0, 0, 2, 50]


@pytest.mark.parametrize("objective", [TEACHER_SENTENCE_OBJECTIVE, BALANCED_TEACHER_SENTENCE_OBJECTIVE,
                                       CONFIDENT_TEACHER_SENTENCE_OBJECTIVE])
def test_teacher_anchor_remains_anonymous_slot_invariant_and_ignores_unknown_frames(objective):
    torch.manual_seed(43)
    teacher = torch.randn((1, 3, 3, 100))
    student = torch.randn_like(teacher)
    target = torch.zeros_like(student)
    target[:, 0, 0, 10:80] = 1
    target[:, 0, 1, 10] = 1
    target[:, 0, 2, 80] = 1
    target[:, 1, 0, 50:90] = 1
    target[:, 1, 1, 50] = 1
    target[:, 1, 2, 90] = 1
    mask = torch.ones_like(target)
    mask[:, :, :, 95:] = 0
    original_student = student.clone().requires_grad_()
    original = pit_loss(original_student, target, mask, objective, teacher_logits=teacher)
    original.backward()
    assert torch.all(original_student.grad[..., 95:] == 0)
    moved = student[:, [2, 0, 1]].clone().requires_grad_()
    swapped = pit_loss(moved, target, mask, objective, teacher_logits=teacher)
    swapped.backward()
    assert original.item() == pytest.approx(swapped.item(), rel=1e-6)
    assert torch.allclose(moved.grad, original_student.grad[:, [2, 0, 1]], atol=1e-7)
    moved_teacher = pit_loss(student, target, mask, objective, teacher_logits=teacher[:, [1, 2, 0]])
    assert original.item() == pytest.approx(moved_teacher.item(), rel=1e-6)


def test_teacher_objective_requires_an_explicit_matching_teacher():
    logits = torch.zeros((1, 1, 3, 100))
    with pytest.raises(ValueError, match="teacher"):
        pit_loss(logits, logits, logits, TEACHER_SENTENCE_OBJECTIVE)


def test_balanced_teacher_anchor_does_not_dilute_a_correct_true_edge_with_more_background():
    gradients = []
    for length in (20, 200):
        target = torch.zeros((1, 3, length))
        target[:, 1:, 5] = 1
        teacher = torch.full_like(target, -4)
        teacher[:, 1:, 5] = 4
        student = teacher.clone()
        student[:, 1:, 5] = 2
        student.requires_grad_()
        trusted_teacher_loss(student, teacher, target, torch.ones_like(target), balanced=True).sum().backward()
        gradients.append(student.grad[0, 1, 5].item())
    assert gradients[0] < 0
    assert gradients[0] == pytest.approx(gradients[1])


def test_balanced_teacher_objective_handles_empty_trusted_classes_and_frozen_outputs():
    student = torch.randn((1, 3, 3, 100), requires_grad=True)
    teacher = torch.randn_like(student, requires_grad=True)
    loss = pit_loss(student, torch.zeros_like(student), torch.zeros_like(student), BALANCED_TEACHER_SENTENCE_OBJECTIVE,
                    teacher_logits=teacher)
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(student.grad).all()
    assert torch.all(student.grad == 0)
    assert teacher.grad is None


def test_confident_teacher_never_protects_published_false_peaks_or_soft_label_shoulders():
    target = torch.zeros((1, 1, 3, 100))
    target[:, :, 0, 10:90] = 1
    target[:, :, 1, 10] = 1
    target[:, :, 2, 90] = 1
    target[:, :, 1, 11] = 0.2
    teacher = torch.full_like(target, -5)
    teacher[:, :, 0, 10:90] = 4
    teacher[:, :, 1, 10] = 2
    teacher[:, :, 2, 90] = 2
    teacher[:, :, 1, 11] = -4
    teacher[:, :, 1:, 50] = torch.logit(torch.tensor(0.4))
    initial = teacher.clone()
    initial[:, :, 1:, 50] = -2
    initial[:, :, 1, 11] = -2
    initial[:, :, 1, 10] = 1
    gradients = []
    for weight in (0, 10):
        prediction = initial.clone().requires_grad_()
        parent = teacher.clone().requires_grad_()
        pit_loss(prediction, target, torch.ones_like(target), CONFIDENT_TEACHER_SENTENCE_OBJECTIVE,
                 teacher_logits=parent, hard_weight=1, teacher_weight=weight).backward()
        gradients.append(prediction.grad)
        assert parent.grad is None
    assert gradients[1][0, 0, 1, 10] < gradients[0][0, 0, 1, 10]
    assert torch.equal(gradients[1][:, :, 1:, 50], gradients[0][:, :, 1:, 50])
    assert gradients[1][0, 0, 1, 11] == gradients[0][0, 0, 1, 11]


def test_sparse_boundary_objective_is_explicit_and_preserves_parent_with_zero_regularization():
    torch.manual_seed(17)
    prediction = torch.randn((2, 3, 3, 100))
    target = torch.zeros_like(prediction)
    target[:, 0, 0, 10:80] = 1
    target[:, 0, 1, 10] = 1
    target[:, 0, 2, 80] = 1
    mask = torch.ones_like(target)
    assert torch.equal(pit_loss(prediction, target, mask), pit_loss(prediction, target, mask, LOSS_OBJECTIVE))
    assert torch.equal(pit_loss(prediction, target, mask, SPARSE_BOUNDARY_OBJECTIVE, hard_weight=0),
                       pit_loss(prediction, target, mask, LOSS_OBJECTIVE))


def test_sparse_boundary_regularization_pushes_true_peaks_up_and_sentence_exterior_false_peaks_down():
    target = torch.zeros((1, 1, 3, 200))
    target[:, :, 0, 20:150] = 1
    target[:, :, 1, 20] = 1
    target[:, :, 2, 150] = 1
    initial = torch.full_like(target, -4)
    initial[:, :, 0, 20:150] = 4
    initial[:, :, 0, 90] = -4
    initial[:, :, 1:, 180] = 4
    gradients = []
    for objective in (REGULARIZED_SENTENCE_OBJECTIVE, SPARSE_BOUNDARY_OBJECTIVE):
        prediction = initial.clone().requires_grad_()
        loss = pit_loss(prediction, target, torch.ones_like(target), objective)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(prediction.grad).all()
        gradients.append(prediction.grad)
    assert gradients[1][0, 0, 1, 20] < gradients[0][0, 0, 1, 20] < 0
    assert gradients[1][0, 0, 2, 150] < gradients[0][0, 0, 2, 150] < 0
    assert gradients[1][0, 0, 1, 180] > gradients[0][0, 0, 1, 180] > 0
    assert gradients[1][0, 0, 2, 180] > gradients[0][0, 0, 2, 180] > 0
    assert gradients[1][0, 0, 0, 90] == gradients[0][0, 0, 0, 90]


def test_sparse_boundary_regularization_does_not_dilute_positive_edges_with_more_background():
    gradients = []
    for length in (20, 200):
        target = torch.zeros((1, 3, length))
        target[:, 1:, 5] = 1
        prediction = torch.zeros_like(target, requires_grad=True)
        sparse_boundary_hard_loss(prediction, target, torch.ones_like(target)).sum().backward()
        gradients.append(prediction.grad[0, 1, 5].item())
    assert gradients[0] < 0
    assert gradients[0] == pytest.approx(gradients[1])


@pytest.mark.parametrize("positive,negative", [(True, True), (True, False), (False, True), (False, False)])
def test_sparse_boundary_regularization_averages_only_present_edge_classes(positive, negative):
    target = torch.zeros((1, 3, 20))
    mask = torch.zeros_like(target)
    if positive:
        target[:, 1:, 5] = 1
        mask[:, 1:, 5] = 1
    if negative:
        mask[:, 1:, 10:] = 1
    prediction = torch.zeros_like(target, requires_grad=True)
    loss = sparse_boundary_hard_loss(prediction, target, mask)
    expected = torch.log(torch.tensor(2.0)).item() if positive or negative else 0.0
    assert torch.allclose(loss[:, 1:], torch.full((1, 2), expected))
    assert loss[:, 0].item() == 0
    loss.sum().backward()
    assert torch.isfinite(prediction.grad).all()
    if positive:
        assert torch.all(prediction.grad[:, 1:, 5] < 0)
    if negative:
        assert torch.all(prediction.grad[:, 1:, 10:].sum(-1) > 0)


def test_sparse_boundary_objective_ignores_unknown_extensions_without_changing_known_gradients():
    torch.manual_seed(29)
    initial = torch.randn((1, 1, 3, 100))
    target = torch.zeros_like(initial)
    target[:, :, 0, 10:80] = 1
    target[:, :, 1, 10] = 1
    target[:, :, 2, 80] = 1
    prediction = initial.clone().requires_grad_()
    original = pit_loss(prediction, target, torch.ones_like(target), SPARSE_BOUNDARY_OBJECTIVE)
    original.backward()
    extended = torch.cat((initial, torch.full_like(initial, 1000)), -1).requires_grad_()
    extended_target = torch.cat((target, torch.ones_like(target)), -1)
    extended_mask = torch.cat((torch.ones_like(target), torch.zeros_like(target)), -1)
    measured = pit_loss(extended, extended_target, extended_mask, SPARSE_BOUNDARY_OBJECTIVE)
    measured.backward()
    assert original.item() == pytest.approx(measured.item(), rel=1e-6)
    assert torch.allclose(prediction.grad, extended.grad[..., :100], atol=1e-7)
    assert torch.all(extended.grad[..., 100:] == 0)


def test_sparse_boundary_objective_has_finite_zero_loss_and_gradient_without_known_frames():
    prediction = torch.randn((2, 3, 3, 200), requires_grad=True)
    target = torch.rand_like(prediction)
    loss = pit_loss(prediction, target, torch.zeros_like(prediction), SPARSE_BOUNDARY_OBJECTIVE)
    loss.backward()
    assert loss.item() == 0
    assert torch.isfinite(prediction.grad).all()
    assert torch.all(prediction.grad == 0)


@pytest.mark.parametrize("logit", [-1000.0, 1000.0])
def test_sparse_boundary_objective_keeps_extreme_finite_logits_stable(logit):
    prediction = torch.full((1, 2, 3, 100), logit, requires_grad=True)
    target = torch.zeros_like(prediction)
    target[:, 0, 0, 10:80] = 1
    target[:, 0, 1, 10] = 1
    target[:, 0, 1, 11] = 0.2
    target[:, 0, 2, 80] = 1
    mask = torch.ones_like(target)
    mask[..., 90:] = 0
    loss = pit_loss(prediction, target, mask, SPARSE_BOUNDARY_OBJECTIVE)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(prediction.grad).all()
    assert torch.all(prediction.grad[..., 90:] == 0)


def test_sparse_boundary_regularization_preserves_gaussian_labels_and_never_mines_their_shoulders_as_negatives():
    targets, masks = make_targets([{"start": 1.0, "end": 2.0, "slot": 0},
                                   {"start": 2.0, "end": 3.0, "slot": 0}],
                                  [{"start": 0, "end": 10.24}], 0, 1024, 1)
    target, mask = torch.from_numpy(targets[None, 0]), torch.from_numpy(masks[None, 0])
    prediction = torch.zeros_like(target)
    prediction[:, 1:] = torch.logit(target[:, 1:].clamp(1e-5, 1 - 1e-5))
    prediction.requires_grad_()
    loss = sparse_boundary_hard_loss(prediction, target, mask)
    loss.sum().backward()
    support = (target[:, 1:, 197:204] > 0) & (target[:, 1:, 197:204] < 1)
    assert torch.allclose(prediction.grad[:, 1:, 197:204][support], torch.zeros_like(
        prediction.grad[:, 1:, 197:204][support]), atol=1e-7)
    assert torch.isfinite(loss).all()
    assert torch.isfinite(prediction.grad).all()
