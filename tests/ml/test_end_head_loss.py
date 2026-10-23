"""Frozen anonymous-slot alignment and supervised terminal-peak optimization."""

import itertools

import pytest
import torch
from torch.nn import functional as F

from koumori.ml.end_head_loss import align_end_targets, end_head_loss
from koumori.ml.model import weighted_head_loss


def gaussian_targets(centers=(30, 65), frames=100):
    target = torch.zeros((1, len(centers), frames))
    positions = torch.arange(frames)
    for slot, center in enumerate(centers):
        distance = positions - center
        target[0, slot] = torch.where(distance.abs() <= 3, torch.exp(-0.5 * distance.float().square()), 0)
    return target


def supervision():
    target = torch.zeros((1, 3, 3, 100))
    target[0, 0, 0, 10:50] = 1
    target[0, 0, 1, 10] = 1
    target[0, 0, 2, 50] = 1
    target[0, 1, 0, 30:80] = 1
    target[0, 1, 1, 30] = 1
    target[0, 1, 2, 80] = 1
    mask = torch.ones_like(target)
    mask[0, 1, :, 90:] = 0
    mask[0, 2, :, :5] = 0
    return target, mask


def test_frozen_parent_alignment_returns_predicted_to_target_assignment_and_moves_mask_with_labels():
    target, mask = supervision()
    order = [2, 0, 1]
    parent = (target[:, order] * 12 - 6).requires_grad_()
    original_target, original_mask = target.clone(), mask.clone()
    aligned_target, aligned_mask, assignment = align_end_targets(parent, target, mask)
    assert assignment.tolist() == [order]
    assert assignment.dtype == torch.int64
    assert torch.equal(aligned_target, target[:, order])
    assert torch.equal(aligned_mask, mask[:, order])
    assert torch.equal(target, original_target)
    assert torch.equal(mask, original_mask)
    student = torch.zeros((1, 3, 100), requires_grad=True)
    end_head_loss(student, aligned_target[:, :, 2], aligned_mask[:, :, 2],
                  parent_logits=parent[:, :, 2], teacher_weight=1).backward()
    assert parent.grad is None


def test_parent_assignment_matches_the_existing_full_head_pit_cost_and_deterministic_ties():
    torch.manual_seed(43)
    target, mask = supervision()
    parent = torch.randn_like(target)
    _, _, assignment = align_end_targets(parent, target, mask)
    weights = parent.new_tensor([1, 2, 2])
    costs = []
    permutations = list(itertools.permutations(range(3)))
    for order in permutations:
        costs.append(sum((weighted_head_loss(parent[:, p], target[:, t], mask[:, t]) * weights).sum(-1) / 5
                         for p, t in enumerate(order)))
    assert assignment.tolist() == [list(permutations[torch.stack(costs, 1).argmin(1).item()])]
    _, _, tied = align_end_targets(torch.zeros_like(target), torch.zeros_like(target), torch.zeros_like(mask))
    assert tied.tolist() == [[0, 1, 2]]


def test_alignment_is_equivariant_to_parent_and_gold_slot_permutations():
    target, mask = supervision()
    parent = target * 12 - 6
    original_target, original_mask, _ = align_end_targets(parent, target, mask)
    prediction_order, target_order = [1, 2, 0], [2, 0, 1]
    aligned_target, aligned_mask, assignment = align_end_targets(
        parent[:, prediction_order], target[:, target_order], mask[:, target_order])
    assert torch.equal(aligned_target, original_target[:, prediction_order])
    assert torch.equal(aligned_mask, original_mask[:, prediction_order])
    assert assignment.tolist() == [[target_order.index(slot) for slot in prediction_order]]


def test_bce_matches_v1_end_weighting_and_does_not_dilute_with_unlabelled_slots():
    torch.manual_seed(17)
    target = gaussian_targets()
    logits = torch.randn_like(target)
    mask = torch.ones_like(target)
    mask[:, 1, 50:] = 0
    weight = (1 + 19 * target) * mask
    expected = ((F.binary_cross_entropy_with_logits(logits, target, reduction='none') * weight).sum(-1)
                / weight.sum(-1)).mean()
    original = end_head_loss(logits, target, mask, objective='bce')
    assert torch.equal(original, expected)
    empty = torch.zeros_like(logits[:, :1])
    extended = end_head_loss(torch.cat((logits, empty), 1), torch.cat((target, empty), 1),
                             torch.cat((mask, empty), 1), objective='bce')
    assert torch.equal(original, extended)


@pytest.mark.parametrize('objective', ['bce', 'localized'])
def test_slot_permutations_preserve_loss_and_corresponding_gradients(objective):
    torch.manual_seed(29)
    target = gaussian_targets((20, 50, 80))
    initial, teacher = torch.randn_like(target), torch.randn_like(target)
    mask = torch.ones_like(target)
    mask[:, 1, :10] = 0
    mask[:, 2, 90:] = 0
    first = initial.clone().requires_grad_()
    loss = end_head_loss(first, target, mask, parent_logits=teacher, objective=objective)
    loss.backward()
    order = [2, 0, 1]
    second = initial[:, order].clone().requires_grad_()
    measured = end_head_loss(second, target[:, order], mask[:, order], parent_logits=teacher[:, order], objective=objective)
    measured.backward()
    assert loss.item() == pytest.approx(measured.item(), rel=1e-6)
    assert torch.allclose(second.grad, first.grad[:, order], atol=1e-7)


@pytest.mark.parametrize('objective', ['bce', 'localized'])
def test_unknown_values_and_padding_cannot_change_known_loss_or_gradient(objective):
    torch.manual_seed(29)
    target = gaussian_targets((20, 75))
    initial, teacher = torch.randn_like(target), torch.randn_like(target)
    mask = torch.ones_like(target)
    mask[..., 90:] = 0
    capture = torch.zeros_like(target)
    capture[..., 50] = 1
    first = initial.clone().requires_grad_()
    loss = end_head_loss(first, target, mask, parent_logits=teacher, objective=objective,
                         capture_negative_mask=capture, capture_weight=.3)
    loss.backward()
    altered = initial.clone()
    altered[..., 90:] = 1000
    second = torch.cat((altered, torch.full_like(altered, -1000)), -1).requires_grad_()
    changed_target = target.clone()
    changed_target[..., 90:] = 1
    measured = end_head_loss(second, torch.cat((changed_target, torch.ones_like(target)), -1),
        torch.cat((mask, torch.zeros_like(mask)), -1),
        parent_logits=torch.cat((teacher, torch.full_like(teacher, 1000)), -1), objective=objective,
        capture_negative_mask=torch.cat((capture, torch.ones_like(capture)), -1), capture_weight=.3)
    measured.backward()
    assert loss.item() == pytest.approx(measured.item(), rel=1e-6)
    assert torch.allclose(first.grad[..., :90], second.grad[..., :90], atol=1e-7)
    assert torch.all(first.grad[..., 90:] == 0)
    assert torch.all(second.grad[..., 90:] == 0)


@pytest.mark.parametrize('shift', [6, 10])
def test_localization_pulls_a_60_to_100ms_late_peak_back_to_the_original_center(shift):
    target = gaussian_targets((40,))
    prediction = torch.full_like(target, -6)
    prediction[..., 40 + shift] = 6
    prediction.requires_grad_()
    loss = (end_head_loss(prediction, target, torch.ones_like(target), localization_weight=1,
                         negative_weight=0, teacher_weight=0)
            - end_head_loss(prediction, target, torch.ones_like(target), objective='bce'))
    loss.backward()
    assert torch.isfinite(loss)
    assert loss.item() > 1
    assert prediction.grad[0, 0, 40] < 0
    assert prediction.grad[0, 0, 40 + shift] > 0


def test_other_slot_true_end_and_gaussian_support_are_excluded_from_local_negative_regularization():
    target = gaussian_targets((40, 48))
    prediction = torch.zeros_like(target, requires_grad=True)
    mask = torch.ones_like(target)
    regularizer = (end_head_loss(prediction, target, mask, teacher_weight=0,
                                 localization_weight=1, negative_weight=1)
                   - end_head_loss(prediction, target, mask, objective='bce'))
    regularizer.backward()
    assert torch.allclose(prediction.grad[0, 0, 45:52], torch.zeros(7), atol=1e-7)
    assert prediction.grad[0, 0, 40] < 0


def test_local_gaussian_kl_is_zero_when_the_masked_local_distribution_matches_gaussian_mass():
    target = gaussian_targets((40,))
    logits = torch.where(target > 0, target.clamp_min(1e-20).log(), -1000).requires_grad_()
    mask = torch.ones_like(target)
    base = end_head_loss(logits, target, mask, objective='bce')
    total = end_head_loss(logits, target, mask, localization_weight=1, negative_weight=0, teacher_weight=0)
    assert total.item() == pytest.approx(base.item(), abs=1e-6)


def test_localization_without_a_known_unit_center_is_zero_even_with_soft_shoulders():
    target = torch.zeros((1, 2, 50))
    target[..., 20:23] = .5
    logits = torch.randn_like(target, requires_grad=True)
    mask = torch.ones_like(target)
    base = end_head_loss(logits, target, mask, objective='bce')
    localized = end_head_loss(logits, target, mask, localization_weight=1, negative_weight=0, teacher_weight=0)
    assert torch.equal(localized, base)


@pytest.mark.parametrize('center', [0, 99])
def test_truncated_core_boundary_has_the_same_localization_as_unknown_padding(center):
    torch.manual_seed(43)
    target = gaussian_targets((center,))
    initial = torch.randn_like(target)
    first = initial.clone().requires_grad_()
    original = end_head_loss(first, target, torch.ones_like(target), teacher_weight=0)
    original.backward()
    extended = torch.cat((initial, torch.full_like(initial, 1000)), -1).requires_grad_()
    measured = end_head_loss(extended, torch.cat((target, torch.ones_like(target)), -1),
        torch.cat((torch.ones_like(target), torch.zeros_like(target)), -1), teacher_weight=0)
    measured.backward()
    assert original.item() == pytest.approx(measured.item(), rel=1e-6)
    assert torch.allclose(first.grad, extended.grad[..., :100], atol=1e-7)
    assert torch.all(extended.grad[..., 100:] == 0)


def test_localized_and_capture_analytic_gradients_match_finite_differences():
    torch.manual_seed(43)
    target = gaussian_targets((5, 20), frames=30).double()
    logits = torch.randn_like(target, requires_grad=True)
    teacher, mask = torch.randn_like(target), torch.ones_like(target)
    capture = torch.zeros_like(target)
    capture[..., 12] = 1
    assert torch.autograd.gradcheck(lambda values: end_head_loss(values, target, mask,
        parent_logits=teacher, radius_frames=10, capture_negative_mask=capture, capture_weight=.1),
        (logits,), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_hard_negative_regularization_suppresses_background_peaks_and_is_tie_stable_under_unknown_padding():
    target = torch.zeros((1, 1, 100))
    initial = torch.zeros_like(target)
    initial[..., 70] = 6
    prediction = initial.clone().requires_grad_()
    loss = (end_head_loss(prediction, target, torch.ones_like(target), localization_weight=0,
                          negative_weight=1, teacher_weight=0)
            - end_head_loss(prediction, target, torch.ones_like(target), objective='bce'))
    loss.backward()
    assert prediction.grad[0, 0, 70] > 0
    moved = torch.cat((initial, torch.zeros_like(initial)), -1).requires_grad_()
    extended_target = torch.zeros_like(moved)
    extended_mask = torch.cat((torch.ones_like(target), torch.zeros_like(target)), -1)
    extended = (end_head_loss(moved, extended_target, extended_mask, localization_weight=0,
                              negative_weight=1, teacher_weight=0)
                - end_head_loss(moved, extended_target, extended_mask, objective='bce'))
    extended.backward()
    assert loss.item() == pytest.approx(extended.item())
    assert torch.allclose(prediction.grad, moved.grad[..., :100])
    assert torch.all(moved.grad[..., 100:] == 0)


def test_teacher_is_detached_and_protects_only_correct_confident_classes():
    target = gaussian_targets((40,))
    teacher = torch.full_like(target, -5)
    teacher[..., 40] = 4
    teacher[..., 75] = 4
    teacher[..., 80] = -1
    initial = torch.full_like(target, -2)
    initial[..., 40] = 1
    gradients = []
    for weight in (0, 1):
        prediction = initial.clone().requires_grad_()
        parent = teacher.clone().requires_grad_()
        loss = end_head_loss(prediction, target, torch.ones_like(target), parent_logits=parent,
                             localization_weight=0, negative_weight=0, teacher_weight=weight)
        loss.backward()
        assert parent.grad is None
        gradients.append(prediction.grad)
    assert gradients[1][0, 0, 40] < gradients[0][0, 0, 40]
    assert gradients[1][0, 0, 70] > gradients[0][0, 0, 70]
    assert gradients[1][0, 0, 75] == gradients[0][0, 0, 75]
    assert gradients[1][0, 0, 80] == gradients[0][0, 0, 80]


@pytest.mark.parametrize('trusted_class', ['positive', 'negative', 'neither'])
def test_teacher_regularization_averages_only_present_trusted_classes(trusted_class):
    target = torch.ones((1, 1, 10)) if trusted_class == 'positive' else torch.zeros((1, 1, 10))
    parent = torch.full_like(target, 4 if trusted_class == 'positive' else -4 if trusted_class == 'negative' else 0)
    prediction = torch.full_like(target, 1 if trusted_class == 'positive' else -1)
    mask = torch.ones_like(target)
    base = end_head_loss(prediction, target, mask, objective='bce')
    measured = end_head_loss(prediction, target, mask, parent_logits=parent,
                             localization_weight=0, negative_weight=0, teacher_weight=1)
    p = parent.sigmoid()
    divergence = p * (F.logsigmoid(parent) - F.logsigmoid(prediction))
    divergence += (1 - p) * (F.logsigmoid(-parent) - F.logsigmoid(-prediction))
    expected = divergence.mean().item() if trusted_class != 'neither' else 0
    assert measured.item() - base.item() == pytest.approx(expected, abs=1e-6)


def test_capture_uses_absolute_publication_threshold_and_only_nonempty_known_slots():
    prediction = torch.zeros((1, 2, 100), requires_grad=True)
    target, mask, capture = torch.zeros_like(prediction), torch.ones_like(prediction), torch.zeros_like(prediction)
    capture[0, 0, 50] = 1
    loss = (end_head_loss(prediction, target, mask, objective='bce', capture_negative_mask=capture,
                         capture_weight=1, capture_threshold=.3, capture_margin=.2)
            - end_head_loss(prediction, target, mask, objective='bce'))
    threshold = torch.logit(torch.tensor(.3)) - .2
    assert loss.item() == pytest.approx(F.softplus(-threshold).item())
    loss.backward()
    assert prediction.grad[0, 0, 50] > 0
    assert torch.count_nonzero(prediction.grad).item() == 1
    mask[0, 0, 50] = 0
    measured = end_head_loss(prediction.detach(), target, mask, objective='bce',
                             capture_negative_mask=capture, capture_weight=1)
    assert torch.equal(measured, end_head_loss(prediction.detach(), target, mask, objective='bce'))


def test_capture_cannot_penalize_any_slot_near_another_true_endpoint():
    target = gaussian_targets((40, 65))
    prediction = torch.zeros_like(target, requires_grad=True)
    mask = torch.ones_like(target)
    capture = torch.zeros_like(target)
    capture[0, 0, 62:69] = 1
    measured = end_head_loss(prediction, target, mask, objective='bce', capture_negative_mask=capture, capture_weight=1)
    base = end_head_loss(prediction, target, mask, objective='bce')
    assert torch.equal(measured, base)


def test_full_record_protection_prevents_negative_penalties_across_both_core_boundaries():
    target = gaussian_targets((48, 75, 102), frames=150)[..., 50:100]
    frames = torch.arange(50, 100)
    protected = torch.stack([(frames - center).abs() <= 5 for center in (48, 75, 102)]).any(0)
    protected = protected[None, None].expand_as(target)
    initial = torch.zeros_like(target)
    initial[..., 3] = 6
    initial[..., 47] = 6
    capture = torch.zeros_like(target)
    capture[..., 3] = 1
    capture[..., 47] = 1
    prediction = initial.clone().requires_grad_()
    mask = torch.ones_like(target)
    regularizer = (end_head_loss(prediction, target, mask, localization_weight=1, negative_weight=1,
        teacher_weight=0, capture_negative_mask=capture, capture_weight=1, true_end_protection_mask=protected)
        - end_head_loss(prediction, target, mask, objective='bce'))
    regularizer.backward()
    assert torch.allclose(prediction.grad[..., 3], torch.zeros_like(prediction.grad[..., 3]), atol=1e-7)
    assert torch.allclose(prediction.grad[..., 47], torch.zeros_like(prediction.grad[..., 47]), atol=1e-7)
    unprotected = initial.clone().requires_grad_()
    penalty = (end_head_loss(unprotected, target, mask, localization_weight=1, negative_weight=1,
        teacher_weight=0, capture_negative_mask=capture, capture_weight=1)
        - end_head_loss(unprotected, target, mask, objective='bce'))
    penalty.backward()
    assert torch.all(unprotected.grad[..., 3] > 0)
    assert torch.all(unprotected.grad[..., 47] > 0)


def test_cross_core_protection_and_loss_are_equivalent_under_unknown_padding_on_both_sides():
    torch.manual_seed(17)
    target = gaussian_targets((48, 75, 102), frames=150)[..., 50:100]
    positions = torch.arange(50, 100)
    protected = torch.stack([(positions - center).abs() <= 5 for center in (48, 75, 102)]).any(0)
    protected = protected[None, None].expand_as(target)
    initial = torch.randn_like(target)
    prediction = initial.clone().requires_grad_()
    mask, capture = torch.ones_like(target), torch.ones_like(target)
    original = end_head_loss(prediction, target, mask, teacher_weight=0, capture_negative_mask=capture,
                             capture_weight=.2, true_end_protection_mask=protected)
    original.backward()
    padding = torch.full_like(initial[..., :10], 1000)
    extended = torch.cat((padding, initial, -padding), -1).requires_grad_()
    added = torch.ones_like(padding)
    zero = torch.zeros_like(padding)
    measured = end_head_loss(extended, torch.cat((added, target, added), -1),
        torch.cat((zero, mask, zero), -1), teacher_weight=0,
        capture_negative_mask=torch.cat((added, capture, added), -1), capture_weight=.2,
        true_end_protection_mask=torch.cat((added, protected.float(), added), -1))
    measured.backward()
    assert original.item() == pytest.approx(measured.item(), rel=1e-6)
    assert torch.allclose(prediction.grad, extended.grad[..., 10:60], atol=1e-7)
    assert torch.all(extended.grad[..., :10] == 0)
    assert torch.all(extended.grad[..., 60:] == 0)
    assert torch.equal(end_head_loss(initial, target, mask, objective='bce', true_end_protection_mask=protected),
                       end_head_loss(initial, target, mask, objective='bce'))


@pytest.mark.parametrize('objective', ['bce', 'localized'])
@pytest.mark.parametrize('logit', [-1000., 1000.])
def test_extreme_finite_inputs_and_empty_supervision_have_finite_zero_or_directional_gradients(objective, logit):
    for known in (False, True):
        target = gaussian_targets((0, 99))
        prediction = torch.full_like(target, logit, requires_grad=True)
        teacher = torch.full_like(target, -logit, requires_grad=True)
        mask = torch.ones_like(target) if known else torch.zeros_like(target)
        loss = end_head_loss(prediction, target, mask, parent_logits=teacher, objective=objective,
                             capture_negative_mask=torch.ones_like(target), capture_weight=.1)
        loss.backward()
        assert torch.isfinite(loss)
        assert torch.isfinite(prediction.grad).all()
        assert teacher.grad is None
        if not known:
            assert loss.item() == 0
            assert torch.all(prediction.grad == 0)


@pytest.mark.parametrize('options', [
    {'objective': 'wrong'}, {'localization_weight': -1}, {'negative_weight': float('inf')},
    {'teacher_weight': float('nan')}, {'radius_frames': 0}, {'radius_frames': 2.5}, {'radius_frames': True},
    {'capture_weight': -1}, {'capture_threshold': 0}, {'capture_threshold': 1},
    {'capture_margin': -1}, {'capture_margin': float('inf')}, {'capture_weight': 1},
])
def test_invalid_configuration_is_rejected(options):
    target = gaussian_targets()
    with pytest.raises(ValueError):
        end_head_loss(torch.zeros_like(target), target, torch.ones_like(target),
                      parent_logits=torch.zeros_like(target), **options)


def test_teacher_is_required_only_for_an_enabled_localized_teacher_term():
    target = gaussian_targets()
    logits, mask = torch.zeros_like(target), torch.ones_like(target)
    assert torch.isfinite(end_head_loss(logits, target, mask, objective='bce'))
    assert torch.isfinite(end_head_loss(logits, target, mask, teacher_weight=0))
    with pytest.raises(ValueError, match='parent'):
        end_head_loss(logits, target, mask)


@pytest.mark.parametrize('fault', ['shape', 'nan', 'target', 'mask', 'teacher_shape', 'capture_shape', 'capture_range',
                                  'protection_shape', 'protection_range', 'protection_nan'])
def test_invalid_end_tensors_are_rejected(fault):
    target = gaussian_targets()
    logits, mask, teacher, capture = (torch.zeros_like(target), torch.ones_like(target),
                                      torch.zeros_like(target), torch.zeros_like(target))
    protection = torch.zeros_like(target)
    if fault == 'shape':
        logits = logits[..., :-1]
    elif fault == 'nan':
        logits[..., 0] = float('nan')
    elif fault == 'target':
        target[..., 0] = 1.1
    elif fault == 'mask':
        mask[..., 0] = -1
    elif fault == 'teacher_shape':
        teacher = teacher[..., :-1]
    elif fault == 'capture_shape':
        capture = capture[..., :-1]
    elif fault == 'capture_range':
        capture[..., 0] = 2
    elif fault == 'protection_shape':
        protection = protection[..., :-1]
    elif fault == 'protection_range':
        protection[..., 0] = 2
    else:
        protection[..., 0] = float('nan')
    with pytest.raises(ValueError):
        end_head_loss(logits, target, mask, parent_logits=teacher, capture_negative_mask=capture,
                      true_end_protection_mask=protection)


@pytest.mark.parametrize('fault', ['shape', 'channels', 'capacity', 'nan'])
def test_invalid_parent_alignment_is_rejected(fault):
    target, mask = supervision()
    parent = torch.zeros_like(target)
    if fault == 'shape':
        parent = parent[..., :-1]
    elif fault == 'channels':
        parent, target, mask = parent[:, :, :2], target[:, :, :2], mask[:, :, :2]
    elif fault == 'capacity':
        parent, target, mask = (torch.zeros((1, 7, 3, 100)) for _ in range(3))
    else:
        parent[..., 0] = float('inf')
    with pytest.raises(ValueError):
        align_end_targets(parent, target, mask)
