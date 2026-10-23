"""Frozen-parent slot alignment and masked terminal-peak losses."""

from __future__ import annotations

import itertools
import math
from numbers import Real

import torch
from torch.nn import functional as F

from .model import weighted_head_loss

EDGE_SUPPORT_FRAMES = 3
TRUE_EDGE_PROTECTION_FRAMES = 5
HARD_NEGATIVE_FRACTION = 0.05


def _validate_tensors(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, dimensions: int) -> None:
    if (not all(isinstance(value, torch.Tensor) for value in (logits, target, mask))
            or logits.ndim != dimensions or not all(logits.shape)
            or logits.shape != target.shape or logits.shape != mask.shape
            or not logits.is_floating_point() or not target.is_floating_point()
            or target.dtype != logits.dtype or target.device != logits.device or mask.device != logits.device
            or mask.is_complex()):
        raise ValueError("Logits, targets and masks require matching nonempty floating-point shapes and devices.")
    if (not all(torch.isfinite(value).all() for value in (logits, target, mask))
            or torch.any((target < 0) | (target > 1)) or torch.any((mask < 0) | (mask > 1))):
        raise ValueError("Logits must be finite; targets and masks must be finite values in [0, 1].")


def _validate_weight(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite nonnegative number.")


def align_end_targets(parent_logits: torch.Tensor, targets: torch.Tensor,
                      mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align complete targets/masks once using detached parent v1 PIT, returning predicted-to-target slot indices."""
    _validate_tensors(parent_logits, targets, mask, 4)
    batch, slots, channels, frames = parent_logits.shape
    if channels != 3 or slots > 6:
        raise ValueError("Frozen parent alignment requires three heads and at most six anonymous slots.")
    with torch.no_grad():
        parent = parent_logits.detach()
        weights = parent.new_tensor([1.0, 2.0, 2.0])
        costs = torch.stack([torch.stack([
            (weighted_head_loss(parent[:, predicted], targets[:, target], mask[:, target]) * weights).sum(-1) / 5
            for target in range(slots)], dim=1) for predicted in range(slots)], dim=1)
        permutations = tuple(itertools.permutations(range(slots)))
        alternatives = torch.stack([
            sum(costs[:, predicted, permutation[predicted]] for predicted in range(slots)) / slots
            for permutation in permutations], dim=1)
        assignment = torch.tensor(permutations, dtype=torch.int64, device=parent.device)[alternatives.argmin(1)]
        indices = assignment[:, :, None, None].expand(batch, slots, channels, frames)
        return targets.gather(1, indices), mask.gather(1, indices), assignment


def _mean_nonempty(values: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
    return (values * present).sum() / present.sum().clamp_min(1)


def _neighborhood_counts(target: torch.Tensor, known: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    centers = (target >= 0.999) & known
    counts = centers.sum(1).to(target.dtype)
    radius = TRUE_EDGE_PROTECTION_FRAMES
    neighbors = F.conv1d(counts[:, None], target.new_ones((1, 1, 2 * radius + 1)), padding=radius)[:, 0]
    return centers, neighbors


def _local_gaussian_kl(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                       centers: torch.Tensor, protected: torch.Tensor, radius: int) -> torch.Tensor:
    anchors = centers.nonzero(as_tuple=False)
    if not len(anchors):
        return logits.sum(-1) * 0
    batch, slot, center = anchors.unbind(1)
    offsets = torch.arange(-radius, radius + 1, device=logits.device)
    positions = center[:, None] + offsets
    in_core = (positions >= 0) & (positions < logits.shape[-1])
    positions = positions.clamp(0, logits.shape[-1] - 1)
    local_logits = logits[batch[:, None], slot[:, None], positions]
    local_target = target[batch[:, None], slot[:, None], positions]
    local_mask = mask[batch[:, None], slot[:, None], positions]
    known = (local_mask > 0) & in_core
    support = (offsets.abs() <= EDGE_SUPPORT_FRAMES) & (local_target > 0) & known
    local_protection = protected[batch[:, None], slot[:, None], positions]
    negative = (local_target == 0) & known & ~local_protection
    eligible = support | negative
    mass = torch.where(support, local_target * local_mask, 0)
    q = mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(logits.dtype).tiny)
    log_probability = F.log_softmax(local_logits.masked_fill(~eligible, -torch.inf), dim=-1)
    selected_log_probability = torch.where(support, log_probability, 0)
    divergence = (q * (q.clamp_min(torch.finfo(logits.dtype).tiny).log() - selected_log_probability)).sum(-1)
    divergence = divergence.clamp_min(0)
    indices = batch * logits.shape[1] + slot
    sums = logits.new_zeros(logits.shape[0] * logits.shape[1]).scatter_add(0, indices, divergence)
    counts = logits.new_zeros(logits.shape[0] * logits.shape[1]).scatter_add(0, indices, torch.ones_like(divergence))
    return (sums / counts.clamp_min(1)).reshape(logits.shape[:2])


def _hard_negatives(logits: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    rows = []
    for prediction, selected in zip(logits.flatten(0, 1), eligible.flatten(0, 1), strict=True):
        values = F.softplus(prediction[selected])
        if not len(values):
            rows.append(prediction.sum() * 0)
        else:
            count = max(1, math.ceil(len(values) * HARD_NEGATIVE_FRACTION))
            rows.append(values.topk(count).values.mean())
    return torch.stack(rows).reshape(logits.shape[:2])


def _trusted_teacher_kl(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                        parent: torch.Tensor) -> torch.Tensor:
    parent = parent.detach()
    probability = parent.sigmoid()
    positive = ((target >= 0.5) & (probability >= 0.5)).to(logits.dtype) * mask
    negative = ((target == 0) & (probability <= 0.1)).to(logits.dtype) * mask
    divergence = probability * (F.logsigmoid(parent) - F.logsigmoid(logits))
    divergence += (1 - probability) * (F.logsigmoid(-parent) - F.logsigmoid(-logits))
    divergence = divergence.clamp_min(0)
    positive_mass, negative_mass = positive.sum(-1), negative.sum(-1)
    positive_mean = (divergence * positive).sum(-1) / positive_mass.clamp_min(torch.finfo(logits.dtype).tiny)
    negative_mean = (divergence * negative).sum(-1) / negative_mass.clamp_min(torch.finfo(logits.dtype).tiny)
    classes = (positive_mass > 0).to(logits.dtype) + (negative_mass > 0).to(logits.dtype)
    return (positive_mean + negative_mean) / classes.clamp_min(1)


def end_head_loss(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, *,
                  parent_logits: torch.Tensor | None = None, objective: str = "localized",
                  localization_weight: float = 0.05, negative_weight: float = 0.02,
                  teacher_weight: float = 0.25, radius_frames: int = 25,
                  capture_negative_mask: torch.Tensor | None = None, capture_weight: float = 0.0,
                  capture_threshold: float = 0.3, capture_margin: float = 0.2,
                  true_end_protection_mask: torch.Tensor | None = None) -> torch.Tensor:
    """Optimize aligned end logits [batch, slot, frame], preserving v1 BCE and optional trusted localization/capture terms.

    Only batch/slot rows containing known frames enter the primary mean. Localized
    teacher regularization requires matching detached parent end logits when its
    weight is positive. Capture is opt-in for either objective and averages only
    rows with a surviving capture mask; unknown frames, Gaussian support and all
    true-end protection bands never enter capture or hard-negative penalties.
    The optional protection mask must be cropped from complete-record gold ends
    so boundaries just outside this core retain their cross-core protection.
    """
    _validate_tensors(logits, target, mask, 3)
    if objective not in ("bce", "localized"):
        raise ValueError("End-head objective must be 'bce' or 'localized'.")
    for name, value in (("localization_weight", localization_weight), ("negative_weight", negative_weight),
                         ("teacher_weight", teacher_weight), ("capture_weight", capture_weight),
                         ("capture_margin", capture_margin)):
        _validate_weight(name, value)
    if type(radius_frames) is not int or radius_frames < 1:
        raise ValueError("radius_frames must be a positive integer.")
    if (isinstance(capture_threshold, bool) or not isinstance(capture_threshold, Real)
            or not math.isfinite(capture_threshold) or not 0 < capture_threshold < 1):
        raise ValueError("capture_threshold must be finite and strictly between zero and one.")
    if parent_logits is not None:
        _validate_tensors(parent_logits, target, mask, 3)
    elif objective == "localized" and teacher_weight > 0:
        raise ValueError("Enabled localized teacher regularization requires parent_logits.")
    if capture_negative_mask is not None:
        _validate_tensors(logits, target, capture_negative_mask, 3)
    elif capture_weight > 0:
        raise ValueError("Enabled capture regularization requires capture_negative_mask.")
    if true_end_protection_mask is not None:
        _validate_tensors(logits, target, true_end_protection_mask, 3)
    target, mask = target.detach(), mask.detach()
    known = mask > 0
    weights = (1 + 19 * target) * mask
    per_slot = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * weights).sum(-1)
    per_slot = per_slot / weights.sum(-1).clamp_min(torch.finfo(logits.dtype).tiny)
    centers, neighbors = _neighborhood_counts(target, known)
    protected = (neighbors[:, None] > 0).expand_as(known)
    if true_end_protection_mask is not None:
        protected = protected | (true_end_protection_mask.detach() > 0)
    if objective == "localized":
        if localization_weight > 0:
            per_slot = per_slot + localization_weight * _local_gaussian_kl(
                logits, target, mask, centers, protected, radius_frames)
        if negative_weight > 0:
            per_slot = per_slot + negative_weight * _hard_negatives(logits, known & (target == 0) & ~protected)
        if teacher_weight > 0:
            per_slot = per_slot + teacher_weight * _trusted_teacher_kl(logits, target, mask, parent_logits)
    result = _mean_nonempty(per_slot, known.any(-1))
    if capture_weight > 0:
        capture = capture_negative_mask.detach() * mask * (target == 0) * ~protected
        mass = capture.sum(-1)
        boundary = math.log(capture_threshold / (1 - capture_threshold)) - capture_margin
        penalty = (F.softplus(logits - boundary) * capture).sum(-1)
        penalty = penalty / mass.clamp_min(torch.finfo(logits.dtype).tiny)
        result = result + capture_weight * _mean_nonempty(penalty, mass > 0)
    return result
