"""Small noncausal temporal model with anonymous parallel subtitle lanes."""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F

LOSS_OBJECTIVE = "pit-weighted-edges-v1"
BALANCED_EDGE_OBJECTIVE = "pit-balanced-edge-classes-v2"
SENTENCE_EDGE_OBJECTIVE = "pit-sentence-hard-examples-v3"
REGULARIZED_SENTENCE_OBJECTIVE = "pit-weighted-sentence-regularization-v4"
TEACHER_SENTENCE_OBJECTIVE = "pit-teacher-anchored-sentence-v5"
BALANCED_TEACHER_SENTENCE_OBJECTIVE = "pit-balanced-teacher-sentence-v6"
CONFIDENT_TEACHER_SENTENCE_OBJECTIVE = "pit-confident-teacher-sentence-v7"
SPARSE_BOUNDARY_OBJECTIVE = "pit-sparse-boundary-regularization-v8"
TEACHER_NEGATIVE_MAXIMUM = 0.1
HARD_EXAMPLE_FRACTION = 0.05
HARD_EXAMPLE_WEIGHT = 0.1
LOSS_OBJECTIVES = (LOSS_OBJECTIVE, BALANCED_EDGE_OBJECTIVE, SENTENCE_EDGE_OBJECTIVE, REGULARIZED_SENTENCE_OBJECTIVE,
                   SPARSE_BOUNDARY_OBJECTIVE)
TEACHER_LOSS_OBJECTIVES = (TEACHER_SENTENCE_OBJECTIVE, BALANCED_TEACHER_SENTENCE_OBJECTIVE,
                           CONFIDENT_TEACHER_SENTENCE_OBJECTIVE)
REFINEMENT_LOSS_OBJECTIVES = (*LOSS_OBJECTIVES, *TEACHER_LOSS_OBJECTIVES)


class TemporalBlock(nn.Module):
    def __init__(self, width: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.first = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.second = nn.Conv1d(width, width, 3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.dropout(F.relu(self.first(inputs)))
        residual = self.dropout(self.second(residual))
        return F.relu(inputs + residual)


class TimingModel(nn.Module):
    def __init__(self, slots: int = 3, width: int = 64):
        super().__init__()
        if slots < 1:
            raise ValueError("At least one output slot is required.")
        self.slots = slots
        self.width = width
        self.projection = nn.Conv1d(82, width, 1)
        self.blocks = nn.Sequential(*(TemporalBlock(width, 2 ** index) for index in range(8)))
        self.output = nn.Conv1d(width, slots * 3, 1)
        nn.init.constant_(self.output.bias, -2.0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        encoded = self.blocks(F.relu(self.projection(inputs)))
        logits = self.output(encoded)[:, :, 512:1536]
        return logits.reshape(inputs.shape[0], self.slots, 3, 1024)


class ExportModel(nn.Module):
    def __init__(self, model: TimingModel):
        super().__init__()
        self.model = model

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(features)).permute(0, 3, 1, 2)


def hard_example_mean(loss: torch.Tensor, eligible: torch.Tensor) -> torch.Tensor:
    """Mine trusted errors independently for each sample and head, excluding unknown padding."""
    maximum = max(1, math.ceil(loss.shape[-1] * HARD_EXAMPLE_FRACTION))
    count = torch.ceil(eligible.sum(-1) * HARD_EXAMPLE_FRACTION).to(torch.int64)
    hardest = loss.masked_fill(~eligible, -torch.inf).topk(maximum, dim=-1).values
    selected = torch.arange(maximum, device=loss.device) < count[..., None]
    return torch.where(selected, hardest, 0).sum(-1) / count.clamp_min(1)


def balanced_head_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    positive = target * valid
    negative = (1 - target) * valid
    positive_mass, negative_mass = positive.sum(-1), negative.sum(-1)
    positive_loss = -(F.logsigmoid(prediction) * positive).sum(-1) / positive_mass.clamp_min(1e-8)
    negative_loss = -(F.logsigmoid(-prediction) * negative).sum(-1) / negative_mass.clamp_min(1e-8)
    classes = (positive_mass > 0).to(prediction.dtype) + (negative_mass > 0).to(prediction.dtype)
    return (positive_loss + negative_loss) / classes.clamp_min(1)


def sentence_head_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    base = balanced_head_loss(prediction, target, valid)
    active = (target[:, 0] == 1) & (valid[:, 0] > 0)
    coverage_hard = hard_example_mean(F.softplus(-prediction[:, 0]), active)
    coverage = (base[:, 0] + coverage_hard) / (1 + active.any(-1).to(prediction.dtype))
    interior = active[:, None] & (target[:, 1:] == 0) & (valid[:, 1:] > 0)
    edge_hard = hard_example_mean(F.softplus(prediction[:, 1:]), interior)
    edges = (base[:, 1:] + edge_hard) / (1 + interior.any(-1).to(prediction.dtype))
    return torch.cat((coverage[:, None], edges), dim=1)


def weighted_head_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    positive_weight = 1 + target * prediction.new_tensor([0.0, 19.0, 19.0])[None, :, None]
    weighted = F.binary_cross_entropy_with_logits(prediction, target, reduction="none") * positive_weight * valid
    return weighted.sum(-1) / (positive_weight * valid).sum(-1).clamp_min(1)


def sentence_hard_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    active = (target[:, 0] == 1) & (valid[:, 0] > 0)
    coverage = hard_example_mean(F.softplus(-prediction[:, 0]), active)
    interior = active[:, None] & (target[:, 1:] == 0) & (valid[:, 1:] > 0)
    edges = hard_example_mean(F.softplus(prediction[:, 1:]), interior)
    return torch.cat((coverage[:, None], edges), dim=1)


def sparse_boundary_hard_loss(prediction: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Balance Gaussian boundary support against trusted hard negatives, including outside sentences and empty slots."""
    active = (target[:, 0] == 1) & (valid[:, 0] > 0)
    coverage = hard_example_mean(F.softplus(-prediction[:, 0]), active)
    positive = target[:, 1:] * valid[:, 1:]
    positive_mass = positive.sum(-1)
    positive_loss = (F.binary_cross_entropy_with_logits(prediction[:, 1:], target[:, 1:], reduction="none")
                     * positive).sum(-1) / positive_mass.clamp_min(1e-8)
    negative = (target[:, 1:] == 0) & (valid[:, 1:] > 0)
    negative_loss = hard_example_mean(F.softplus(prediction[:, 1:]), negative)
    classes = (positive_mass > 0).to(prediction.dtype) + negative.any(-1).to(prediction.dtype)
    edges = (positive_loss + negative_loss) / classes.clamp_min(1)
    return torch.cat((coverage[:, None], edges), dim=1)


def trusted_teacher_loss(prediction: torch.Tensor, teacher: torch.Tensor,
                         target: torch.Tensor, valid: torch.Tensor, *, balanced: bool = False,
                         negative_maximum: float | None = None) -> torch.Tensor:
    teacher = teacher.detach()
    probability = teacher.sigmoid()
    correct = ((probability >= 0.5) == (target >= 0.5)).to(prediction.dtype) * valid
    if negative_maximum is not None:
        correct = (((target >= 0.5) & (probability >= 0.5))
                   | ((target == 0) & (probability <= negative_maximum))).to(prediction.dtype) * valid
    divergence = probability * (F.logsigmoid(teacher) - F.logsigmoid(prediction))
    divergence += (1 - probability) * (F.logsigmoid(-teacher) - F.logsigmoid(-prediction))
    if balanced:
        positive = correct * (target >= 0.5)
        negative = correct * (target < 0.5)
        positive_mass, negative_mass = positive.sum(-1), negative.sum(-1)
        positive_loss = (divergence * positive).sum(-1) / positive_mass.clamp_min(1)
        negative_loss = (divergence * negative).sum(-1) / negative_mass.clamp_min(1)
        classes = (positive_mass > 0).to(prediction.dtype) + (negative_mass > 0).to(prediction.dtype)
        return (positive_loss + negative_loss) / classes.clamp_min(1)
    return (divergence * correct).sum(-1) / correct.sum(-1).clamp_min(1)


def align_teacher_to_targets(teacher: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Align only the frozen teacher; the student still minimizes its complete new PIT objective."""
    slots = teacher.shape[1]
    with torch.no_grad():
        weights = teacher.new_tensor([1.0, 2.0, 2.0])
        costs = torch.stack([torch.stack([weighted_head_loss(teacher[:, predicted], targets[:, target], mask[:, target])
                                         .mul(weights).sum(-1) / 5 for target in range(slots)], dim=1)
                             for predicted in range(slots)], dim=1)
        permutations = tuple(itertools.permutations(range(slots)))
        alternatives = torch.stack([sum(costs[:, slot, permutation[slot]] for slot in range(slots))
                                    for permutation in permutations], dim=1)
        inverse = torch.tensor([[permutation.index(target) for target in range(slots)] for permutation in permutations],
                               device=teacher.device)
        chosen = inverse[alternatives.argmin(1)]
        return teacher.detach().gather(1, chosen[:, :, None, None].expand(-1, -1, teacher.shape[2], teacher.shape[3]))


def pit_loss(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor,
             objective: str = LOSS_OBJECTIVE, *, teacher_logits: torch.Tensor | None = None,
             hard_weight: float = HARD_EXAMPLE_WEIGHT, teacher_weight: float = 1.0) -> torch.Tensor:
    """Window-level PIT; targets/masks [batch, slot, coverage/start/end, frame]."""
    slots = logits.shape[1]
    if slots > 6:
        raise ValueError("PIT capacity above six requires a different assignment implementation.")
    if objective not in REFINEMENT_LOSS_OBJECTIVES:
        raise ValueError(f"Unsupported training loss objective: {objective}")
    if objective in TEACHER_LOSS_OBJECTIVES and (teacher_logits is None or teacher_logits.shape != logits.shape):
        raise ValueError("Teacher-anchored refinement requires matching frozen teacher outputs.")
    aligned_teacher = align_teacher_to_targets(teacher_logits, targets, mask) if objective in TEACHER_LOSS_OBJECTIVES else None
    channel_weights = logits.new_tensor([1.0, 2.0, 2.0])[None, :, None]
    costs = []
    for predicted_slot in range(slots):
        row = []
        for target_slot in range(slots):
            target = targets[:, target_slot]
            valid = mask[:, target_slot]
            prediction = logits[:, predicted_slot]
            if objective == LOSS_OBJECTIVE:
                head_loss = weighted_head_loss(prediction, target, valid)
                row.append((head_loss * channel_weights.squeeze(-1)).sum(-1) / 5)
                continue
            if objective == SENTENCE_EDGE_OBJECTIVE:
                head_loss = sentence_head_loss(prediction, target, valid)
                row.append((head_loss * channel_weights.squeeze(-1)).sum(-1) / 5)
                continue
            if objective == SPARSE_BOUNDARY_OBJECTIVE:
                head_loss = weighted_head_loss(prediction, target, valid)
                head_loss = head_loss + hard_weight * sparse_boundary_hard_loss(prediction, target, valid)
                row.append((head_loss * channel_weights.squeeze(-1)).sum(-1) / 5)
                continue
            if objective in (REGULARIZED_SENTENCE_OBJECTIVE, *TEACHER_LOSS_OBJECTIVES):
                head_loss = weighted_head_loss(prediction, target, valid)
                head_loss = head_loss + hard_weight * sentence_hard_loss(prediction, target, valid)
                if objective in TEACHER_LOSS_OBJECTIVES:
                    head_loss = head_loss + teacher_weight * trusted_teacher_loss(
                        prediction, aligned_teacher[:, target_slot], target, valid,
                        balanced=objective in (BALANCED_TEACHER_SENTENCE_OBJECTIVE, CONFIDENT_TEACHER_SENTENCE_OBJECTIVE),
                        negative_maximum=TEACHER_NEGATIVE_MAXIMUM if objective == CONFIDENT_TEACHER_SENTENCE_OBJECTIVE
                        else None)
                row.append((head_loss * channel_weights.squeeze(-1)).sum(-1) / 5)
                continue
            coverage = (F.binary_cross_entropy_with_logits(prediction[:, 0], target[:, 0], reduction="none")
                        * valid[:, 0]).sum(-1) / valid[:, 0].sum(-1).clamp_min(1)
            positive = target[:, 1:] * valid[:, 1:]
            negative = (1 - target[:, 1:]) * valid[:, 1:]
            positive_mass, negative_mass = positive.sum(-1), negative.sum(-1)
            positive_loss = -(F.logsigmoid(prediction[:, 1:]) * positive).sum(-1)
            negative_loss = -(F.logsigmoid(-prediction[:, 1:]) * negative).sum(-1)
            edge_loss = (positive_loss / positive_mass.clamp_min(1e-8)
                         + negative_loss / negative_mass.clamp_min(1e-8))
            edge_loss = edge_loss / ((positive_mass > 0).to(logits.dtype)
                                     + (negative_mass > 0).to(logits.dtype)).clamp_min(1)
            head_loss = torch.cat((coverage[:, None], edge_loss), dim=1)
            row.append((head_loss * channel_weights.squeeze(-1)).sum(-1) / 5)
        costs.append(torch.stack(row, dim=1))
    pair_cost = torch.stack(costs, dim=1)
    permutations = tuple(itertools.permutations(range(slots)))
    alternatives = torch.stack([
        sum(pair_cost[:, slot, permutation[slot]] for slot in range(slots)) / slots
        for permutation in permutations
    ], dim=1)
    return alternatives.min(dim=1).values.mean()
