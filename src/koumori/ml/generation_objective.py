"""Vectorized anonymous-lane refinement with a frozen, independently matched teacher."""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import torch

from .model import (
    REGULARIZED_SENTENCE_OBJECTIVE as SENTENCE,
)
from .model import (
    SPARSE_BOUNDARY_OBJECTIVE as BOUNDARY,
)
from .model import (
    TEACHER_NEGATIVE_MAXIMUM,
    align_teacher_to_targets,
    sentence_hard_loss,
    sparse_boundary_hard_loss,
    trusted_teacher_loss,
    weighted_head_loss,
)

CONFIDENT_BOUNDARY = "pit-sparse-trusted-boundaries-v9"


def generation_loss(logits, targets, mask, objective, hard_weight, teacher=None):
    """Match complete predictions to labels, irrespective of how teacher slots were assigned."""
    if objective not in (SENTENCE, BOUNDARY, CONFIDENT_BOUNDARY):
        raise ValueError("Invalid generation training objective.")
    batch, slots, heads, length = logits.shape
    if slots > 6 or heads != 3 or targets.shape != logits.shape or mask.shape != logits.shape:
        raise ValueError("Invalid anonymous timing channels or PIT capacity.")

    def expand(values, axis):
        return values.unsqueeze(axis).expand(-1, slots, slots, -1, -1).reshape(-1, heads, length)

    prediction, target, valid = expand(logits, 2), expand(targets, 1), expand(mask, 1)
    hard = sentence_hard_loss if objective == SENTENCE else sparse_boundary_hard_loss
    cost = weighted_head_loss(prediction, target, valid) + hard_weight * hard(prediction, target, valid)
    if objective == CONFIDENT_BOUNDARY:
        if teacher is None or teacher.shape != logits.shape:
            raise ValueError("A matching frozen teacher is required.")
        aligned = align_teacher_to_targets(teacher, targets, mask)
        cost = cost + trusted_teacher_loss(prediction, expand(aligned, 1), target, valid, balanced=True,
                                            negative_maximum=TEACHER_NEGATIVE_MAXIMUM)
    pairs = (cost * cost.new_tensor([1., 2., 2.])).sum(-1).reshape(batch, slots, slots)
    choices = list(itertools.permutations(range(slots)))
    indices = torch.tensor([[row * slots + column for row, column in enumerate(order)] for order in choices],
                           device=logits.device)
    totals = pairs.flatten(1)[:, indices].sum(-1) / (5 * slots)
    return totals.min(1).values.mean()


@torch.no_grad()
def window_difficulty(logits, targets, mask):
    """Mine verified coverage holes, lost edges and interior false peaks from a frozen parent."""
    probability = align_teacher_to_targets(logits, targets, mask).sigmoid()
    active = (targets[:, :, 0] == 1) & (mask[:, :, 0] > 0)
    coverage = ((1 - probability[:, :, 0]) * active).amax((1, 2))
    edges = targets[:, :, 1:]
    positive = (edges >= .5) & (mask[:, :, 1:] > 0)
    interior = active[:, :, None] & (edges == 0) & (mask[:, :, 1:] > 0)
    lost = ((1 - probability[:, :, 1:]) * positive).amax((1, 2, 3))
    false = (probability[:, :, 1:] * interior).amax((1, 2, 3))
    return (coverage + lost + false) / 3


def sampling_distribution(domains, groups, weights, difficulty, fraction=.10):
    """Preserve domain shares and overlap weights while discounting repeated sources."""
    domains = np.asarray(domains)
    difficulty = np.asarray(difficulty, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (not len(weights) or len(groups) != len(weights) or domains.shape != weights.shape
            or difficulty.shape != weights.shape or np.any(difficulty < 0) or not np.isfinite(difficulty).all()
            or np.any(weights <= 0) or not np.isfinite(weights).all() or not 0 <= fraction <= 1):
        raise ValueError("Invalid generation sampling inputs.")
    counts = Counter(zip(domains, groups))
    discount = np.sqrt([counts[key] for key in zip(domains, groups)])
    ordinary = weights / discount
    mass = Counter(domains)
    if "speech" in mass and "singing" in mass:
        mass["speech"] = mass["singing"] = (mass["speech"] + mass["singing"]) / 2
    distribution = np.zeros_like(ordinary)
    for domain, share in mass.items():
        subset = domains == domain
        local = ordinary[subset] / ordinary[subset].sum()
        scores = difficulty[subset]
        if scores.any():
            hard = local * (scores >= np.quantile(scores[scores > 0], .8)) * (scores > 0)
            local = (1 - fraction) * local + fraction * hard / hard.sum()
        distribution[subset] = share * local
    return distribution / distribution.sum()
