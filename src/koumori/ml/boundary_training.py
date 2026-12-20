"""Losses and early stopping for the offline acoustic branch."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from .boundary_samples import ACOUSTIC, CONTEXT

BATCH = 48


def _human_loss(prediction, targets, masks, end_only):
    first = 2 if end_only else 0
    p, y, known = prediction[:, first:], targets[:, first:], masks[:, first:]
    positive, negative = y * known, (1 - y) * known
    # Balanced Brier classification does not treat the unlabeled side as a negative example.
    correct = ((1 - p).square() * positive).sum(-1) / positive.sum(-1).clamp_min(1)
    wrong = (p.square() * negative).sum(-1) / negative.sum(-1).clamp_min(1)
    classification = (correct + wrong).sum(-1)
    # Position error has support only on explicitly reviewed edges and reviewed neighboring frames.
    edges = 1 if end_only else 2
    active = p[:, -edges:] * known[:, -edges:]
    gold = positive[:, -edges:]
    kernel = torch.arange(-25, 26, device=p.device, dtype=p.dtype).abs().view(1, 1, -1) / 25
    vicinity = F.max_pool1d(gold, 51, 1, 25)
    distance = F.conv1d(gold, kernel.expand(edges, 1, -1), padding=25, groups=edges).clamp_max(1)
    local = active * vicinity
    position = (local * distance).sum((1, 2)) / local.sum((1, 2)).clamp_min(1)
    total = classification + .2 * position
    if not end_only:
        intersection = (p[:, 0] * positive[:, 0]).sum(1)
        union = positive[:, 0].sum(1) + (p[:, 0] * negative[:, 0]).sum(1)
        total = total + .5 * (1 - (intersection + .01) / (union + .01))
    return total


def _loss(model, inputs, targets, masks, bags, peaks, weights, human):
    prediction = model(inputs)
    parent = inputs[:, ACOUSTIC:ACOUSTIC + 3, CONTEXT:-CONTEXT]
    end_only = model.mode == "end"
    edge = prediction[:, 2:] if end_only else prediction[:, 1:]
    # Multiple-instance supervision: a coarse split needs a peak somewhere on each side.
    # An unbroken note should not contain a strong artificial break.
    split = (edge * (bags > 0)[:, None]).amax(-1)
    joined = (edge * (bags < 0)[:, None]).amax(-1)
    missed = F.relu(.55 - split).square().mean(1) * (bags > 0).any(1)
    fragmented = F.relu(joined - .30).square().mean(1)
    # The official model remains the anchor outside reviewed edges.
    drift = (prediction - parent).square() * (1 - masks)
    loss = missed + fragmented + 4 * drift.mean((1, 2)) + drift.amax((1, 2))
    # A two-pass listening agreement only asks for a nearby peak on the agreed side.
    # Unknown frames never supply negative examples or exact location targets.
    positive = peaks[:, 1:] if end_only else peaks
    local = (edge * positive).amax(-1)
    loss = loss + (F.relu(.6 - local).square() * positive.any(-1)).sum(1)
    if human:
        loss = loss + 3 * _human_loss(prediction, targets, masks, end_only)
    return (loss * weights).mean()


def _batches(data, device, indices=None):
    arrays = (data.features, data.targets, data.masks, data.bags, data.peaks, data.weights)
    if indices is None:
        for i in range(0, len(data), BATCH):
            yield [v[i:i + BATCH].to(device) for v in arrays]
    else:
        for selected in indices.split(BATCH):
            yield [v.index_select(0, selected).to(device) for v in arrays]


@torch.no_grad()
def _evaluate(model, data, device):
    model.eval()
    total = torch.zeros((), device=device)
    for batch in _batches(data, device):
        total += len(batch[0]) * _loss(model, *batch, human=data.summary["has_masks"])
    value = float(total) / len(data)
    if not math.isfinite(value):
        raise ValueError("Nonfinite acoustic evaluation loss.")
    return value


def fit(factory, data, mode, seed, epochs, device, validation):
    if (data.split != "train" or not len(data) or type(seed) is not int
            or type(epochs) is not int or not 1 <= epochs <= 12):
        raise ValueError("Require training examples, an integer seed and 1–12 epochs.")
    if validation is not None and (validation.split != "validation" or not len(validation)
                                   or data.groups & validation.groups or data.recordings & validation.recordings):
        raise ValueError("Validation must not overlap a training source.")
    monitor = validation if validation is not None else data
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        model = factory(mode).to(device)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    initial = _evaluate(model, data, device)
    best = math.inf
    best_state, best_epoch, history = None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(data), generator=rng)
        for batch in _batches(data, device, order):
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, *batch, human=data.summary["has_masks"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        metric = _evaluate(model, monitor, device)
        history.append(metric)
        if metric < best - 1e-8:
            best, best_epoch = metric, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= 3:
            break
    model.load_state_dict(best_state)
    final = _evaluate(model, data, device)
    weak_only = not data.summary["usable_end"] if mode == "end" else data.summary["weak_only"]
    return model.cpu().eval(), {"seed": seed, "mode": mode, "epochs": len(history), "device": str(device),
                               "initial_loss": initial, "final_loss": final, "best_epoch": best_epoch,
                               "monitor": monitor.split, "monitor_losses": history, "best_loss": best,
                               "evidence": data.summary, "weak_only": weak_only}
