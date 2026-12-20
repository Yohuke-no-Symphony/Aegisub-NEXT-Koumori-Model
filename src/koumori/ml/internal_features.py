"""Evaluate the acoustic evidence for a gap independently of the deployed model's peak positions."""

from __future__ import annotations

import numpy as np

from .pair_pauses import BANDS, CONTEXT, MAX_GAP
from .phrase_candidates import MINIMUM_SIDE

STRIDE = 5
CHANNELS = BANDS + 4
DIMENSION = 7 * CHANNELS + 1


def grid(first, last):
    """Cover both boundaries on a 50 ms grid with 250 ms of voice context on either side."""
    for a in range(first + CONTEXT, last - CONTEXT - MINIMUM_SIDE + 1, STRIDE):
        for b in range(a + MINIMUM_SIDE, min(a + MAX_GAP, last - CONTEXT) + 1, STRIDE):
            yield a, b


def describe_grid(raw, points):
    """Contrast both shoulders with the interior, retaining motion under sustained accompaniment."""
    if not len(points):
        return np.empty((0, DIMENSION), np.float32)
    a, b = np.asarray(points, dtype=np.int64).T
    first = int(a.min()) - CONTEXT
    last = int(b.max()) + CONTEXT
    if first < 0 or last > len(raw) or np.any((b - a < MINIMUM_SIDE) | (b - a > MAX_GAP)):
        raise ValueError("Invalid gap or missing acoustic context.")
    section = raw[max(0, first - 2):last]
    mel = section[:, :80]
    moving = np.abs(mel[2:] - mel[:-2]).mean(1)
    movement = np.pad(moving, (2, 0), mode="edge")
    energy = np.abs(section[2:, 80] - section[:-2, 80])
    channels = np.column_stack((mel.reshape(-1, BANDS, 80 // BANDS).mean(2),
                                section[:, 80:], movement, np.pad(energy, (2, 0), mode="edge")))
    x = channels[-(last - first):].astype(np.float64)
    integral = np.vstack((np.zeros((1, CHANNELS)), x.cumsum(0)))
    square = np.vstack((np.zeros((1, CHANNELS)), (x * x).cumsum(0)))
    a, b = a - first, b - first

    def mean(i, j):
        return (integral[j] - integral[i]) / (j - i)[:, None]

    def deviation(i, j, level):
        return np.sqrt(np.maximum(0., (square[j] - square[i]) / (j - i)[:, None] - level ** 2))

    left, right, gap = mean(a - CONTEXT, a), mean(b, b + CONTEXT), mean(a, b)
    low = np.minimum(left, right)
    middle = (a + b) // 2
    flanks = (deviation(a - CONTEXT, a, left) + deviation(b, b + CONTEXT, right)) * .5
    short = MINIMUM_SIDE // 2
    return np.column_stack((low - gap, np.maximum(left, right) - gap,
                            low - np.maximum(mean(a, middle), mean(middle, b)),
                            flanks - deviation(a, b, gap), gap,
                            mean(a - short, a) - mean(a, a + short),
                            mean(b, b + short) - mean(b - short, b), (b - a) / MAX_GAP)).astype(np.float32)
