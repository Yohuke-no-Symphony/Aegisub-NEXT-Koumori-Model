"""Class-balanced logistic regression for isolated timing diagnostics."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True)
class LogisticPolicy:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    summary: dict

    def scores(self, features):
        return ((features - self.center) / self.scale).clip(-5., 5.) @ self.coefficients[1:] + self.coefficients[0]


def fit_logistic(features, labels, groups, summary, *, regularization, restore_prior):
    """Balance each class across source groups without learning a file-specific intercept."""
    if not any(labels) or all(labels):
        raise ValueError("Both classes are required for logistic fitting.")
    buckets = list(zip(groups, labels, strict=True))
    counts = Counter(buckets)
    weights = np.array([1. / np.sqrt(counts[k]) for k in buckets])
    y = np.asarray(labels)
    for label in (0, 1):
        weights[y == label] /= weights[y == label].sum() * 2
    x = np.concatenate(features)
    center, scale = x.mean(axis=0), x.std(axis=0).clip(min=.01)
    x = np.column_stack((np.ones(len(x)), ((x - center) / scale).clip(-5., 5.)))

    def objective(coef):
        scores = x @ coef
        penalty = regularization * coef
        penalty[0] = 0.
        loss = weights @ (np.logaddexp(0., scores) - y * scores) + .5 * (coef @ penalty)
        return loss, x.T @ ((expit(scores) - y) * weights) + penalty

    solution = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not solution.success or not np.isfinite(solution.x).all():
        raise ValueError("Timing policy fit failed.")
    coefficients = solution.x.copy()
    if restore_prior:
        positives = sum(labels)
        coefficients[0] += np.log(positives / (len(labels) - positives))
    return LogisticPolicy(center, scale, coefficients, summary)
