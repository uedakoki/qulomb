"""Shared sampling correctness bounds for tests and repository benchmarks."""

from __future__ import annotations

from math import log, sqrt


def sample_distribution_tolerance(shots: int, categories: int) -> float:
    """Return a conservative shots-dependent L-infinity confidence bound.

    The bound is a Hoeffding/union-bound envelope at 99.9% confidence.  It is
    intentionally capped at one, the largest possible distribution error.
    """
    if type(shots) is not int or shots < 1:
        raise ValueError("shots must be a positive integer")
    if type(categories) is not int or categories < 1:
        raise ValueError("categories must be a positive integer")
    alpha = 0.001
    return min(1.0, sqrt(log(2.0 * categories / alpha) / (2.0 * shots)) + 1.0 / shots)
