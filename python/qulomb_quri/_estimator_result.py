"""Result types and scalar adaptation for the QURI estimator adapter."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ExactEstimate:
    """Exact expectation-value estimate with zero statistical error."""

    value: complex
    error: float = 0.0


@dataclass(frozen=True)
class InternalAccelerationEstimate:
    """Exact estimate returned by an explicitly requested internal boundary."""

    value: complex
    error: float = 0.0
    metrics: Mapping[str, object] = field(default_factory=dict)
    term_expectations: Sequence[complex] = ()


def _to_exact_estimate(estimate: InternalAccelerationEstimate) -> ExactEstimate:
    """Adapt an internal scalar result to the public QURI-compatible result."""
    return ExactEstimate(value=estimate.value)
