from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol


class GateLike(Protocol):
    """Minimal QURI gate surface consumed by the adapter."""

    name: str
    target_indices: Sequence[int]
    control_indices: Sequence[int]
    params: Sequence[float]
    unitary_matrix: Sequence[Sequence[complex]]


class CircuitLike(Protocol):
    """Minimal QURI circuit surface consumed by the adapter."""

    qubit_count: int
    gates: Sequence[GateLike]


class _ShotCircuitLike(CircuitLike, Protocol):
    """Minimal QURI circuit surface consumed by the private shot route."""

    cbit_count: int


class ParametricCircuitLike(CircuitLike, Protocol):
    """Minimal QURI parametric circuit surface consumed by the adapter."""

    parameter_count: int

    def bind_parameters(self, parameter_values: Sequence[float]) -> CircuitLike:
        """Bind positional parameter values using QURI Parts binding order."""
        ...


class CircuitStateLike(Protocol):
    """Minimal circuit-backed state surface consumed by the estimator."""

    qubit_count: int
    circuit: CircuitLike


type PauliLabelLike = Iterable[tuple[int, object]]
type OperatorLike = Mapping[PauliLabelLike, complex] | PauliLabelLike
type SamplerResult = dict[int, int]
type IdealSamplerResult = dict[int, float]


@dataclass(frozen=True)
class ShotResult:
    """Native shot result; `classical_counts` maps final register integers to counts.

    Classical bit 0 is LSB; repeated writes retain the last value. Count totals
    equal positive shots, zero shots is `{}`, and no measurement is `{0: shots}`.
    The host result needs no close. See `create_shot_runner` for invocation.
    """

    classical_counts: dict[int, int]
