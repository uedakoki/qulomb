"""Synchronous QURI Parts sampling jobs backed by the vector sampler."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import cast

from qulomb import Precision
from quri_parts.backend import SamplingBackend, SamplingCounts, SamplingJob, SamplingResult
from quri_parts.circuit import ImmutableQuantumCircuit

from ._types import CircuitLike
from .sampler import create_vector_sampler


@dataclass(frozen=True)
class _Result:
    counts: SamplingCounts


@dataclass(frozen=True)
class _CompletedJob:
    _result: SamplingResult

    def result(self) -> SamplingResult:
        return self._result


class QulombSamplingBackend(SamplingBackend):
    """Run QURI sampling jobs synchronously using one seeded vector sampler.

    Device, precision, shot validation and RNG sequencing follow
    `create_vector_sampler`. Each job retains only its read-only counts.
    """

    def __init__(
        self, *, device: str, seed: int | None = None, precision: Precision | str = "f32"
    ) -> None:
        self._sampler = create_vector_sampler(device=device, seed=seed, precision=precision)

    def sample(self, circuit: ImmutableQuantumCircuit, shots: int) -> SamplingJob:
        """Sample immediately, raising any errors before returning the completed job."""
        counts = self._sampler(cast(CircuitLike, circuit), shots)
        return _CompletedJob(_Result(MappingProxyType(counts)))
