"""Logical circuit execution for the optional quri-vm package."""

from typing import cast

from qulomb import Precision
from quri_parts.circuit import NonParametricQuantumCircuit
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.estimator import Estimatable
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector
from quri_vm.simulator import LogicalCircuitSimulator  # ty: ignore[import-not-found]

from ._types import CircuitLike, SamplerResult
from .density import create_density_matrix_estimator
from .estimator import ExactEstimate, create_vector_estimator
from .sampler import create_stochastic_vector_sampler, create_vector_sampler


class QulombSimulator(LogicalCircuitSimulator):
    """Pass an instance to `VM(logical_circuit_simulator=...)` from `quri_vm.vm`.

    Both methods use the selected device and precision. Native resources are
    released after each call. Install `quri-vm` to import this module.
    """

    def __init__(self, *, device: str, precision: Precision | str = "f32") -> None:
        self._device = device
        self._precision = precision

    def sample(
        self,
        circuit: NonParametricQuantumCircuit,
        shots: int,
        noise_model: NoiseModel | None = None,
    ) -> SamplerResult:
        """Sample a state vector, using stochastic trajectories for noisy circuits."""
        if noise_model is None:
            sampler = create_vector_sampler(device=self._device, precision=self._precision)
        else:
            sampler = create_stochastic_vector_sampler(
                noise_model, device=self._device, precision=self._precision
            )
        return sampler(cast(CircuitLike, circuit), shots)

    def estimate(
        self,
        estimatable: Estimatable,
        state: CircuitQuantumState | QuantumStateVector,
        noise_model: NoiseModel | None = None,
    ) -> ExactEstimate:
        """Estimate from a state vector or, with noise, a density matrix."""
        if noise_model is not None:
            estimate = create_density_matrix_estimator(
                noise_model, device=self._device, precision=self._precision
            )
            return estimate(estimatable, state)
        with create_vector_estimator(device=self._device, precision=self._precision) as estimator:
            return estimator(estimatable, state)
