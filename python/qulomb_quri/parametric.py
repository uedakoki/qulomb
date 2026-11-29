"""Internal execution helper for explicitly bound QURI parametric circuits."""

from __future__ import annotations

from collections.abc import Sequence

from qulomb import Simulator, StateVector

from ._types import ParametricCircuitLike
from .convert import convert_parametric_circuit


def run_parametric(
    quri_circuit: ParametricCircuitLike,
    parameter_values: Sequence[float],
    *,
    device: str = "cpu",
    precision: str = "f32",
) -> StateVector:
    """Bind, convert, and execute one parameter vector through public APIs."""
    circuit = convert_parametric_circuit(quri_circuit, parameter_values)
    return Simulator(device=device, precision=precision).run(circuit)
