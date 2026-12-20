"""QURI state evaluation facade for Qulomb."""

from __future__ import annotations

from typing import cast

import numpy as np
from qulomb import Circuit, Precision, Simulator, UnsupportedCapabilityError
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector

from ._types import CircuitLike
from .convert import convert_circuit
from .errors import UnsupportedStateError

__all__ = ["evaluate_state_to_vector"]


def _convert_state(
    state: object,
    precision: Precision | str,
    *,
    converted_circuit: Circuit | None = None,
) -> tuple[Circuit, np.ndarray | None]:
    """Convert a supported QURI state into native circuit and initial state."""
    if isinstance(state, (QuantumStateVector, CircuitQuantumState)):
        quri_state = state
    else:
        raise UnsupportedStateError("only CircuitQuantumState and QuantumStateVector are supported")
    if converted_circuit is None:
        converted_circuit = convert_circuit(cast(CircuitLike, quri_state.circuit))
    if isinstance(quri_state, QuantumStateVector):
        try:
            normalized_precision = Precision(precision)
        except (TypeError, ValueError) as exc:
            raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
        dtype = np.complex64 if normalized_precision is Precision.F32 else np.complex128
        initial_state = np.array(quri_state.vector, dtype=dtype, order="C", copy=True)
    else:
        initial_state = None
    return converted_circuit, initial_state


def evaluate_state_to_vector(
    state: CircuitQuantumState | QuantumStateVector,
    *,
    device: str,
    precision: Precision | str = "f32",
) -> QuantumStateVector:
    """Evaluate a supported QURI state with Qulomb.

    Args:
        state: A circuit-backed state or a state vector with an optional circuit.
        device: Qulomb execution device, such as ``"cpu"``, ``"metal"``, or ``"cuda"``.
        precision: Native statevector precision. Defaults to ``"f32"``.
            CUDA supports only ``"f32"`` when the backend is available.

    Returns:
        A QURI ``QuantumStateVector`` containing the evaluated amplitudes and
        an empty associated circuit. If native re-entry would fail, only this
        output may be rescaled once (L2 change at most 1e-5 for f32, 1e-12
        for f64). Its complex128 vector is independent of
        the input, whose attached circuit is applied once without mutation.

    Raises:
        UnsupportedStateError: If ``state`` is outside the supported QURI
            state boundary.
        InvalidCircuitError: If the native initial-state validation fails.
        ExecutionError: If the evaluated vector cannot be safely reused.
        UnsupportedCapabilityError: If precision/capability is unsupported.

    Backend errors propagate without fallback; no backend resource is retained.
    See the [state contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    return _evaluate(state, device=device, precision=precision, reusable=True)


def _evaluate(
    state: CircuitQuantumState | QuantumStateVector,
    *,
    device: str,
    precision: Precision | str,
    reusable: bool = False,
) -> QuantumStateVector:
    """Share the single execution; overlap estimators consume unadjusted amplitudes."""
    converted_circuit, initial_state = _convert_state(state, precision)
    simulator = Simulator(device=device, precision=precision)
    native_state = simulator.run(converted_circuit, initial_state=initial_state)

    values = (
        native_state._to_reusable_numpy(state.qubit_count) if reusable else native_state.to_numpy()
    )
    amplitudes = np.asarray(values, dtype=np.complex128)
    return QuantumStateVector(state.qubit_count, vector=amplitudes)
