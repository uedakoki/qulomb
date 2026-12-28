"""QURI state evaluation facade for Qulomb."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
from numpy.typing import ArrayLike
from qulomb import Circuit, Precision, Simulator, UnsupportedCapabilityError
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector

from ._types import CircuitLike
from .convert import convert_circuit
from .errors import UnsupportedStateError

__all__ = ["evaluate_state_to_vector", "get_marginal_probability", "run_circuit"]


def _copy_initial_state(vector: ArrayLike, precision: Precision | str) -> np.ndarray:
    try:
        normalized_precision = Precision(precision)
    except (TypeError, ValueError) as exc:
        raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
    dtype = np.complex64 if normalized_precision is Precision.F32 else np.complex128
    return np.array(vector, dtype=dtype, order="C", copy=True)


def run_circuit(
    circuit: CircuitLike,
    init_state: ArrayLike,
    *,
    device: str,
    precision: Precision | str = "f32",
) -> np.ndarray:
    """Apply a QURI circuit to a copy of the initial amplitudes.

    The input must be a normalized vector of length ``2**circuit.qubit_count``
    after conversion to the requested precision. Return the raw amplitudes in
    that precision, with qubit zero as the least significant bit. Native
    validation and backend errors propagate without fallback.
    """
    converted = convert_circuit(circuit)
    initial = _copy_initial_state(init_state, precision)
    simulator = Simulator(device=device, precision=precision)
    return simulator.run(converted, initial_state=initial).to_numpy()


def get_marginal_probability(state_vector: ArrayLike, measured_values: Mapping[int, int]) -> float:
    """Sum squared magnitudes matching the specified qubit outcomes.

    Qubit zero is the least significant bit. An empty mapping returns the
    total mass without normalization. Invalid vector shapes, qubit indices,
    or outcomes other than integer zero and one raise ValueError.
    """
    vector = np.asarray(state_vector)
    if vector.ndim != 1 or not vector.size or vector.size & (vector.size - 1):
        raise ValueError("state_vector must be a vector of length 2**n")
    width = vector.size.bit_length() - 1
    selection: list[int | slice] = [slice(None)] * width
    for qubit, value in measured_values.items():
        if (
            isinstance(qubit, bool)
            or not isinstance(qubit, (int, np.integer))
            or not 0 <= qubit < width
        ):
            raise ValueError(f"invalid qubit index: {qubit}")
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value not in (0, 1)
        ):
            raise ValueError(f"invalid outcome for qubit {qubit}: {value}")
        selection[width - 1 - int(qubit)] = int(value)
    matched = vector.reshape((2,) * width)[tuple(selection)]
    amplitudes = np.asarray(matched, dtype=np.complex128)
    return float(np.vdot(amplitudes, amplitudes).real)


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
        initial_state = _copy_initial_state(quri_state.vector, precision)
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
        device: Qulomb execution device, ``"cpu"``, ``"metal"``, ``"cuda"``, or ``"vulkan"``.
        precision: Native statevector precision. Defaults to ``"f32"``.
            Metal supports only ``"f32"``. CUDA and Vulkan require device support for ``"f64"``.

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
