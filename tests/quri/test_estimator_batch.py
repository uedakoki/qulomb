"""Public QURI batch regression with real CPU f64 prepared reductions."""

from math import sin
from typing import cast
from unittest.mock import patch

import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import ExecutionError, Simulator
from qulomb_quri import OperatorConversionError, create_vector_estimator
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator import QuantumEstimator, create_general_estimator_from_estimator
from quri_parts.core.estimator.gradient import create_numerical_gradient_estimator
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import (
    CircuitQuantumState,
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
)


def test_general_estimator_retained_batch() -> None:
    a = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    b = GeneralCircuitQuantumState(1, circuit)
    z = pauli_label("Z0")
    p = Operator({pauli_label("X0"): 1, z: 1 + 2j})
    handles = []
    prepare = Simulator._prepare_state

    def observe(simulator, *args):
        handle = prepare(simulator, *args)
        handles.append(handle)
        return handle

    base = create_vector_estimator(device="cpu", precision="f64")
    assert isinstance(base, estimator_module._VectorEstimator)
    with patch.object(Simulator, "_prepare_state", observe), base:
        general = create_general_estimator_from_estimator(
            cast(QuantumEstimator[CircuitQuantumState], base)
        )
        rows = list(general([z, p, p], [a, a, b]))
        again = general(z, b)
        # Both basis states have zero X expectation and opposite Z eigenvalues.
        assert ([r.value for r in rows], again.value) == ([1, 1 + 2j, -1 - 2j], -1)
        assert all(r.error == 0 for r in [*rows, again])
        assert [r.value for r in general.concurrent_estimator([p, z], [b])] == [-1 - 2j, -1]
        assert len(handles) == 2
        assert [r.value for r in general.concurrent_estimator([z], [b, a])] == [-1, 1]
        assert len(handles) == 3 and handles[2] is not handles[0]

        # Preflight keeps A. A later borrowed failure detaches B, even though
        # the successful prefix ran, and the next B must prepare again.
        with pytest.raises(OperatorConversionError):
            general([pauli_label("Z1"), z], [b, b])
        assert general(z, a).value == 1 and len(handles) == 3
        error = ExecutionError(
            "late row", error_code="backend_execution_failed", category="runtime"
        )
        with patch.object(
            estimator_module._execution, "_estimate_native_general_pauli_terms", side_effect=error
        ) as fail:
            with pytest.raises(ExecutionError) as caught:
                general([z, p, p], [a, b, a])
            assert caught.value is error and fail.call_count == 1
        assert len(handles) == 4
        assert general(z, b).value == -1 and len(handles) == 5
        with patch.object(estimator_module, "_to_exact_estimate", side_effect=error):
            with pytest.raises(ExecutionError) as wrapped:
                general([z, z], [a, b])
            assert wrapped.value is error
        assert general(z, a).value == 1 and len(handles) == 6


def test_central_gradient_original_axes() -> None:
    circuit = LinearMappedParametricQuantumCircuit(1)
    x, y, z = circuit.add_parameters("x", "y", "z")
    circuit.add_ParametricRY_gate(0, {x: 1.0, y: 2.0, z: 3.0})
    state = ParametricCircuitQuantumState(1, circuit)
    op = Operator({pauli_label("X0"): 1, pauli_label("Z0"): 2j})
    base = create_vector_estimator(device="cpu", precision="f64")
    assert isinstance(base, estimator_module._VectorEstimator)
    with base:
        general = create_general_estimator_from_estimator(
            cast(QuantumEstimator[CircuitQuantumState], base)
        )
        gradient = create_numerical_gradient_estimator(
            general.concurrent_parametric_estimator, delta=0.25
        )
        values = gradient(op, state, [0.0, 0.0, 0.0]).values
    # RY(t) gives sin(t) + 2i cos(t). The even part cancels on each axis.
    # Allow f64 roundoff in one rotation, two reductions and division by 1/4.
    assert values == pytest.approx([8 * sin(k / 8) for k in (1, 2, 3)], abs=1e-12, rel=0)


if __name__ == "__main__":
    test_central_gradient_original_axes()
    test_general_estimator_retained_batch()
    print("CPU f64: ordered complex batch, replacement, revisit and failure retention")
