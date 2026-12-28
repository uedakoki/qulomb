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


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_native_batch_matches_standard_helper(precision):
    from qulomb_quri import create_concurrent_vector_estimator
    from quri_parts.core.state import QuantumStateVector

    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    a, b = GeneralCircuitQuantumState(1), GeneralCircuitQuantumState(1, circuit)
    vector = QuantumStateVector(1, vector=[0j, 1j])
    z = pauli_label("Z0")
    p = Operator({pauli_label("X0"): 2j, z: -1})
    batch = create_concurrent_vector_estimator(device="cpu", precision=precision)
    with create_vector_estimator(device="cpu", precision=precision) as scalar:
        reference = create_general_estimator_from_estimator(scalar).concurrent_estimator
        for ops, states in (
            ([z], [a, b, b, a]),
            ([p, z], [b]),
            ([z, p], [b, a]),
            ([z, p, Operator(), p], [b, vector, a, b]),
            ([p] * 65, [a]),
        ):
            assert list(batch(ops, states)) == list(reference(ops, states))
        for ops, states in (([], []), ([p], []), ([z, p], [a, a, b])):
            with pytest.raises(ValueError) as expected:
                reference(ops, states)
            with pytest.raises(ValueError) as actual:
                batch(ops, states)
            assert str(actual.value) == str(expected.value)


@pytest.mark.parametrize(("n", "m"), [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_native_batch_reads_inputs_in_quri_order(n, m):
    from qulomb_quri import create_concurrent_vector_estimator

    reads = []

    class Observed(list):
        def __iter__(self):
            for item in super().__iter__():
                reads.append(item)
                yield item

    operators = Observed([pauli_label("Z0")] * n)
    states = Observed([GeneralCircuitQuantumState(1)] * m)
    with create_vector_estimator(device="cpu") as scalar:
        reference = create_general_estimator_from_estimator(scalar).concurrent_estimator
        expected = list(reference(operators, states))
    expected_reads = reads.copy()
    reads.clear()
    batch = create_concurrent_vector_estimator(device="cpu")
    assert list(batch(operators, states)) == expected
    assert reads == expected_reads


def test_native_batch_flushes_before_late_iteration_error():
    from qulomb_quri import create_concurrent_vector_estimator

    class Failing(list):
        def __iter__(self):
            yield self[0]
            raise RuntimeError("late input")

    batch = create_concurrent_vector_estimator(device="cpu")
    operators = Failing([pauli_label("Z0")] * 2)
    states = [GeneralCircuitQuantumState(1)]
    with pytest.raises(RuntimeError, match="late input"):
        batch(operators, states)
    error = ExecutionError("earlier failure", error_code="backend_execution_failed")
    with patch.object(Simulator, "_estimate_batch", side_effect=error) as fail:
        with pytest.raises(ExecutionError) as caught:
            batch(operators, states)
        assert caught.value is error and fail.call_count == 1


def test_native_batch_propagates_earlier_failure_without_retry():
    from qulomb_quri import create_concurrent_vector_estimator

    batch = create_concurrent_vector_estimator(device="cpu")
    state = GeneralCircuitQuantumState(1)
    z, invalid = pauli_label("Z0"), pauli_label("Z1")
    error = ExecutionError("earlier failure", error_code="backend_execution_failed")
    with patch.object(Simulator, "_estimate_batch", side_effect=error) as fail:
        with pytest.raises(ExecutionError) as caught:
            batch([z, invalid], [state])
        assert caught.value is error and fail.call_count == 1
        with pytest.raises(OperatorConversionError):
            batch([invalid, z], [state])
        assert fail.call_count == 1
    assert [row.value for row in batch([z], [state])] == [1]


def test_native_parameter_points_use_one_batch():
    from qulomb_quri import create_concurrent_parametric_vector_estimator

    circuit = LinearMappedParametricQuantumCircuit(1)
    x, y = circuit.add_parameters("x", "y")
    circuit.add_ParametricRY_gate(0, {x: 1.0, y: -2.0})
    state = ParametricCircuitQuantumState(1, circuit)
    op = Operator({pauli_label("X0"): 1j, pauli_label("Z0"): 2})
    points = [[0, 1.0], [0.25, 0.5], [1.0, 0.25]]
    batch = create_concurrent_parametric_vector_estimator(device="cpu", precision="f64")
    with create_vector_estimator(device="cpu", precision="f64") as scalar:
        reference = create_general_estimator_from_estimator(scalar).concurrent_parametric_estimator
        expected = list(reference(op, state, points))
    original = Simulator._estimate_batch
    with patch.object(Simulator, "_estimate_batch", autospec=True, side_effect=original) as run:
        assert list(batch(op, state, points)) == expected
        assert run.call_count == 1
        with pytest.raises(KeyError):
            batch(op, state, [*points, [1]])
        assert run.call_count == 1


if __name__ == "__main__":
    test_central_gradient_original_axes()
    test_general_estimator_retained_batch()
    print("CPU f64: ordered complex batch, replacement, revisit and failure retention")
