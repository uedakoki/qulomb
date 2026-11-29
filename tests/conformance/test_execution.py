"""Shared execution cases for supported public backend rows."""

from __future__ import annotations

import numpy as np
from qulomb import CircuitBuilder, Precision


def _tolerance(precision: Precision) -> float:
    return 1e-12 if precision is Precision.F64 else 1e-5


def test_supported_backend_preserves_gate_semantics_and_little_endian_order(
    supported_backend,
    backend_simulator,
) -> None:
    """Use one asymmetric control/target circuit for every supported statevector row."""
    circuit = CircuitBuilder(3).h(2).cnot(2, 0).x(1).build()
    state = backend_simulator.run(circuit)

    expected = np.zeros(8, dtype=state.to_numpy().dtype)
    expected[[2, 7]] = 1 / np.sqrt(2)
    np.testing.assert_allclose(
        state.to_numpy(),
        expected,
        atol=_tolerance(supported_backend.precision),
        rtol=_tolerance(supported_backend.precision),
    )


def test_supported_backend_accepts_valid_two_qubit_unitary_payload(
    supported_backend,
    backend_simulator,
) -> None:
    """Exercise the public matrix payload without reimplementing gate execution in Python."""
    dtype = np.complex128 if supported_backend.precision is Precision.F64 else np.complex64
    matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
        ],
        dtype=dtype,
    )
    circuit = CircuitBuilder(3).unitary_matrix((2, 0), matrix).build()
    state = backend_simulator.run(circuit, initial_state=1).to_numpy()

    expected = np.zeros(8, dtype=dtype)
    expected[4] = 1
    np.testing.assert_allclose(
        state,
        expected,
        atol=_tolerance(supported_backend.precision),
        rtol=_tolerance(supported_backend.precision),
    )


def test_supported_backend_accepts_zero_basis_and_vector_initial_states(
    supported_backend,
    backend_simulator,
) -> None:
    """Initial-state forms share one public run boundary on every supported row."""
    dtype = np.complex128 if supported_backend.precision is Precision.F64 else np.complex64
    circuit = CircuitBuilder(2).build()
    zero = backend_simulator.run(circuit).to_numpy()
    basis = backend_simulator.run(circuit, initial_state=1).to_numpy()
    vector = backend_simulator.run(
        circuit,
        initial_state=np.array([0, 0, 1, 0], dtype=dtype),
    ).to_numpy()

    np.testing.assert_array_equal(zero, np.array([1, 0, 0, 0], dtype=dtype))
    np.testing.assert_array_equal(basis, np.array([0, 1, 0, 0], dtype=dtype))
    np.testing.assert_array_equal(vector, np.array([0, 0, 1, 0], dtype=dtype))


def test_supported_backend_preserves_multi_qubit_gate_semantics(backend_simulator) -> None:
    """A Toffoli case keeps the common suite representative without a gate matrix duplicate."""
    circuit = CircuitBuilder(3).x(2).x(1).toffoli(2, 1, 0).build()
    state = backend_simulator.run(circuit).to_numpy()

    expected = np.zeros(8, dtype=state.dtype)
    expected[7] = 1
    np.testing.assert_array_equal(state, expected)


def test_supported_backend_reuses_an_immutable_circuit_snapshot(backend_simulator) -> None:
    """A builder mutation after build cannot alter a previously built circuit."""
    builder = CircuitBuilder(1).x(0)
    first = builder.build()
    builder.h(0)
    second = builder.build()

    np.testing.assert_array_equal(backend_simulator.run(first).to_numpy(), [0, 1])
    np.testing.assert_allclose(
        backend_simulator.run(second).to_numpy(),
        np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64),
        atol=1e-5,
        rtol=1e-5,
    )


def test_native_sampling_counts_have_total_and_support(sampling_simulator) -> None:
    """CPU/Metal native sampling preserves counts total, support, and seed replay."""
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    first = sampling_simulator.run_shots(circuit, 256, seed=123)
    second = sampling_simulator.run_shots(circuit, 256, seed=123)

    assert first == second
    assert sum(first.values()) == 256
    assert set(first) <= {0, 3}


def test_native_no_readback_completes_without_materializing_state(sampling_simulator) -> None:
    """The private no-readback boundary returns no public statevector."""
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()

    assert sampling_simulator._run_no_readback(circuit) is None
