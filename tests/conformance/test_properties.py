"""Numerical, execution-path, and sampling properties with fixed bounds."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest
from qulomb import CircuitBuilder, Device, InvalidCircuitError, Precision, Simulator
from qulomb_quri import convert_circuit, convert_parametric_circuit

from tests.support.bounded_cases import (
    SEEDS,
    build_qulomb,
    make_case,
)
from tests.support.qulomb_reference import Circuit as ReferenceCircuit
from tests.support.qulomb_reference import Simulator as ReferenceSimulator


def _tolerance(precision: str) -> float:
    return 1e-12 if precision == "f64" else 1e-5


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("seed", SEEDS[:16], ids=lambda seed: f"seed{seed:02d}")
def test_unitary_random_cases_preserve_norm(seed: int, precision: str) -> None:
    case = make_case(seed, precision=precision)
    state = Simulator(device=Device.CPU, precision=Precision(precision)).run(
        build_qulomb(case), initial_state=case.initial_state(precision)
    )

    assert state.norm() == pytest.approx(1.0, abs=_tolerance(precision))


def test_basis_index_and_vector_injection_are_the_same_initial_state() -> None:
    circuit = CircuitBuilder(3).build()
    basis_index = 5
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    basis = simulator.run(circuit, initial_state=basis_index).to_numpy()
    vector = np.zeros(8, dtype=np.complex64)
    vector[basis_index] = 1
    injected = simulator.run(circuit, initial_state=vector).to_numpy()

    np.testing.assert_array_equal(basis, injected)


def test_unitary_then_adjoint_restores_a_phase_sensitive_state() -> None:
    rng = np.random.default_rng(0x410A)
    source = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix, triangular = np.linalg.qr(source)
    phases = np.diag(triangular)
    matrix = matrix * np.divide(phases, np.abs(phases))
    matrix = matrix.astype(np.complex64)
    before_matrix = CircuitBuilder(3).h(0).rx(1, 0.37).build()
    matrix_gate = CircuitBuilder(3).unitary_matrix((2, 0), matrix).build()
    inverse = CircuitBuilder(3).unitary_matrix((2, 0), matrix.conj().T).build()
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    state = simulator.run(before_matrix).to_numpy()
    transformed = simulator.run(matrix_gate, initial_state=state).to_numpy()
    restored = simulator.run(inverse, initial_state=transformed).to_numpy()

    np.testing.assert_allclose(restored, state, atol=1e-5, rtol=1e-5)


def test_global_phase_changes_amplitudes_but_not_probabilities_or_expectations() -> None:
    base = CircuitBuilder(2).h(0).ry(1, 0.41).cnot(0, 1).build()
    phased = CircuitBuilder(2).h(0).ry(1, 0.41).cnot(0, 1).global_phase(0.73).build()
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    first = simulator.run(base).to_numpy()
    second = simulator.run(phased).to_numpy()

    assert not np.allclose(first, second, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(np.abs(first) ** 2, np.abs(second) ** 2, atol=1e-5, rtol=1e-5)
    terms = ((("X", 0),), (("Y", 1),), (("Z", 0),))
    with simulator._prepare_state(base) as prepared:
        first_expectations = prepared._general_pauli_expectations(terms)[0]
    with simulator._prepare_state(phased) as prepared:
        second_expectations = prepared._general_pauli_expectations(terms)[0]
    np.testing.assert_allclose(first_expectations, second_expectations, atol=1e-5, rtol=1e-5)


def test_prepared_pauli_signs(supported_backend, backend_simulator) -> None:
    """The two mixed terms have opposite signs despite the same Z distribution."""
    f32 = supported_backend.precision is Precision.F32
    state = np.array([0, 1, 1j, 0], dtype=np.complex64 if f32 else np.complex128)
    state /= math.sqrt(2)
    # Z0, Z1 and Z0 Z1 uniquely determine the two-qubit Z distribution.
    terms = (
        (("X", 0), ("Y", 1)),
        (("Y", 0), ("X", 1)),
        (("Z", 0),),
        (("Z", 1),),
        (("Z", 0), ("Z", 1)),
    )
    with backend_simulator._prepare_state(
        CircuitBuilder(2).build(), initial_state=state
    ) as prepared:
        values, _, transferred, dispatches, _ = prepared._general_pauli_expectations(terms)
    if supported_backend.device is not Device.CPU:
        assert dispatches > 0
        assert transferred == (4 if f32 else 8) * len(terms)
    np.testing.assert_allclose(values, [1, -1, 0, 0, -1], atol=1e-6 if f32 else 1e-12, rtol=0)


def test_prepared_pauli_batch_preserves_term_order_at_state_tail(
    supported_backend, backend_simulator
) -> None:
    n = 12
    a, b = 0.37, 0.83
    circuit = CircuitBuilder(n).ry(0, a).rx(1, b).h(2).build()
    terms = (
        (("X", 0), ("Z", 3)),
        (("Y", 1),),
        (("Z", 0),),
        (("X", 2),),
        (("Y", 1), ("Z", 3)),
        (("X", 0),),
        (),
        (("Y", 0),),
        (("X", 0), ("Z", 1)),
    )
    with backend_simulator._prepare_state(circuit, initial_state=(1 << n) - 1) as prepared:
        values, _, transferred, dispatches, _ = prepared._general_pauli_expectations(terms)

    f32 = supported_backend.precision is Precision.F32
    if supported_backend.device is Device.CPU:
        assert transferred == 0
    else:
        assert dispatches > 0
        assert transferred == (4 if f32 else 8) * len(terms)

    expected = (
        math.sin(a),
        math.sin(b),
        -math.cos(a),
        -1,
        -math.sin(b),
        -math.sin(a),
        1,
        0,
        math.sin(a) * math.cos(b),
    )
    np.testing.assert_allclose(values, expected, atol=1e-6 if f32 else 1e-12, rtol=0)


def test_only_explicitly_commuting_gate_orderings_are_swappable() -> None:
    first = CircuitBuilder(3).h(0).h(2).rz(1, 0.31).build()
    second = CircuitBuilder(3).rz(1, 0.31).h(2).h(0).build()
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)

    np.testing.assert_allclose(
        simulator.run(first).to_numpy(),
        simulator.run(second).to_numpy(),
        atol=1e-5,
        rtol=1e-5,
    )


def test_fused_unfused_and_prepared_direct_paths_agree() -> None:
    case = make_case(19, precision="f32")
    circuit = build_qulomb(case)
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    initial_state = case.initial_state("f32")
    fused = simulator.run(circuit, initial_state=initial_state).to_numpy()
    unfused = simulator._run_unfused(circuit, initial_state=case.initial_state("f32")).to_numpy()
    prepared = simulator._prepare_state(circuit)
    try:
        prepared_value = prepared._single_term_z_expectation((0,))[0]
    finally:
        prepared.close()
    direct_value = simulator._single_term_z_expectation(circuit, (0,))[0]

    np.testing.assert_allclose(fused, unfused, atol=1e-5, rtol=1e-5)
    assert prepared_value == pytest.approx(direct_value, abs=1e-5)


@pytest.mark.parametrize("barrier", [False, True], ids=["continuous", "barrier"])
def test_fusion_runs_match_reference_across_continuous_and_barrier_boundaries(
    barrier: bool,
) -> None:
    builder = CircuitBuilder(3)
    reference = ReferenceCircuit(3)
    for method, angle in (("h", None), ("rx", 0.31), ("rz", -0.47)):
        if angle is None:
            builder = getattr(builder, method)(0)
            reference = getattr(reference, method)(0)
        else:
            builder = getattr(builder, method)(0, angle)
            reference = getattr(reference, method)(0, angle)
    if barrier:
        builder = builder.cnot(0, 1)
        reference = reference.cnot(0, 1)
    builder = builder.s(0)
    reference = reference.s(0)
    circuit = builder.build()
    initial_state = np.arange(1, 9, dtype=np.float32) + 1j * np.arange(8, 0, -1, dtype=np.float32)
    initial_state /= np.linalg.norm(initial_state)
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    fused = simulator.run(circuit, initial_state=initial_state).to_numpy()
    unfused = simulator._run_unfused(circuit, initial_state=initial_state).to_numpy()
    expected = ReferenceSimulator("f32").run(reference, initial_state=initial_state)

    np.testing.assert_allclose(fused, unfused, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fused, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_gate_prefixes_use_current_input(precision: str) -> None:
    """Observe each prefix so inverse gates cannot hide a wrong local operation."""
    sim = Simulator(Device.CPU, Precision(precision))
    oracle = ReferenceSimulator(precision)
    builder = CircuitBuilder(4)
    reference = ReferenceCircuit(4)
    dtype = np.complex64 if precision == "f32" else np.complex128
    x = np.arange(1, 17, dtype=dtype) + 1j * np.arange(16, 0, -1, dtype=dtype)
    x /= np.linalg.norm(x)
    y = np.roll(x.conj(), 3)
    matrix = [[0, 1j], [1, 0]]
    gates = [
        ("h", 2),
        ("x", 0),
        ("y", 2),
        ("sqrtx", 0),
        ("sqrtydag", 2),
        ("rx", 2, 0.37),
        ("ry", 0, -0.52),
        ("sqrtxdag", 2),
        ("sqrty", 0),
        ("u2", 0, 0.3, -0.4),
        ("u3", 2, -0.7, 0.1, 0.6),
        ("unitary_matrix", [2], matrix),
        ("cnot", 2, 0),
        ("swap", 3, 1),
        ("toffoli", 0, 3, 2),
        ("z", 2),
        ("s", 1),
        ("tdag", 3),
        ("t", 0),
        ("sdag", 3),
        ("rz", 1, 0.29),
        ("u1", 2, 0.14),
        ("cz", 1, 3),
        ("global_phase", -0.41),
        ("pauli", [2, 0], ["Z", "Z"]),
        ("pauli_rotation", [1, 3], ["Z", "Z"], 0.47),
        ("multi_controlled", [0, 2], 1, [[1j, 0], [0, 1]]),
        ("unitary_matrix", [3, 0], np.diag([1, 1j, -1j, -1])),
        ("pauli", [3, 0, 1], ["Z", "Y", "X"]),
        ("pauli_rotation", [2, 0, 3], ["Y", "X", "Z"], -0.32),
        ("multi_controlled", [3, 1], 0, matrix),
        ("unitary_matrix", [2, 0], np.eye(4)[[2, 0, 3, 1]]),
        ("unitary_matrix", [3, 0, 2], np.eye(8)[[3, 5, 7, 1, 4, 6, 0, 2]]),
    ]
    tol = _tolerance(precision)
    for name, *args in gates:
        getattr(builder, "_multi_controlled" if name == "multi_controlled" else name)(*args)
        reference = getattr(reference, name)(*args)
        circuit = builder.build()
        assert sim._run_no_readback(circuit, x) is None
        expected = oracle.run(reference, y)
        for run in (sim.run, sim._run_unfused):
            np.testing.assert_allclose(
                run(circuit, y).to_numpy(),
                expected,
                atol=tol,
                rtol=tol,
                err_msg=name,
            )


def _sampling_case(index: int) -> tuple[object, ReferenceCircuit]:
    builder = CircuitBuilder(3)
    reference = ReferenceCircuit(3)
    for qubit in range(3):
        if (index >> qubit) & 1:
            builder.h(qubit)
            reference = reference.h(qubit)
        if (index >> (qubit + 3)) & 1:
            angle = (index + qubit + 1) * math.pi / 7
            builder.rz(qubit, angle)
            reference = reference.rz(qubit, angle)
    if index % 2:
        builder.cnot(0, 2)
        reference = reference.cnot(0, 2)
    if index % 3 == 0:
        builder.cz(1, 2)
        reference = reference.cz(1, 2)
    if index % 5 == 0:
        builder.swap(0, 1)
        reference = reference.swap(0, 1)
    return builder.build(), reference


@pytest.mark.parametrize("index", range(16), ids=lambda index: f"sample{index:02d}")
def test_sampling_counts_are_reproducible_bounded_and_within_linf(index: int) -> None:
    shots = 4096
    circuit, reference_circuit = _sampling_case(index)
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    first_dense = simulator._sample_counts(circuit, shots, 0x410 + index)[0]
    second_dense = simulator._sample_counts(circuit, shots, 0x410 + index)[0]
    first = {state: int(count) for state, count in enumerate(first_dense) if count}
    second = {state: int(count) for state, count in enumerate(second_dense) if count}
    expected_state = ReferenceSimulator("f32").run(reference_circuit)
    expected_probabilities = np.abs(expected_state) ** 2
    k = expected_probabilities.size
    bound = min(1.0, math.sqrt(math.log(2 * k * 16 / 1e-6) / (2 * shots)) + 1 / shots)

    assert k <= 8
    assert first == second
    assert sum(first.values()) == shots
    assert all(type(value) is int and value >= 0 for value in first.values())
    assert set(first) <= set(range(8))
    observed = np.array([first.get(state, 0) / shots for state in range(8)])
    np.testing.assert_array_less(
        np.abs(observed - expected_probabilities),
        bound + 1e-12,
    )


def test_measurement_classical_bit_order_is_little_endian_and_collapse_is_stable() -> None:
    circuit = CircuitBuilder(3, 3).x(0).x(2).measure((2, 0), (0, 2)).build()
    counts = Simulator(device=Device.CPU).run_shots(circuit, 64, seed=9)

    assert counts == {5: 64}


def test_sampling_and_initial_state_overflow_are_rejected_before_execution() -> None:
    simulator = Simulator(device=Device.CPU)
    circuit = CircuitBuilder(1).build()

    with pytest.raises(InvalidCircuitError):
        simulator.run_shots(circuit, sys.maxsize + 1, seed=0)
    with pytest.raises(InvalidCircuitError):
        simulator.run(circuit, initial_state=1 << 63)
    with pytest.raises(InvalidCircuitError):
        simulator.run_shots(circuit, True, seed=0)


@pytest.mark.parametrize("family", ["RX", "RY", "RZ", "PauliRotation"])
def test_quri_parametric_family_is_explicitly_bound_before_concrete_comparison(family: str) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(3)
    first = source.add_parameter("first")
    second = source.add_parameter("second")
    source.add_H_gate(1)
    if family == "PauliRotation":
        source.add_ParametricPauliRotation_gate((2, 0), (1, 2), first)
        source.add_ParametricPauliRotation_gate((1,), (3,), second)
    else:
        add_gate = getattr(source, f"add_Parametric{family}_gate")
        add_gate(2, first)
        add_gate(0, second)
    values = (0.41, -0.23)
    bound = source.bind_parameters(values)
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    actual = simulator.run(convert_parametric_circuit(source, values)).to_numpy()
    expected = simulator.run(convert_circuit(bound)).to_numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
