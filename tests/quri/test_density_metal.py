"""Metal f32 acceptance tests for the public QURI density factories."""

from __future__ import annotations

import numpy as np
import pytest
from qulomb_quri import (
    create_density_matrix_estimator,
    create_density_matrix_ideal_sampler,
    create_density_matrix_ideal_state_sampler,
    create_density_matrix_sampler,
    create_density_matrix_state_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import (
    AmplitudeDampingNoise,
    BitFlipNoise,
    DepthIntervalNoise,
    GateIntervalNoise,
    MeasurementNoise,
    PauliNoise,
    PhaseFlipNoise,
)
from quri_parts.circuit.noise.noise_model import NoiseModel
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector


def _circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(1)
    circuit.add_CNOT_gate(1, 0)
    circuit.add_X_gate(1)
    return circuit


def _noise_model() -> NoiseModel:
    return NoiseModel(
        [
            AmplitudeDampingNoise(0.6, 0.4, target_gates=["X"], qubit_indices=[1]),
            GateIntervalNoise(
                [PauliNoise([[1, 3]], [0.18], qubit_indices=[1, 0])],
                1,
            ),
            DepthIntervalNoise([PhaseFlipNoise(0.12, qubit_indices=[0])], 2),
            MeasurementNoise([BitFlipNoise(0.07)]),
        ]
    )


@pytest.mark.requires_metal
def test_metal_density_estimator_matches_cpu_for_complex_states_and_noise_placements() -> None:
    circuit = _circuit()
    vector = np.array([0.5, 0.5j, -0.5j, -0.5], dtype=np.complex128)
    original = vector.copy()
    states = (
        GeneralCircuitQuantumState(2, circuit),
        QuantumStateVector(2, vector=vector, circuit=circuit),
    )
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1"), 0.3)
    operator.add_term(pauli_label("Y0"), -0.4)
    operator.add_term(pauli_label("Z1"), 0.2)
    noise_model = _noise_model()
    cpu = create_density_matrix_estimator(noise_model, device="cpu", precision="f32")
    metal = create_density_matrix_estimator(noise_model, device="metal", precision="f32")

    for state in states:
        expected = cpu(operator, state)
        actual = metal(operator, state)
        assert actual.value == pytest.approx(expected.value, abs=2e-5, rel=2e-5)
        assert actual.error == 0.0

    np.testing.assert_array_equal(vector, original)


@pytest.mark.requires_metal
def test_metal_density_circuit_samplers_match_cpu_weights_and_seeded_counts() -> None:
    circuit = _circuit()
    noise_model = _noise_model()
    shots = 1024

    cpu_weights = create_density_matrix_ideal_sampler(noise_model, device="cpu", precision="f32")(
        circuit, shots=shots
    )
    metal_weights = create_density_matrix_ideal_sampler(
        noise_model, device="metal", precision="f32"
    )(circuit, shots=shots)
    indices = range(4)
    np.testing.assert_allclose(
        [metal_weights.get(index, 0.0) / shots for index in indices],
        [cpu_weights.get(index, 0.0) / shots for index in indices],
        atol=2e-5,
        rtol=2e-5,
    )

    first = create_density_matrix_sampler(noise_model, device="metal", seed=123, precision="f32")(
        circuit, shots=shots
    )
    second = create_density_matrix_sampler(noise_model, device="metal", seed=123, precision="f32")(
        circuit, shots=shots
    )
    assert first == second
    assert all(isinstance(index, int) and isinstance(count, int) for index, count in first.items())
    assert sum(first.values()) == shots


@pytest.mark.requires_metal
def test_metal_density_state_samplers_apply_attached_circuit_once() -> None:
    vector = np.array([np.sqrt(0.75), 0.5j], dtype=np.complex128)
    original = vector.copy()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=vector, circuit=circuit)
    noise_model = NoiseModel()
    shots = 2048

    weights = create_density_matrix_ideal_state_sampler(
        noise_model, device="metal", precision="f32"
    )(state, shots=shots)
    assert weights == {0: pytest.approx(shots * 0.25), 1: pytest.approx(shots * 0.75)}

    first = create_density_matrix_state_sampler(
        noise_model, device="metal", seed=19, precision="f32"
    )(state, shots=shots)
    second = create_density_matrix_state_sampler(
        noise_model, device="metal", seed=19, precision="f32"
    )(state, shots=shots)
    assert first == second
    assert sum(first.values()) == shots
    assert first[0] / shots == pytest.approx(0.25, abs=0.06)
    assert first[1] / shots == pytest.approx(0.75, abs=0.06)
    np.testing.assert_array_equal(vector, original)


@pytest.mark.requires_metal
@pytest.mark.parametrize(
    ("qubit_indices", "expected_outcome"),
    [
        pytest.param((0,), 1, id="qubit-0"),
        pytest.param((1,), 2, id="qubit-1"),
        pytest.param((), 3, id="all-qubits"),
    ],
)
def test_metal_density_measurement_noise_honors_qubit_indices(
    qubit_indices: tuple[int, ...], expected_outcome: int
) -> None:
    circuit = QuantumCircuit(2)
    noise = MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=qubit_indices)

    weights = create_density_matrix_ideal_sampler(
        NoiseModel([noise]), device="metal", precision="f32"
    )(circuit, shots=8)

    assert weights == {expected_outcome: pytest.approx(8.0)}


@pytest.mark.requires_metal
def test_metal_density_ideal_sampler_preserves_configured_pauli_target_order() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_CNOT_gate(1, 0)
    noise_model = NoiseModel(
        [PauliNoise([[1, 3]], [1.0], qubit_indices=[0, 1], target_gates=["CNOT"])]
    )

    weights = create_density_matrix_ideal_sampler(noise_model, device="metal", precision="f32")(
        circuit, shots=8
    )

    assert weights == {1: pytest.approx(8.0)}
