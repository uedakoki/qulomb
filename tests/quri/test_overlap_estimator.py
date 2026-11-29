from __future__ import annotations

import os

import numpy as np
import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import DeviceUnavailableError, ExecutionError, UnsupportedCapabilityError
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    create_vector_overlap_estimator,
    create_vector_overlap_weighted_sum_estimator,
)
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator import create_parametric_overlap_weighted_sum_estimator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
    QuantumStateVector,
)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vector_overlap_is_exact_squared_magnitude_for_complex_states(
    precision: str,
) -> None:
    zero = QuantumStateVector(1, vector=[1, 0])
    one = QuantumStateVector(1, vector=[0, 1])
    ket = QuantumStateVector(1, vector=[np.sqrt(0.75), 0.5j])
    phase_shifted_ket = QuantumStateVector(1, vector=np.exp(0.73j) * np.asarray(ket.vector))
    estimate = create_vector_overlap_estimator(device="cpu", precision=precision)

    same = estimate(zero, zero)
    orthogonal = estimate(zero, one)
    partial = estimate(QuantumStateVector(1, vector=[1, 0]), ket)
    phase_shifted = estimate(QuantumStateVector(1, vector=[1, 0]), phase_shifted_ket)

    assert same.value == pytest.approx(1.0)
    assert orthogonal.value == pytest.approx(0.0)
    assert partial.value == pytest.approx(0.75)
    assert phase_shifted.value == pytest.approx(0.75)
    assert all(item.error == 0.0 for item in (same, orthogonal, partial, phase_shifted))
    assert isinstance(partial.value, float)


def test_vector_overlap_evaluates_initial_vector_and_circuit_once_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_vector = np.asarray([np.sqrt(0.6), 1j * np.sqrt(0.4)], dtype=np.complex128)
    initial_before = initial_vector.copy()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=initial_vector, circuit=circuit)
    state_vector_before = np.asarray(state.vector).copy()
    gates_before = state.circuit.gates
    bra = QuantumStateVector(1, vector=[1, 0])
    calls: list[object] = []
    evaluate = estimator_module.evaluate_state_to_vector

    def track_evaluation(state_input, *, device: str, precision: str = "f32"):
        calls.append(state_input)
        return evaluate(state_input, device=device, precision=precision)

    monkeypatch.setattr(estimator_module, "evaluate_state_to_vector", track_evaluation)
    estimate = create_vector_overlap_estimator(device="cpu", precision="f64")(state, bra)

    assert estimate.value == pytest.approx(0.4)
    assert len(calls) == 2
    assert calls[0] is state
    assert calls[1] is bra
    np.testing.assert_array_equal(initial_vector, initial_before)
    np.testing.assert_array_equal(state.vector, state_vector_before)
    assert state.circuit.gates == gates_before


def test_weighted_overlap_sums_complex_weights_and_allows_different_pair_widths() -> None:
    kets = [
        QuantumStateVector(1, vector=[1, 0]),
        QuantumStateVector(2, vector=[1, 0, 0, 0]),
    ]
    bras = [
        QuantumStateVector(1, vector=[1, 0]),
        QuantumStateVector(2, vector=[np.sqrt(0.75), 0, 0.5, 0]),
    ]
    weights = [1 + 2j, -0.5j]

    estimate = create_vector_overlap_weighted_sum_estimator(device="cpu")(kets, bras, weights)

    assert estimate.value == pytest.approx(1 + 1.625j)
    assert estimate.error == 0.0


def test_weighted_overlap_empty_and_invalid_inputs_do_not_evaluate_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def reject_evaluation(state, *, device: str, precision: str = "f32"):
        calls.append(state)
        raise AssertionError("invalid or empty inputs must not evaluate a state")

    monkeypatch.setattr(estimator_module, "evaluate_state_to_vector", reject_evaluation)
    single = create_vector_overlap_estimator(device="cuda", precision="f32")
    estimate = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")

    empty = estimate([], [], [])
    assert empty.value == 0j
    assert empty.error == 0.0

    with pytest.raises(ValueError, match="qubit counts"):
        single(QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(2, vector=[1, 0, 0, 0]))
    with pytest.raises(ValueError, match="same length"):
        estimate([QuantumStateVector(1, vector=[1, 0])], [], [1 + 0j])
    with pytest.raises(ValueError, match="qubit counts"):
        estimate(
            [QuantumStateVector(1, vector=[1, 0])],
            [QuantumStateVector(2, vector=[1, 0, 0, 0])],
            [1 + 0j],
        )
    with pytest.raises(ValueError, match="qubit counts"):
        estimate(
            [QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(1, vector=[1, 0])],
            [QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(2, vector=[1, 0, 0, 0])],
            [1 + 0j, 1 + 0j],
        )

    assert calls == []


@pytest.mark.parametrize(
    "error_type",
    [
        DeviceUnavailableError,
        UnsupportedCapabilityError,
        UnsupportedGateError,
        CircuitConversionError,
        ExecutionError,
    ],
)
def test_cuda_overlap_propagates_errors_without_backend_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    ket = QuantumStateVector(1, vector=[1, 0])
    bra = QuantumStateVector(1, vector=[np.sqrt(0.75), 0.5j])
    error = error_type("CUDA overlap failed")
    calls: list[tuple[object, str, str]] = []

    def fail_evaluation(state, *, device: str, precision: str = "f32"):
        calls.append((state, device, precision))
        if device != "cuda" or precision != "f32":
            raise AssertionError("CUDA overlap must not fall back to another backend or precision")
        raise error

    monkeypatch.setattr(estimator_module, "evaluate_state_to_vector", fail_evaluation)
    exact = create_vector_overlap_estimator(device="cuda", precision="f32")
    with pytest.raises(error_type) as raised:
        exact(ket, bra)
    assert raised.value is error
    assert calls == [(ket, "cuda", "f32")]

    calls.clear()
    weighted = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")
    with pytest.raises(error_type) as raised:
        weighted([ket], [bra], [1 + 2j])
    assert raised.value is error
    assert calls == [(ket, "cuda", "f32")]


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_quri_parametric_weighted_overlap_helper_binds_parameters(
    precision: str,
) -> None:
    circuit = LinearMappedParametricQuantumCircuit(1)
    theta = circuit.add_parameter("theta")
    circuit.add_ParametricRY_gate(0, theta)
    state = ParametricCircuitQuantumState(1, circuit)
    base = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    estimator = create_parametric_overlap_weighted_sum_estimator(base)

    result = estimator(
        (state, [[0.0], [np.pi]]),
        (state, [[np.pi], [np.pi]]),
        [1 + 1j, -2j],
    )

    assert result.value == pytest.approx(-2j)
    assert result.error == 0.0


@pytest.mark.requires_metal
def test_vector_overlap_runs_on_metal_f32() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    ket = GeneralCircuitQuantumState(1, circuit)
    bra = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    estimate = create_vector_overlap_estimator(device="metal", precision="f32")(ket, bra)

    assert estimate.value == pytest.approx(0.5, abs=1e-5)
    assert estimate.error == 0.0


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_overlap_f32_matches_cpu_for_circuit_and_vector_states() -> None:
    zero = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    x_circuit = QuantumCircuit(1)
    x_circuit.add_X_gate(0)
    one = GeneralCircuitQuantumState(1, x_circuit)
    superposition_circuit = QuantumCircuit(1)
    superposition_circuit.add_H_gate(0)
    superposition_circuit.add_S_gate(0)
    superposition = GeneralCircuitQuantumState(1, superposition_circuit)
    initial_vector = np.array([np.sqrt(0.6), 1j * np.sqrt(0.4)], dtype=np.complex128)
    vector_circuit = QuantumCircuit(1)
    vector_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(1, vector=initial_vector, circuit=vector_circuit)
    initial_before = vector_state.vector.copy()
    gates_before = tuple(vector_state.circuit.gates)

    cpu = create_vector_overlap_estimator(device="cpu", precision="f32")
    cuda = create_vector_overlap_estimator(device="cuda", precision="f32")
    cases = (
        (zero, zero, 1.0),
        (zero, one, 0.0),
        (zero, superposition, 0.5),
        (zero, vector_state, 0.4),
        (vector_state, vector_state, 1.0),
    )
    for ket, bra, expected in cases:
        cpu_estimate = cpu(ket, bra)
        cuda_estimate = cuda(ket, bra)
        assert cuda_estimate.value == pytest.approx(cpu_estimate.value, abs=1e-5, rel=1e-5)
        assert cuda_estimate.value == pytest.approx(expected, abs=1e-5, rel=1e-5)
        assert cuda_estimate.error == 0.0

    weighted = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")
    weighted_estimate = weighted(
        [zero, vector_state],
        [superposition, zero],
        [1 + 2j, -0.5j],
    )
    assert weighted_estimate.value == pytest.approx(0.5 + 0.8j, abs=1e-5, rel=1e-5)
    assert weighted_estimate.error == 0.0

    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    parametric_state = ParametricCircuitQuantumState(1, parametric_circuit)
    parametric_weighted = create_parametric_overlap_weighted_sum_estimator(weighted)
    parametric_estimate = parametric_weighted(
        (parametric_state, [[0.0], [np.pi]]),
        (parametric_state, [[np.pi], [np.pi]]),
        [1 + 1j, -2j],
    )
    assert parametric_estimate.value == pytest.approx(-2j, abs=1e-5, rel=1e-5)
    assert parametric_estimate.error == 0.0
    np.testing.assert_array_equal(vector_state.vector, initial_before)
    assert tuple(vector_state.circuit.gates) == gates_before
    print("CUDA-QURI-OVERLAP-001 observed: CQS,QSV,f32,weighted,error-zero,no-mutation")
