from __future__ import annotations

import os

import numpy as np
import pytest
import qulomb_quri
import qulomb_quri.state as state_module
from qulomb import DeviceUnavailableError, InvalidCircuitError, UnsupportedCapabilityError
from qulomb_quri import CircuitConversionError, UnsupportedStateError, evaluate_state_to_vector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    QuantumStateVector,
)


def _x_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    return circuit


def test_evaluate_circuit_quantum_state_returns_complex128_with_empty_circuit() -> None:
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cpu")

    assert isinstance(result, QuantumStateVector)
    assert result.vector.dtype == np.complex128
    np.testing.assert_allclose(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


def test_evaluate_quantum_state_vector_applies_circuit_once_and_preserves_input() -> None:
    vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=vector, circuit=_x_circuit())
    source_vector = state.vector.copy()
    source_gates = tuple(state.circuit.gates)

    result = evaluate_state_to_vector(state, device="cpu", precision="f64")

    np.testing.assert_allclose(
        result.vector,
        np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
    )
    np.testing.assert_array_equal(state.vector, source_vector)
    assert tuple(state.circuit.gates) == source_gates
    np.testing.assert_allclose(
        evaluate_state_to_vector(result, device="cpu", precision="f64").vector,
        result.vector,
    )


@pytest.mark.parametrize(
    ("precision", "expected_dtype"),
    [("f32", np.complex64), ("f64", np.complex128)],
)
def test_evaluate_quantum_state_vector_uses_selected_native_dtype(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
    expected_dtype: type[np.complex64] | type[np.complex128],
) -> None:
    conversion_calls: list[object] = []
    initial_states: list[np.ndarray | None] = []

    class FakeState:
        def to_numpy(self) -> np.ndarray:
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert device == "cpu"
            assert precision in {"f32", "f64"}

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            del circuit
            initial_states.append(initial_state)
            return FakeState()

    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or object(),
    )
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))

    evaluate_state_to_vector(state, device="cpu", precision=precision)

    assert len(initial_states) == 1
    assert initial_states[0] is not None
    assert initial_states[0].dtype == expected_dtype
    assert initial_states[0].flags.c_contiguous
    assert initial_states[0].flags.writeable
    assert conversion_calls == [state.circuit]
    assert initial_states[0] is not state.vector
    initial_states[0][0] = 0
    np.testing.assert_array_equal(state.vector, np.array([1, 0], dtype=np.complex128))


def test_evaluate_converts_and_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    converted = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def to_numpy(self) -> np.ndarray:
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cpu", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    def convert_once(circuit: object) -> object:
        conversion_calls.append(circuit)
        return converted

    monkeypatch.setattr(state_module, "convert_circuit", convert_once)
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cpu")

    assert isinstance(result, QuantumStateVector)
    assert conversion_calls == [state.circuit]
    assert run_calls == [(converted, None)]


@pytest.mark.parametrize(
    "vector",
    [
        np.array([np.nan, 0], dtype=np.complex128),
        np.array([1, 1], dtype=np.complex128),
    ],
    ids=["non-finite", "non-normalized"],
)
def test_evaluate_preserves_native_initial_state_validation(vector: np.ndarray) -> None:
    state = QuantumStateVector(1, vector=vector)

    with pytest.raises(InvalidCircuitError) as raised:
        evaluate_state_to_vector(state, device="cpu")

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


def test_evaluate_preserves_native_width_validation() -> None:
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))
    state._vector = np.array([1], dtype=np.complex128)

    with pytest.raises(InvalidCircuitError, match="shape"):
        evaluate_state_to_vector(state, device="cpu", precision="f64")


def test_evaluate_rejects_unsupported_state() -> None:
    with pytest.raises(UnsupportedStateError):
        evaluate_state_to_vector(object(), device="cpu")  # type: ignore[arg-type]


def test_evaluate_rejects_invalid_precision_without_fallback() -> None:
    state = GeneralCircuitQuantumState(1, _x_circuit())

    with pytest.raises(UnsupportedCapabilityError) as raised:
        evaluate_state_to_vector(state, device="cpu", precision="invalid")

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_evaluate_quantum_state_vector_rejects_invalid_precision_without_fallback() -> None:
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))

    with pytest.raises(UnsupportedCapabilityError) as raised:
        evaluate_state_to_vector(state, device="cpu", precision="invalid")

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_evaluate_circuit_quantum_state_routes_cuda_f32_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_circuit = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def to_numpy(self) -> np.ndarray:
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or native_circuit,
    )
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cuda", precision="f32")

    assert conversion_calls == [state.circuit]
    assert run_calls == [(native_circuit, None)]
    assert result.vector.dtype == np.complex128
    np.testing.assert_array_equal(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


def test_evaluate_quantum_state_vector_routes_cuda_with_owned_f32_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_circuit = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def to_numpy(self) -> np.ndarray:
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or native_circuit,
    )
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    source_vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=source_vector, circuit=_x_circuit())
    original_vector = state.vector.copy()
    original_gates = tuple(state.circuit.gates)

    result = evaluate_state_to_vector(state, device="cuda", precision="f32")

    assert conversion_calls == [state.circuit]
    assert len(run_calls) == 1
    assert run_calls[0][0] is native_circuit
    initial_state = run_calls[0][1]
    assert initial_state is not None
    assert initial_state.dtype == np.complex64
    assert initial_state.flags.c_contiguous
    assert initial_state.flags.writeable
    assert initial_state is not state.vector
    np.testing.assert_array_equal(initial_state, original_vector.astype(np.complex64))
    initial_state[0] = 0
    np.testing.assert_array_equal(state.vector, original_vector)
    assert tuple(state.circuit.gates) == original_gates
    assert result.vector.dtype == np.complex128
    np.testing.assert_array_equal(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


@pytest.mark.parametrize(
    ("error_type", "precision", "error_code", "category"),
    [
        (UnsupportedCapabilityError, "f64", "unsupported_capability", "unsupported"),
        (DeviceUnavailableError, "f32", "device_unavailable", "device"),
    ],
)
def test_evaluate_cuda_propagates_initialization_errors_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[UnsupportedCapabilityError] | type[DeviceUnavailableError],
    precision: str,
    error_code: str,
    category: str,
) -> None:
    error = error_type("CUDA initialization failed")
    simulator_calls: list[tuple[str, str]] = []

    class FailingSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            simulator_calls.append((device, precision))
            raise error

    monkeypatch.setattr(state_module, "Simulator", FailingSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    with pytest.raises(error_type) as raised:
        evaluate_state_to_vector(state, device="cuda", precision=precision)

    assert raised.value is error
    assert raised.value.error_code == error_code
    assert raised.value.category == category
    assert simulator_calls == [("cuda", precision)]


def test_evaluate_cuda_preserves_malformed_circuit_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForbiddenSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("malformed CUDA state must not construct a Simulator")

    monkeypatch.setattr(state_module, "Simulator", ForbiddenSimulator)
    malformed_circuit = type(
        "MalformedCircuit",
        (),
        {"qubit_count": 1, "gates": (type("MalformedGate", (), {"name": "UnknownGate"})(),)},
    )()
    state = GeneralCircuitQuantumState(1)
    state._circuit = malformed_circuit  # type: ignore[assignment]

    with pytest.raises(CircuitConversionError):
        evaluate_state_to_vector(state, device="cuda")


def test_evaluate_accepts_bound_parametric_circuit() -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_ParametricRY_gate(0, theta)
    bound = source.bind_parameters([np.pi])

    result = evaluate_state_to_vector(
        GeneralCircuitQuantumState(1, bound),
        device="cpu",
        precision="f64",
    )

    np.testing.assert_allclose(
        result.vector,
        np.array([0, 1], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_state_evaluation_matches_cpu_for_both_state_inputs() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_RZ_gate(0, 0.37)
    circuit_state = GeneralCircuitQuantumState(1, circuit)
    vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    vector_state = QuantumStateVector(1, vector=vector, circuit=_x_circuit())
    source_vector = vector_state.vector.copy()
    source_gates = tuple(vector_state.circuit.gates)

    for state in (circuit_state, vector_state):
        expected = evaluate_state_to_vector(state, device="cpu", precision="f32")
        actual = evaluate_state_to_vector(state, device="cuda", precision="f32")

        assert actual.vector.dtype == np.complex128
        assert tuple(actual.circuit.gates) == ()
        np.testing.assert_allclose(actual.vector, expected.vector, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            evaluate_state_to_vector(actual, device="cuda", precision="f32").vector,
            actual.vector,
            atol=1e-5,
            rtol=1e-5,
        )

    np.testing.assert_array_equal(vector_state.vector, source_vector)
    assert tuple(vector_state.circuit.gates) == source_gates
    with pytest.raises(UnsupportedCapabilityError) as raised:
        evaluate_state_to_vector(vector_state, device="cuda", precision="f64")
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"
    print("CUDA-QURI-STATE-001 observed: CQS,QSV,f64-unsupported")


def test_estimator_accepts_quantum_state_vector() -> None:
    from quri_parts.core.operator import pauli_label

    estimate = qulomb_quri.create_vector_estimator(device="cpu")(
        pauli_label("Z0"),
        QuantumStateVector(1),
    )

    assert estimate.value == 1.0 + 0.0j


@pytest.mark.requires_metal
def test_evaluate_quantum_state_vector_supports_metal_f32() -> None:
    state = QuantumStateVector(
        1,
        vector=np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128),
        circuit=_x_circuit(),
    )

    result = evaluate_state_to_vector(state, device="metal", precision="f32")

    np.testing.assert_allclose(
        result.vector,
        np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-5,
        rtol=1e-5,
    )
