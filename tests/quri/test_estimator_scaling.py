from dataclasses import dataclass

import numpy as np
import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import Circuit, Simulator
from qulomb_quri import (
    BackendContractError,
    CircuitConversionError,
    OperatorConversionError,
    UnsupportedOperatorError,
    UnsupportedStateError,
    create_vector_estimator,
)
from qulomb_quri._types import CircuitStateLike
from qulomb_quri.convert import convert_circuit
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, quantum_state


def _bell_state() -> GeneralCircuitQuantumState:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    return GeneralCircuitQuantumState(2, circuit)


def _estimate_with_internal_acceleration(
    operator: object,
    state: CircuitStateLike,
    *,
    device: str,
    capability: str,
    precision: str = "f32",
) -> estimator_module.InternalAccelerationEstimate:
    return estimator_module.estimate_with_internal_acceleration(
        operator,
        state,
        device=device,
        capability=capability,
        precision=precision,
    )


def test_single_term_z_only_acceleration_matches_host_oracle_for_identity_and_endian() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator()
    operator.add_term(PAULI_IDENTITY, 0.25)

    identity = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="single_term_z_only_probability_readback",
    )
    z0 = _estimate_with_internal_acceleration(
        pauli_label("Z0"),
        state,
        device="cpu",
        capability="single_term_z_only_probability_readback",
    )
    z1 = _estimate_with_internal_acceleration(
        pauli_label("Z1"),
        state,
        device="cpu",
        capability="single_term_z_only_probability_readback",
    )

    host = create_vector_estimator(device="cpu")
    assert abs(identity.value - host(operator, state).value) <= 1e-5
    assert abs(z0.value - (-1.0 + 0.0j)) <= 1e-5
    assert abs(z1.value - (1.0 + 0.0j)) <= 1e-5
    assert identity.metrics["output_boundary"] == "scalar"
    assert identity.metrics["readback_boundary"] == "no_readback"
    assert identity.metrics["materialization_boundary"] == "no_readback"
    assert identity.metrics["estimated_readback_bytes"] == 0
    assert identity.metrics["actual_readback_bytes"] == 0


def test_single_term_z_only_native_reduction_matches_host_oracle_without_probability_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(2, circuit)

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _single_term_z_expectation(
            self,
            z_qubits: tuple[int, ...],
        ) -> tuple[float, float, int, int, int]:
            assert z_qubits == (0, 1)
            return -1.0, 0.25, 4, 1, 0

        def close(self) -> None:
            pass

        def _probabilities(self, circuit: object) -> tuple[np.ndarray, float]:
            del circuit
            raise AssertionError("native reduction must not read a probability vector")

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        pauli_label("Z0 Z1"),
        state,
        device="cpu",
        capability="single_term_z_only_native_reduction",
    )

    assert estimate.value == -1.0 + 0.0j
    assert estimate.term_expectations == (-1.0 + 0.0j,)
    assert estimate.metrics["capability"] == "single_term_z_only_native_reduction"
    assert estimate.metrics["output_boundary"] == "scalar"
    assert estimate.metrics["readback_boundary"] == "scalar"
    assert estimate.metrics["materialization_boundary"] == "scalar"
    assert estimate.metrics["estimated_readback_bytes"] == 4
    assert estimate.metrics["actual_readback_bytes"] == 4
    assert estimate.metrics["pauli_evaluation_boundary"] == "backend_scalar_z_parity_reduction"
    assert estimate.metrics["host_device_transfer_seconds"] == 0.25
    assert estimate.metrics["transferred_probability_bytes"] == 0
    assert estimate.metrics["scalar_readback_bytes"] == 4


def test_single_term_z_only_native_reduction_applies_coefficient_in_adapter() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator()
    operator.add_term(pauli_label("Z0"), 0.25)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="single_term_z_only_native_reduction",
    )
    host = create_vector_estimator(device="cpu")

    assert abs(estimate.value - (-0.25 + 0.0j)) <= 1e-5
    assert abs(estimate.value - host(operator, state).value) <= 1e-5
    assert estimate.term_expectations == (-1.0 + 0.0j,)


def test_single_term_z_only_native_reduction_evaluates_identity_norm() -> None:
    estimate = _estimate_with_internal_acceleration(
        Operator({PAULI_IDENTITY: 0.5}),
        GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        device="cpu",
        capability="single_term_z_only_native_reduction",
    )
    assert estimate.value == 0.5 + 0.0j
    assert estimate.term_expectations == (1.0 + 0.0j,)
    assert estimate.metrics["readback_boundary"] == "scalar"
    assert estimate.metrics["actual_readback_bytes"] == 4


def test_single_term_z_only_native_reduction_rejects_unsupported_shape() -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    with pytest.raises(UnsupportedOperatorError, match="requires exactly one Pauli term"):
        operator = Operator()
        operator.add_term(pauli_label("Z0"), 1.0)
        operator.add_term(PAULI_IDENTITY, 1.0)
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability="single_term_z_only_native_reduction",
        )

    with pytest.raises(UnsupportedOperatorError, match="supports only identity and Z"):
        _estimate_with_internal_acceleration(
            pauli_label("X0"),
            state,
            device="cpu",
            capability="single_term_z_only_native_reduction",
        )


def test_multi_term_z_only_native_reduction_calls_backend_once_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 0.5)
    operator.add_term(PAULI_IDENTITY, -0.25)
    operator.add_term(pauli_label("Z0"), 2.0)
    calls = 0

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _multi_term_z_expectations(
            self,
            z_qubit_terms: tuple[tuple[int, ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            nonlocal calls
            calls += 1
            assert z_qubit_terms == ((0, 1), (), (0,))
            return (1.0, 1.0, 0.0), 0.25, 12, 1, 0

        def close(self) -> None:
            pass

        def _probabilities(self, circuit: object) -> tuple[np.ndarray, float]:
            del circuit
            raise AssertionError("native reduction must not read a probability vector")

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="multi_term_z_only_native_reduction",
    )

    assert calls == 1
    assert estimate.value == 0.25 + 0.0j
    assert estimate.term_expectations == (1.0 + 0.0j, 1.0 + 0.0j, 0.0 + 0.0j)
    assert estimate.metrics["materialization_boundary"] == "small_vector"
    assert estimate.metrics["readback_boundary"] == "small_vector"
    assert estimate.metrics["term_count"] == 3
    assert estimate.metrics["non_identity_term_count"] == 2
    assert estimate.metrics["actual_readback_bytes"] == 12
    assert estimate.metrics["host_device_transfer_seconds"] == 0.25


def test_multi_term_z_only_native_reduction_rejects_invalid_backend_result_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 0.5)
    operator.add_term(pauli_label("Z0"), 2.0)

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _multi_term_z_expectations(
            self,
            z_qubit_terms: tuple[tuple[int, ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            assert z_qubit_terms == ((0, 1), (0,))
            return (1.0,), 0.25, 4, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    with pytest.raises(BackendContractError, match="invalid expectation count"):
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability="multi_term_z_only_native_reduction",
        )


def test_multi_term_z_only_native_reduction_evaluates_identity_norm() -> None:
    estimate = _estimate_with_internal_acceleration(
        Operator({PAULI_IDENTITY: 0.5}),
        GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        device="cpu",
        capability="multi_term_z_only_native_reduction",
    )
    assert estimate.value == 0.5 + 0.0j
    assert estimate.term_expectations == (1.0 + 0.0j,)
    assert estimate.metrics["readback_boundary"] == "scalar"
    assert estimate.metrics["actual_readback_bytes"] == 4


def test_multi_term_z_only_native_reduction_matches_host_and_rejects_xy() -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 0.5)
    operator.add_term(PAULI_IDENTITY, -0.25)
    operator.add_term(pauli_label("Z0"), 2.0)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="multi_term_z_only_native_reduction",
    )
    host = create_vector_estimator(device="cpu")(operator, state)
    assert abs(estimate.value - host.value) <= 1e-5

    with pytest.raises(UnsupportedOperatorError, match="supports only identity and Z"):
        _estimate_with_internal_acceleration(
            pauli_label("X0"),
            state,
            device="cpu",
            capability="multi_term_z_only_native_reduction",
        )


def test_general_pauli_native_reduction_calls_backend_once_and_applies_coefficients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1"), 0.5 + 0.25j)
    operator.add_term(PAULI_IDENTITY, -0.25)
    operator.add_term(pauli_label("Z0"), 2.0)
    calls = 0

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f64"

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            nonlocal calls
            calls += 1
            assert terms == ((("X", 0), ("Y", 1)), (), (("Z", 0),))
            return (0.5, 1.0, -1.0), 0.25, 24, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="general_pauli_native_reduction",
        precision="f64",
    )

    assert calls == 1
    assert estimate.value == pytest.approx(-2.0 + 0.125j)
    assert estimate.term_expectations == (0.5 + 0.0j, 1.0 + 0.0j, -1.0 + 0.0j)
    assert estimate.metrics["capability"] == "general_pauli_native_reduction"
    assert estimate.metrics["precision"] == "f64"
    assert estimate.metrics["readback_boundary"] == "small_vector"
    assert estimate.metrics["materialization_boundary"] == "small_vector"
    assert estimate.metrics["term_count"] == 3
    assert estimate.metrics["non_identity_term_count"] == 2
    assert estimate.metrics["actual_readback_bytes"] == 24


@pytest.mark.parametrize("operator", [Operator()])
def test_general_pauli_native_reduction_zero_avoids_backend(
    monkeypatch: pytest.MonkeyPatch,
    operator: Operator,
) -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            del device, precision
            raise AssertionError("zero/identity-only native reduction must not construct backend")

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="general_pauli_native_reduction",
    )

    assert estimate.value == sum(operator.values(), start=0.0 + 0.0j)
    assert estimate.metrics["readback_boundary"] == "no_readback"
    assert estimate.metrics["materialization_boundary"] == "no_readback"
    assert estimate.metrics["actual_readback_bytes"] == 0
    assert estimate.metrics["host_device_transfer_seconds"] == 0.0


def test_general_pauli_native_reduction_rejects_invalid_backend_result_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("X0"), 1.0)
    operator.add_term(pauli_label("Y1"), 1.0)

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            del device, precision

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            del terms
            return (1.0,), 0.0, 4, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    with pytest.raises(BackendContractError, match="invalid expectation count"):
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability="general_pauli_native_reduction",
        )


@pytest.mark.parametrize(("precision", "tolerance"), [("f32", 1e-5), ("f64", 1e-12)])
def test_general_pauli_native_reduction_matches_host_oracle(
    precision: str,
    tolerance: float,
) -> None:
    circuit = QuantumCircuit(3)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    circuit.add_RX_gate(1, 0.37)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_RY_gate(2, -0.41)
    state = GeneralCircuitQuantumState(3, circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1 Z2"), 0.5 + 0.25j)
    operator.add_term(PAULI_IDENTITY, -0.125)
    operator.add_term(pauli_label("Y0 Y2"), -0.75)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="general_pauli_native_reduction",
        precision=precision,
    )
    if precision == "f32":
        host_value = create_vector_estimator(device="cpu")(operator, state).value
    else:
        host_state = (
            Simulator(device="cpu", precision="f64").run(convert_circuit(circuit)).to_numpy()
        )
        host_value, _ = estimator_module._execution._expect_terms(
            host_state,
            estimator_module.convert_operator(operator).terms,
        )

    assert abs(estimate.value - host_value) <= tolerance


def test_public_f64_estimator_matches_f64_core_oracle() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_RY_gate(1, -0.41)
    circuit.add_CNOT_gate(0, 1)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1"), 0.5 + 0.25j)
    operator.add_term(PAULI_IDENTITY, -0.125)
    operator.add_term(pauli_label("Z0 Z1"), -0.75)

    estimate = create_vector_estimator(device="cpu", precision="f64")(operator, state)
    native_state = Simulator(device="cpu", precision="f64").run(convert_circuit(circuit)).to_numpy()
    expected, _ = estimator_module._execution._expect_terms(
        native_state,
        estimator_module.convert_operator(operator).terms,
    )

    assert abs(estimate.value - expected) <= 1e-12


def test_native_z_only_f64_readback_floor_uses_float64_itemsize(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _bell_state()

    class FakeSimulator:
        def __init__(self, device: str, precision: str) -> None:
            assert (device, precision) == ("cpu", "f64")

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _single_term_z_expectation(
            self,
            z_qubits: tuple[int, ...],
        ) -> tuple[float, float, int, int, int]:
            assert z_qubits == (0,)
            return 0.25, 0.0, 4, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        pauli_label("Z0"),
        state,
        device="cpu",
        capability="single_term_z_only_native_reduction",
        precision="f64",
    )

    assert estimate.metrics["scalar_readback_bytes"] == np.dtype(np.float64).itemsize

    multi_term = Operator()
    multi_term.add_term(pauli_label("Z0"), 1.0)
    multi_estimate = _estimate_with_internal_acceleration(
        multi_term,
        state,
        device="cpu",
        capability="multi_term_z_only_native_reduction",
        precision="f64",
    )

    assert multi_estimate.metrics["scalar_readback_bytes"] == np.dtype(np.float64).itemsize


def test_probability_terminal_f64_preserves_probability_dtype_and_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    probabilities = np.array([1.0, 0.0], dtype=np.float64)
    constructor_calls: list[tuple[str, str]] = []

    class FakeSimulator:
        def __init__(self, device: str, precision: str) -> None:
            constructor_calls.append((device, precision))

        def _probabilities(self, circuit: object) -> tuple[np.ndarray, float]:
            del circuit
            return probabilities, 0.125

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        pauli_label("X0"),
        state,
        device="cpu",
        capability="general_pauli_operator",
        precision="f64",
    )

    assert constructor_calls == [("cpu", "f64")]
    assert estimate.metrics["probability_vector_size_bytes"] == probabilities.nbytes


@pytest.mark.requires_metal
def test_metal_general_pauli_native_reduction_matches_host_oracle() -> None:
    circuit = QuantumCircuit(3)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    circuit.add_RX_gate(1, 0.37)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_RY_gate(2, -0.41)
    state = GeneralCircuitQuantumState(3, circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1 Z2"), 0.5 + 0.25j)
    operator.add_term(PAULI_IDENTITY, -0.125)
    operator.add_term(pauli_label("Y0 Y2"), -0.75)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="metal",
        capability="general_pauli_native_reduction",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["readback_boundary"] == "small_vector"
    assert estimate.metrics["actual_readback_bytes"] == 3 * np.dtype(np.float32).itemsize


def test_single_term_z_only_rejects_unsupported_shape_without_public_breakage() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    with pytest.raises(UnsupportedOperatorError):
        _estimate_with_internal_acceleration(
            pauli_label("X0"),
            state,
            device="cpu",
            capability="single_term_z_only_probability_readback",
        )

    public_estimate = create_vector_estimator(device="cpu")(pauli_label("X0"), state)
    assert abs(public_estimate.value - (1.0 + 0.0j)) <= 1e-5


def test_general_pauli_operator_acceleration_matches_host_oracle_for_xy_and_ordering() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    circuit.add_H_gate(1)
    state = GeneralCircuitQuantumState(2, circuit)
    first = Operator()
    first.add_term(PAULI_IDENTITY, 0.5)
    first.add_term(pauli_label("Y0"), 0.25)
    first.add_term(pauli_label("X1"), -0.75)
    second = Operator()
    second.add_term(pauli_label("X1"), -0.75)
    second.add_term(pauli_label("Y0"), 0.25)
    second.add_term(PAULI_IDENTITY, 0.5)

    first_estimate = _estimate_with_internal_acceleration(
        first,
        state,
        device="cpu",
        capability="general_pauli_operator",
    )
    second_estimate = _estimate_with_internal_acceleration(
        second,
        state,
        device="cpu",
        capability="general_pauli_operator",
    )
    host = create_vector_estimator(device="cpu")

    assert abs(first_estimate.value - (0.0 + 0.0j)) <= 1e-5
    assert abs(first_estimate.value - host(first, state).value) <= 1e-5
    assert abs(second_estimate.value - host(second, state).value) <= 1e-5
    assert abs(first_estimate.value - second_estimate.value) <= 1e-5


def test_cpu_general_pauli_primitive_matches_existing_host_estimator_oracle() -> None:
    circuit = QuantumCircuit(3)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    circuit.add_RX_gate(1, 0.37)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_RY_gate(2, -0.41)
    state = GeneralCircuitQuantumState(3, circuit)
    labels = (pauli_label("X0 Y1 Z2"), pauli_label("Y0 Y2"), pauli_label("Z1 X2"))

    with Simulator(device="cpu")._prepare_state(convert_circuit(circuit)) as prepared:
        expectations, _, _, _, _ = prepared._general_pauli_expectations(
            (
                (("X", 0), ("Y", 1), ("Z", 2)),
                (("Y", 0), ("Y", 2)),
                (("Z", 1), ("X", 2)),
            )
        )
    oracle = tuple(
        create_vector_estimator(device="cpu")(label, state).value.real for label in labels
    )

    assert expectations == pytest.approx(oracle, abs=1e-5)


def test_internal_acceleration_uses_probability_boundary_without_statevector_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    probabilities = np.array([1.0, 0.0], dtype=np.float32)

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f32"

        def run(self, circuit: object) -> object:
            del circuit
            raise AssertionError("internal acceleration must not materialize statevector")

        def _probabilities(self, circuit: object) -> tuple[np.ndarray, float]:
            del circuit
            return probabilities, 0.125

    monkeypatch.setattr(
        estimator_module._execution,
        "_run_circuit_state",
        lambda *, device, state: (_ for _ in ()).throw(
            AssertionError("internal acceleration must not call _run_circuit_state")
        ),
    )
    monkeypatch.setattr(
        estimator_module._execution,
        "Simulator",
        FakeSimulator,
    )

    estimate = _estimate_with_internal_acceleration(
        pauli_label("X0"),
        state,
        device="cpu",
        capability="general_pauli_operator",
    )

    assert estimate.metrics["host_device_transfer_seconds"] == 0.125
    assert estimate.metrics["probability_vector_size_bytes"] == probabilities.nbytes
    assert estimate.metrics["materialization_boundary"] == "probability_vector"
    assert estimate.metrics["pauli_evaluation_boundary"] == "backend_probability_vector_host_parity"


def test_same_state_pauli_batching_evaluates_terms_once_against_host_oracle() -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 1.0)
    operator.add_term(pauli_label("X0 X1"), 0.5)
    operator.add_term(PAULI_IDENTITY, -0.25)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="same_state_pauli_per_term_readback",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - (1.25 + 0.0j)) <= 1e-5
    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["capability"] == "same_state_pauli_per_term_readback"
    assert estimate.metrics["term_evaluation_mode"] == "same_state_per_term_readback"
    assert "same_state_pauli_batch" not in estimate.metrics.values()
    assert "same_state_batch" not in estimate.metrics.values()
    assert estimate.metrics["term_count"] == 3
    assert len(estimate.term_expectations) == 3
    assert all(
        abs(actual - expected) <= 1e-5
        for actual, expected in zip(
            estimate.term_expectations,
            (1.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j),
            strict=True,
        )
    )


def test_same_state_batching_does_not_accept_vector_state_or_circuit_batching() -> None:
    vector_state = quantum_state(1, vector=np.array([1, 0], dtype=np.complex128))

    with pytest.raises(UnsupportedStateError):
        _estimate_with_internal_acceleration(
            pauli_label("Z0"),
            vector_state,
            device="cpu",
            capability="same_state_pauli_per_term_readback",
        )


def test_same_state_grouped_readback_reuses_probability_vectors_by_measurement_basis() -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 1.0)
    operator.add_term(pauli_label("Z0"), 0.25)
    operator.add_term(pauli_label("X0 X1"), 0.5)
    operator.add_term(PAULI_IDENTITY, -0.25)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="same_state_pauli_grouped_readback",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["capability"] == "same_state_pauli_grouped_readback"
    assert estimate.metrics["term_evaluation_mode"] == "same_state_grouped_readback"
    assert estimate.metrics["measurement_group_count"] == 2
    assert estimate.metrics["probability_readback_count"] == 2
    assert estimate.metrics["term_count"] == 4
    assert estimate.metrics["transferred_probability_bytes"] == (
        2 * estimate.metrics["probability_vector_size_bytes"]
    )
    assert len(estimate.term_expectations) == 4
    assert all(
        abs(actual - expected) <= 1e-5
        for actual, expected in zip(
            estimate.term_expectations,
            (1.0 + 0.0j, 0.0 + 0.0j, 1.0 + 0.0j, 1.0 + 0.0j),
            strict=True,
        )
    )


@pytest.mark.parametrize(("precision", "tolerance"), [("f32", 1e-5), ("f64", 1e-12)])
def test_grouped_pauli_order(
    precision: str, tolerance: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    circuit = QuantumCircuit(3)
    circuit.add_H_gate(2)
    circuit.add_S_gate(2)
    circuit.add_X_gate(1)
    circuit.add_X_gate(0)
    circuit.add_H_gate(0)
    operator = Operator()
    operator.add_term(pauli_label("Y2 Z1"), -1.0)
    operator.add_term(pauli_label("Z1 X0"), -2.0)
    operator.add_term(pauli_label("Y2 X0"), 4.0)

    readbacks: list[np.ndarray] = []
    probabilities = Simulator._probabilities

    def record(simulator: Simulator, circuit: Circuit) -> tuple[np.ndarray, float]:
        result = probabilities(simulator, circuit)
        readbacks.append(result[0])
        return result

    monkeypatch.setattr(Simulator, "_probabilities", record)
    estimate = _estimate_with_internal_acceleration(
        operator,
        GeneralCircuitQuantumState(3, circuit),
        device="cpu",
        precision=precision,
        capability="same_state_pauli_grouped_readback",
    )

    # One shared readback of |011⟩; only Y2 X0 keeps its sign on bit reversal.
    assert estimate.metrics["measurement_group_count"] == 1
    assert estimate.metrics["probability_readback_count"] == 1
    np.testing.assert_allclose(readbacks, [[0, 0, 0, 1, 0, 0, 0, 0]], rtol=0, atol=tolerance)
    assert estimate.term_expectations == pytest.approx((-1, 1, -1), abs=tolerance)
    assert estimate.value == pytest.approx(-5, abs=tolerance)


def test_grouped_readback_splits_terms_that_need_different_measurement_bases() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0"), 1.0)
    operator.add_term(pauli_label("Z0"), 1.0)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="same_state_pauli_grouped_readback",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["measurement_group_count"] == 2
    assert estimate.metrics["probability_readback_count"] == 2


def test_grouped_readback_identity_only_term_does_not_read_probability_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GeneralCircuitQuantumState(2, QuantumCircuit(2))
    operator = Operator()
    operator.add_term(PAULI_IDENTITY, 0.5)

    class FakeSimulator:
        def __init__(self, device: str, precision: str = "f32") -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _probabilities(self, circuit: object) -> tuple[np.ndarray, float]:
            del circuit
            raise AssertionError("identity-only grouped readback must not read probabilities")

    monkeypatch.setattr(estimator_module._execution, "Simulator", FakeSimulator)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="same_state_pauli_grouped_readback",
    )

    assert estimate.value == 0.5 + 0.0j
    assert estimate.term_expectations == (1.0 + 0.0j,)
    assert estimate.metrics["measurement_group_count"] == 0
    assert estimate.metrics["probability_readback_count"] == 0
    assert estimate.metrics["transferred_probability_bytes"] == 0


@pytest.mark.parametrize(
    "capability",
    ["same_state_pauli_per_term_readback", "same_state_pauli_grouped_readback"],
)
def test_probability_paths_validate_circuit_before_unsupported_precision(
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
) -> None:
    def reject_source_circuit(circuit: object) -> object:
        del circuit
        raise CircuitConversionError("invalid QURI circuit payload")

    class FailSimulator:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            raise AssertionError("circuit validation must precede Simulator construction")

    monkeypatch.setattr(estimator_module._execution, "convert_circuit", reject_source_circuit)
    monkeypatch.setattr(estimator_module._execution, "Simulator", FailSimulator)

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        _estimate_with_internal_acceleration(
            pauli_label("X0"),
            GeneralCircuitQuantumState(1, QuantumCircuit(1)),
            device="metal",
            capability=capability,
            precision="f64",
        )


@pytest.mark.parametrize(
    "capability",
    ["same_state_pauli_per_term_readback", "same_state_pauli_grouped_readback"],
)
@pytest.mark.parametrize("operator", [Operator(), Operator({PAULI_IDENTITY: 0.75})])
def test_probability_paths_short_circuit_identity_and_zero_before_unsupported_precision(
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
    operator: Operator,
) -> None:
    class FailSimulator:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            raise AssertionError("identity/zero shortcut must not construct Simulator")

    monkeypatch.setattr(estimator_module._execution, "Simulator", FailSimulator)
    estimate = _estimate_with_internal_acceleration(
        operator,
        GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        device="metal",
        capability=capability,
        precision="f64",
    )

    assert estimate.value == sum(operator.values(), start=0.0 + 0.0j)
    assert estimate.metrics["readback_boundary"] == "no_readback"


@pytest.mark.parametrize(
    "legacy_capability",
    [
        "same_state_pauli_batch",
        "hamiltonian_batch",
    ],
)
def test_retired_per_term_capability_aliases_are_rejected(legacy_capability: str) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 1.0)
    operator.add_term(pauli_label("X0 X1"), 0.5)

    with pytest.raises(UnsupportedOperatorError, match="unsupported internal acceleration"):
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability=legacy_capability,
        )


def test_hamiltonian_level_batching_exposes_term_structure_metrics() -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), -1.0)
    operator.add_term(pauli_label("X0 X1"), 0.5)
    operator.add_term(pauli_label("Z0"), 0.125)
    operator.add_term(PAULI_IDENTITY, -0.25)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="hamiltonian_per_term_readback",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - (-0.75 + 0.0j)) <= 1e-5
    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["evaluation_scope"] == "hamiltonian"
    assert estimate.metrics["capability"] == "hamiltonian_per_term_readback"
    assert isinstance(estimate.metrics["term_structure_key_count"], int)
    assert estimate.metrics["term_structure_key_count"] >= 2
    assert estimate.metrics["benchmark_metric_surface"] == "hamiltonian_term_structure"
    assert estimate.metrics["hamiltonian_grouping_strategy"] == "none_per_term_probability_readback"
    assert "hamiltonian_batch" not in estimate.metrics.values()
    assert "term_structure_probability_rotation" not in estimate.metrics.values()


def test_hamiltonian_term_structure_metrics_are_qubit_sensitive() -> None:
    state = GeneralCircuitQuantumState(4, QuantumCircuit(4))
    operator = Operator()
    operator.add_term(pauli_label("X0"), 1.0)
    operator.add_term(pauli_label("X1"), 1.0)
    operator.add_term(pauli_label("Z0 Z1"), 1.0)
    operator.add_term(pauli_label("Z2 Z3"), 1.0)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="hamiltonian_per_term_readback",
    )

    assert estimate.metrics["term_structure_key_count"] == 4


def test_hamiltonian_grouped_readback_exposes_grouping_metrics() -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), -1.0)
    operator.add_term(pauli_label("Z0"), 0.125)
    operator.add_term(pauli_label("X0 X1"), 0.5)
    operator.add_term(PAULI_IDENTITY, -0.25)

    estimate = _estimate_with_internal_acceleration(
        operator,
        state,
        device="cpu",
        capability="hamiltonian_grouped_readback",
    )
    host = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - host.value) <= 1e-5
    assert estimate.metrics["evaluation_scope"] == "hamiltonian"
    assert estimate.metrics["capability"] == "hamiltonian_grouped_readback"
    assert estimate.metrics["hamiltonian_grouping_strategy"] == "quri_bitwise_commuting"
    assert estimate.metrics["measurement_group_count"] == 2
    assert estimate.metrics["probability_readback_count"] == 2
    assert estimate.metrics["term_count"] == 4
    assert estimate.metrics["benchmark_metric_surface"] == "hamiltonian_grouped_readback"
    assert estimate.metrics["transferred_probability_bytes"] == (
        2 * estimate.metrics["probability_vector_size_bytes"]
    )


@pytest.mark.requires_metal
@pytest.mark.parametrize(
    "capability",
    [
        "single_term_z_only_probability_readback",
        "single_term_z_only_native_reduction",
        "multi_term_z_only_native_reduction",
        "general_pauli_operator",
        "same_state_pauli_per_term_readback",
        "same_state_pauli_grouped_readback",
        "hamiltonian_per_term_readback",
        "hamiltonian_grouped_readback",
    ],
)
def test_estimator_internal_acceleration_matches_across_backends(capability: str) -> None:
    state = _bell_state()
    operator = Operator()
    operator.add_term(pauli_label("Z0 Z1"), 1.0)
    operator.add_term(PAULI_IDENTITY, 0.25)
    if capability in {
        "single_term_z_only_probability_readback",
        "single_term_z_only_native_reduction",
    }:
        operator = pauli_label("Z0 Z1")

    cpu = _estimate_with_internal_acceleration(operator, state, device="cpu", capability=capability)
    metal = _estimate_with_internal_acceleration(
        operator,
        state,
        device="metal",
        capability=capability,
    )

    assert abs(cpu.value - metal.value) <= 1e-5


@pytest.mark.parametrize(
    "capability",
    [
        "single_term_z_only_probability_readback",
        "single_term_z_only_native_reduction",
        "multi_term_z_only_native_reduction",
        "general_pauli_native_reduction",
        "general_pauli_operator",
        "same_state_pauli_per_term_readback",
        "same_state_pauli_grouped_readback",
        "hamiltonian_per_term_readback",
        "hamiltonian_grouped_readback",
    ],
)
def test_internal_acceleration_rejects_out_of_range_pauli_index_before_backend(
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
) -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = ((1, FakePauli("Z")),)

    class GuardSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError(
                "internal acceleration must validate indices before backend access"
            )

    monkeypatch.setattr(estimator_module._execution, "Simulator", GuardSimulator)

    with pytest.raises(OperatorConversionError) as excinfo:
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability=capability,
        )

    message = str(excinfo.value)
    assert "1" in message
    assert "[0, 1)" in message


@pytest.mark.parametrize(
    "capability",
    [
        "single_term_z_only_probability_readback",
        "single_term_z_only_native_reduction",
        "multi_term_z_only_native_reduction",
        "general_pauli_native_reduction",
        "general_pauli_operator",
        "same_state_pauli_per_term_readback",
        "same_state_pauli_grouped_readback",
        "hamiltonian_per_term_readback",
        "hamiltonian_grouped_readback",
    ],
)
def test_internal_acceleration_rejects_out_of_range_pauli_index_in_later_term_before_backend(
    monkeypatch: pytest.MonkeyPatch,
    capability: str,
) -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = Operator()
    operator.add_term(pauli_label("X0"), 0.25)
    operator.add_term(pauli_label("Z1"), -0.5)

    class GuardSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError(
                "internal acceleration must validate all terms before backend access"
            )

    monkeypatch.setattr(estimator_module._execution, "Simulator", GuardSimulator)

    with pytest.raises(OperatorConversionError) as excinfo:
        _estimate_with_internal_acceleration(
            operator,
            state,
            device="cpu",
            capability=capability,
        )

    message = str(excinfo.value)
    assert "1" in message
    assert "[0, 1)" in message
    assert "Z1" in message
