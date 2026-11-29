from __future__ import annotations

import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    Simulator,
    UnsupportedDeviceError,
)
from qulomb._native import cuda_feature_enabled
from qulomb_quri import (
    BackendContractError,
    UnsupportedGateError,
    convert_circuit,
    create_vector_estimator,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.estimator import create_general_estimator_from_estimator
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState

from examples.quri_estimator_helpers import main


def _require_cuda_runtime() -> None:
    if not cuda_feature_enabled():
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_standard_estimator_helpers_compose_on_cpu(precision: str) -> None:
    main(device="cpu", precision=precision)


@pytest.mark.requires_metal
def test_standard_estimator_helpers_compose_on_metal_f32() -> None:
    main(device="metal", precision="f32")


def test_standard_estimator_helpers_compose_on_cuda_f32() -> None:
    _require_cuda_runtime()
    main(device="cuda", precision="f32")


def test_general_estimator_propagates_cuda_unavailability_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = DeviceUnavailableError(
        "CUDA device is unavailable", error_code="device_unavailable", category="device"
    )
    simulator_calls: list[tuple[str, str]] = []

    class UnavailableSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            simulator_calls.append((device, precision))
            raise error

    monkeypatch.setattr(estimator_module, "Simulator", UnavailableSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda", precision="f32") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(DeviceUnavailableError) as raised:
            general_estimator(pauli_label("X0"), state)

    assert raised.value is error
    assert simulator_calls == [("cuda", "f32")]


def test_general_estimator_propagates_unsupported_gate_before_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_unsupported_gate(circuit: object) -> object:
        del circuit
        gate = type("UnsupportedGate", (), {"name": "UnknownGate"})()
        source = type("UnsupportedCircuit", (), {"qubit_count": 1, "gates": (gate,)})()
        return convert_circuit(source)

    class FailSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("unsupported gate must fail before backend construction")

    monkeypatch.setattr(estimator_module, "convert_circuit", reject_unsupported_gate)
    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(UnsupportedGateError, match="UnknownGate"):
            general_estimator(pauli_label("X0"), state)


def test_general_estimator_propagates_cuda_execution_error_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ExecutionError(
        "CUDA execution failed", error_code="backend_execution_failed", category="runtime"
    )

    class PreparedState:
        def _general_pauli_expectations(
            self, terms: tuple[tuple[tuple[str, int], ...], ...]
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            del terms
            raise error

        def close(self) -> None:
            pass

    class FailingSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def _prepare_state(self, circuit: object) -> PreparedState:
            del circuit
            return PreparedState()

        def _probabilities(self, circuit: object) -> object:
            del circuit
            raise AssertionError("CUDA errors must not select probability fallback")

    monkeypatch.setattr(estimator_module, "Simulator", FailingSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda", precision="f32") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(ExecutionError) as raised:
            general_estimator(pauli_label("X0"), state)

    assert raised.value is error


def test_general_estimator_preserves_wrapped_estimator_lifecycle() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    with create_vector_estimator(device="cpu", precision="f64") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        assert general_estimator(pauli_label("X0"), state).value == pytest.approx(1.0)

    with pytest.raises(BackendContractError, match="estimator is closed"):
        general_estimator(pauli_label("X0"), state)
