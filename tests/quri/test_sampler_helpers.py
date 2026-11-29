from __future__ import annotations

import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
from qulomb import DeviceUnavailableError, ExecutionError, Simulator, UnsupportedDeviceError
from qulomb._native import cuda_feature_enabled
from qulomb_quri import (
    UnsupportedGateError,
    create_concurrent_vector_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator.sampling import create_general_sampling_estimator
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling import (
    GeneralSampler,
    create_concurrent_parametric_sampler_from_concurrent_sampler,
    create_parametric_sampler_from_sampler,
    create_parametric_state_sampler_from_state_sampler,
)
from quri_parts.core.sampling.shots_allocator import create_equipartition_shots_allocator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

from examples.quri_sampler_helpers import main


def _require_cuda_runtime() -> None:
    if not cuda_feature_enabled():
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_standard_sampler_helpers_compose_on_cpu(precision: str) -> None:
    main(device="cpu", precision=precision)


@pytest.mark.requires_metal
def test_standard_sampler_helpers_compose_on_metal_f32() -> None:
    main(device="metal", precision="f32")


def test_standard_sampler_helpers_compose_on_cuda_f32() -> None:
    _require_cuda_runtime()
    main(device="cuda", precision="f32")


def test_state_sampler_composes_with_quri_parametric_and_general_helpers() -> None:
    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    vector = np.array([1.0, 0.0], dtype=np.complex128)
    state = ParametricQuantumStateVector(1, parametric_circuit, vector=vector)
    original_vector = state.vector.copy()
    state_sampler = create_vector_state_sampler(device="cpu", seed=9, precision="f64")
    parametric_state_sampler = create_parametric_state_sampler_from_state_sampler(state_sampler)

    helper_counts = parametric_state_sampler(state, 256, [np.pi])
    bound_state = state.bind_parameters([np.pi])
    explicit_counts = create_vector_state_sampler(device="cpu", seed=9, precision="f64")(
        bound_state, 256
    )
    assert helper_counts == explicit_counts == {1: 256}
    np.testing.assert_array_equal(state.vector, original_vector)

    general_sampler = GeneralSampler(
        create_vector_sampler(device="cpu", seed=11),
        state_sampler,
    )
    x_circuit = QuantumCircuit(1)
    x_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(1, vector=np.array([0.0, 1.0], dtype=np.complex128))

    assert general_sampler(x_circuit, 16) == {1: 16}
    assert general_sampler(vector_state, 16) == {1: 16}


def test_cuda_state_sampler_composes_with_quri_parametric_and_general_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator_calls: list[tuple[str, str, np.ndarray | None]] = []

    class CudaProbabilitySimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert (device, precision) == ("cuda", "f32")

        def _probabilities(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> tuple[np.ndarray, float]:
            del circuit
            simulator_calls.append(("cuda", "f32", initial_state))
            return np.array([0.0, 1.0], dtype=np.float32), 0.0

    monkeypatch.setattr(sampling_backend_module, "Simulator", CudaProbabilitySimulator)
    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    state = ParametricQuantumStateVector(
        1, parametric_circuit, vector=np.array([1.0, 0.0], dtype=np.complex128)
    )
    state_sampler = create_vector_state_sampler(device="cuda", seed=9)
    parametric_state_sampler = create_parametric_state_sampler_from_state_sampler(state_sampler)

    helper_counts = parametric_state_sampler(state, 32, [np.pi])
    explicit_counts = create_vector_state_sampler(device="cuda", seed=9)(
        state.bind_parameters([np.pi]), 32
    )
    assert helper_counts == explicit_counts == {1: 32}

    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1, vector=np.array([1.0, 0.0], dtype=np.complex128), circuit=circuit
    )
    general_sampler = GeneralSampler(
        create_vector_sampler(device="cuda", seed=11),
        create_vector_state_sampler(device="cuda", seed=11),
    )
    assert general_sampler(vector_state, 16) == {1: 16}
    assert all(device == "cuda" and precision == "f32" for device, precision, _ in simulator_calls)
    assert simulator_calls[0][2] is not None
    assert simulator_calls[0][2].dtype == np.complex64


def test_parametric_sampler_propagates_cuda_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = DeviceUnavailableError(
        "CUDA device is unavailable", error_code="device_unavailable", category="device"
    )

    class UnavailableSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")
            raise error

    monkeypatch.setattr(sampling_backend_module, "Simulator", UnavailableSimulator)
    circuit = LinearMappedParametricQuantumCircuit(1)
    theta = circuit.add_parameter("theta")
    circuit.add_ParametricRY_gate(0, theta)
    parametric_sampler = create_parametric_sampler_from_sampler(
        create_vector_sampler(device="cuda", seed=1, precision="f32")
    )

    with pytest.raises(DeviceUnavailableError) as raised:
        parametric_sampler(circuit, 8, [0.2])

    assert raised.value is error


def test_concurrent_parametric_sampler_propagates_unsupported_gate() -> None:
    unsupported_gate = type("UnsupportedGate", (), {"name": "UnknownGate"})()
    unsupported_circuit = type(
        "UnsupportedCircuit", (), {"qubit_count": 1, "gates": (unsupported_gate,)}
    )()
    parametric_circuit = type(
        "ParametricCircuit",
        (),
        {"bind_parameters": lambda self, parameters: unsupported_circuit},
    )()
    concurrent_sampler = create_concurrent_vector_sampler(device="cuda", seed=1)
    parametric_sampler = create_concurrent_parametric_sampler_from_concurrent_sampler(
        concurrent_sampler
    )

    with pytest.raises(UnsupportedGateError, match="UnknownGate"):
        list(parametric_sampler(parametric_circuit, [(8, [0.2])]))


def test_concurrent_sampling_estimator_propagates_cuda_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ExecutionError(
        "CUDA execution failed", error_code="backend_execution_failed", category="runtime"
    )

    def fail_probability_vector(*args: object, **kwargs: object) -> object:
        assert args[0] == "cuda"
        assert kwargs["precision"] == "f32"
        raise error

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = create_concurrent_vector_sampler(device="cuda", seed=1, precision="f32")
    estimator = create_general_sampling_estimator(
        8,
        sampler,
        bitwise_commuting_pauli_measurement,
        create_equipartition_shots_allocator(),
    )
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    with pytest.raises(ExecutionError) as raised:
        list(estimator.concurrent_estimator([pauli_label("Z0")], [state]))

    assert raised.value is error
