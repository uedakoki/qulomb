from __future__ import annotations

import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.sampler as sampler_module
from qulomb_quri import (
    SamplerInputError,
    create_concurrent_vector_sampler,
    create_concurrent_vector_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector


def test_concurrent_sampler_returns_eager_results_in_input_order() -> None:
    first = QuantumCircuit(1)
    first.add_X_gate(0)
    second = QuantumCircuit(1)

    requests = ((circuit, shots) for circuit, shots in ((first, 3), (second, 4)))
    results = create_concurrent_vector_sampler(device="cpu", seed=123)(requests)

    assert type(results) is list
    assert results == [{1: 3}, {0: 4}]


def test_concurrent_sampler_returns_empty_list_for_empty_input() -> None:
    results = create_concurrent_vector_sampler(device="cpu", seed=123)(iter(()))

    assert type(results) is list
    assert results == []


def test_concurrent_sampler_matches_sequential_base_sampler_and_advances_rng() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    concurrent = create_concurrent_vector_sampler(device="cpu", seed=123)
    manual = create_vector_sampler(device="cpu", seed=123)

    assert concurrent([(circuit, 64), (circuit, 64)]) == [
        manual(circuit, 64),
        manual(circuit, 64),
    ]
    assert concurrent([(circuit, 64)]) == [manual(circuit, 64)]


def test_concurrent_sampler_zero_shots_skip_rng_and_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.integers_calls = 0
            self.multinomial_calls = 0

        def integers(self, *args: object, **kwargs: object) -> int:
            del args, kwargs
            self.integers_calls += 1
            raise AssertionError("zero shots must not consume sampler RNG")

        def multinomial(self, *args: object, **kwargs: object) -> np.ndarray:
            del args, kwargs
            self.multinomial_calls += 1
            raise AssertionError("zero shots must not consume sampler RNG")

    rng = RecordingRng()

    def fail_backend(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("zero shots must not reach the backend")

    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: rng)
    monkeypatch.setattr(sampler_module, "convert_circuit", fail_backend)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fail_backend)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_backend)

    concurrent = create_concurrent_vector_sampler(device="cpu", seed=123)
    assert concurrent([(object(), 0), (object(), 0)]) == [{}, {}]
    assert rng.integers_calls == 0
    assert rng.multinomial_calls == 0


def test_concurrent_sampler_forwards_base_sampler_errors() -> None:
    concurrent = create_concurrent_vector_sampler(device="cpu", seed=123)

    with pytest.raises(SamplerInputError, match="invalid sampler shots -1"):
        concurrent([(QuantumCircuit(1), -1)])


def test_concurrent_state_sampler_is_sequential_and_preserves_input_order() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    states = [
        GeneralCircuitQuantumState(1, circuit),
        QuantumStateVector(1, vector=np.array([1.0, 0.0], dtype=np.complex128)),
    ]
    concurrent = create_concurrent_vector_state_sampler(device="cpu", seed=123)
    manual = create_vector_state_sampler(device="cpu", seed=123)
    requests = [(states[0], 32), (states[1], 32)]

    assert concurrent(iter(requests)) == [manual(*request) for request in requests]
    assert concurrent([]) == []


def test_cuda_concurrent_state_sampler_is_eager_and_preserves_input_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_states: list[np.ndarray | None] = []

    class CudaProbabilitySimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert (device, precision) == ("cuda", "f32")

        def _probabilities(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> tuple[np.ndarray, float]:
            del circuit
            initial_states.append(initial_state)
            probabilities = (
                np.array([0.0, 1.0], dtype=np.float32)
                if initial_state is not None
                else np.array([1.0, 0.0], dtype=np.float32)
            )
            return probabilities, 0.0

    monkeypatch.setattr(sampling_backend_module, "Simulator", CudaProbabilitySimulator)
    vector_circuit = QuantumCircuit(1)
    vector_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1,
        vector=np.array([1.0, 0.0], dtype=np.complex128),
        circuit=vector_circuit,
    )
    circuit_state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    concurrent = create_concurrent_vector_state_sampler(device="cuda", seed=5)

    results = concurrent([(vector_state, 8), (circuit_state, 8)])

    assert type(results) is list
    assert results == [{1: 8}, {0: 8}]
    assert len(initial_states) == 2
    assert initial_states[0] is not None
    assert initial_states[1] is None
    assert concurrent([]) == []
    assert len(initial_states) == 2


def test_concurrent_state_sampler_zero_shots_skip_state_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_conversion(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("zero shots must not convert the state")

    monkeypatch.setattr(sampler_module, "_convert_state", fail_conversion)
    concurrent = create_concurrent_vector_state_sampler(device="cpu", seed=123)

    assert concurrent([(object(), 0)]) == [{}]  # type: ignore[list-item]
