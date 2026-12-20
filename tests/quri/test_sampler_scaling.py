import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.sampler as sampler_module
from qulomb import Simulator, StateVector, UnsupportedCapabilityError
from qulomb_quri.sampler import (
    create_vector_ideal_sampler,
    create_vector_ideal_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import QuantumStateVector

from tests.support.sampling import sample_distribution_tolerance


def _ghz_circuit(n_qubits: int) -> QuantumCircuit:
    circuit = QuantumCircuit(n_qubits)
    circuit.add_H_gate(0)
    for target in range(1, n_qubits):
        circuit.add_CNOT_gate(0, target)
    return circuit


def _assert_sample_distribution_matches_probability_reference(
    counts: dict[int, int],
    reference: dict[int, float],
    *,
    shots: int,
    categories: int,
) -> None:
    assert sum(counts.values()) == shots
    assert set(counts).issubset(reference)
    tolerance = sample_distribution_tolerance(shots, categories)
    for state, expected_weight in reference.items():
        observed_probability = counts.get(state, 0) / float(shots)
        expected_probability = expected_weight / float(shots)
        assert abs(observed_probability - expected_probability) <= tolerance


def test_sampler_transfer_boundaries_document_probability_and_sampling_materialization() -> None:
    _SAMPLER_TRANSFER_BOUNDARIES = sampler_module._SAMPLER_TRANSFER_BOUNDARIES

    assert _SAMPLER_TRANSFER_BOUNDARIES["probability_calculation"] == "Simulator._probabilities"
    assert _SAMPLER_TRANSFER_BOUNDARIES["sampling"] == "probability_vector_only"
    assert _SAMPLER_TRANSFER_BOUNDARIES["stochastic_validation"] == "distribution_only"


def test_samplers_do_not_materialize_full_statevector(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_to_numpy(self: StateVector) -> np.ndarray:
        raise AssertionError("sampler transfer path must not call to_numpy")

    monkeypatch.setattr(StateVector, "to_numpy", fail_to_numpy)
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    standard = create_vector_sampler(device="cpu", seed=123)(circuit, shots=64)
    ideal = create_vector_ideal_sampler(device="cpu")(circuit, shots=100)

    assert set(standard) <= {0, 1}
    assert np.isclose(ideal[0], 50.0, atol=1e-5)
    assert np.isclose(ideal[1], 50.0, atol=1e-5)


def test_samplers_use_probability_path_without_full_simulator_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_run(self: Simulator, circuit: object) -> StateVector:
        raise AssertionError("sampler transfer path must not call Simulator.run")

    monkeypatch.setattr(Simulator, "run", fail_run)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)

    standard = create_vector_sampler(device="cpu", seed=123)(circuit, 16)
    ideal = create_vector_ideal_sampler(device="cpu")(circuit, 16)

    assert standard == {1: 16}
    assert ideal == {1: 16.0}


def test_cpu_standard_sampler_dispatches_native_counts_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, int]] = []

    def fail_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, circuit, precision
        raise AssertionError("CPU native sampler must not use probability-vector host sampling")

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del circuit, precision
        calls.append((device, shots, seed))
        return np.array([shots, 0], dtype=np.uint32), 0.0, 2 * np.dtype(np.uint32).itemsize

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fake_native_sample_counts)

    counts = create_vector_sampler(device="cpu", seed=123)(QuantumCircuit(1), shots=7)

    assert counts == {0: 7}
    assert [(device, shots) for device, shots, _ in calls] == [("cpu", 7)]
    assert isinstance(calls[0][2], int)


def test_native_counts_bridge_falls_back_after_only_exact_native_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable_native(*args: object, **kwargs: object) -> tuple[np.ndarray, float, int]:
        del args, kwargs
        raise UnsupportedCapabilityError(
            "native sampler unavailable",
            capability_code=sampler_module.NATIVE_SAMPLER_UNAVAILABLE,
        )

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", unavailable_native)
    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda device, circuit, **kwargs: (np.array([1.0, 0.0]), 0.0),
    )

    sampler = create_vector_sampler(device="cpu", seed=123)

    assert sampler(QuantumCircuit(1), shots=3) == {0: 3}


def test_cpu_sampler_native_seed_is_factory_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_seed_pairs: list[tuple[int, int]] = []
    current_pair: list[int] = []

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, precision
        current_pair.append(seed)
        if len(current_pair) == 2:
            seen_seed_pairs.append((current_pair[0], current_pair[1]))
            current_pair.clear()
        return np.array([1, 0], dtype=np.uint32), 0.0, 2 * np.dtype(np.uint32).itemsize

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fake_native_sample_counts)

    first = create_vector_sampler(device="cpu", seed=123)
    second = create_vector_sampler(device="cpu", seed=123)

    first(QuantumCircuit(1), shots=1)
    second(QuantumCircuit(1), shots=1)
    first(QuantumCircuit(1), shots=1)
    second(QuantumCircuit(1), shots=1)

    assert len(seen_seed_pairs) == 2
    assert seen_seed_pairs[0][0] == seen_seed_pairs[0][1]
    assert seen_seed_pairs[1][0] == seen_seed_pairs[1][1]
    assert seen_seed_pairs[0][0] != seen_seed_pairs[1][0]


@pytest.mark.parametrize("n_qubits", [3, 8])
@pytest.mark.parametrize("shots", [128, 4096])
def test_cpu_native_sampler_distribution_matches_probability_reference(
    n_qubits: int,
    shots: int,
) -> None:
    circuit = _ghz_circuit(n_qubits)
    reference = create_vector_ideal_sampler(device="cpu")(circuit, shots=shots)
    first_sampler = create_vector_sampler(device="cpu", seed=0xC0FFEE)
    second_sampler = create_vector_sampler(device="cpu", seed=0xC0FFEE)

    first_counts = first_sampler(circuit, shots=shots)
    second_counts = second_sampler(circuit, shots=shots)

    assert first_counts == second_counts
    _assert_sample_distribution_matches_probability_reference(
        first_counts,
        reference,
        shots=shots,
        categories=1 << n_qubits,
    )


def test_cpu_counter_width_host_fallback_distribution_matches_probability_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n_qubits, shots = 8, 4096
    circuit = _ghz_circuit(n_qubits)
    reference = create_vector_ideal_sampler(device="cpu")(circuit, shots=shots)
    # Exercise the established CPU host path by crossing the native counter
    # representability boundary; retired work-budget values are irrelevant.
    monkeypatch.setattr(sampler_module, "_MAX_NATIVE_SAMPLE_SHOTS", 0)

    first_sampler = create_vector_sampler(device="cpu", seed=0xC0FFEE)
    second_sampler = create_vector_sampler(device="cpu", seed=0xC0FFEE)
    first_counts = first_sampler(circuit, shots=shots)
    second_counts = second_sampler(circuit, shots=shots)

    assert first_counts == second_counts
    _assert_sample_distribution_matches_probability_reference(
        first_counts,
        reference,
        shots=shots,
        categories=1 << n_qubits,
    )


def test_metal_standard_sampler_dispatches_native_counts_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int, int]] = []

    def fail_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, circuit, precision
        raise AssertionError("metal sampler must not use probability-vector host sampling")

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del circuit, precision
        calls.append((device, shots, seed))
        return np.array([0, shots], dtype=np.uint32), 0.002, 2 * np.dtype(np.uint32).itemsize

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fake_native_sample_counts)

    counts = create_vector_sampler(device="metal", seed=123)(QuantumCircuit(1), shots=7)

    assert counts == {1: 7}
    assert [(device, shots) for device, shots, _ in calls] == [("metal", 7)]
    assert isinstance(calls[0][2], int)


@pytest.mark.parametrize(
    ("qubit_count", "shots"),
    [
        (20, 1),
        (20, 2),
        (24, 1),
        (25, 1),
    ],
)
def test_metal_standard_sampler_ignores_retired_state_scan_work_budget(
    monkeypatch: pytest.MonkeyPatch,
    qubit_count: int,
    shots: int,
) -> None:
    native_calls: list[tuple[int, int]] = []

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        received_shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, seed, precision
        native_calls.append((qubit_count, received_shots))
        return np.array([received_shots], dtype=np.uint32), 0.0, np.dtype(np.uint32).itemsize

    def fake_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, circuit, precision
        return np.array([1.0], dtype=np.float32), 0.0

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fake_native_sample_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fake_probability_vector)
    monkeypatch.setattr(
        sampler_module,
        "_validated_sample_counts",
        lambda payload, **kwargs: payload,
    )
    monkeypatch.setattr(
        sampler_module,
        "_validated_probability_vector",
        lambda payload, **kwargs: payload,
    )

    counts = create_vector_sampler(device="metal", seed=123)(
        QuantumCircuit(qubit_count), shots=shots
    )

    assert counts == {0: shots}
    assert native_calls == [(qubit_count, shots)]


def test_metal_native_sampler_preserves_factory_seed_after_retired_work_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_seeds: list[int] = []

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, precision
        seen_seeds.append(seed)
        return np.array([0, shots], dtype=np.uint32), 0.0, 2 * np.dtype(np.uint32).itemsize

    monkeypatch.setattr(
        sampling_backend_module,
        "native_sample_counts",
        fake_native_sample_counts,
    )
    monkeypatch.setattr(
        sampler_module,
        "_validated_sample_counts",
        lambda payload, **kwargs: payload,
    )

    circuit = QuantumCircuit(24)
    first = create_vector_sampler(device="metal", seed=123)
    second = create_vector_sampler(device="metal", seed=123)

    assert first(circuit, shots=1) == second(circuit, shots=1) == {1: 1}
    assert seen_seeds[0] == seen_seeds[1]


def test_metal_standard_sampler_surfaces_native_state_size_capability_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qulomb import UnsupportedCapabilityError

    def rejecting_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, seed, precision
        raise UnsupportedCapabilityError(
            "native sampler counts are unavailable for this state size",
            capability_code="sampler_native_counts",
        )

    monkeypatch.setattr(
        sampling_backend_module, "native_sample_counts", rejecting_native_sample_counts
    )
    with pytest.raises(UnsupportedCapabilityError, match="state size"):
        create_vector_sampler(device="metal", seed=123)(QuantumCircuit(1), shots=3)


@pytest.mark.requires_metal
def test_metal_state_sampler_unavailable_fallback_uses_probability_path_without_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(
        1,
        vector=np.array([0.0, 1.0], dtype=np.complex128),
        circuit=circuit,
    )

    def unavailable_native(*args: object, **kwargs: object) -> tuple[np.ndarray, float, int]:
        del args, kwargs
        raise UnsupportedCapabilityError(
            "native sampler unavailable",
            capability_code=sampler_module.NATIVE_SAMPLER_UNAVAILABLE,
        )

    def fail_run(self: Simulator, *args: object, **kwargs: object) -> StateVector:
        del self, args, kwargs
        raise AssertionError("Metal probability fallback must not materialize a statevector")

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", unavailable_native)
    monkeypatch.setattr(Simulator, "run", fail_run)

    counts = create_vector_state_sampler(device="metal", seed=123)(state, shots=32)

    assert counts == {0: 32}


def test_metal_standard_sampler_reraises_unrelated_native_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qulomb import UnsupportedCapabilityError

    def rejecting_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, seed, precision
        raise UnsupportedCapabilityError(
            "native sampler counts are unavailable for this shot count",
            capability_code="native_sampler_counts_shot_limit",
        )

    monkeypatch.setattr(
        sampling_backend_module, "native_sample_counts", rejecting_native_sample_counts
    )
    sampler = create_vector_sampler(device="metal", seed=123)

    with pytest.raises(UnsupportedCapabilityError, match="shot count"):
        sampler(QuantumCircuit(1), shots=3)


def test_metal_sampler_native_seed_is_factory_scoped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_seed_pairs: list[tuple[int, int]] = []
    current_pair: list[int] = []

    def fake_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, precision
        current_pair.append(seed)
        if len(current_pair) == 2:
            seen_seed_pairs.append((current_pair[0], current_pair[1]))
            current_pair.clear()
        return np.array([1, 0], dtype=np.uint32), 0.0, 2 * np.dtype(np.uint32).itemsize

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fake_native_sample_counts)

    first = create_vector_sampler(device="metal", seed=123)
    second = create_vector_sampler(device="metal", seed=123)

    first(QuantumCircuit(1), shots=1)
    second(QuantumCircuit(1), shots=1)
    first(QuantumCircuit(1), shots=1)
    second(QuantumCircuit(1), shots=1)

    assert len(seen_seed_pairs) == 2
    assert seen_seed_pairs[0][0] == seen_seed_pairs[0][1]
    assert seen_seed_pairs[1][0] == seen_seed_pairs[1][1]
    assert seen_seed_pairs[0][0] != seen_seed_pairs[1][0]


def test_metal_ideal_sampler_dispatches_native_distribution_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    def fail_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, circuit, precision
        raise AssertionError("metal ideal sampler must not use probability-vector host weighting")

    def fake_native_ideal_counts(
        device: str,
        circuit: object,
        shots: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del circuit, precision
        calls.append((device, shots))
        return (
            np.array([0.0, float(shots)], dtype=np.float32),
            0.003,
            2 * np.dtype(np.float32).itemsize,
        )

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", fake_native_ideal_counts)

    counts = create_vector_ideal_sampler(device="metal")(QuantumCircuit(1), shots=11)

    assert counts == {1: 11.0}
    assert calls == [("metal", 11)]


def test_metal_ideal_sampler_preserves_weights_across_native_mass_width(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    boundary = 1 << 24
    probabilities = np.array([0, 0.25, 0, 0.75], dtype=np.float32) * np.float32(1 + 2**-20)
    original = probabilities.copy()
    probabilities.setflags(write=False)
    calls: list[str] = []

    def native_ideal_counts(
        device: str,
        circuit: object,
        shots: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del circuit
        assert (device, precision, shots) == ("metal", "f32", boundary)
        calls.append("native")
        payload = np.array([0, shots / 4, 0, 3 * shots / 4], dtype=np.float32)
        return payload, 0.0, payload.nbytes

    def probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del circuit
        assert (device, precision) == ("metal", "f32")
        calls.append("probability")
        return probabilities, 0.0

    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", native_ideal_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probability_vector)

    sample = create_vector_ideal_sampler(device="metal")
    circuit = QuantumCircuit(2)
    assert sample(circuit, shots=boundary) == {1: 4_194_304.0, 3: 12_582_912.0}
    assert sample(circuit, shots=boundary + 1) == {1: 4_194_304.25, 3: 12_582_912.75}
    assert calls == ["native", "probability"]
    np.testing.assert_array_equal(probabilities, original)


def test_metal_ideal_state_sampler_dispatches_native_distribution_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = np.array([0.5, np.sqrt(0.75), 0.0, 0.0], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    seen: list[tuple[str, int, object, np.ndarray | None]] = []

    def fail_probability_vector(*args: object, **kwargs: object) -> tuple[np.ndarray, float]:
        del args, kwargs
        raise AssertionError("representable Metal ideal calls must use the native payload")

    def fake_native_ideal_counts(
        device: str,
        native_circuit: object,
        shots: int,
        *,
        precision: object,
        initial_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, int]:
        del native_circuit
        seen.append((device, shots, precision, initial_state))
        return np.array([shots * 0.75, shots * 0.25, 0.0, 0.0], dtype=np.float32), 0.0, 16

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", fake_native_ideal_counts)

    counts = create_vector_ideal_state_sampler(device="metal")(state, shots=8)

    assert counts == {0: 6.0, 1: 2.0}
    assert len(seen) == 1
    device, shots, precision, initial_state = seen[0]
    assert device == "metal"
    assert shots == 8
    assert precision == "f32"
    assert initial_state is not None
    assert initial_state.dtype == np.complex64
    np.testing.assert_array_equal(initial_state, state.vector.astype(np.complex64))


def test_metal_ideal_state_sampler_uses_host_float_weighting_above_native_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shots = (1 << 24) + 1
    vector = np.array([0.5, np.sqrt(0.75)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=vector)
    probability_initial_states: list[np.ndarray | None] = []

    def fail_native_ideal_counts(*args: object, **kwargs: object) -> tuple[np.ndarray, float, int]:
        del args, kwargs
        raise AssertionError("oversized Metal ideal calls must use probability weighting")

    def fake_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
        initial_state: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float]:
        del circuit
        assert device == "metal"
        assert precision == "f32"
        probability_initial_states.append(initial_state)
        return np.array([0.25, 0.75], dtype=np.float32), 0.0

    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", fail_native_ideal_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fake_probability_vector)

    counts = create_vector_ideal_state_sampler(device="metal")(state, shots=shots)

    assert counts == {0: 4_194_304.25, 1: 12_582_912.75}
    assert len(probability_initial_states) == 1
    assert probability_initial_states[0] is not None
    assert probability_initial_states[0].dtype == np.complex64
    assert counts[1] != float(np.float32(np.float32(0.75) * np.float32(shots)))


@pytest.mark.requires_metal
def test_metal_oversized_ideal_state_sampler_uses_probability_path_without_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shots = (1 << 24) + 1
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(
        1,
        vector=np.array([0.0, 1.0], dtype=np.complex128),
        circuit=circuit,
    )

    def fail_run(self: Simulator, *args: object, **kwargs: object) -> StateVector:
        del self, args, kwargs
        raise AssertionError("oversized Metal ideal fallback must not materialize a statevector")

    monkeypatch.setattr(Simulator, "run", fail_run)

    counts = create_vector_ideal_state_sampler(device="metal")(state, shots=shots)

    assert counts == {0: float(shots)}


def test_native_ideal_bridge_forwards_run_scoped_initial_state(monkeypatch) -> None:
    circuit = QuantumCircuit(1)
    initial_state = np.array([0.5, np.sqrt(0.75)], dtype=np.complex64)
    calls: list[tuple[object, int, object]] = []

    class FakeSimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert device == "metal"
            assert precision == "f32"

        def _ideal_counts(
            self,
            native_circuit: object,
            shots: int,
            state: np.ndarray | None = None,
        ) -> tuple[np.ndarray, float, int]:
            calls.append((native_circuit, shots, state))
            return np.array([1.0, 3.0], dtype=np.float32), 0.0, 8

    native_circuit = sampler_module.convert_circuit(circuit)
    monkeypatch.setattr(sampling_backend_module, "Simulator", FakeSimulator)
    result = sampling_backend_module.native_ideal_counts(
        "metal",
        native_circuit,
        4,
        precision="f32",
        initial_state=initial_state,
    )

    assert result[0].tolist() == [1.0, 3.0]
    assert calls == [(native_circuit, 4, initial_state)]
