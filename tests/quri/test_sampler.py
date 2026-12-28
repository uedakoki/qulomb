import inspect
import os
from numbers import Integral

import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.sampler as sampler_module
import qulomb_quri.state as state_module
from qulomb import (
    Circuit,
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    Precision,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb_quri import (
    BackendContractError,
    CircuitConversionError,
    SamplerInputError,
    UnsupportedGateError,
    UnsupportedStateError,
    create_vector_ideal_sampler,
    create_vector_ideal_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

from tests.support.sampling import sample_distribution_tolerance


def test_sampler_callables_retain_only_rng_and_immutable_configuration() -> None:
    stochastic = create_vector_sampler(device="cpu", seed=123)
    state_stochastic = create_vector_state_sampler(device="cpu", seed=123)
    ideal = create_vector_ideal_sampler(device="cpu")
    ideal_state_sampler = create_vector_ideal_state_sampler(device="cpu")

    stochastic_state = inspect.getclosurevars(stochastic).nonlocals
    state_stochastic_state = inspect.getclosurevars(state_stochastic).nonlocals
    ideal_state = inspect.getclosurevars(ideal).nonlocals
    ideal_state_sampler_state = inspect.getclosurevars(ideal_state_sampler).nonlocals

    assert set(stochastic_state) == {"device", "precision", "rng"}
    assert stochastic_state["device"] == "cpu"
    assert stochastic_state["precision"] == "f32"
    assert isinstance(stochastic_state["rng"], np.random.Generator)
    assert set(state_stochastic_state) == {"device", "precision", "rng"}
    assert isinstance(state_stochastic_state["rng"], np.random.Generator)
    assert ideal_state == {"device": "cpu", "precision": "f32"}
    assert ideal_state_sampler_state == {"device": "cpu", "precision": "f32"}
    for sampler in (stochastic, state_stochastic, ideal, ideal_state_sampler):
        assert not any(
            isinstance(value, (Circuit, Simulator))
            for value in inspect.getclosurevars(sampler).nonlocals.values()
        )
        assert not any(hasattr(sampler, name) for name in ("close", "dispose", "__enter__"))


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vector_state_sampler_applies_attached_circuit_once_and_preserves_input(
    precision: str,
) -> None:
    vector = np.array([np.sqrt(0.75), 0.5, 0.0, 0.0], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    original_vector = state.vector.copy()
    original_gates = tuple(state.circuit.gates)
    sampler = create_vector_state_sampler(device="cpu", seed=72, precision=precision)

    counts = sampler(state, shots=4000)

    assert set(counts) == {2, 3}
    assert sum(counts.values()) == 4000
    assert counts[2] / 4000 == pytest.approx(0.75, abs=0.04)
    np.testing.assert_array_equal(state.vector, original_vector)
    assert tuple(state.circuit.gates) == original_gates

    replacement = QuantumStateVector(
        2,
        vector=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128),
    )
    assert sampler(replacement, shots=32) == {3: 32}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vector_ideal_state_sampler_weights_selected_state_after_attached_circuit(
    precision: str,
) -> None:
    vector = np.array(
        [np.sqrt(0.125), np.sqrt(0.25), np.sqrt(0.625), 0.0],
        dtype=np.complex128,
    )
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    original_vector = state.vector.copy()
    original_gates = tuple(state.circuit.gates)
    sampler = create_vector_ideal_state_sampler(device="cpu", precision=precision)

    counts = sampler(state, shots=1000)

    assert counts.keys() == {0, 1, 3}
    assert counts[0] == pytest.approx(250.0, abs=0.1)
    assert counts[1] == pytest.approx(125.0, abs=0.1)
    assert counts[3] == pytest.approx(625.0, abs=0.1)
    assert all(type(weight) is float for weight in counts.values())
    np.testing.assert_array_equal(state.vector, original_vector)
    assert tuple(state.circuit.gates) == original_gates

    replacement = QuantumStateVector(
        2,
        vector=np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128),
    )
    assert sampler(replacement, shots=32) == {3: 32.0}


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        pytest.param("cpu", "f32", id="cpu-f32"),
        pytest.param("cpu", "f64", id="cpu-f64"),
        pytest.param("metal", "f32", id="metal-f32", marks=pytest.mark.requires_metal),
        pytest.param(
            "cuda",
            "f32",
            id="cuda-f32",
            marks=pytest.mark.skipif(
                os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
                reason="requires the physical CUDA test gate",
            ),
        ),
    ],
)
def test_host_ideal_state_sampler_preserves_complex_basis_weights(
    device: str, precision: str
) -> None:
    # Born masses before X0: [0, 1/2, 1/4, 1/4]. The first
    # nonzero amplitude has both planes; the second uses only imaginary.
    vector = np.array([0, 0.5 + 0.5j, 0.5j, 0.5], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    original_vector = state.vector.copy()
    # Still only four weights. The large request selects the Metal host
    # weighting path; ideal never loops over shots or draws from an RNG.
    shots = (1 << 24) + 1 if device == "metal" else 3
    counts = create_vector_ideal_state_sampler(device=device, precision=precision)(state, shots)

    assert counts == {0: shots / 2, 2: shots / 4, 3: shots / 4}
    assert all(type(weight) is float for weight in counts.values())
    np.testing.assert_array_equal(state.vector, original_vector)


def test_cpu_host_standard_sampler_observes_imaginary_basis_without_reindexing() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=np.array([0, 0, 1j, 0]), circuit=circuit)

    counts = create_vector_state_sampler(device="cpu", precision="f64", seed=72)(state, 3)

    assert counts == {3: 3}
    assert type(counts[3]) is int


def test_vector_ideal_state_sampler_accepts_circuit_quantum_state() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    state = GeneralCircuitQuantumState(2, circuit)

    assert create_vector_ideal_state_sampler(device="cpu")(state, shots=16) == {2: 16.0}


@pytest.mark.requires_metal
def test_metal_vector_ideal_state_sampler_uses_native_weighted_counts() -> None:
    vector = np.array([np.sqrt(0.125), np.sqrt(0.25), np.sqrt(0.625), 0.0], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)

    counts = create_vector_ideal_state_sampler(device="metal")(state, shots=1000)

    assert counts[0] == pytest.approx(250.0, abs=0.1)
    assert counts[1] == pytest.approx(125.0, abs=0.1)
    assert counts[3] == pytest.approx(625.0, abs=0.1)


def test_vector_state_sampler_accepts_circuit_quantum_state() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    assert create_vector_state_sampler(device="cpu", seed=4)(state, shots=16) == {1: 16}


def test_vector_ideal_state_sampler_zero_shots_skip_state_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_conversion(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("zero shots must not convert the state")

    monkeypatch.setattr(sampler_module, "_convert_state", fail_conversion)
    sampler = create_vector_ideal_state_sampler(device="metal", precision="invalid")

    assert sampler(object(), shots=0) == {}  # type: ignore[arg-type]


def test_vector_state_sampler_zero_shots_skip_state_conversion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_conversion(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("zero shots must not convert the state")

    monkeypatch.setattr(sampler_module, "_convert_state", fail_conversion)
    sampler = create_vector_state_sampler(device="cpu", seed=4)

    assert sampler(object(), shots=0) == {}  # type: ignore[arg-type]


@pytest.mark.requires_metal
def test_metal_vector_state_sampler_samples_from_initial_state() -> None:
    vector = np.array([np.sqrt(0.75), 0.5, 0.0, 0.0], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)

    counts = create_vector_state_sampler(device="metal", seed=19)(state, shots=2000)

    assert set(counts) <= {2, 3}
    assert sum(counts.values()) == 2000
    assert counts[2] / 2000 == pytest.approx(0.75, abs=0.06)


def test_samplers_convert_once_and_pass_the_same_immutable_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = QuantumCircuit(1)
    native_circuit = CircuitBuilder(1).build()
    converted: list[object] = []
    native_dispatched: list[Circuit] = []
    probability_dispatched: list[Circuit] = []

    def convert_once(circuit: object) -> Circuit:
        converted.append(circuit)
        return native_circuit

    def native_counts(
        device: str,
        circuit: Circuit,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, seed, precision
        native_dispatched.append(circuit)
        return np.array([shots, 0], dtype=np.uint32), 0.0, 8

    def probabilities(
        device: str,
        circuit: Circuit,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, precision
        probability_dispatched.append(circuit)
        return np.array([1.0, 0.0]), 0.0

    monkeypatch.setattr(sampler_module, "convert_circuit", convert_once)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", native_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probabilities)

    assert create_vector_sampler(device="cpu", seed=123)(source, shots=4) == {0: 4}
    assert create_vector_ideal_sampler(device="cpu")(source, shots=4) == {0: 4.0}
    assert converted == [source, source]
    assert native_dispatched == [native_circuit]
    assert probability_dispatched == [native_circuit]


def _assert_ideal_counts_close(
    expected: dict[int, float],
    actual: dict[int, float],
    *,
    shots: int,
) -> None:
    """Check ideal-sampler shape and mass while allowing native f32 round-off."""
    assert actual.keys() == expected.keys()
    for counts in (expected, actual):
        assert sum(counts.values()) == pytest.approx(float(shots), rel=1e-6, abs=1e-5)
    for index, expected_count in expected.items():
        # Metal weighted counts are returned as f32; CPU uses host arithmetic.
        assert actual[index] == pytest.approx(expected_count, rel=1e-6, abs=1e-5)


def test_sampler_seed_is_reproducible() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    first_sampler = create_vector_sampler(device="cpu", seed=123)
    second_sampler = create_vector_sampler(device="cpu", seed=123)

    assert first_sampler(circuit, shots=128) == second_sampler(circuit, shots=128)
    assert first_sampler(circuit, shots=128) == second_sampler(circuit, shots=128)


def test_sampler_x_gate_is_deterministic() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)

    counts = create_vector_sampler(device="cpu", seed=0)(circuit, shots=32)

    assert counts == {1: 32}


def test_sampler_bell_state_has_expected_support_and_distribution() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)

    counts = create_vector_sampler(device="cpu", seed=7)(circuit, shots=10_000)

    assert set(counts) <= {0, 3}
    tolerance = sample_distribution_tolerance(10_000, 4)
    assert abs(counts[0] / 10_000 - 0.5) <= tolerance
    assert abs(counts[3] / 10_000 - 0.5) <= tolerance


def _run_cuda_sampler(
    factory: object,
    circuit: QuantumCircuit,
    shots: int,
    *,
    seed: int | None = None,
) -> dict[int, int] | dict[int, float]:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        pytest.skip("requires the CUDA-enabled native extension")
    sampler = (
        factory(device="cuda", seed=seed)
        if factory is create_vector_sampler
        else factory(device="cuda")
    )
    try:
        return sampler(circuit, shots)
    except DeviceUnavailableError as exc:
        pytest.skip(f"requires an available CUDA runtime: {exc}")


def test_cuda_sampler_handles_basis_and_bell_circuits() -> None:
    x_circuit = QuantumCircuit(1)
    x_circuit.add_X_gate(0)
    assert _run_cuda_sampler(create_vector_sampler, x_circuit, 32, seed=0) == {1: 32}

    bell_circuit = QuantumCircuit(2)
    bell_circuit.add_H_gate(0)
    bell_circuit.add_CNOT_gate(0, 1)
    counts = _run_cuda_sampler(create_vector_sampler, bell_circuit, 10_000, seed=7)
    assert set(counts) <= {0, 3}
    assert abs(counts[0] / 10_000 - 0.5) <= 0.03
    assert abs(counts[3] / 10_000 - 0.5) <= 0.03


def test_cuda_ideal_sampler_returns_f32_weighted_counts() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    counts = _run_cuda_sampler(create_vector_ideal_sampler, circuit, 100)

    assert set(counts) == {0, 1}
    assert counts[0] == pytest.approx(50.0, rel=1e-5, abs=1e-5)
    assert counts[1] == pytest.approx(50.0, rel=1e-5, abs=1e-5)
    assert all(
        type(value) is float and np.isfinite(value) and value >= 0.0 for value in counts.values()
    )


def test_cuda_sampler_seed_is_reproducible() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    first = _run_cuda_sampler(create_vector_sampler, circuit, 128, seed=123)
    second = _run_cuda_sampler(create_vector_sampler, circuit, 128, seed=123)

    assert first == second


@pytest.mark.requires_metal
def test_metal_public_sampler_is_reproducible_with_sparse_bell_counts() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    shots = 10_000

    first_counts = create_vector_sampler(device="metal", seed=123)(circuit, shots=shots)
    second_counts = create_vector_sampler(device="metal", seed=123)(circuit, shots=shots)

    assert first_counts == second_counts
    assert set(first_counts) == {0, 3}
    assert all(
        isinstance(state, int) and isinstance(count, int) for state, count in first_counts.items()
    )
    assert sum(first_counts.values()) == shots
    assert abs(first_counts[0] / shots - 0.5) <= 0.03
    assert abs(first_counts[3] / shots - 0.5) <= 0.03


def test_ideal_sampler_returns_probability_weighted_counts() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    counts = create_vector_ideal_sampler(device="cpu")(circuit, shots=100)

    assert set(counts) == {0, 1}
    assert np.isclose(counts[0], 50.0, atol=1e-5)
    assert np.isclose(counts[1], 50.0, atol=1e-5)


@pytest.mark.requires_metal
def test_ideal_sampler_matches_across_backends() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)

    cpu = create_vector_ideal_sampler(device="cpu")(circuit, shots=100)
    metal = create_vector_ideal_sampler(device="metal")(circuit, shots=100)

    _assert_ideal_counts_close(cpu, metal, shots=100)


def test_sampler_supports_new_rotation_gates() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, np.pi)

    counts = create_vector_sampler(device="cpu", seed=0)(circuit, shots=32)

    assert counts == {1: 32}


def test_native_counts_requires_current_compact_extension(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DenseOnlySimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _sample_counts(
            self,
            circuit: object,
            shots: int,
            seed: int,
        ) -> tuple[np.ndarray, float, int]:
            assert circuit is native_circuit
            assert shots == 5
            assert seed == 123
            return np.array([2, 0, 3], dtype=np.uint32), 0.25, 12

    native_circuit = object()
    monkeypatch.setattr(sampling_backend_module, "Simulator", DenseOnlySimulator)
    with pytest.raises(AttributeError, match="_sample_compact_counts"):
        sampling_backend_module.native_sample_counts("cpu", native_circuit, shots=5, seed=123)


def test_sampler_uses_compact_bridge_without_dense_compatibility_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CompactSimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert device == "cpu"
            assert precision == "f32"

        def _sample_compact_counts(
            self,
            circuit: object,
            shots: int,
            seed: int,
        ) -> tuple[np.ndarray, float, int]:
            del circuit, seed
            assert shots == 128
            return np.array([64, 0, 0, 0, 0, 0, 0, 64], dtype=np.uint32), 0.0, 32

    monkeypatch.setattr(sampling_backend_module, "Simulator", CompactSimulator)
    circuit = QuantumCircuit(3)

    assert create_vector_sampler(device="cpu", seed=123)(circuit, shots=128) == {0: 64, 7: 64}


@pytest.mark.parametrize(
    ("shots", "expected_message"),
    [
        (True, "invalid sampler shots True: expected non-negative integer"),
        (1.5, "invalid sampler shots 1.5: expected non-negative integer"),
        ("4", "invalid sampler shots '4': expected non-negative integer"),
        (-1, "invalid sampler shots -1: expected non-negative integer"),
    ],
)
def test_samplers_reject_invalid_shots_with_shared_public_error(
    monkeypatch: pytest.MonkeyPatch,
    shots: object,
    expected_message: str,
) -> None:
    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("invalid shots must be rejected before probability evaluation")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    circuit = QuantumCircuit(1)

    for sampler in (
        create_vector_sampler(device="cpu", seed=123),
        create_vector_ideal_sampler(device="cpu"),
        create_vector_ideal_state_sampler(device="cpu"),
    ):
        with pytest.raises(SamplerInputError, match=expected_message) as exc_info:
            sampler(circuit, shots=shots)
        assert str(exc_info.value) == expected_message


def test_samplers_reject_shots_outside_portable_usize_before_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("non-portable shots must be rejected before backend execution")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    shots = 1 << (np.dtype(np.uintp).itemsize * 8)

    for sampler in (
        create_vector_sampler(device="cpu", seed=123),
        create_vector_ideal_sampler(device="cpu"),
        create_vector_ideal_state_sampler(device="cpu"),
    ):
        with pytest.raises(SamplerInputError, match="non-negative integer up to"):
            sampler(QuantumCircuit(1), shots=shots)


@pytest.mark.parametrize(
    ("factory", "device"),
    [
        (create_vector_sampler, "cpu"),
        (create_vector_sampler, "metal"),
        (create_vector_sampler, "cuda"),
        (create_vector_ideal_sampler, "cpu"),
        (create_vector_ideal_sampler, "metal"),
        (create_vector_ideal_sampler, "cuda"),
        (create_vector_ideal_state_sampler, "cpu"),
        (create_vector_ideal_state_sampler, "metal"),
        (create_vector_ideal_state_sampler, "cuda"),
    ],
)
def test_samplers_reject_shots_above_host_i64_before_conversion(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
    device: str,
) -> None:
    monkeypatch.setattr(
        sampler_module,
        "convert_circuit",
        lambda circuit: (_ for _ in ()).throw(
            AssertionError("shot overflow must be rejected before circuit conversion")
        ),
    )
    sampler = (
        factory(device=device, seed=123)
        if factory is create_vector_sampler
        else factory(device=device)
    )

    with pytest.raises(SamplerInputError, match="non-negative integer up to"):
        sampler(QuantumCircuit(1), shots=int(np.iinfo(np.int64).max) + 1)


@pytest.mark.parametrize(
    "payload",
    [
        [0.5, 0.5],
        np.array([[0.5, 0.5]], dtype=np.float32),
        np.array([1.0], dtype=np.float32),
        np.array([0, 1], dtype=np.int64),
        np.array([np.nan, 1.0], dtype=np.float32),
        np.array([-0.1, 1.1], dtype=np.float32),
        np.array([0.2, 0.2], dtype=np.float32),
    ],
    ids=["non-array", "rank", "length", "dtype", "non-finite", "negative", "mass"],
)
def test_host_samplers_reject_invalid_probability_backend_payloads(
    monkeypatch: pytest.MonkeyPatch,
    payload: object,
) -> None:
    # CPU f64 uses the real host route; no RNG method may be needed to
    # reject a malformed backend payload.
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: object())

    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda device, circuit, **kwargs: (payload, 0.0),
    )
    for sampler in (
        create_vector_sampler(device="cpu", precision="f64", seed=123),
        create_vector_ideal_sampler(device="cpu", precision="f64"),
    ):
        with pytest.raises(BackendContractError, match="probability_vector backend"):
            sampler(QuantumCircuit(1), shots=4)


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (np.array([0.0, 4.0], dtype=np.float32), "invalid dtype"),
        (np.array([4], dtype=np.uint32), "invalid vector length"),
        (np.array([6, -1], dtype=np.int32), "negative values"),
        (np.array([0, 0], dtype=np.uint32), "do not sum"),
        (np.array([1, 1], dtype=np.uint32), "do not sum"),
        (np.array([2**32 - 1, 5], dtype=np.uint32), "do not sum"),
        (np.array([2**64 - 1, 5], dtype=np.uint64), "do not sum"),
    ],
    ids=["dtype", "length", "negative", "all-zero", "mass", "wrap-u32", "wrap-u64"],
)
def test_metal_sampler_rejects_invalid_native_count_payloads(
    monkeypatch: pytest.MonkeyPatch,
    payload: np.ndarray,
    reason: str,
) -> None:
    monkeypatch.setattr(
        sampling_backend_module,
        "native_sample_counts",
        lambda device, circuit, shots, seed, **kwargs: (payload, 0.0, payload.nbytes),
    )

    with pytest.raises(BackendContractError, match=f"sample_counts backend.*{reason}"):
        create_vector_sampler(device="metal", seed=123)(QuantumCircuit(1), shots=4)


def test_native_sampler_does_not_ignore_masked_counts() -> None:
    counts = np.ma.array([4, 123], dtype=np.uint32, mask=[False, True])
    with pytest.raises(np.ma.MaskError):
        sampling_backend_module.validated_sample_counts(
            counts, circuit=CircuitBuilder(1).build(), shots=4
        )


@pytest.mark.parametrize("dtype", [np.uint32, np.int32, np.uint64, np.int64])
def test_native_sampler_preserves_nonzero_basis_order_and_builtin_counts(
    monkeypatch: pytest.MonkeyPatch, dtype: type[np.integer]
) -> None:
    payload = np.array([3, 0, 2, 0], dtype=dtype)[::-1]
    monkeypatch.setattr(
        sampling_backend_module,
        "native_sample_counts",
        lambda device, circuit, shots, seed, **kwargs: (payload, 0.0, payload.nbytes),
    )

    counts = create_vector_sampler(device="cpu", seed=123)(QuantumCircuit(2), shots=5)

    assert list(counts.items()) == [(1, 2), (3, 3)]
    assert all(type(key) is int and type(count) is int for key, count in counts.items())


@pytest.mark.parametrize(
    "payload",
    [
        np.array([0, 4], dtype=np.uint32),
        np.array([4.0], dtype=np.float32),
        np.array([np.nan, 4.0], dtype=np.float32),
        np.array([-1.0, 5.0], dtype=np.float32),
        np.array([1.0, 1.0], dtype=np.float32),
    ],
    ids=["dtype", "length", "non-finite", "negative", "mass"],
)
def test_metal_ideal_sampler_rejects_invalid_native_weight_payloads(
    monkeypatch: pytest.MonkeyPatch,
    payload: np.ndarray,
) -> None:
    monkeypatch.setattr(
        sampling_backend_module,
        "native_ideal_counts",
        lambda device, circuit, shots, **kwargs: (payload, 0.0, payload.nbytes),
    )

    with pytest.raises(BackendContractError, match="ideal_counts backend"):
        create_vector_ideal_sampler(device="metal")(QuantumCircuit(1), shots=4)


def test_cpu_samplers_keep_public_shots_contract_above_native_counts_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.shots: list[int] = []

        def multinomial(self, shots: int, probabilities: np.ndarray) -> np.ndarray:
            np.testing.assert_array_equal(probabilities, np.array([1.0, 0.0]))
            self.shots.append(shots)
            return np.array([shots, 0], dtype=np.int64)

    monkeypatch.setattr(sampler_module, "_MAX_NATIVE_SAMPLE_SHOTS", 8)
    shots = sampler_module._MAX_NATIVE_SAMPLE_SHOTS + 1
    recording_rng = RecordingRng()
    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda device, circuit, **kwargs: (np.array([1.0, 0.0]), 0.0),
    )

    def fail_native_sample_counts(*args: object) -> tuple[np.ndarray, float, int]:
        del args
        raise AssertionError("CPU large-shot host selection must not call native counts")

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fail_native_sample_counts)
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: recording_rng)

    standard = create_vector_sampler(device="cpu", seed=123)
    ideal = create_vector_ideal_sampler(device="cpu")

    assert standard(QuantumCircuit(1), shots=shots) == {0: shots}
    assert recording_rng.shots == [shots]
    assert ideal(QuantumCircuit(1), shots=shots) == {0: float(shots)}


def test_invalid_circuit_is_rejected_before_native_seed_or_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.integers_calls = 0

        def integers(self, *args: object, **kwargs: object) -> int:
            del args, kwargs
            self.integers_calls += 1
            raise AssertionError("invalid circuit must not consume native seed")

    native_calls = 0

    def fail_native_sample_counts(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, seed
        nonlocal native_calls
        native_calls += 1
        raise AssertionError("invalid circuit must not reach native bridge")

    recording_rng = RecordingRng()
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: recording_rng)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fail_native_sample_counts)

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        create_vector_sampler(device="cpu", seed=123)(object(), shots=1)

    assert recording_rng.integers_calls == 0
    assert native_calls == 0


def test_host_sampling_uses_one_multinomial_count_vector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.calls: list[tuple[int, np.ndarray]] = []

        def multinomial(self, shots: int, probabilities: np.ndarray) -> np.ndarray:
            self.calls.append((shots, probabilities.copy()))
            return np.array([shots, 0], dtype=np.int64)

    shots = 10_000_000
    recording_rng = RecordingRng()
    monkeypatch.setattr(sampler_module, "_MAX_NATIVE_SAMPLE_SHOTS", 0)
    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda device, circuit, **kwargs: (np.array([0.75, 0.25]), 0.0),
    )
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: recording_rng)

    counts = create_vector_sampler(device="cpu", seed=123)(QuantumCircuit(1), shots=shots)

    assert len(recording_rng.calls) == 1
    assert recording_rng.calls[0][0] == shots
    np.testing.assert_array_equal(recording_rng.calls[0][1], np.array([0.75, 0.25]))
    assert sum(counts.values()) == shots


_U32_SHOTS = (1 << 32) - 1
_I64_SHOTS = (1 << 63) - 1


@pytest.mark.parametrize("device", ["metal", "cuda"])
@pytest.mark.parametrize("state_input", [False, True])
@pytest.mark.parametrize(
    "shots", [_U32_SHOTS - 1, _U32_SHOTS, _U32_SHOTS + 1, _I64_SHOTS - 1, _I64_SHOTS]
)
def test_standard_gpu_shot_limits_preserve_device_input_and_counts(
    monkeypatch: pytest.MonkeyPatch, device: str, state_input: bool, shots: int
) -> None:
    calls: list[str] = []

    class RecordingRng:
        def integers(self, *args: object, **kwargs: object) -> int:
            calls.append("native-seed")
            return 42

        def multinomial(self, n: int, probabilities: np.ndarray) -> np.ndarray:
            calls.append("host-draw")
            assert n == shots
            np.testing.assert_array_equal(probabilities, [0.75, 0.25])
            return np.array([n - 1, 1], dtype=np.int64)

    def check_request(actual_device, circuit, precision, initial_state):
        assert actual_device == device
        assert circuit.n_qubits == 1
        assert precision == "f32"
        if state_input:
            assert initial_state.dtype == np.complex64
            np.testing.assert_array_equal(initial_state, [0j, 1j])
        else:
            assert initial_state is None

    def probability_vector(actual_device, circuit, *, precision, initial_state=None):
        calls.append("probability")
        check_request(actual_device, circuit, precision, initial_state)
        return np.array([0.75, 0.25], dtype=np.float32), 0.0

    def native_counts(actual_device, circuit, n, seed, *, precision, initial_state=None):
        calls.append("native-counts")
        check_request(actual_device, circuit, precision, initial_state)
        assert n == shots and seed == 42
        return np.array([n - 1, 1], dtype=np.uint32), 0.0, 8

    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: RecordingRng())
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probability_vector)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", native_counts)
    if state_input:
        sampler = create_vector_state_sampler(device=device, seed=123)
        counts = sampler(QuantumStateVector(1, vector=np.array([0j, 1j])), shots)
    else:
        sampler = create_vector_sampler(device=device, seed=123)
        counts = sampler(QuantumCircuit(1), shots)

    assert counts == {0: shots - 1, 1: 1}
    assert all(type(key) is int and type(count) is int for key, count in counts.items())
    assert calls == (
        ["native-seed", "native-counts"]
        if device == "metal" and shots <= _U32_SHOTS
        else ["probability", "host-draw"]
    )


@pytest.mark.parametrize("device", ["metal", "cuda"])
@pytest.mark.parametrize("factory", [create_vector_sampler, create_vector_state_sampler])
def test_standard_gpu_host_limit_and_zero_precede_conversion_and_draw(
    monkeypatch: pytest.MonkeyPatch, device: str, factory
) -> None:
    def unreachable(*args, **kwargs):
        pytest.fail("a rejected or zero-shot request must not convert or execute")

    monkeypatch.setattr(sampler_module, "convert_circuit", unreachable)
    monkeypatch.setattr(sampler_module, "_convert_state", unreachable)
    monkeypatch.setattr(sampler_module, "_sample_native_circuit", unreachable)
    sampler = factory(device=device, seed=123)
    assert sampler(object(), 0) == {}
    for shots in (-1, True, _I64_SHOTS + 1):
        with pytest.raises(SamplerInputError) as caught:
            sampler(object(), shots)
        assert caught.value.error_code == "invalid_input"
        if shots == _I64_SHOTS + 1:
            assert str(_I64_SHOTS) in str(caught.value)


@pytest.mark.parametrize("device", ["metal", "cuda"])
@pytest.mark.parametrize("failure", ["capability", "resource", "readback", "shape"])
def test_wide_standard_gpu_preserves_first_probability_failure_without_retry(
    monkeypatch: pytest.MonkeyPatch, device: str, failure: str
) -> None:
    first = {
        "capability": UnsupportedCapabilityError(
            "capability refused probability",
            capability_code=sampler_module.NATIVE_SAMPLER_UNAVAILABLE,
        ),
        "resource": ExecutionError(
            "probability allocation refused",
            error_code="resource_limit_exceeded",
            requested_bytes=32,
            limit_bytes=16,
        ),
        "readback": ExecutionError("first probability readback failed"),
    }.get(failure)
    calls: list[str] = []

    class NoDraw:
        def integers(self, *args, **kwargs):
            pytest.fail("direct host path must not consume a native seed")

        def multinomial(self, *args, **kwargs):
            pytest.fail("a failed probability request must not draw")

    def probabilities(actual_device, circuit, *, precision):
        calls.append(actual_device)
        assert actual_device == device and precision == "f32"
        if first is not None:
            raise first
        return np.array([1.0], dtype=np.float32), 0.0

    def no_native(*args, **kwargs):
        pytest.fail("a failed direct request must not retry the native path")

    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: NoDraw())
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probabilities)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", no_native)
    with pytest.raises(type(first) if first is not None else BackendContractError) as caught:
        create_vector_sampler(device=device, seed=123)(QuantumCircuit(1), _U32_SHOTS + 1)
    assert calls == [device]
    if first is not None:
        assert caught.value is first
    else:
        assert "invalid vector length" in str(caught.value)


@pytest.mark.parametrize(
    ("error_code", "category"),
    [
        ("resource_limit_exceeded", "resource"),
        ("resource_allocation_failed", "resource"),
        ("backend_execution_failed", "runtime"),
    ],
)
def test_metal_sampler_does_not_fallback_on_native_execution_errors(
    monkeypatch: pytest.MonkeyPatch,
    error_code: str,
    category: str,
) -> None:
    def raise_resource_error(
        device: str,
        circuit: object,
        shots: int,
        seed: int,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float, int]:
        del device, circuit, shots, seed, precision
        raise ExecutionError(
            error_code,
            error_code=error_code,
        )

    def fail_probability_vector(
        device: str,
        circuit: object,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del device, circuit, precision
        raise AssertionError("resource failures must not trigger host fallback")

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", raise_resource_error)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)

    with pytest.raises(ExecutionError) as raised:
        create_vector_sampler(device="metal", seed=123)(QuantumCircuit(8), shots=8)

    assert raised.value.error_code == error_code
    assert raised.value.category == category


def test_zero_shots_short_circuits_before_backend_and_rng(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.multinomial_calls = 0

        def multinomial(self, *args: object, **kwargs: object) -> np.ndarray:
            self.multinomial_calls += 1
            raise AssertionError("zero shots must not consume RNG state")

    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("zero shots must not evaluate probabilities")

    recording_rng = RecordingRng()
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda seed: recording_rng)
    standard = create_vector_sampler(device="cpu", seed=123)
    metal_standard = create_vector_sampler(device="metal", seed=123)
    cuda_standard = create_vector_sampler(device="cuda", seed=123)
    ideal = create_vector_ideal_sampler(device="cpu")
    metal_ideal = create_vector_ideal_sampler(device="metal")
    cuda_ideal = create_vector_ideal_sampler(device="cuda")
    dummy_circuit = object()

    assert standard(dummy_circuit, shots=0) == {}
    assert metal_standard(dummy_circuit, shots=0) == {}
    assert cuda_standard(dummy_circuit, shots=0) == {}
    assert ideal(dummy_circuit, shots=0) == {}
    assert metal_ideal(dummy_circuit, shots=0) == {}
    assert cuda_ideal(dummy_circuit, shots=0) == {}
    assert recording_rng.multinomial_calls == 0


@pytest.mark.parametrize("factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_cuda_quri_samplers_use_private_probability_bridge_and_host_result(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
) -> None:
    calls: list[tuple[str, Circuit, object]] = []

    def probability_vector(
        device: str,
        circuit: Circuit,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        calls.append((device, circuit, precision))
        return np.array([0.25, 0.75], dtype=np.float32), 0.0

    monkeypatch.setattr(sampling_backend_module, "probability_vector", probability_vector)
    monkeypatch.setattr(
        sampling_backend_module,
        "native_sample_counts",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("CUDA must not dispatch native sample counts")
        ),
    )
    monkeypatch.setattr(
        sampling_backend_module,
        "native_ideal_counts",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("CUDA must not dispatch native ideal counts")
        ),
    )

    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    sampler = (
        factory(device="cuda", seed=123)
        if factory is create_vector_sampler
        else factory(device="cuda")
    )

    result = sampler(circuit, shots=16)

    assert calls[0][0] == "cuda"
    assert calls[0][1].n_qubits == 1
    assert calls[0][2] == "f32"
    assert sum(result.values()) == 16
    if factory is create_vector_sampler:
        assert all(type(value) is int and value >= 0 for value in result.values())
    else:
        assert all(type(value) is float and value >= 0.0 for value in result.values())


@pytest.mark.parametrize("factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_cuda_quri_samplers_preserve_input_validation_before_capability(
    factory: object,
) -> None:
    sampler = (
        factory(device="cuda", seed=123)
        if factory is create_vector_sampler
        else factory(device="cuda")
    )

    with pytest.raises(SamplerInputError):
        sampler(object(), shots=-1)
    with pytest.raises(CircuitConversionError):
        sampler(object(), shots=1)

    measurement_gate = type("MeasurementGate", (), {"name": "Measurement"})()
    measurement_circuit = type(
        "MeasurementCircuit",
        (),
        {"qubit_count": 1, "gates": (measurement_gate,)},
    )()
    with pytest.raises(UnsupportedGateError):
        sampler(measurement_circuit, shots=1)


@pytest.mark.parametrize("sampler_factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_samplers_normalize_hostile_repr_failures_to_sampler_input_error(
    monkeypatch: pytest.MonkeyPatch,
    sampler_factory: object,
) -> None:
    class HostileRepr:
        def __repr__(self) -> str:
            raise RuntimeError("repr exploded")

    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("invalid shots must be rejected before probability evaluation")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = (
        sampler_factory(device="cpu", seed=123)
        if sampler_factory is create_vector_sampler
        else sampler_factory(device="cpu")
    )

    with pytest.raises(
        SamplerInputError,
        match=r"^invalid sampler shots <unrepresentable value>: expected non-negative integer$",
    ) as exc_info:
        sampler(QuantumCircuit(1), shots=HostileRepr())

    assert (
        str(exc_info.value)
        == "invalid sampler shots <unrepresentable value>: expected non-negative integer"
    )


@pytest.mark.parametrize("sampler_factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_samplers_normalize_hostile_repr_result_format_failures_to_sampler_input_error(
    monkeypatch: pytest.MonkeyPatch,
    sampler_factory: object,
) -> None:
    class HostileSummary(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format exploded")

    class HostileReprResult:
        def __repr__(self) -> str:
            return HostileSummary("hostile_summary")

    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("invalid shots must be rejected before probability evaluation")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = (
        sampler_factory(device="cpu", seed=123)
        if sampler_factory is create_vector_sampler
        else sampler_factory(device="cpu")
    )

    with pytest.raises(
        SamplerInputError,
        match=r"^invalid sampler shots hostile_summary: expected non-negative integer$",
    ) as exc_info:
        sampler(QuantumCircuit(1), shots=HostileReprResult())

    assert (
        str(exc_info.value)
        == "invalid sampler shots hostile_summary: expected non-negative integer"
    )


@pytest.mark.parametrize("sampler_factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_samplers_normalize_hostile_instance_checks_to_sampler_input_error(
    monkeypatch: pytest.MonkeyPatch,
    sampler_factory: object,
) -> None:
    class HostileClassAccess:
        @property
        def __class__(self) -> type:
            raise RuntimeError("__class__ exploded")

        def __repr__(self) -> str:
            return "hostile_class_access"

    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("invalid shots must be rejected before probability evaluation")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = (
        sampler_factory(device="cpu", seed=123)
        if sampler_factory is create_vector_sampler
        else sampler_factory(device="cpu")
    )

    with pytest.raises(
        SamplerInputError,
        match=r"^invalid sampler shots hostile_class_access: expected non-negative integer$",
    ) as exc_info:
        sampler(QuantumCircuit(1), shots=HostileClassAccess())

    assert (
        str(exc_info.value)
        == "invalid sampler shots hostile_class_access: expected non-negative integer"
    )


@pytest.mark.parametrize("sampler_factory", [create_vector_sampler, create_vector_ideal_sampler])
def test_samplers_normalize_virtual_integral_int_failures_to_sampler_input_error(
    monkeypatch: pytest.MonkeyPatch,
    sampler_factory: object,
) -> None:
    class ExplodingVirtualIntegral:
        def __int__(self) -> int:
            raise RuntimeError("int exploded")

        def __repr__(self) -> str:
            return "exploding_virtual_integral"

    Integral.register(ExplodingVirtualIntegral)

    def fail_probability_vector(device: str, circuit: object) -> tuple[np.ndarray, float]:
        raise AssertionError("invalid shots must be rejected before probability evaluation")

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = (
        sampler_factory(device="cpu", seed=123)
        if sampler_factory is create_vector_sampler
        else sampler_factory(device="cpu")
    )

    with pytest.raises(
        SamplerInputError,
        match=r"^invalid sampler shots exploding_virtual_integral: expected non-negative integer$",
    ) as exc_info:
        sampler(QuantumCircuit(1), shots=ExplodingVirtualIntegral())

    assert (
        str(exc_info.value)
        == "invalid sampler shots exploding_virtual_integral: expected non-negative integer"
    )


@pytest.mark.parametrize("shots", [32, np.int64(32), np.uint32(32)])
def test_sampler_accepts_positive_integer_scalar_shots(shots: object) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)

    counts = create_vector_sampler(device="cpu", seed=0)(circuit, shots=shots)

    assert counts == {1: 32}


@pytest.mark.parametrize("shots", [100, np.int64(100), np.uint32(100)])
def test_ideal_sampler_accepts_positive_integer_scalar_shots(shots: object) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)

    counts = create_vector_ideal_sampler(device="cpu")(circuit, shots=shots)

    assert set(counts) == {0, 1}
    assert np.isclose(counts[0], 50.0, atol=1e-5)
    assert np.isclose(counts[1], 50.0, atol=1e-5)


def test_cpu_f64_standard_sampler_uses_probability_vector_host_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    precision_calls: list[object] = []

    def fail_native_sample_counts(*args: object, **kwargs: object) -> tuple[np.ndarray, float, int]:
        del args, kwargs
        raise AssertionError("CPU f64 must not use the f32 compact native-counts bridge")

    def probability_vector(
        device: str,
        circuit: Circuit,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del circuit
        assert device == "cpu"
        precision_calls.append(precision)
        return np.array([1.0, 0.0], dtype=np.float64), 0.0

    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", fail_native_sample_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probability_vector)

    counts = create_vector_sampler(device="cpu", seed=123, precision=Precision.F64)(
        QuantumCircuit(1), shots=8
    )

    assert counts == {0: 8}
    assert precision_calls == [Precision.F64]

    class F64String(str):
        pass

    subclass_precision = F64String("f64")
    counts = create_vector_sampler(device="cpu", seed=123, precision=subclass_precision)(
        QuantumCircuit(1), shots=8
    )

    assert counts == {0: 8}
    assert precision_calls == [Precision.F64, subclass_precision]
    assert type(precision_calls[1]) is F64String


def test_cpu_f64_ideal_sampler_uses_probability_vector_host_weighting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    precision_calls: list[object] = []

    def fail_native_ideal_counts(*args: object, **kwargs: object) -> tuple[np.ndarray, float, int]:
        del args, kwargs
        raise AssertionError("CPU ideal sampler must not use native weighted counts")

    def probability_vector(
        device: str,
        circuit: Circuit,
        *,
        precision: object,
    ) -> tuple[np.ndarray, float]:
        del circuit
        assert device == "cpu"
        precision_calls.append(precision)
        return np.array([0.25, 0.75], dtype=np.float64), 0.0

    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", fail_native_ideal_counts)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", probability_vector)

    counts = create_vector_ideal_sampler(device="cpu", precision="f64")(QuantumCircuit(1), shots=8)

    assert counts == {0: 2.0, 1: 6.0}
    assert all(type(value) is float for value in counts.values())
    assert precision_calls == ["f64"]


@pytest.mark.parametrize(
    ("factory", "device", "precision"),
    [
        (create_vector_sampler, "metal", "f64"),
        (create_vector_sampler, "cuda", "f64"),
        (create_vector_sampler, "cpu", "invalid"),
        (create_vector_ideal_sampler, "metal", Precision.F64),
        (create_vector_ideal_sampler, "cuda", Precision.F64),
        (create_vector_ideal_sampler, "cpu", "invalid"),
        (create_vector_state_sampler, "cuda", Precision.F64),
        (create_vector_ideal_state_sampler, "metal", Precision.F64),
        (create_vector_ideal_state_sampler, "cuda", Precision.F64),
        (create_vector_ideal_state_sampler, "cpu", "invalid"),
    ],
)
def test_sampler_precision_errors_are_lazy_and_typed(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
    device: str,
    precision: object,
) -> None:
    constructor_calls: list[dict[str, object]] = []

    class FailingSimulator:
        def __init__(self, **kwargs: object) -> None:
            constructor_calls.append(kwargs)
            raise UnsupportedCapabilityError(
                "unsupported sampler precision",
                error_code="unsupported_capability",
                category="unsupported",
            )

    monkeypatch.setattr(sampling_backend_module, "Simulator", FailingSimulator)
    sampler = (
        factory(device=device, seed=123, precision=precision)
        if factory is create_vector_sampler
        else factory(device=device, precision=precision)
    )
    assert constructor_calls == []

    sampler_input = (
        GeneralCircuitQuantumState(1, QuantumCircuit(1))
        if factory in (create_vector_state_sampler, create_vector_ideal_state_sampler)
        else QuantumCircuit(1)
    )
    with pytest.raises(UnsupportedCapabilityError) as raised:
        sampler(sampler_input, shots=1)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"
    assert constructor_calls == [{"device": device, "precision": precision}]


@pytest.mark.parametrize(
    "factory",
    [
        create_vector_sampler,
        create_vector_ideal_sampler,
        create_vector_state_sampler,
        create_vector_ideal_state_sampler,
    ],
)
def test_sampler_zero_shots_skip_precision_validation(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
) -> None:
    def fail_conversion(circuit: object) -> Circuit:
        del circuit
        raise AssertionError("zero shots must return before circuit conversion")

    def fail_simulator(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("zero shots must return before backend construction")

    monkeypatch.setattr(sampler_module, "convert_circuit", fail_conversion)
    monkeypatch.setattr(sampling_backend_module, "Simulator", fail_simulator)
    sampler = (
        factory(device="metal", seed=123, precision="invalid")
        if factory is create_vector_sampler
        else factory(device="metal", precision="invalid")
    )

    assert sampler(object(), shots=0) == {}


@pytest.mark.parametrize(
    "factory", [create_vector_state_sampler, create_vector_ideal_state_sampler]
)
@pytest.mark.parametrize("state_kind", ["circuit", "vector"])
def test_cuda_state_samplers_use_cuda_probability_bridge_and_host_results(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
    state_kind: str,
) -> None:
    probability_calls: list[tuple[Circuit, np.ndarray | None]] = []

    class CudaProbabilitySimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert device == "cuda"
            assert precision == "f32"

        def _probabilities(
            self,
            circuit: Circuit,
            initial_state: np.ndarray | None = None,
        ) -> tuple[np.ndarray, float]:
            probability_calls.append((circuit, initial_state))
            if initial_state is None:
                probabilities = np.array([0.0, 1.0], dtype=np.float32)
            elif np.array_equal(initial_state, [0.0, 1.0]):
                probabilities = np.array([1.0, 0.0], dtype=np.float32)
            else:
                probabilities = np.array([0.25, 0.75], dtype=np.float32)
            return probabilities, 0.0

    def unexpected_native_counts(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("CUDA state sampling must use the probability-vector bridge")

    monkeypatch.setattr(sampling_backend_module, "Simulator", CudaProbabilitySimulator)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", unexpected_native_counts)
    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", unexpected_native_counts)

    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    vector = np.array([np.sqrt(0.75), 0.5], dtype=np.complex128)
    state = (
        QuantumStateVector(1, vector=vector, circuit=circuit)
        if state_kind == "vector"
        else GeneralCircuitQuantumState(1, circuit)
    )
    original_vector = state.vector.copy() if isinstance(state, QuantumStateVector) else None
    original_gates = tuple(state.circuit.gates)
    shots = 4000

    if factory is create_vector_state_sampler:
        sampler = factory(device="cuda", seed=19)
        result = sampler(state, shots=shots)
        replay = factory(device="cuda", seed=19)(state, shots=shots)
        assert result == replay
        assert sum(result.values()) == shots
        assert all(type(count) is int for count in result.values())
        expected_one_probability = 1.0 if state_kind == "circuit" else 0.75
        assert result.get(1, 0) / shots == pytest.approx(expected_one_probability, abs=0.04)
        if state_kind == "vector":
            replacement = QuantumStateVector(1, vector=np.array([0.0, 1.0], dtype=np.complex128))
            assert sampler(replacement, shots=shots) == {0: shots}
        assert len(probability_calls) == (3 if state_kind == "vector" else 2)
    else:
        sampler = factory(device="cuda")
        result = sampler(state, shots=shots)
        assert result == (
            {1: float(shots)} if state_kind == "circuit" else {0: 0.25 * shots, 1: 0.75 * shots}
        )
        assert all(type(weight) is float for weight in result.values())
        if state_kind == "vector":
            replacement = QuantumStateVector(1, vector=np.array([0.0, 1.0], dtype=np.complex128))
            assert sampler(replacement, shots=shots) == {0: float(shots)}
        assert len(probability_calls) == (2 if state_kind == "vector" else 1)

    assert all(native_circuit.n_qubits == 1 for native_circuit, _ in probability_calls)
    if state_kind == "vector":
        for _, initial_state in probability_calls:
            assert initial_state is not None
            assert initial_state.dtype == np.complex64
            assert not np.shares_memory(initial_state, vector)
        np.testing.assert_array_equal(state.vector, original_vector)
    else:
        assert all(initial_state is None for _, initial_state in probability_calls)
    assert tuple(state.circuit.gates) == original_gates


@pytest.mark.parametrize(
    "factory", [create_vector_state_sampler, create_vector_ideal_state_sampler]
)
def test_cuda_state_sampler_preserves_validation_and_structured_runtime_errors(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
) -> None:
    constructor_calls: list[str] = []
    original_convert_circuit = state_module.convert_circuit

    class UnexpectedSimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            constructor_calls.append(device)
            raise AssertionError("invalid QURI state must be rejected before backend setup")

    monkeypatch.setattr(sampling_backend_module, "Simulator", UnexpectedSimulator)
    sampler = (
        factory(device="cuda", seed=4)
        if factory is create_vector_state_sampler
        else factory(device="cuda")
    )
    with pytest.raises(SamplerInputError):
        sampler(object(), shots=-1)
    with pytest.raises(UnsupportedStateError):
        sampler(object(), shots=1)

    invalid_state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    def fail_state_circuit_conversion(circuit: object) -> Circuit:
        del circuit
        raise UnsupportedGateError("unsupported test gate")

    monkeypatch.setattr(state_module, "convert_circuit", fail_state_circuit_conversion)
    with pytest.raises(UnsupportedGateError):
        sampler(invalid_state, shots=1)
    assert constructor_calls == []
    monkeypatch.setattr(state_module, "convert_circuit", original_convert_circuit)

    runtime_error = DeviceUnavailableError(
        "CUDA device is unavailable", error_code="device_unavailable", category="device"
    )

    class UnavailableSimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert (device, precision) == ("cuda", "f32")
            constructor_calls.append(device)
            raise runtime_error

    monkeypatch.setattr(sampling_backend_module, "Simulator", UnavailableSimulator)
    valid_state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with pytest.raises(DeviceUnavailableError) as raised:
        sampler(valid_state, shots=1)
    assert raised.value is runtime_error
    assert constructor_calls == ["cuda"]


@pytest.mark.parametrize(
    "factory", [create_vector_state_sampler, create_vector_ideal_state_sampler]
)
def test_cuda_state_sampler_zero_and_oversized_shots_skip_state_work(
    monkeypatch: pytest.MonkeyPatch,
    factory: object,
) -> None:
    class RecordingRng:
        def __init__(self) -> None:
            self.multinomial_calls = 0

        def multinomial(self, *args: object, **kwargs: object) -> np.ndarray:
            del args, kwargs
            self.multinomial_calls += 1
            raise AssertionError("zero shots must not consume the host RNG")

    rng = RecordingRng()

    def unexpected_work(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("shots validation must precede conversion and backend work")

    monkeypatch.setattr(np.random, "default_rng", lambda seed: rng)
    monkeypatch.setattr(sampler_module, "_convert_state", unexpected_work)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", unexpected_work)
    monkeypatch.setattr(sampling_backend_module, "native_sample_counts", unexpected_work)
    monkeypatch.setattr(sampling_backend_module, "native_ideal_counts", unexpected_work)
    sampler = (
        factory(device="cuda", seed=4)
        if factory is create_vector_state_sampler
        else factory(device="cuda")
    )

    assert sampler(object(), shots=0) == {}
    with pytest.raises(SamplerInputError):
        sampler(object(), shots=int(np.iinfo(np.int64).max) + 1)
    assert rng.multinomial_calls == 0


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(create_vector_state_sampler, id="stochastic"),
        pytest.param(create_vector_ideal_state_sampler, id="ideal"),
    ],
)
@pytest.mark.parametrize("state_kind", ["circuit", "vector"], ids=["circuit", "vector"])
def test_cuda_state_sampler_uses_real_backend_when_available(
    factory: object,
    state_kind: str,
) -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        pytest.skip("requires the CUDA-enabled native extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")

    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = (
        QuantumStateVector(
            1,
            vector=np.array([np.sqrt(0.75), 0.5], dtype=np.complex128),
            circuit=circuit,
        )
        if state_kind == "vector"
        else GeneralCircuitQuantumState(1, circuit)
    )
    shots = 4000
    if factory is create_vector_state_sampler:
        counts = factory(device="cuda", seed=19)(state, shots=shots)
        assert sum(counts.values()) == shots
        assert all(type(count) is int for count in counts.values())
        if state_kind == "circuit":
            assert counts == {1: shots}
        else:
            assert set(counts) == {0, 1}
            assert counts[1] / shots == pytest.approx(0.75, abs=0.06)
    else:
        weighted_counts = factory(device="cuda")(state, shots=shots)
        expected = (
            {1: float(shots)} if state_kind == "circuit" else {0: 0.25 * shots, 1: 0.75 * shots}
        )
        assert weighted_counts.keys() == expected.keys()
        np.testing.assert_allclose(
            list(weighted_counts.values()),
            list(expected.values()),
            rtol=1e-5,
            atol=1e-4,
        )
        assert all(type(weight) is float for weight in weighted_counts.values())
