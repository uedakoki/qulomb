"""Public QURI regression coverage for density-matrix factories."""

from __future__ import annotations

import os

import numpy as np
import pytest
import qulomb_quri._density_noise as density_noise_module
import qulomb_quri.density as density_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Precision,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb_quri import (
    SamplerInputError,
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
    BitPhaseFlipNoise,
    DepolarizingNoise,
    DepthIntervalNoise,
    GateIntervalNoise,
    GateNoiseInstruction,
    GeneralDepolarizingNoise,
    KrausNoise,
    MeasurementNoise,
    PauliNoise,
    PhaseAmplitudeDampingNoise,
    PhaseDampingNoise,
    PhaseFlipNoise,
    ProbabilisticNoise,
    ResetNoise,
    ThermalRelaxationNoise,
)
from quri_parts.circuit.noise.noise_model import NoiseModel
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

_I = np.eye(2, dtype=np.complex128)
_X = np.array([[0, 1], [1, 0]], dtype=np.complex128)
_Y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
_Z = np.diag([1, -1]).astype(np.complex128)
_PAULI = (_I, _X, _Y, _Z)
_H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)


_NOISE_CASES: list[tuple[str, GateNoiseInstruction]] = [
    ("bit flip", BitFlipNoise(0.21)),
    ("phase flip", PhaseFlipNoise(0.17)),
    ("bit phase flip", BitPhaseFlipNoise(0.23)),
    ("depolarizing", DepolarizingNoise(0.19)),
    ("Pauli", PauliNoise([[1], [3]], [0.18, 0.27])),
    ("general depolarizing", GeneralDepolarizingNoise(0.29, 1)),
    (
        "probabilistic",
        ProbabilisticNoise([np.real(_X).tolist(), np.real(_Z).tolist()], [0.22, 0.31]),
    ),
    (
        "Kraus",
        KrausNoise(
            [
                [[1, 0], [0, np.sqrt(0.72)]],
                [[0, np.sqrt(0.28)], [0, 0]],
            ]
        ),
    ),
    ("reset", ResetNoise(0.18, 0.27)),
    ("phase damping", PhaseDampingNoise(0.31)),
    ("amplitude damping", AmplitudeDampingNoise(0.37, 0.22)),
    ("phase amplitude damping", PhaseAmplitudeDampingNoise(0.13, 0.29, 0.24)),
    ("thermal relaxation", ThermalRelaxationNoise(1.7, 2.9, 0.4, 0.23)),
]


def _noise_kraus(noise: GateNoiseInstruction) -> tuple[np.ndarray, ...]:
    """Build a small NumPy reference channel from QURI's public payload."""
    name = noise.name
    params = noise.params
    if name == "BitFlipNoise":
        p = params[0]
        return np.sqrt(1 - p) * _I, np.sqrt(p) * _X
    if name == "PhaseFlipNoise":
        p = params[0]
        return np.sqrt(1 - p) * _I, np.sqrt(p) * _Z
    if name == "BitPhaseFlipNoise":
        # QURI maps this channel to independent X and Z flips.
        p = params[0]
        return (
            np.sqrt((1 - p) ** 2) * _I,
            np.sqrt(p * (1 - p)) * _X,
            np.sqrt(p * (1 - p)) * _Z,
            np.sqrt(p**2) * _Y,
        )
    if name == "DepolarizingNoise":
        p = params[0]
        return (np.sqrt(1 - p) * _I, *tuple(np.sqrt(p / 3) * item for item in _PAULI[1:]))
    if name in {"PauliNoise", "GeneralDepolarizingNoise"}:
        operators = tuple(
            np.sqrt(probability) * _PAULI[term[0]]
            for term, probability in zip(noise.pauli_list, noise.prob_list, strict=True)
        )
        remainder = 1 - sum(noise.prob_list)
        return operators + ((np.sqrt(remainder) * _I,) if remainder > 0 else ())
    if name == "ProbabilisticNoise":
        return tuple(
            np.sqrt(probability) * np.asarray(matrix, dtype=np.complex128)
            for matrix, probability in zip(noise.gate_matrices, noise.prob_list, strict=True)
        )
    return tuple(np.asarray(operator, dtype=np.complex128) for operator in noise.kraus_operators)


def _apply_channel(rho: np.ndarray, noise: GateNoiseInstruction) -> np.ndarray:
    return sum(
        (operator @ rho @ operator.conj().T for operator in _noise_kraus(noise)),
        start=np.zeros_like(rho),
    )


def _expected_pauli(rho: np.ndarray, pauli: np.ndarray) -> complex:
    return complex(np.trace(pauli @ rho))


def _require_cuda_density_runtime() -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail("CUDA density host evidence requires the CUDA-enabled extension")
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail(f"CUDA density host evidence requires an available device: {exc}")
        pytest.skip(f"requires an available CUDA device: {exc}")


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(("channel", "noise"), _NOISE_CASES, ids=[case[0] for case in _NOISE_CASES])
def test_density_estimator_matches_numpy_kraus_reference_for_quri_channels(
    precision: str,
    channel: str,
    noise: GateNoiseInstruction,
) -> None:
    del channel
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    rho = _H @ np.diag([1.0, 0.0]) @ _H.conj().T
    expected_rho = _apply_channel(rho, noise)
    estimator = create_density_matrix_estimator(
        NoiseModel([noise]), device="cpu", precision=precision
    )
    tolerance = 1e-5 if precision == "f32" else 1e-10

    for pauli_name, pauli in (("X0", _X), ("Y0", _Y), ("Z0", _Z)):
        estimate = estimator(pauli_label(pauli_name), state)
        assert estimate.value == pytest.approx(
            _expected_pauli(expected_rho, pauli), abs=tolerance, rel=tolerance
        )
        assert estimate.error == 0.0

    probabilities = create_density_matrix_ideal_sampler(
        NoiseModel([noise]), device="cpu", precision=precision
    )(circuit, shots=100)
    expected_probabilities = {
        index: float(expected_rho[index, index].real * 100)
        for index in range(2)
        if expected_rho[index, index].real > 0
    }
    assert probabilities == pytest.approx(expected_probabilities, abs=tolerance, rel=tolerance)


def test_density_estimator_handles_identity_and_empty_operators() -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    estimator = create_density_matrix_estimator(NoiseModel(), device="cpu", precision="f64")

    identity_estimate = estimator(PAULI_IDENTITY, state)
    empty_estimate = estimator(Operator(), state)

    assert identity_estimate.value == pytest.approx(1.0)
    assert identity_estimate.error == 0.0
    assert empty_estimate.value == pytest.approx(0.0)
    assert empty_estimate.error == 0.0


def test_depth_interval_applies_before_gate_at_the_configured_depth() -> None:
    vector = np.array([0.0, 1.0], dtype=np.complex128)
    original = vector.copy()
    circuit = QuantumCircuit(1)
    for _ in range(3):
        circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=vector, circuit=circuit)
    noise = AmplitudeDampingNoise(0.6, 0.4)
    model = NoiseModel([DepthIntervalNoise([noise], 2)])

    estimate = create_density_matrix_estimator(model, device="cpu", precision="f64")(
        pauli_label("Z0"), state
    )

    # Two X gates leave |1>; damping runs before gate three, and the final X leaves
    # 0.36 in |1>. The depth-three terminal flush has no interval-two event.
    assert estimate.value == pytest.approx(0.28, abs=1e-10)
    np.testing.assert_array_equal(vector, original)


def test_density_estimator_preserves_direct_then_gate_interval_noise_order() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    direct = AmplitudeDampingNoise(0.6, 0.4, target_gates=["X"])
    interval = GateIntervalNoise([ResetNoise(0.2, 0.3)], 1)
    model = NoiseModel([direct, interval])

    estimate = create_density_matrix_estimator(model, device="cpu", precision="f64")(
        pauli_label("Z0"), GeneralCircuitQuantumState(1, circuit)
    )

    # Direct damping maps |1> to 0.64 excited population; reset then maps it to 0.62.
    assert estimate.value == pytest.approx(-0.24, abs=1e-10)


def test_density_ideal_sampler_preserves_pauli_qubit_order_on_reversed_cnot_operands() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_CNOT_gate(1, 0)
    noise = PauliNoise([[1, 3]], [1.0], qubit_indices=[0, 1], target_gates=["CNOT"])

    probabilities = create_density_matrix_ideal_sampler(
        NoiseModel([noise]), device="cpu", precision="f64"
    )(circuit, shots=8)

    # QURI's Pauli mapping uses the configured (0, 1) order, so X0 yields state 1.
    assert probabilities == {1: pytest.approx(8.0)}


def test_density_circuit_samplers_return_seeded_counts_and_probability_weights() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    model = NoiseModel([BitFlipNoise(0.2)])
    first = create_density_matrix_sampler(model, device="cpu", seed=123, precision="f64")
    second = create_density_matrix_sampler(model, device="cpu", seed=123, precision="f64")

    counts = first(circuit, shots=256)
    assert counts == second(circuit, shots=256)
    assert all(isinstance(count, int) for count in counts.values())
    assert sum(counts.values()) == 256

    weights = create_density_matrix_ideal_sampler(model, device="cpu", precision="f64")(
        circuit, shots=100
    )
    assert weights == {0: pytest.approx(50.0), 1: pytest.approx(50.0)}


def test_density_measurement_noise_records_locked_quri_selected_target_behavior() -> None:
    circuit = QuantumCircuit(2)
    model = NoiseModel([MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=[0])])
    sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision="f64")

    observed = sampler(circuit, shots=8)
    intended_if_quri_preserved_targets = {1: 8.0}

    # QURI Parts 0.25.1 drops MeasurementNoise.qubit_indices in its terminal resolver,
    # so the selected bit flip reaches both qubits and produces state 3. This assertion
    # intentionally captures that documented upstream limitation; it must change when
    # the locked QURI behavior is fixed or the adapter can recover the original targets.
    assert observed == {3: pytest.approx(8.0)}
    assert observed != intended_if_quri_preserved_targets


def test_density_state_samplers_match_qsv_probabilities_and_keep_seeded_counts() -> None:
    vector = np.array([np.sqrt(0.75), 1j * 0.5], dtype=np.complex128)
    original = vector.copy()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=vector, circuit=circuit)
    model = NoiseModel()

    ideal = create_density_matrix_ideal_state_sampler(model, device="cpu", precision="f64")
    probabilities = ideal(state, shots=64)
    assert probabilities == {0: pytest.approx(16.0), 1: pytest.approx(48.0)}

    first = create_density_matrix_state_sampler(model, device="cpu", seed=123, precision="f64")
    second = create_density_matrix_state_sampler(model, device="cpu", seed=123, precision="f64")
    first_counts = first(state, shots=256)
    assert first_counts == second(state, shots=256)
    assert all(isinstance(count, int) for count in first_counts.values())
    assert sum(first_counts.values()) == 256
    np.testing.assert_array_equal(vector, original)


def test_density_samplers_validate_shots_and_short_circuit_zero_without_conversion() -> None:
    model = NoiseModel()
    for device in ("cpu", "cuda"):
        samplers = (
            create_density_matrix_sampler(model, device=device, seed=3),
            create_density_matrix_ideal_sampler(model, device=device),
            create_density_matrix_state_sampler(model, device=device, seed=3),
            create_density_matrix_ideal_state_sampler(model, device=device),
        )
        for sampler in samplers:
            assert sampler(object(), shots=0) == {}
            for invalid_shots in (True, -1, 1.5):
                with pytest.raises(SamplerInputError):
                    sampler(object(), shots=invalid_shots)


def test_density_sampler_preserves_resource_limit_error_metadata() -> None:
    circuit = QuantumCircuit(1)
    sampler = create_density_matrix_ideal_sampler(NoiseModel(), device="cpu", max_memory_bytes=1)

    with pytest.raises(ExecutionError) as raised:
        sampler(circuit, shots=1)

    assert raised.value.error_code == "resource_limit_exceeded"
    assert raised.value.category == "resource"
    assert raised.value.requested_bytes is not None
    assert raised.value.requested_bytes > 1
    assert raised.value.limit_bytes == 1


def test_density_cuda_capability_and_resource_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qulomb._native import cuda_feature_enabled

    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    noise = NoiseModel([BitFlipNoise(0.2)])
    if not cuda_feature_enabled():
        sampler = create_density_matrix_ideal_sampler(
            noise,
            device="cuda",
            max_memory_bytes=1,
        )
        with pytest.raises(UnsupportedCapabilityError) as unsupported:
            sampler(circuit, shots=1)
        assert unsupported.value.error_code == "unsupported_capability"
        return

    unsupported_precision = create_density_matrix_ideal_sampler(
        noise,
        device="cuda",
        precision="f64",
        max_memory_bytes=1,
    )
    with pytest.raises(UnsupportedCapabilityError) as unsupported:
        unsupported_precision(circuit, shots=1)
    assert unsupported.value.error_code == "unsupported_capability"

    too_small = create_density_matrix_ideal_sampler(
        noise,
        device="cuda",
        precision="f32",
        max_memory_bytes=1,
    )
    with pytest.raises(ExecutionError) as resource:
        too_small(circuit, shots=1)
    assert resource.value.error_code == "resource_limit_exceeded"
    assert resource.value.category == "resource"

    monkeypatch.setenv("QULOMB_FORCE_CUDA_UNAVAILABLE", "1")
    unavailable = create_density_matrix_ideal_sampler(
        noise,
        device="cuda",
        precision="f32",
    )
    with pytest.raises(DeviceUnavailableError) as runtime:
        unavailable(circuit, shots=1)
    assert runtime.value.error_code == "device_unavailable"
    assert runtime.value.category == "device"


def test_qsv_f32_state_copy_waits_for_total_memory_preflight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vector = np.array([np.sqrt(0.75), 0.5j], dtype=np.complex128)
    state = QuantumStateVector(1, vector=vector, circuit=QuantumCircuit(1))
    source = state.vector
    original_array = density_module.np.array
    state_copies: list[np.ndarray] = []

    def record_state_copy(value: object, *args: object, **kwargs: object) -> np.ndarray:
        if value is source and kwargs.get("dtype") == np.dtype(np.complex64):
            state_copies.append(value)
        return original_array(value, *args, **kwargs)

    monkeypatch.setattr(density_module.np, "array", record_state_copy)
    sampler = create_density_matrix_state_sampler(
        NoiseModel(), device="cpu", precision="f32", max_memory_bytes=1
    )
    estimator = create_density_matrix_estimator(
        NoiseModel(), device="cpu", precision="f32", max_memory_bytes=1
    )

    for call in (
        lambda: sampler(state, shots=1),
        lambda: estimator(pauli_label("Z0"), state),
    ):
        with pytest.raises(ExecutionError) as raised:
            call()
        assert raised.value.error_code == "resource_limit_exceeded"
        assert raised.value.category == "resource"

    assert state_copies == []


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_invalid_quri_kraus_payload_precedes_density_memory_limit(device: str) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    non_trace_preserving = KrausNoise([np.eye(2).tolist(), np.eye(2).tolist()])
    sampler = create_density_matrix_ideal_sampler(
        NoiseModel([non_trace_preserving]),
        device=device,
        precision="f64",
        max_memory_bytes=1,
    )

    with pytest.raises(InvalidCircuitError) as raised:
        sampler(circuit, shots=1)

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize("phase", (1.0, 1j))
def test_kraus_completeness_preserves_small_terms_between_cancelling_products(phase) -> None:
    small = 1e-10 - 1e-18
    large_amplitude = np.sqrt((1.0 - small) / 2.0)
    small_amplitude = np.sqrt(small)
    payload = [
        [[large_amplitude, phase * large_amplitude], [0, 0]],
        [[small_amplitude, phase * small_amplitude], [0, 0]],
        [[large_amplitude, -phase * large_amplitude], [0, 0]],
    ]
    # Naive accumulation rounds this accepted off-diagonal residual above the
    # f64 tolerance; completeness must retain the small middle contribution.
    assert abs(sum(operator[0][0] * operator[0][1] for operator in payload)) > 1e-10
    density_noise_module._validate_kraus_noise(
        KrausNoise([np.eye(2).tolist()]),
        payload,
        2,
        Precision.F64,
    )


@pytest.mark.parametrize(
    ("channel", "noise"),
    _NOISE_CASES,
    ids=[case[0] for case in _NOISE_CASES],
)
def test_cuda_density_estimator_matches_cpu_for_quri_channels(
    channel: str,
    noise: GateNoiseInstruction,
) -> None:
    del channel
    _require_cuda_density_runtime()
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0"), 0.3)
    operator.add_term(pauli_label("Y0"), -0.2)
    operator.add_term(pauli_label("Z0"), 0.7)
    operator.add_term(PAULI_IDENTITY, 0.1)

    expected = create_density_matrix_estimator(NoiseModel([noise]), device="cpu", precision="f32")(
        operator, state
    )
    actual = create_density_matrix_estimator(NoiseModel([noise]), device="cuda", precision="f32")(
        operator, state
    )

    assert actual.value == pytest.approx(expected.value, abs=3e-5, rel=3e-5)
    assert actual.error == 0.0


def test_cuda_density_placements_all_factories_and_qsv_input() -> None:
    _require_cuda_density_runtime()
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(1)
    circuit.add_CNOT_gate(1, 0)
    circuit.add_X_gate(1)
    noise_model = NoiseModel(
        [
            AmplitudeDampingNoise(0.6, 0.4, target_gates=["X"], qubit_indices=[1]),
            GateIntervalNoise([PauliNoise([[1, 3]], [0.18], qubit_indices=[1, 0])], 1),
            DepthIntervalNoise([PhaseFlipNoise(0.12, qubit_indices=[0])], 2),
            MeasurementNoise([BitFlipNoise(0.07)]),
        ]
    )
    vector = np.array([0.5, 0.5j, -0.5j, -0.5], dtype=np.complex128)
    original = vector.copy()
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    operator = Operator()
    operator.add_term(pauli_label("X0 Y1"), 0.3)
    operator.add_term(pauli_label("Y0"), -0.4)
    operator.add_term(pauli_label("Z1"), 0.2)
    shots = 1024

    cpu_estimate = create_density_matrix_estimator(noise_model, device="cpu", precision="f32")(
        operator, state
    )
    cuda_estimate = create_density_matrix_estimator(noise_model, device="cuda", precision="f32")(
        operator, state
    )
    assert cuda_estimate.value == pytest.approx(cpu_estimate.value, abs=3e-5, rel=3e-5)
    assert cuda_estimate.error == 0.0

    cpu_weights = create_density_matrix_ideal_sampler(noise_model, device="cpu", precision="f32")(
        circuit, shots=shots
    )
    cuda_weights = create_density_matrix_ideal_sampler(noise_model, device="cuda", precision="f32")(
        circuit, shots=shots
    )
    np.testing.assert_allclose(
        [cuda_weights.get(index, 0.0) / shots for index in range(4)],
        [cpu_weights.get(index, 0.0) / shots for index in range(4)],
        atol=3e-5,
        rtol=3e-5,
    )

    first = create_density_matrix_sampler(noise_model, device="cuda", precision="f32", seed=123)(
        circuit, shots=shots
    )
    replay = create_density_matrix_sampler(noise_model, device="cuda", precision="f32", seed=123)(
        circuit, shots=shots
    )
    assert first == replay
    assert sum(first.values()) == shots
    np.testing.assert_allclose(
        [first.get(index, 0) / shots for index in range(4)],
        [cuda_weights.get(index, 0.0) / shots for index in range(4)],
        atol=0.08,
        rtol=0,
    )

    cpu_state_weights = create_density_matrix_ideal_state_sampler(
        noise_model, device="cpu", precision="f32"
    )(state, shots=shots)
    cuda_state_weights = create_density_matrix_ideal_state_sampler(
        noise_model, device="cuda", precision="f32"
    )(state, shots=shots)
    np.testing.assert_allclose(
        [cuda_state_weights.get(index, 0.0) / shots for index in range(4)],
        [cpu_state_weights.get(index, 0.0) / shots for index in range(4)],
        atol=3e-5,
        rtol=3e-5,
    )
    first_state = create_density_matrix_state_sampler(
        noise_model, device="cuda", precision="f32", seed=456
    )(state, shots=shots)
    replay_state = create_density_matrix_state_sampler(
        noise_model, device="cuda", precision="f32", seed=456
    )(state, shots=shots)
    assert first_state == replay_state
    assert sum(first_state.values()) == shots
    np.testing.assert_allclose(
        [first_state.get(index, 0) / shots for index in range(4)],
        [cuda_state_weights.get(index, 0.0) / shots for index in range(4)],
        atol=0.08,
        rtol=0,
    )
    np.testing.assert_array_equal(vector, original)

    selected_measurement_noise = NoiseModel(
        [MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=[0])]
    )
    selected_measurement_weights = create_density_matrix_ideal_sampler(
        selected_measurement_noise, device="cuda", precision="f32"
    )(QuantumCircuit(2), shots=8)
    assert selected_measurement_weights == {3: pytest.approx(8.0)}

    attached_vector = np.array([np.sqrt(0.75), 0.5j], dtype=np.complex128)
    attached_original = attached_vector.copy()
    attached_circuit = QuantumCircuit(1)
    attached_circuit.add_X_gate(0)
    attached_state = QuantumStateVector(1, vector=attached_vector, circuit=attached_circuit)
    attached_weights = create_density_matrix_ideal_state_sampler(
        NoiseModel(), device="cuda", precision="f32"
    )(attached_state, shots=shots)
    assert attached_weights == {0: pytest.approx(shots * 0.25), 1: pytest.approx(shots * 0.75)}
    np.testing.assert_array_equal(attached_vector, attached_original)


def test_cuda_density_circuit_sampler_uses_one_conversion_and_cuda_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_cuda_density_runtime()
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    original_convert = density_module.convert_circuit
    original_run = Simulator._run_density_matrix
    conversions: list[object] = []
    selected_devices: list[str] = []

    def record_conversion(source: object) -> object:
        conversions.append(source)
        return original_convert(source)

    def record_run(*args: object, **kwargs: object) -> object:
        device = kwargs.get("device")
        assert device == "cuda"
        selected_devices.append(str(device))
        return original_run(*args, **kwargs)

    monkeypatch.setattr(density_module, "convert_circuit", record_conversion)
    monkeypatch.setattr(Simulator, "_run_density_matrix", staticmethod(record_run))

    weights = create_density_matrix_ideal_sampler(NoiseModel(), device="cuda", precision="f32")(
        circuit, shots=8
    )

    assert weights == {0: pytest.approx(4.0), 1: pytest.approx(4.0)}
    assert conversions == [circuit]
    assert selected_devices == ["cuda"]
