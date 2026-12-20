from __future__ import annotations

import copy
import inspect
import math
import os

import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.sampler as sampler_module
import qulomb_quri.state as state_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb_quri import (
    SamplerInputError,
    create_stochastic_vector_sampler,
    create_stochastic_vector_state_sampler,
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
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

from examples.quri_stochastic_sampler import main as stochastic_sampler_example


def _require_cuda_stochastic_runtime() -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail("CUDA stochastic host evidence requires the CUDA-enabled extension")
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail(f"CUDA stochastic host evidence requires an available device: {exc}")
        pytest.skip(f"requires an available CUDA device: {exc}")


def _thermal_relaxation_noise() -> GateNoiseInstruction:
    """Build the QURI thermal channel with a real Kraus factorization."""
    t1, t2, gate_time, excited = 1.7, 2.9, 0.4, 0.23
    reset_probability = 1.0 - math.exp(-gate_time / t1)
    coherence = math.exp(-gate_time / t2)
    phase_flip_probability = (1.0 - coherence / math.sqrt(1.0 - reset_probability)) / 2.0
    ground = 1.0 - excited
    root_survival = math.sqrt(1.0 - reset_probability)
    root_reset = math.sqrt(reset_probability)
    base = (
        np.sqrt(ground) * np.array([[1.0, 0.0], [0.0, root_survival]]),
        np.sqrt(ground) * np.array([[0.0, root_reset], [0.0, 0.0]]),
        np.sqrt(excited) * np.array([[root_survival, 0.0], [0.0, 1.0]]),
        np.sqrt(excited) * np.array([[0.0, 0.0], [root_reset, 0.0]]),
    )
    z = np.diag([1.0, -1.0])
    kraus = tuple(
        (scale * operator).tolist()
        for scale, operators in (
            (math.sqrt(1.0 - phase_flip_probability), base),
            (math.sqrt(phase_flip_probability), tuple(z @ item for item in base)),
        )
        for operator in operators
    )
    # The standard QURI helper is checked separately through the public sampler.
    return GateNoiseInstruction(
        name="ThermalRelaxationNoise",
        qubit_count=1,
        params=(t1, t2, gate_time, excited),
        qubit_indices=(),
        target_gates=(),
        kraus_operators=kraus,
    )


_X = np.array([[0.0, 1.0], [1.0, 0.0]])
_Z = np.diag([1.0, -1.0])
_STOCHASTIC_NOISE_CASES = [
    ("bit_flip", BitFlipNoise(0.21), "z", 0.326),
    ("phase_flip", PhaseFlipNoise(0.17), "x", 0.3133238098),
    ("bit_phase_flip", BitPhaseFlipNoise(0.23), "x", 0.3472649353),
    ("depolarizing", DepolarizingNoise(0.19), "z", 0.276),
    ("pauli", PauliNoise([[1], [3]], [0.18, 0.27]), "z", 0.308),
    ("general_depolarizing", GeneralDepolarizingNoise(0.29, 1), "z", 0.316),
    (
        "probabilistic",
        ProbabilisticNoise([_X.tolist(), _Z.tolist()], [0.35, 0.65]),
        "z",
        0.41,
    ),
    (
        "kraus",
        KrausNoise(
            [
                [[1.0, 0.0], [0.0, math.sqrt(0.72)]],
                [[0.0, math.sqrt(0.28)], [0.0, 0.0]],
            ]
        ),
        "z",
        0.144,
    ),
    ("reset", ResetNoise(0.18, 0.27), "z", 0.38),
    ("phase_damping", PhaseDampingNoise(0.31), "x", 0.2650531975),
    ("amplitude_damping", AmplitudeDampingNoise(0.37, 0.22), "x", 0.2755005568),
    (
        "phase_amplitude_damping",
        PhaseAmplitudeDampingNoise(0.13, 0.29, 0.24),
        "x",
        0.2845934077,
    ),
    ("thermal_relaxation", _thermal_relaxation_noise(), "z", 0.2062898491),
]


def _circuit_and_noise(probability: float = 1.0) -> tuple[QuantumCircuit, NoiseModel]:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    noise = BitFlipNoise(probability, target_gates=["X"])
    return circuit, NoiseModel([noise])


@pytest.mark.parametrize(
    ("channel", "noise", "measurement_axis", "expected_one_probability"),
    _STOCHASTIC_NOISE_CASES,
    ids=[case[0] for case in _STOCHASTIC_NOISE_CASES],
)
@pytest.mark.parametrize(
    ("device", "precision", "shots", "tolerance"),
    [
        ("cpu", "f32", 4096, 0.04),
        ("cpu", "f64", 4096, 0.04),
        ("cuda", "f32", 4096, 0.04),
        pytest.param(
            "metal",
            "f32",
            256,
            0.12,
            marks=pytest.mark.requires_metal,
        ),
    ],
    ids=["cpu_f32", "cpu_f64", "cuda_f32", "metal_f32"],
)
def test_stochastic_sampler_matches_independent_channel_distribution(
    channel: str,
    noise: GateNoiseInstruction,
    measurement_axis: str,
    expected_one_probability: float,
    device: str,
    precision: str,
    shots: int,
    tolerance: float,
) -> None:
    del channel
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, math.acos(0.6))
    circuit.add_RZ_gate(0, math.pi / 4)
    if measurement_axis == "x":
        circuit.add_RY_gate(0, -math.pi / 2)
    elif measurement_axis == "y":
        circuit.add_RX_gate(0, math.pi / 2)

    # The two preparation gates create Bloch vector (0.4*sqrt(2),
    # 0.4*sqrt(2), 0.6). Gate interval two applies exactly one channel before
    # the optional basis rotation. Expected probabilities are fixed analytic
    # values from the channel definitions, independent of the adapter converter.
    model = NoiseModel([GateIntervalNoise([noise], 2)])
    # Fixed seed keeps each matrix row repeatable. CPU uses 4096 shots with a
    # four-percentage-point band; Metal syncs and reads back each shot, so 256
    # shots with a twelve-point band keep the real-device matrix bounded while
    # remaining about four binomial standard deviations at the highest p here.
    counts = create_stochastic_vector_sampler(model, device=device, seed=812, precision=precision)(
        circuit, shots
    )

    assert sum(counts.values()) == shots
    assert set(counts) <= {0, 1}
    assert counts.get(1, 0) / shots == pytest.approx(
        expected_one_probability,
        abs=tolerance,
    )
    if device == "cuda":
        cpu_counts = create_stochastic_vector_sampler(
            model, device="cpu", seed=813, precision="f32"
        )(circuit, shots)
        assert counts.get(1, 0) / shots == pytest.approx(
            cpu_counts.get(1, 0) / shots,
            abs=0.06,
        )


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_stochastic_bell_reset(precision: str) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_H_gate(1)
    noise = ResetNoise(1.0, 0.0, qubit_indices=[0], target_gates=["CNOT"])
    sampler = create_stochastic_vector_sampler(
        NoiseModel([noise]), device="cpu", seed=812, precision=precision
    )

    # Coherently adding reset branches would erase key 2 after H1.
    counts = sampler(circuit, 64)
    assert sum(counts.values()) == 64
    assert set(counts) == {0, 2}
    assert counts[0] > 0 and counts[2] > 0


def test_stochastic_sampler_accepts_quri_thermal_relaxation_helper() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, math.acos(0.6))
    circuit.add_RZ_gate(0, math.pi / 4)
    noise = ThermalRelaxationNoise(1.7, 2.9, 0.4, 0.23)
    sampler = create_stochastic_vector_sampler(
        NoiseModel([GateIntervalNoise([noise], 2)]), device="cpu", seed=812
    )

    counts = sampler(circuit, 4096)

    assert sum(counts.values()) == 4096
    assert counts.get(1, 0) / 4096 == pytest.approx(0.2062898491, abs=0.04)


@pytest.mark.parametrize("placement", ["gate", "depth", "measurement"])
@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda_f32"])
def test_stochastic_sampler_supports_standard_noise_placements(placement: str, device: str) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    noise = BitFlipNoise(1.0)
    if placement == "gate":
        placement_noise = GateIntervalNoise([noise], 1)
    elif placement == "depth":
        placement_noise = DepthIntervalNoise([noise], 1)
    else:
        placement_noise = MeasurementNoise([noise])

    sampler = create_stochastic_vector_sampler(
        NoiseModel([placement_noise]), device=device, seed=31
    )

    assert sampler(circuit, 32) == {0: 32}


@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda_f32"])
def test_stochastic_sampler_honors_gate_and_qubit_filters(device: str) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_H_gate(1)
    circuit.add_X_gate(0)
    circuit.add_X_gate(1)
    circuit.add_H_gate(0)
    circuit.add_H_gate(1)
    noise = PhaseFlipNoise(1.0, qubit_indices=[0], target_gates=["X"])

    counts = create_stochastic_vector_sampler(NoiseModel([noise]), device=device, seed=20)(
        circuit, 32
    )

    # The selected X on qubit zero flips its |+> phase; qubit one is excluded.
    assert counts == {1: 32}


def test_stochastic_sampler_preserves_direct_then_interval_noise_order() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    direct = AmplitudeDampingNoise(0.6, 0.0, target_gates=["X"])
    interval = GateIntervalNoise([ResetNoise(0.2, 0.3)], 1)
    sampler = create_stochastic_vector_sampler(
        NoiseModel([direct, interval]), device="cpu", seed=18
    )
    shots = 8192

    counts = sampler(circuit, shots)

    assert sum(counts.values()) == shots
    assert counts.get(1, 0) / shots == pytest.approx(0.5, abs=0.03)


def test_quri_measurement_noise_resolves_only_at_readout(measurement_noise_case) -> None:
    circuit, model, expected_targets, _ = measurement_noise_case
    resolver = model.noises_for_circuit()
    for gate in circuit.gates:
        qubits = tuple(gate.control_indices) + tuple(gate.target_indices)
        assert not resolver.noises_for_depth(qubits, circuit)
        assert not resolver.noises_for_gate(gate, circuit)

    pairs = resolver.noises_for_depth((0, 1), circuit)
    assert sorted(tuple(targets) for targets, _ in pairs) == [(q,) for q in expected_targets]


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
    ids=["cpu_f32", "cpu_f64", "cuda_f32", "metal_f32"],
)
def test_stochastic_measurement_noise_honors_qubit_indices(
    device: str, precision: str, measurement_noise_case
) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit, model, _, expected_basis = measurement_noise_case
    sampler = create_stochastic_vector_sampler(model, device=device, precision=precision, seed=16)

    assert sampler(circuit, 8) == {expected_basis: 8}


@pytest.mark.parametrize("shots", [True, -1])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_stochastic_sampler_rejects_bool_and_negative_shots(shots: object, device: str) -> None:
    circuit, noise_model = _circuit_and_noise()
    sampler = create_stochastic_vector_sampler(noise_model, device=device)

    with pytest.raises(SamplerInputError):
        sampler(circuit, shots)  # type: ignore[arg-type]


def test_stochastic_sampler_rejects_unsupported_channel_without_ignoring_it() -> None:
    unsupported = GateNoiseInstruction(
        name="UnsupportedNoise",
        qubit_count=1,
        params=(),
        qubit_indices=(),
        target_gates=(),
    )
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    sampler = create_stochastic_vector_sampler(NoiseModel([unsupported]), device="cpu")

    with pytest.raises(UnsupportedCapabilityError):
        sampler(circuit, 8)


@pytest.mark.parametrize(
    ("device", "precision"),
    [("cpu", "f32"), ("cpu", "f64"), ("cuda", "f32")],
    ids=["cpu_f32", "cpu_f64", "cuda_f32"],
)
def test_stochastic_circuit_sampler_runs_seeded_trajectory(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit, noise_model = _circuit_and_noise(0.5)
    first = create_stochastic_vector_sampler(
        noise_model, device=device, seed=123, precision=precision
    )
    second = create_stochastic_vector_sampler(
        noise_model, device=device, seed=123, precision=precision
    )

    first_sequence = (first(circuit, 64), first(circuit, 64))
    second_sequence = (second(circuit, 64), second(circuit, 64))

    assert first_sequence == second_sequence
    assert all(sum(counts.values()) == 64 for counts in first_sequence)


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
    ids=["cpu_f32", "cpu_f64", "cuda_f32", "metal_f32"],
)
def test_stochastic_state_sampler_copies_vector_and_applies_circuit_once(
    device: str,
    precision: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit, noise_model = _circuit_and_noise()
    vector = np.array([1.0, 0.0], dtype=np.complex128)
    state = QuantumStateVector(1, vector=vector, circuit=circuit)
    original_vector = state.vector.copy()
    original_gates = tuple(state.circuit.gates)
    converted: list[object] = []
    real_converter = state_module.convert_circuit
    real_state_converter = sampler_module._convert_state

    def convert_once(source: object):
        converted.append(source)
        return real_converter(source)

    def copy_state(source: object, selected_precision: object):
        converted_circuit, initial_state = real_state_converter(source, selected_precision)
        assert initial_state is not None
        assert not np.shares_memory(initial_state, state.vector)
        return converted_circuit, initial_state

    monkeypatch.setattr(state_module, "convert_circuit", convert_once)
    monkeypatch.setattr(sampler_module, "_convert_state", copy_state)
    sampler = create_stochastic_vector_state_sampler(
        noise_model, device=device, seed=72, precision=precision
    )

    counts = sampler(state, 64)

    assert counts == {0: 64}
    assert converted == [circuit]
    np.testing.assert_array_equal(state.vector, original_vector)
    assert tuple(state.circuit.gates) == original_gates


@pytest.mark.parametrize(
    "device",
    ["cpu", "cuda", pytest.param("metal", marks=pytest.mark.requires_metal)],
    ids=["cpu_f32", "cuda_f32", "metal_f32"],
)
def test_stochastic_trajectory_keeps_coherence_through_placed_channels_and_terminal_counts(
    device: str,
) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()

    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(1)
    circuit.add_CNOT_gate(1, 2)
    circuit.add_Identity_gate(0)
    circuit.add_S_gate(0)
    circuit.add_H_gate(0)
    model = NoiseModel(
        [
            BitFlipNoise(0.5, qubit_indices=[1], target_gates=["Identity"]),
            PhaseFlipNoise(1.0, qubit_indices=[0], target_gates=["Identity"]),
            MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=[2]),
        ]
    )
    vector = np.array([(1 + 1j) / 2, (-1 + 1j) / 2, 0, 0, 0, 0, 0, 0])
    original = vector.copy()
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    sample = create_stochastic_vector_state_sampler(model, device=device, seed=17)

    # The first branch chooses q1, and CNOT copies it to q2. On either
    # branch, Z noise followed by S rotates |+Y> to |+>, so H makes q0 zero.
    # Terminal X2 leaves only |010> and |100>. No frequency or cross-device
    # same-seed equality is required: a finite run can return either subset.
    counts = sample(state, 16)
    assert sum(counts.values()) == 16
    assert counts.keys() <= {2, 4}
    assert all(count > 0 for count in counts.values())
    np.testing.assert_array_equal(state.vector, original)
    np.testing.assert_array_equal(vector, original)


@pytest.mark.parametrize("device", ["cpu", "cuda"], ids=["cpu", "cuda_f32"])
def test_stochastic_state_sampler_accepts_circuit_quantum_state(device: str) -> None:
    if device == "cuda":
        _require_cuda_stochastic_runtime()
    circuit, noise_model = _circuit_and_noise()
    state = GeneralCircuitQuantumState(1, circuit)

    counts = create_stochastic_vector_state_sampler(noise_model, device=device, seed=4)(state, 16)

    assert counts == {0: 16}


@pytest.mark.parametrize("state_sampler", [False, True])
@pytest.mark.parametrize("device", ["metal", "cuda"])
def test_stochastic_zero_shots_skip_noise_state_backend_and_rng(
    state_sampler: bool,
    device: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        pytest.fail("zero-shot call reached execution")

    monkeypatch.setattr(sampler_module, "convert_circuit", fail)
    monkeypatch.setattr(sampler_module, "_convert_state", fail)
    monkeypatch.setattr(sampler_module, "_plan_noise_model", fail)
    monkeypatch.setattr(sampler_module, "Simulator", fail)
    noise_model = object()
    factory = (
        create_stochastic_vector_state_sampler
        if state_sampler
        else create_stochastic_vector_sampler
    )
    sampler = factory(noise_model, device=device, seed=9)
    rng = inspect.getclosurevars(sampler).nonlocals["rng"]
    rng_state = copy.deepcopy(rng.bit_generator.state)

    if state_sampler:
        assert sampler(object(), 0) == {}  # type: ignore[arg-type]
    else:
        assert sampler(object(), 0) == {}  # type: ignore[arg-type]

    assert rng.bit_generator.state == rng_state


def test_stochastic_cuda_execution_errors_propagate_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit, noise_model = _circuit_and_noise()
    failure = ExecutionError("CUDA trajectory failed")
    selected_devices: list[str] = []

    class FailingSimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            del precision
            selected_devices.append(device)

        def _run_trajectory(self, *_args: object, **_kwargs: object) -> object:
            raise failure

    def fail_probability_fallback(*_args: object, **_kwargs: object) -> object:
        pytest.fail("stochastic execution attempted a probability fallback")

    monkeypatch.setattr(sampler_module, "Simulator", FailingSimulator)
    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_fallback)
    sampler = create_stochastic_vector_sampler(
        noise_model, device="cuda", precision="f32", seed=520
    )

    with pytest.raises(ExecutionError) as raised:
        sampler(circuit, 8)

    assert raised.value is failure
    assert selected_devices == ["cuda"]


def test_cuda_stochastic_sampling_estimator_example() -> None:
    _require_cuda_stochastic_runtime()

    stochastic_sampler_example(device="cuda")


@pytest.mark.requires_metal
def test_stochastic_circuit_sampler_dispatches_native_metal_trajectory() -> None:
    circuit, noise_model = _circuit_and_noise()

    counts = create_stochastic_vector_sampler(noise_model, device="metal", seed=17)(circuit, 16)

    assert counts == {0: 16}
