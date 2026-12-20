"""Public QURI regression coverage for density-matrix factories."""

from __future__ import annotations

import os
from fractions import Fraction
from math import atan2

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
    create_stochastic_vector_sampler,
    create_stochastic_vector_state_sampler,
)
from qulomb_quri.errors import BackendContractError, CircuitConversionError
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


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(
    ("cnot", "qubit", "other", "observable", "expected"),
    [
        ((0, 1), 1, 3, "X0 X1", 0.5),  # Bell: a second flip halves XX again.
        ((1, 0), 0, 1, "X0", 0.5),  # |0+>: only Z0 changes the relative sign.
        ((1, 0), 1, 1, "X0", 1.0),
    ],
)
def test_density_phase_flip(
    precision: str, cnot: tuple[int, int], qubit: int, other: int, observable: str, expected: float
) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(*cnot)
    noise = PhaseFlipNoise(0.25, qubit_indices=[qubit], target_gates=["CNOT"])
    model = NoiseModel([noise])
    sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
    estimator = create_density_matrix_estimator(model, device="cpu", precision=precision)
    tolerance = 1e-5 if precision == "f32" else 1e-10

    assert sampler(circuit, shots=100) == pytest.approx({0: 50.0, other: 50.0}, rel=tolerance)
    estimate = estimator(pauli_label(observable), GeneralCircuitQuantumState(2, circuit))
    assert estimate.value == pytest.approx(expected, abs=tolerance)

    # Dropping the Z1 channel on |0+> would be invisible in both outputs.
    assert density_noise_module._scheduled_noise(model, circuit, qubit_count=2) == [
        (2, (qubit,), noise)
    ]


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_density_trace(precision: str) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_X_gate(0)
    circuit.add_S_gate(1)
    model = NoiseModel([PhaseFlipNoise(0.25, qubit_indices=[1], target_gates=["S"])])
    sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
    estimator = create_density_matrix_estimator(model, device="cpu", precision=precision)
    state = GeneralCircuitQuantumState(2, circuit)
    tolerance = 1e-5 if precision == "f32" else 1e-10

    # Transposing the density matrix leaves both counts intact but negates XY and YX.
    assert sampler(circuit, shots=8) == pytest.approx({1: 4.0, 2: 4.0}, rel=tolerance)
    traces = tuple(estimator(pauli_label(p), state).value for p in ("X0 Y1", "Y0 X1"))
    assert traces == pytest.approx((0.5, -0.5), abs=tolerance)


_noise_devices = pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
    ids=["cpu_f32", "cpu_f64", "cuda_f32", "metal_f32"],
)


@_noise_devices
def test_density_estimator_reduces_complex_paulis_in_operator_order(
    device: str, precision: Precision
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(2)
    # Global phase times (|001> + i|010>)/sqrt(2). Z0 changes the relative
    # phase; Z2 would not. One 1/4 phase flip scales the coherence by 1/2.
    vector = np.array([0, (1 + 1j) / 2, (-1 + 1j) / 2, 0, 0, 0, 0, 0])
    original = vector.copy()
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    model = NoiseModel([MeasurementNoise([PhaseFlipNoise(0.25)], qubit_indices=[0])])
    estimator = create_density_matrix_estimator(model, device=device, precision=precision)
    xy, yx = pauli_label("X0 Y1"), pauli_label("Y0 X1")
    # Raw trace is 1, XY is +1/2, and YX is -1/2. Keep the identity
    # between the other terms so it cannot consume a nonidentity slot.
    for operator in (
        Operator({xy: 3 + 1j, PAULI_IDENTITY: 2, yx: 5 - 2j}),
        Operator({yx: 5 - 2j, PAULI_IDENTITY: 2, xy: 3 + 1j}),
    ):
        result = estimator(operator, state)
        assert result.value == pytest.approx(1 + 1.5j, abs=1e-5)
        assert result.error == 0.0
    np.testing.assert_array_equal(vector, original)


@pytest.mark.parametrize(
    ("device", "precision", "use_named_gates"),
    [
        ("cpu", "f32", False),
        ("cpu", "f64", False),
        ("cpu", "f32", True),
        ("cuda", "f32", True),
        ("cuda", "f32", False),
        pytest.param("metal", "f32", False, marks=pytest.mark.requires_metal),
    ],
    ids=[
        "cpu_f32",
        "cpu_f64",
        "cpu_f32_named_gates",
        "cuda_f32_named_gates",
        "cuda_f32",
        "metal_f32",
    ],
)
def test_density_estimator_executes_complex_initial_state_and_gate(
    device: str, precision: Precision, use_named_gates: bool
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()

    circuit = QuantumCircuit(3)
    # For target order (q0, q1), |01> -> q|11>, |10> -> |00>.
    if use_named_gates:
        # X1 followed by a controlled phase gives the same transformation. The U1
        # exponents sum to theta * (a & b) for bits a and b after X1.
        half_phase = atan2(4, 3) / 2
        circuit.add_X_gate(1)
        circuit.add_U1_gate(0, half_phase)
        circuit.add_U1_gate(1, half_phase)
        circuit.add_CNOT_gate(0, 1)
        circuit.add_U1_gate(1, -half_phase)
        circuit.add_CNOT_gate(0, 1)
    else:
        phase = (3 + 4j) / 5
        matrix = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, phase, 0, 0]]
        circuit.add_UnitaryMatrix_gate([0, 1], matrix)
    vector = np.array([0, (1 + 1j) / 2, (-1 + 1j) / 2, 0, 0, 0, 0, 0])
    original = vector.copy()
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    model = NoiseModel([MeasurementNoise([PhaseFlipNoise(0.25)], qubit_indices=[0])])
    estimate = create_density_matrix_estimator(model, device=device, precision=precision)

    # The output support is |000>, |011>, with relative phase (4-3i)/5.
    # Readout phase flip halves both off-diagonal coherences.
    for observable, expected in (
        (PAULI_IDENTITY, 1),
        (pauli_label("Z0 Z1"), 1),
        (pauli_label("X0 X1"), 2 / 5),
        (pauli_label("X0 Y1"), -3 / 10),
    ):
        result = estimate(observable, state)
        assert result.value == pytest.approx(expected, abs=1e-5, rel=0.0)
        assert result.error == 0.0
    np.testing.assert_array_equal(state.vector, original)
    np.testing.assert_array_equal(vector, original)


@_noise_devices
def test_density_estimator_orders_same_boundary_before_gate_and_terminal_noise(
    device: str, precision: Precision
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()

    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(0)
    circuit.add_CNOT_gate(0, 1)
    model = NoiseModel(
        [
            ResetNoise(1.0, 0.0, qubit_indices=[0], target_gates=["Identity"]),
            BitFlipNoise(1.0, qubit_indices=[0], target_gates=["Identity"]),
            MeasurementNoise([BitFlipNoise(1.0)], qubit_indices=[1]),
        ]
    )
    # Identity disappears from the native gate list. The first boundary drains
    # reset, then X0, before CNOT. Terminal X1 then leaves |001>.
    observable = Operator({pauli_label("Z0"): 1, pauli_label("Z1"): 2})
    result = create_density_matrix_estimator(model, device=device, precision=precision)(
        observable, GeneralCircuitQuantumState(3, circuit)
    )
    assert result.value == 1.0
    assert result.error == 0.0


@_noise_devices
def test_density_estimator_uses_raw_trace_for_identity(device: str, precision: Precision) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    # This K is within the existing precision-dependent Gram tolerance.
    # Each of eight channel applications scales rho by (1 + delta)^2.
    delta = 2.0 ** (-20 if precision == "f32" else -40)
    k = 1 + delta
    channel = KrausNoise([[[k, 0], [0, k]]], qubit_indices=[2], target_gates=["Identity"])
    circuit = QuantumCircuit(3)
    for _ in range(8):
        circuit.add_Identity_gate(2)
    estimator = create_density_matrix_estimator(
        NoiseModel([channel]), device=device, precision=precision
    )
    result = estimator(PAULI_IDENTITY, GeneralCircuitQuantumState(3, circuit))
    assert result.value == pytest.approx(k**16, rel=0.0, abs=delta / 4)
    assert result.error == 0.0


@pytest.mark.parametrize(
    ("precision", "exponent", "rejected_exponent"),
    [
        ("f32", 18, 16),
        ("f64", 35, 32),
    ],
)
def test_cpu_accepted_offdiagonal_kraus_returns_raw_trace(
    precision: str, exponent: int, rejected_exponent: int
) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_Identity_gate(1)

    def model(delta: Fraction) -> NoiseModel:
        return NoiseModel(
            [
                KrausNoise(
                    [[[1, float(delta)], [0, 1]]], qubit_indices=[1], target_gates=["Identity"]
                )
            ]
        )

    delta = Fraction(1, 2**exponent)
    estimator = create_density_matrix_estimator(model(delta), device="cpu", precision=precision)
    limited = create_density_matrix_estimator(
        model(delta), device="cpu", precision=precision, max_memory_bytes=1
    )
    invalid = create_density_matrix_estimator(
        model(Fraction(1, 2**rejected_exponent)),
        device="cpu",
        precision=precision,
        max_memory_bytes=1,
    )
    for sign in (1, -1):
        # Equal populations on q1; only their coherence differs. q0 is a spectator.
        vector = np.zeros(4, dtype=np.complex128)
        vector[[1, 3]] = [(1 + 1j) / 2, sign * (1 + 1j) / 2]
        original = vector.copy()
        state = QuantumStateVector(2, vector=vector, circuit=circuit)
        result = estimator(PAULI_IDENTITY, state)
        # For K(z,w)=(z+δw,w), the exact mass is 1 ± δ + δ²/2.
        # Use the exact nominal values: every fixture input is representable.
        expected = 1 + sign * delta + delta**2 / 2
        assert abs(Fraction(result.value.real) - expected) < delta / 16
        assert result.value.imag == result.error == 0
        np.testing.assert_array_equal(state.vector, original)

        with pytest.raises(ExecutionError) as resource:
            limited(PAULI_IDENTITY, state)
        assert resource.value.error_code == "resource_limit_exceeded"
        assert resource.value.category == "resource"

        # This fails before the valid 1-byte limit can reject the allocation.
        with pytest.raises(CircuitConversionError, match="non-trace-preserving") as error:
            invalid(PAULI_IDENTITY, state)
        assert error.value.error_code == "invalid_input"
        assert error.value.category == "invalid"


@pytest.mark.parametrize(("precision", "exponent"), [("f32", 18), ("f64", 42)])
def test_cpu_composed_density_effects_and_ideal_weights(precision: str, exponent: int) -> None:
    delta = Fraction(1, 2**exponent)
    model = NoiseModel(
        [
            KrausNoise([[[1, float(delta)], [0, 1]]], qubit_indices=[0], target_gates=["Identity"]),
            PhaseFlipNoise(0.25, qubit_indices=[0], target_gates=["S"]),
        ]
    )
    circuit = QuantumCircuit(1)
    circuit.add_Identity_gate(0)
    circuit.add_X_gate(0)
    circuit.add_S_gate(0)
    original = np.array([(1 + 1j) / 2] * 2)
    state = QuantumStateVector(1, vector=original.copy(), circuit=circuit)

    # The shear scales the first amplitude by 1+δ, X swaps populations, S
    # moves coherence into Y, and phase flip halves it without moving population.
    population = (1 + delta) ** 2 / 2
    trace = Fraction(1, 2) + population
    y = (1 + delta) / 2
    estimate = create_density_matrix_estimator(model, device="cpu", precision=precision)
    for operator, value in (
        (PAULI_IDENTITY, trace),
        (Operator({PAULI_IDENTITY: 0.5, pauli_label("Y0"): 0.5}), (trace + y) / 2),
        (Operator({PAULI_IDENTITY: 0.5, pauli_label("Y0"): -0.5}), (trace - y) / 2),
    ):
        answer = estimate(operator, state)
        assert abs(Fraction(answer.value.real) - value) < delta / 16
        assert answer.value.imag == answer.error == 0

    ideal = create_density_matrix_ideal_state_sampler(model, device="cpu", precision=precision)
    weights = ideal(state, shots=1)
    assert weights.keys() == {0, 1}
    expected = {0: Fraction(1, 2) / trace, 1: population / trace}
    for basis, probability in weights.items():
        assert abs(Fraction(probability) - expected[basis]) < delta / 16
    np.testing.assert_array_equal(state.vector, original)


@_noise_devices
def test_ordered_kraus_accumulates_all_complex_branches(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    correlated = KrausNoise(
        [
            (np.eye(4) * np.sqrt(0.75)).tolist(),
            (np.diag([1, -1, 1, -1]) / 2).tolist(),
        ],
        qubit_indices=[2, 0],
        target_gates=["CNOT"],
    )
    damping = AmplitudeDampingNoise(0.25, 0.0, qubit_indices=[0], target_gates=["Identity"])
    model = NoiseModel([correlated, damping])
    circuit = QuantumCircuit(3)
    circuit.add_CNOT_gate(2, 0)
    circuit.add_Identity_gate(0)
    vector = np.zeros(8, dtype=np.complex128)
    vector[[1, 4]] = [(1 + 1j) / 2, (-1 + 1j) / 2]
    state = QuantumStateVector(3, vector=vector, circuit=circuit)

    # CNOT puts q0 in |1> and q2 in |+i>. Local bit 0 of the first Kraus
    # operator set is q2, so its phase branch halves <Y2>. Damping q0 yields
    # 1/4 mass in |0> and 3/4 in |1>, without changing q2's marginal.
    estimate = create_density_matrix_estimator(model, device=device, precision=precision)
    ideal = create_density_matrix_ideal_state_sampler(model, device=device, precision=precision)
    # The finite GPU case uses the same independent ideal values, not CPU-as-oracle.
    tol = (2e-6 if device != "cpu" else 2e-7) if precision == "f32" else 1e-13
    trace = estimate(PAULI_IDENTITY, state)
    assert trace.value == pytest.approx(1, abs=tol)
    assert ideal(state, shots=1) == pytest.approx({0: 1 / 8, 1: 3 / 8, 4: 1 / 8, 5: 3 / 8}, abs=tol)
    for label, expected in (("Y2", 1 / 2), ("Z0 Y2", -1 / 4)):
        answer = estimate(pauli_label(label), state)
        assert answer.value == pytest.approx(expected, abs=tol)
        assert answer.error == 0


@_noise_devices
def test_density_samplers_read_interfering_bell_diagonal(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()

    def add_decode(circuit: QuantumCircuit) -> None:
        circuit.add_Identity_gate(2)
        circuit.add_CNOT_gate(0, 2)
        circuit.add_Sdag_gate(0)
        circuit.add_H_gate(0)
        circuit.add_X_gate(1)

    circuit = QuantumCircuit(3)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_S_gate(0)
    add_decode(circuit)
    decode = QuantumCircuit(3)
    add_decode(decode)
    amplitudes = np.zeros(8, dtype=np.complex128)
    amplitudes[[0, 5]] = np.array([1, 1j]) / np.sqrt(2.0)
    original = amplitudes.copy()
    state = QuantumStateVector(3, vector=amplitudes, circuit=decode)
    model = NoiseModel([PhaseFlipNoise(0.25, qubit_indices=[2], target_gates=["Identity"])])

    # The two Kraus branches become |010> and |011> only after interference.
    # Ignoring the channel or swapping/misreading the real diagonal changes the weights.
    for ideal, standard, source in (
        (create_density_matrix_ideal_sampler, create_density_matrix_sampler, circuit),
        (create_density_matrix_ideal_state_sampler, create_density_matrix_state_sampler, state),
    ):
        weights = ideal(model, device=device, precision=precision)(source, shots=16)
        assert weights == pytest.approx({2: 12.0, 3: 4.0}, rel=0.0, abs=2e-6)
        counts = standard(model, device=device, precision=precision, seed=23)(source, shots=16)
        assert sum(counts.values()) == 16
        assert all(isinstance(k, int) and 0 <= k < 8 for k in counts)
        # Do not infer a finite-shot frequency or exact last-bin support from ideal weights.
    np.testing.assert_array_equal(state.vector, original)


@_noise_devices
def test_density_samplers_check_raw_mass_at_requested_precision(
    device: str, precision: str
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    delta, inside, outside = (2.0**-20, 8, 12) if precision == "f32" else (2.0**-42, 4, 6)
    k = 1 + delta
    channel = KrausNoise([[[k, 0], [0, k]]], qubit_indices=[2], target_gates=["Identity"])
    model = NoiseModel([channel])

    def circuit(repetitions: int) -> QuantumCircuit:
        result = QuantumCircuit(3)
        result.add_X_gate(0)
        result.add_X_gate(2)
        for _ in range(repetitions):
            result.add_Identity_gate(2)
        return result

    # Each Kraus application passes Gram admission, but does not preserve exact mass.
    # After m applications the analytic mass is (1 + delta)**(2*m).
    # A f32 diagonal crosses the Python ABI as f64, without switching tolerance.
    ideal = create_density_matrix_ideal_sampler(model, device=device, precision=precision)
    standard = create_density_matrix_sampler(model, device=device, precision=precision, seed=23)
    assert ideal(circuit(inside), shots=8) == {5: 8.0}
    assert standard(circuit(inside), shots=8) == {5: 8}
    for sampler in (ideal, standard):
        with pytest.raises(BackendContractError, match="values that are not normalized"):
            sampler(circuit(outside), shots=8)


def test_density_ideal_uses_host_shot_limit_not_native_weight_limit() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    shots = 2**24 + 1
    model = NoiseModel()
    # This is two probabilities and one floating weight, not a loop of shots.
    for ideal, source in (
        (create_density_matrix_ideal_sampler, circuit),
        (create_density_matrix_ideal_state_sampler, GeneralCircuitQuantumState(1, circuit)),
    ):
        assert ideal(model, device="cpu")(source, shots=shots) == {1: float(shots)}


def test_density_sampling_passes_diagonal_not_trace_and_stops_at_first_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = QuantumCircuit(2)
    native_circuit = density_module.convert_circuit(circuit)
    model = NoiseModel()
    observed = []
    native_error = ExecutionError("diagonal readback first")
    result = np.array([0.0, 0.25, 0.75, 0.0], dtype=np.float64)
    failure = None

    def density_reply(*args, **kwargs):
        assert kwargs["device"] == "cpu" and kwargs["probabilities"] is True
        assert "pauli_terms" not in kwargs
        if failure is not None:
            raise failure
        return result, (), 0.5, native_circuit  # deliberately not the normalization divisor

    def terminal(rng, probabilities, shots):
        observed.append((probabilities.copy(), shots))
        return {1: shots}

    monkeypatch.setattr(density_module, "_density_request", density_reply)
    monkeypatch.setattr(density_module._sampling_backend, "host_sample_counts", terminal)
    sampler = create_density_matrix_sampler(model, device="cpu", seed=42)
    assert sampler(circuit, shots=5) == {1: 5}
    [(forwarded, shots)] = observed
    np.testing.assert_array_equal(forwarded, result)
    assert shots == 5
    observed.clear()

    failure = native_error
    with pytest.raises(ExecutionError) as raised:
        sampler(circuit, shots=5)
    assert raised.value is native_error
    failure = None
    result = np.array([0.0, -0.25, 1.25, 0.0], dtype=np.float64)
    with pytest.raises(BackendContractError, match="negative values"):
        sampler(circuit, shots=5)
    assert not observed


@_noise_devices
def test_single_pauli_selector_is_not_a_joint_target(device: str, precision: Precision) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    # Only q1 participates in both the selector and the two Identity gates.
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(1)
    circuit.add_Identity_gate(2)
    circuit.add_CNOT_gate(1, 0)
    state = GeneralCircuitQuantumState(3, circuit)
    flip = PauliNoise([[1]], [1.0], qubit_indices=[0, 1], target_gates=["Identity"])
    model = NoiseModel([flip])
    assert model.noises_for_gate(circuit.gates[0]) == [((1,), flip)]
    assert not model.noises_for_gate(circuit.gates[1])

    # X1 before CNOT copies the bit into q0. Misplacing it after CNOT gives key 2.
    for factory, source in (
        (create_density_matrix_ideal_sampler, circuit),
        (create_density_matrix_ideal_state_sampler, state),
        (create_density_matrix_sampler, circuit),
        (create_density_matrix_state_sampler, state),
        (create_stochastic_vector_sampler, circuit),
        (create_stochastic_vector_state_sampler, state),
    ):
        assert factory(model, device=device, precision=precision)(source, 8) == {3: 8}
    estimate = create_density_matrix_estimator(model, device=device, precision=precision)
    assert estimate(pauli_label("Z0"), state).value == -1


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_density_correlated_pauli_and_stochastic_support(precision: str) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(1)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_H_gate(1)
    correlated = NoiseModel(
        [PauliNoise([[3, 1]], [0.25], qubit_indices=[1, 0], target_gates=["CNOT"])]
    )
    independent = NoiseModel(
        [
            PhaseFlipNoise(0.25, qubit_indices=[1], target_gates=["CNOT"]),
            BitFlipNoise(0.25, qubit_indices=[0], target_gates=["CNOT"]),
        ]
    )
    tolerance = 1e-5 if precision == "f32" else 1e-10

    # Both models have identical marginals, but only one can flip a single bit.
    for model, expected in (
        (correlated, {0: 12.0, 3: 4.0}),
        (independent, {0: 9.0, 1: 3.0, 2: 3.0, 3: 1.0}),
    ):
        sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
        assert sampler(circuit, shots=16) == pytest.approx(expected, rel=tolerance)

        stochastic = create_stochastic_vector_sampler(
            model, device="cpu", precision=precision, seed=812
        )
        counts = stochastic(circuit, shots=256)
        assert sum(counts.values()) == 256
        assert counts.keys() == expected.keys()
        assert all(count > 0 for count in counts.values())


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("stochastic", [False, True], ids=["density", "stochastic"])
@pytest.mark.parametrize(("damping_first", "expected"), [(False, 0), (True, 1)])
def test_same_gate_noise_order(
    precision: str, stochastic: bool, damping_first: bool, expected: int
) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    flip = BitFlipNoise(1.0, qubit_indices=[0], target_gates=["X"])
    damp = AmplitudeDampingNoise(1.0, 0.0, qubit_indices=[0], target_gates=["X"])
    requested = [damp, flip] if damping_first else [flip, damp]
    model = NoiseModel(requested)

    # Check the resolver order before comparing the two sampler paths.
    resolved = model.noises_for_gate(circuit.gates[0])
    assert [(q, n.name) for q, n in resolved] == [((0,), n.name) for n in requested]
    if stochastic:
        sampler = create_stochastic_vector_sampler(
            model, device="cpu", precision=precision, seed=812
        )
    else:
        sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
    assert sampler(circuit, shots=8) == {expected: 8}


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("stochastic", [False, True], ids=["density", "stochastic"])
@pytest.mark.parametrize(("noisy", "expected"), [(False, 0), (True, 3)])
def test_identity_noise_boundary(
    precision: str, stochastic: bool, noisy: bool, expected: int
) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_Identity_gate(0)
    circuit.add_CNOT_gate(0, 1)
    flip = BitFlipNoise(1.0, qubit_indices=[0], target_gates=["Identity"])
    model = NoiseModel([flip] if noisy else [])

    # Dropping Identity must not move its flip past CNOT (basis 1).
    if stochastic:
        sampler = create_stochastic_vector_sampler(
            model, device="cpu", precision=precision, seed=812
        )
    else:
        sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
    assert sampler(circuit, shots=8) == {expected: 8}


@_noise_devices
@pytest.mark.parametrize("stochastic", [False, True], ids=["density", "stochastic"])
@pytest.mark.parametrize(
    ("placement", "expected"),
    [("F", 3), ("FGD", 5), ("FGM", 2), ("FDM", 6), ("FGDM", 7), ("FGMD", 5)],
)
def test_composed_noise_placement(
    device: str, precision: Precision, stochastic: bool, placement: str, expected: int
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(0)
    circuit.add_CNOT_gate(0, 1)
    noises = {
        "F": BitFlipNoise(1.0, qubit_indices=[0], target_gates=["Identity"]),
        "G": GateIntervalNoise([ResetNoise(1.0, 0.0)], 2),
        "D": DepthIntervalNoise([BitFlipNoise(1.0)], 2),
        "M": MeasurementNoise([ResetNoise(0.0, 1.0)], qubit_indices=[1]),
    }
    model = NoiseModel([noises[key] for key in placement])

    # F -> CNOT -> G (q0 only) -> D (including idle q2) -> M (q1).
    # The shared resolver must not drop G or change the overlapping D/M order.
    if stochastic:
        sampler = create_stochastic_vector_sampler(
            model, device=device, precision=precision, seed=812
        )
    else:
        sampler = create_density_matrix_ideal_sampler(model, device=device, precision=precision)

    assert sampler(circuit, shots=8) == {expected: 8}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_density_amplitude_damping(precision: str) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    noise = AmplitudeDampingNoise(0.75, excited_state_population=0.0, target_gates=["H"])
    estimator = create_density_matrix_estimator(
        NoiseModel([noise]), device="cpu", precision=precision
    )
    tolerance = 1e-5 if precision == "f32" else 1e-10

    # Swapping the environment populations leaves X unchanged but negates Z.
    assert estimator(pauli_label("X0"), state).value == pytest.approx(0.5, abs=tolerance)
    assert estimator(pauli_label("Z0"), state).value == pytest.approx(0.75, abs=tolerance)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(
    "excited, repeats, expected", [(False, 1, 12), (True, 1, 28), (False, 2, 15), (True, 2, 19)]
)
def test_density_repeated_amplitude_damping(
    precision: str, excited: bool, repeats: int, expected: int
) -> None:
    circuit = QuantumCircuit(1)
    if excited:
        circuit.add_X_gate(0)
    for _ in range(repeats):
        circuit.add_Z_gate(0)
    noise = AmplitudeDampingNoise(0.75, excited_state_population=0.25, target_gates=["Z"])
    sampler = create_density_matrix_ideal_sampler(
        NoiseModel([noise]), device="cpu", precision=precision
    )
    tolerance = 1e-5 if precision == "f32" else 1e-10

    # Expected values after repeated amplitude damping, in units of 1/64.
    counts = sampler(circuit, shots=64)
    assert counts == pytest.approx({0: 64 - expected, 1: expected}, rel=tolerance)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_density_bell_reset(precision: str) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    model = NoiseModel([MeasurementNoise([ResetNoise(1.0, 0.0)], qubit_indices=(0,))])
    sampler = create_density_matrix_ideal_sampler(model, device="cpu", precision=precision)
    estimator = create_density_matrix_estimator(model, device="cpu", precision=precision)
    state = GeneralCircuitQuantumState(2, circuit)
    tolerance = 1e-5 if precision == "f32" else 1e-10

    assert sampler(circuit, shots=100) == pytest.approx({0: 50.0, 2: 50.0}, rel=tolerance)
    # Adding the two branch amplitudes instead would give X1 = 1.
    for label, expected in (("Z0", 1), ("Z1", 0), ("X0 X1", 0), ("X1", 0)):
        assert estimator(pauli_label(label), state).value == pytest.approx(expected, abs=tolerance)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(
    "channel, rates, branch_count, diagonal, coherence",
    [
        pytest.param("reset", (0.5, 0.125), 5, (7, 1, 4, 4), 0.375, id="reset"),
        pytest.param("phase", (0.75,), 2, (8, 0, 0, 8), 0.5, id="phase"),
        pytest.param("amplitude", (0.75, 0.5), 4, (5, 3, 3, 5), 0.5, id="amplitude"),
        pytest.param("joint", (0.25, 0.5, 0.25), 6, (7, 1, 3, 5), 0.5, id="joint"),
    ],
)
def test_parameterized_damping_preserves_spectator_coherence(
    precision: str,
    channel: str,
    rates: tuple[float, ...],
    branch_count: int,
    diagonal: tuple[int, ...],
    coherence: float,
) -> None:
    # Little-endian q2 is an idle |+i>; q1,q0 carry (|00> + i|11>)/sqrt(2).
    vector = np.zeros(8, dtype=np.complex128)
    vector[[0, 3, 4, 7]] = [0.5, 0.5j, 0.5j, -0.5]
    original = vector.copy()
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(0)
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    constructor = {
        "reset": ResetNoise,
        "phase": PhaseDampingNoise,
        "amplitude": AmplitudeDampingNoise,
        "joint": PhaseAmplitudeDampingNoise,
    }[channel]
    noise = constructor(*rates, qubit_indices=(0,), target_gates=("Identity",))
    model = NoiseModel([noise])

    plan = density_noise_module._plan_noise_model(
        model, circuit, qubit_count=3, precision=precision
    )
    assert plan.channel_specs == ((0, (0,), branch_count),)
    ((boundary, targets, operators),), _ = density_noise_module._materialize_noise_plan(plan)
    assert (boundary, targets) == (0, (0,))
    assert operators.shape == (branch_count, 2, 2)
    assert operators.dtype == np.complex128
    assert operators.flags.c_contiguous
    np.testing.assert_array_equal(operators, noise.kraus_operators)

    # Compute weights from the independent transition rule, once on each q2 half.
    tolerance = 1e-5 if precision == "f32" else 1e-12
    sampler = create_density_matrix_ideal_state_sampler(model, device="cpu", precision=precision)
    weights = sampler(state, shots=32)
    assert set(weights) <= set(range(8))
    assert [weights.get(key, 0) for key in range(8)] == pytest.approx(diagonal * 2, abs=tolerance)
    estimator = create_density_matrix_estimator(model, device="cpu", precision=precision)
    z0 = (diagonal[0] - diagonal[1] + diagonal[2] - diagonal[3]) / 16
    for op, expected in (
        (PAULI_IDENTITY, 1.0),
        (pauli_label("Z0"), z0),
        (pauli_label("Z1"), 0.0),
        (pauli_label("X0 Y1"), coherence),
        (pauli_label("Y2"), 1.0),
    ):
        result = estimator(op, state)
        assert result.value == pytest.approx(expected, abs=tolerance)
        assert result.error == 0.0

    if channel == "phase":
        # Phase damping cannot flip a bit. This is a support test, not a frequency test.
        stochastic = create_stochastic_vector_state_sampler(
            model, device="cpu", precision=precision, seed=812
        )
        counts = stochastic(state, shots=64)
        assert set(counts) <= {0, 3, 4, 7}
        assert sum(counts.values()) == 64
    np.testing.assert_array_equal(state.vector, original)
    np.testing.assert_array_equal(vector, original)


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


@pytest.mark.parametrize(("device", "precision"), [("cpu", "f32"), ("cpu", "f64"), ("cuda", "f32")])
def test_density_measurement_noise_preserves_selected_qubits(
    device: str, precision: str, measurement_noise_case
) -> None:
    if device == "cuda":
        _require_cuda_density_runtime()
    circuit, model, _, expected_basis = measurement_noise_case
    sampler = create_density_matrix_ideal_sampler(model, device=device, precision=precision)

    assert sampler(circuit, shots=8) == {expected_basis: pytest.approx(8.0)}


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


@pytest.mark.parametrize("state_sampler", [False, True], ids=["circuit", "state"])
def test_density_standard_retains_real_numpy_draw_across_refusal(
    monkeypatch: pytest.MonkeyPatch, state_sampler: bool
) -> None:
    # Exercise both real public factories, the real host draw and NumPy.
    # Only native density is replaced so a bad diagonal can be delivered.
    circuit = QuantumCircuit(1)
    source = QuantumStateVector(1, vector=[1, 0], circuit=circuit) if state_sampler else circuit
    factory = (
        create_density_matrix_state_sampler if state_sampler else create_density_matrix_sampler
    )
    reference = np.random.default_rng(691)
    default_rng = np.random.default_rng
    created = []
    draws = []
    a = np.array([0.75, 0.25])
    b = np.array([0.25, 0.75])
    replies = iter((a, None, b))
    observed = []
    native = density_module.convert_circuit(circuit)

    class RecordingGenerator:
        def __init__(self, seed):
            self.actual = default_rng(seed)

        def multinomial(self, shots, probabilities, /):
            draws.append((self, shots, tuple(probabilities)))
            return self.actual.multinomial(shots, probabilities)

    def create(seed):
        generator = RecordingGenerator(seed)
        created.append(generator)
        return generator

    def density_reply(*args, **kwargs):
        reply = next(replies)
        observed.append(reply is None)
        return reply, (), 1.0, native

    def expected(shots, ps):
        counts = reference.multinomial(shots, ps)
        return {i: int(count) for i, count in enumerate(counts) if count > 0}

    monkeypatch.setattr(density_module.np.random, "default_rng", create)
    monkeypatch.setattr(density_module, "_density_request", density_reply)
    run = factory(NoiseModel(), device="cpu", precision="f64", seed=691)
    (owner,) = created

    assert run(source, 17) == expected(17, a)
    after_a = owner.actual.bit_generator.state
    assert after_a == reference.bit_generator.state
    assert run(object(), 0) == {}
    with pytest.raises(SamplerInputError):
        run(source, -1)
    with pytest.raises(BackendContractError, match="omitted probabilities"):
        run(source, 9)
    assert owner.actual.bit_generator.state == after_a
    assert observed == [False, True]
    assert draws == [(owner, 17, tuple(a))]

    assert run(source, 23) == expected(23, b)
    assert owner.actual.bit_generator.state == reference.bit_generator.state
    assert created == [owner]
    assert draws == [(owner, 17, tuple(a)), (owner, 23, tuple(b))]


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
