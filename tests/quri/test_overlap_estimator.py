from __future__ import annotations

import os
from fractions import Fraction

import numpy as np
import pytest
import qulomb.simulator as simulator_module
import qulomb_quri.estimator as estimator_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
)
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    UnsupportedStateError,
    create_vector_overlap_estimator,
    create_vector_overlap_weighted_sum_estimator,
)
from quri_parts.circuit import (
    LinearMappedParametricQuantumCircuit,
    ParametricQuantumCircuit,
    QuantumCircuit,
)
from quri_parts.core.estimator import create_parametric_overlap_weighted_sum_estimator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vector_overlap_is_exact_squared_magnitude_for_complex_states(
    precision: str,
) -> None:
    zero = QuantumStateVector(1, vector=[1, 0])
    one = QuantumStateVector(1, vector=[0, 1])
    ket = QuantumStateVector(1, vector=[np.sqrt(0.75), 0.5j])
    phase_shifted_ket = QuantumStateVector(1, vector=np.exp(0.73j) * np.asarray(ket.vector))
    estimate = create_vector_overlap_estimator(device="cpu", precision=precision)

    same = estimate(zero, zero)
    orthogonal = estimate(zero, one)
    partial = estimate(QuantumStateVector(1, vector=[1, 0]), ket)
    phase_shifted = estimate(QuantumStateVector(1, vector=[1, 0]), phase_shifted_ket)

    assert same.value == pytest.approx(1.0)
    assert orthogonal.value == pytest.approx(0.0)
    assert partial.value == pytest.approx(0.75)
    assert phase_shifted.value == pytest.approx(0.75)
    assert all(item.error == 0.0 for item in (same, orthogonal, partial, phase_shifted))
    assert isinstance(partial.value, float)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(("phase", "expected"), [(1j, 1.0), (-1j, 0.0)])
def test_vector_overlap_requires_conjugation(
    precision: str, phase: complex, expected: float
) -> None:
    # Without conjugation the two overlaps are interchanged.
    bra = QuantumStateVector(1, vector=np.array([1, 1j]) / np.sqrt(2))
    ket = QuantumStateVector(1, vector=np.array([1, phase]) / np.sqrt(2))
    result = create_vector_overlap_estimator(device="cpu", precision=precision)(ket, bra)
    assert result.value == pytest.approx(expected)
    assert result.error == 0.0


@pytest.mark.parametrize(("precision", "dtype"), [("f32", np.complex64), ("f64", np.complex128)])
def test_vector_overlap_evaluates_initial_vector_and_circuit_once_without_mutation(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
    dtype,
) -> None:
    initial_vector = np.asarray([np.sqrt(0.6), 1j * np.sqrt(0.4)], dtype=np.complex128)
    initial_before = initial_vector.copy()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=initial_vector, circuit=circuit)
    state_vector_before = np.asarray(state.vector).copy()
    gates_before = state.circuit.gates
    bra = QuantumStateVector(1, vector=[1, 0])
    calls: list[object] = []
    materialized = []
    evaluate = estimator_module._evaluate

    def track_evaluation(state_input, *, device: str, precision: str = "f32"):
        calls.append(state_input)
        result = evaluate(state_input, device=device, precision=precision)
        materialized.append(result.vector)
        return result

    monkeypatch.setattr(estimator_module, "_evaluate", track_evaluation)
    estimate = create_vector_overlap_estimator(device="cpu", precision=precision)(state, bra)

    assert estimate.value == pytest.approx(0.4)
    assert len(calls) == 2
    assert calls[0] is state
    assert calls[1] is bra
    # X exchanges the two basis values; it does not change +i to -i.
    # The real native readback and locked QURI getter preserve that ordering.
    for actual, expected in zip(
        materialized, ([1j * np.sqrt(0.4), np.sqrt(0.6)], [1, 0]), strict=True
    ):
        assert actual.shape == (2,) and actual.dtype == np.complex128
        assert not actual.flags.writeable
        np.testing.assert_array_equal(
            actual, np.asarray(expected, dtype=dtype).astype(np.complex128)
        )
    np.testing.assert_array_equal(initial_vector, initial_before)
    np.testing.assert_array_equal(state.vector, state_vector_before)
    assert state.circuit.gates == gates_before


def test_weighted_overlap_sums_complex_weights_and_allows_different_pair_widths() -> None:
    kets = [
        QuantumStateVector(1, vector=[1, 0]),
        QuantumStateVector(2, vector=[1, 0, 0, 0]),
    ]
    bras = [
        QuantumStateVector(1, vector=[1, 0]),
        QuantumStateVector(2, vector=[np.sqrt(0.75), 0, 0.5, 0]),
    ]
    weights = [1 + 2j, -0.5j]

    estimate = create_vector_overlap_weighted_sum_estimator(device="cpu")(kets, bras, weights)

    assert estimate.value == pytest.approx(1 + 1.625j)
    assert estimate.error == 0.0


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("reverse", [False, True])
def test_weighted_overlap_requires_conjugation(precision: str, reverse: bool) -> None:
    # Only the weight paired with +Y contributes.
    plus = QuantumStateVector(1, vector=np.array([1, 1j]) / np.sqrt(2))
    minus = QuantumStateVector(1, vector=np.array([1, -1j]) / np.sqrt(2))
    bras, weights = [plus, minus], [1 + 2j, -3 + 4j]
    if reverse:
        bras.reverse()
        weights.reverse()
    estimate = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    result = estimate([plus, plus], bras, weights)
    swapped = estimate([plus, plus], bras, weights[::-1])
    assert result.value == pytest.approx(1 + 2j)
    assert swapped.value == pytest.approx(-3 + 4j)
    assert result.error == swapped.error == 0.0


@pytest.mark.parametrize(("precision", "k"), [("f32", 9), ("f64", 21)])
def test_overlap_uses_represented_amplitudes_and_pair_order(
    precision: str, k: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Dyadic amplitudes; the squared overlap is a mass squared, not a probability cap.
    state = QuantumStateVector(1, vector=[1, 1j * 2**-k])
    zero = GeneralCircuitQuantumState(1)
    single = create_vector_overlap_estimator(device="cpu", precision=precision)
    mass = 1 + Fraction(1, 4**k)
    expected = float(mass**2)
    assert single(state, state).value == expected
    assert single(state, zero).value == single(zero, state).value == 1.0

    evaluate = estimator_module._evaluate
    calls: list[object] = []

    def track(value, **kwargs):
        calls.append(value)
        return evaluate(value, **kwargs)

    monkeypatch.setattr(estimator_module, "_evaluate", track)
    weighted = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    result = weighted([state, zero], [state, state], [1j, 1])
    assert result.value == complex(1, expected)
    assert result.error == 0.0
    assert calls == [state, state, zero, state]

    calls.clear()
    invalid = QuantumStateVector(1, vector=[1, 1])
    with pytest.raises(InvalidCircuitError, match="normalized"):
        weighted([state, zero, state], [zero, invalid, state], [0, 0, 1])
    assert calls == [state, zero, zero, invalid]


def test_weighted_overlap_empty_and_invalid_inputs_do_not_evaluate_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def reject_evaluation(state, *, device: str, precision: str = "f32"):
        calls.append(state)
        raise AssertionError("invalid or empty inputs must not evaluate a state")

    monkeypatch.setattr(estimator_module, "_evaluate", reject_evaluation)
    single = create_vector_overlap_estimator(device="cuda", precision="f32")
    estimate = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")

    empty = estimate([], [], [])
    assert empty.value == 0j
    assert empty.error == 0.0

    with pytest.raises(ValueError, match="qubit counts"):
        single(QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(2, vector=[1, 0, 0, 0]))
    with pytest.raises(ValueError, match="same length"):
        estimate([QuantumStateVector(1, vector=[1, 0])], [], [1 + 0j])
    with pytest.raises(ValueError, match="qubit counts"):
        estimate(
            [QuantumStateVector(1, vector=[1, 0])],
            [QuantumStateVector(2, vector=[1, 0, 0, 0])],
            [1 + 0j],
        )
    with pytest.raises(ValueError, match="qubit counts"):
        estimate(
            [QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(1, vector=[1, 0])],
            [QuantumStateVector(1, vector=[1, 0]), QuantumStateVector(2, vector=[1, 0, 0, 0])],
            [1 + 0j, 1 + 0j],
        )

    # A later unsupported state wins over a native failure on the first row.
    bad = QuantumStateVector(1, vector=[1, 1])
    with pytest.raises(UnsupportedStateError):
        estimate([bad, bad], [bad, object()], [1, 0])
    with pytest.raises(ValueError, match="same length"):
        estimate([object()], [bad], [])

    assert calls == []


@pytest.mark.parametrize(
    "error_type",
    [
        DeviceUnavailableError,
        UnsupportedCapabilityError,
        UnsupportedGateError,
        CircuitConversionError,
        ExecutionError,
    ],
)
def test_cuda_overlap_propagates_errors_without_backend_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[Exception],
) -> None:
    ket = QuantumStateVector(1, vector=[1, 0])
    bra = QuantumStateVector(1, vector=[np.sqrt(0.75), 0.5j])
    error = error_type("CUDA overlap failed")
    calls: list[tuple[str, str]] = []

    def fail_preparation(*, device: str, precision: str):
        calls.append((device, precision))
        if device != "cuda" or precision != "f32":
            raise AssertionError("CUDA overlap must not fall back to another backend or precision")
        raise error

    monkeypatch.setattr(estimator_module, "Simulator", fail_preparation)
    exact = create_vector_overlap_estimator(device="cuda", precision="f32")
    with pytest.raises(error_type) as raised:
        exact(ket, bra)
    assert raised.value is error
    assert calls == [("cuda", "f32")]

    calls.clear()
    weighted = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")
    with pytest.raises(error_type) as raised:
        weighted([ket], [bra], [1 + 2j])
    assert raised.value is error
    assert calls == [("cuda", "f32")]


@pytest.mark.parametrize(
    ("weighted", "code", "requested", "limit"),
    [
        (False, "resource_limit_exceeded", 32, 31),
        (True, "resource_limit_exceeded", 32, 31),
        (True, "resource_allocation_failed", 64, None),
    ],
)
def test_overlap_keeps_typed_failure_from_ordinary_run(
    monkeypatch: pytest.MonkeyPatch, weighted: bool, code: str, requested: int, limit: int | None
) -> None:
    # The first weighted pair and the second ket really execute on the CPU.
    # Inject only the failing bra below the public Simulator translator; this
    # test does not ask an allocator or a GPU to fail.
    class AllocationFailure(RuntimeError):
        pass

    failure = AllocationFailure("untrusted native diagnostic")
    failure.error_code = code
    failure.requested_bytes = requested
    if limit is not None:
        failure.limit_bytes = limit
    native = simulator_module.NativeSimulator
    actual_runs = []
    constructed = []

    class FailingRun:
        def __init__(self, device, precision):
            constructed.append((device, precision))
            assert (device, precision) == ("cpu", "f64")
            self.original = native(device, precision)

        def run(self, circuit, kind, basis, state32, state64):
            assert kind == "f64_statevector" and state32 is None
            actual_runs.append(tuple(state64))
            if len(actual_runs) == (4 if weighted else 2):
                raise failure
            return self.original.run(circuit, kind, basis, state32, state64)

    def unexpected_result(**kwargs):
        pytest.fail(f"partial overlap published: {kwargs}")

    monkeypatch.setattr(estimator_module, "ExactEstimate", unexpected_result)
    monkeypatch.setattr(simulator_module, "NativeSimulator", FailingRun)
    zero = QuantumStateVector(1, vector=[1, 0])
    phase = QuantumStateVector(1, vector=[1, 1j * 2**-21])
    later = QuantumStateVector(1, vector=[0, 1])
    with pytest.raises(ExecutionError) as caught:
        if weighted:
            estimate = create_vector_overlap_weighted_sum_estimator(device="cpu", precision="f64")
            estimate([zero, phase, later], [zero, zero, later], [2 + 3j, 1, -1j])
        else:
            estimate = create_vector_overlap_estimator(device="cpu", precision="f64")
            estimate(phase, zero)
    error = caught.value
    assert (error.error_code, error.category) == (code, "resource")
    assert (error.requested_bytes, error.limit_bytes) == (requested, limit)
    assert error.__cause__ is failure
    assert str(error) == code.replace("_", " ")
    expected = [tuple(phase.vector), tuple(zero.vector)]
    if weighted:
        expected = [tuple(zero.vector), tuple(zero.vector), *expected]
    assert actual_runs == expected
    assert constructed == [("cpu", "f64")] * len(expected)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_quri_parametric_weighted_overlap_helper_binds_parameters(
    precision: str,
) -> None:
    circuit = LinearMappedParametricQuantumCircuit(1)
    theta = circuit.add_parameter("theta")
    circuit.add_ParametricRY_gate(0, theta)
    state = ParametricCircuitQuantumState(1, circuit)
    base = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    estimator = create_parametric_overlap_weighted_sum_estimator(base)

    result = estimator(
        (state, [[0.0], [np.pi]]),
        (state, [[np.pi], [np.pi]]),
        [1 + 1j, -2j],
    )

    assert result.value == pytest.approx(-2j)
    assert result.error == 0.0


@pytest.mark.parametrize(("precision", "atol"), [("f32", 3e-7), ("f64", 1e-12)])
def test_parametric_overlap_keeps_independent_angles_and_weights(precision, atol):
    ket_circuit = LinearMappedParametricQuantumCircuit(1)
    alpha = ket_circuit.add_parameter("alpha")
    ket_circuit.add_X_gate(0)
    ket_circuit.add_ParametricRY_gate(0, alpha)
    ket_circuit.add_S_gate(0)
    ket = ParametricCircuitQuantumState(1, ket_circuit)
    bra_circuit = LinearMappedParametricQuantumCircuit(1)
    beta = bra_circuit.add_parameter("beta")
    bra_circuit.add_ParametricRY_gate(0, beta)
    bra_circuit.add_S_gate(0)
    bra = ParametricQuantumStateVector(1, bra_circuit, np.array([0, 1j], dtype=np.complex128))

    # Both act on |1> (bra with an irrelevant global i). Common S cancels in
    # the conjugate product: squared overlaps are cos²((alpha-beta)/2).
    # Thus the three positional scores are 1, 1/4 and 0.
    base = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    estimate = create_parametric_overlap_weighted_sum_estimator(base)(
        (ket, [[np.pi / 3], [np.pi], [0.0]]),
        (bra, [[np.pi / 3], [np.pi / 3], [np.pi]]),
        [2 + 3j, -4 + 2j, 7 - 1j],
    )
    assert estimate.value == pytest.approx(1 + 3.5j, abs=atol, rel=0)
    assert estimate.error == 0.0
    np.testing.assert_array_equal(bra.vector, [0, 1j])


def test_parametric_overlap_late_bra_bind_error_precedes_base_call():
    circuit = ParametricQuantumCircuit(1)
    circuit.add_ParametricRY_gate(0)
    state = ParametricCircuitQuantumState(1, circuit)
    base = create_vector_overlap_weighted_sum_estimator(device="not-a-device")
    calls = []

    def observe(kets, bras, weights):
        calls.append((kets, bras, weights))
        return base(kets, bras, weights)

    estimate = create_parametric_overlap_weighted_sum_estimator(observe)
    with pytest.raises(ValueError, match="parameter count"):
        estimate((state, [[0.0], [1.0]]), (state, [[1.0], [1.0, 2.0]]), [1, 2])
    assert calls == []


@pytest.mark.parametrize(("precision", "dtype"), [("f32", np.complex64), ("f64", np.complex128)])
def test_weighted_raw_generations(monkeypatch, precision, dtype):
    # The same QSV occurs three times, including both sides of a zero-weight row.
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=[1, 0], circuit=circuit)
    zero = GeneralCircuitQuantumState(1)
    run = simulator_module.Simulator.run
    raw = simulator_module.StateVector.to_numpy
    inputs, owners, arrays = [], [], []

    def observe_run(self, circuit, initial_state):
        inputs.append(initial_state)
        owner = run(self, circuit, initial_state)
        owners.append(owner)
        return owner

    def observe_raw(self):
        assert self is owners[len(arrays)]
        arrays.append(raw(self))
        return arrays[-1]

    def reject_repair(*args):
        pytest.fail("overlap requested reusable state correction")

    monkeypatch.setattr(simulator_module.Simulator, "run", observe_run)
    monkeypatch.setattr(simulator_module.StateVector, "to_numpy", observe_raw)
    monkeypatch.setattr(simulator_module.StateVector, "_to_reusable_numpy", reject_repair)
    estimate = create_vector_overlap_weighted_sum_estimator(device="cpu", precision=precision)
    result = estimate([state, zero, state], [state, zero, zero], [0, 2j, 7])
    assert (result.value, result.error) == (2j, 0.0)
    assert len({id(owner._native) for owner in owners}) == len(arrays) == 6
    assert [i for i, x in enumerate(inputs) if x is not None] == [0, 1, 4]
    copies = [x for x in inputs if x is not None]
    for i, x in enumerate(copies):
        assert x.dtype == dtype and x.flags.c_contiguous
        assert not any(np.shares_memory(x, y) for y in [state.vector, *copies[:i]])
    for i, x in enumerate(arrays):
        assert x.dtype == dtype
        assert not any(np.shares_memory(x, y) for y in arrays[:i])
        np.testing.assert_array_equal(x, [0, 1] if i in (0, 1, 4) else [1, 0])


@pytest.mark.requires_metal
def test_vector_overlap_runs_on_metal_f32() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    ket = GeneralCircuitQuantumState(1, circuit)
    bra = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    estimate = create_vector_overlap_estimator(device="metal", precision="f32")(ket, bra)

    assert estimate.value == pytest.approx(0.5, abs=1e-5)
    assert estimate.error == 0.0


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_overlap_f32_matches_cpu_for_circuit_and_vector_states() -> None:
    zero = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    x_circuit = QuantumCircuit(1)
    x_circuit.add_X_gate(0)
    one = GeneralCircuitQuantumState(1, x_circuit)
    superposition_circuit = QuantumCircuit(1)
    superposition_circuit.add_H_gate(0)
    superposition_circuit.add_S_gate(0)
    superposition = GeneralCircuitQuantumState(1, superposition_circuit)
    initial_vector = np.array([np.sqrt(0.6), 1j * np.sqrt(0.4)], dtype=np.complex128)
    vector_circuit = QuantumCircuit(1)
    vector_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(1, vector=initial_vector, circuit=vector_circuit)
    initial_before = vector_state.vector.copy()
    gates_before = tuple(vector_state.circuit.gates)

    cpu = create_vector_overlap_estimator(device="cpu", precision="f32")
    cuda = create_vector_overlap_estimator(device="cuda", precision="f32")
    cases = (
        (zero, zero, 1.0),
        (zero, one, 0.0),
        (zero, superposition, 0.5),
        (zero, vector_state, 0.4),
        (vector_state, vector_state, 1.0),
    )
    for ket, bra, expected in cases:
        cpu_estimate = cpu(ket, bra)
        cuda_estimate = cuda(ket, bra)
        assert cuda_estimate.value == pytest.approx(cpu_estimate.value, abs=1e-5, rel=1e-5)
        assert cuda_estimate.value == pytest.approx(expected, abs=1e-5, rel=1e-5)
        assert cuda_estimate.error == 0.0

    weighted = create_vector_overlap_weighted_sum_estimator(device="cuda", precision="f32")
    weighted_estimate = weighted(
        [zero, vector_state],
        [superposition, zero],
        [1 + 2j, -0.5j],
    )
    assert weighted_estimate.value == pytest.approx(0.5 + 0.8j, abs=1e-5, rel=1e-5)
    assert weighted_estimate.error == 0.0

    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    parametric_state = ParametricCircuitQuantumState(1, parametric_circuit)
    parametric_weighted = create_parametric_overlap_weighted_sum_estimator(weighted)
    parametric_estimate = parametric_weighted(
        (parametric_state, [[0.0], [np.pi]]),
        (parametric_state, [[np.pi], [np.pi]]),
        [1 + 1j, -2j],
    )
    assert parametric_estimate.value == pytest.approx(-2j, abs=1e-5, rel=1e-5)
    assert parametric_estimate.error == 0.0
    np.testing.assert_array_equal(vector_state.vector, initial_before)
    assert tuple(vector_state.circuit.gates) == gates_before
    print("CUDA-QURI-OVERLAP-001 observed: CQS,QSV,f32,weighted,error-zero,no-mutation")


@pytest.mark.parametrize("device", ["cuda", "vulkan"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_gpu_overlap_reduces_complex_amplitudes_before_readback(
    device: str, precision: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1":
        pytest.skip("requires the CUDA host-evidence gate")
    if device == "vulkan" and not os.environ.get("QULOMB_VULKAN_ADAPTER"):
        pytest.skip("requires a physical Vulkan adapter")

    rng = np.random.default_rng(1140)
    width = 13
    amplitudes = rng.normal(size=2**width) + 1j * rng.normal(size=2**width)
    amplitudes /= np.linalg.norm(amplitudes)
    ket = QuantumStateVector(width, vector=amplitudes)
    bra = QuantumStateVector(width, vector=amplitudes * np.exp(0.71j))
    tolerance = 1e-5 if precision == "f32" else 1e-12
    cpu = create_vector_overlap_estimator(device="cpu", precision=precision)(ket, bra)
    simulator = simulator_module.Simulator(device=device, precision=precision)
    with (
        simulator._prepare_state(*estimator_module._convert_state(ket, precision)) as k,
        simulator._prepare_overlap_bra(k, *estimator_module._convert_state(bra, precision)) as b,
    ):
        assert k._inner_product(b) == pytest.approx(np.exp(-0.71j), abs=tolerance, rel=tolerance)
        assert k._accounting()["actual_readback_bytes"] == (8 if precision == "f32" else 16)
        assert b._accounting()["actual_readback_bytes"] == 0

    def reject_readback(*args, **kwargs):
        pytest.fail("GPU overlap attempted full state readback")

    monkeypatch.setattr(simulator_module.Simulator, "run", reject_readback)
    single = create_vector_overlap_estimator(device=device, precision=precision)
    weighted = create_vector_overlap_weighted_sum_estimator(device=device, precision=precision)
    assert single(ket, bra).value == pytest.approx(cpu.value, abs=tolerance, rel=tolerance)
    assert weighted([ket, bra], [bra, ket], [1j, -2]).value == pytest.approx(
        (1j - 2) * cpu.value, abs=tolerance, rel=tolerance
    )
    assert weighted([], [], []).value == 0j
    with pytest.raises(ValueError, match="same length"):
        weighted([ket], [], [1])
