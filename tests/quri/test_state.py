from __future__ import annotations

import os

import numpy as np
import pytest
import qulomb_quri
import qulomb_quri.state as state_module
from qulomb import (
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb_quri import CircuitConversionError, UnsupportedStateError, evaluate_state_to_vector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    QuantumStateVector,
)


def _x_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    return circuit


def test_evaluate_circuit_quantum_state_returns_complex128_with_empty_circuit() -> None:
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cpu")

    assert isinstance(result, QuantumStateVector)
    assert result.vector.dtype == np.complex128
    np.testing.assert_allclose(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


def test_evaluate_quantum_state_vector_applies_circuit_once_and_preserves_input() -> None:
    vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=vector, circuit=_x_circuit())
    source_vector = state.vector.copy()
    source_gates = tuple(state.circuit.gates)

    result = evaluate_state_to_vector(state, device="cpu", precision="f64")

    np.testing.assert_allclose(
        result.vector,
        np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
    )
    np.testing.assert_array_equal(state.vector, source_vector)
    assert tuple(state.circuit.gates) == source_gates
    np.testing.assert_allclose(
        evaluate_state_to_vector(result, device="cpu", precision="f64").vector,
        result.vector,
    )


@pytest.mark.parametrize(
    ("precision", "expected_dtype"),
    [("f32", np.complex64), ("f64", np.complex128)],
)
def test_evaluate_quantum_state_vector_uses_selected_native_dtype(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
    expected_dtype: type[np.complex64] | type[np.complex128],
) -> None:
    conversion_calls: list[object] = []
    initial_states: list[np.ndarray | None] = []

    class FakeState:
        def _to_reusable_numpy(self, n_qubits: int) -> np.ndarray:
            assert n_qubits == 1
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert device == "cpu"
            assert precision in {"f32", "f64"}

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            del circuit
            initial_states.append(initial_state)
            return FakeState()

    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or object(),
    )
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))

    evaluate_state_to_vector(state, device="cpu", precision=precision)

    assert len(initial_states) == 1
    assert initial_states[0] is not None
    assert initial_states[0].dtype == expected_dtype
    assert initial_states[0].flags.c_contiguous
    assert initial_states[0].flags.writeable
    assert conversion_calls == [state.circuit]
    assert initial_states[0] is not state.vector
    initial_states[0][0] = 0
    np.testing.assert_array_equal(state.vector, np.array([1, 0], dtype=np.complex128))


def test_evaluate_converts_and_runs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    converted = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def _to_reusable_numpy(self, n_qubits: int) -> np.ndarray:
            assert n_qubits == 1
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cpu", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    def convert_once(circuit: object) -> object:
        conversion_calls.append(circuit)
        return converted

    monkeypatch.setattr(state_module, "convert_circuit", convert_once)
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cpu")

    assert isinstance(result, QuantumStateVector)
    assert conversion_calls == [state.circuit]
    assert run_calls == [(converted, None)]


@pytest.mark.parametrize(
    "vector",
    [
        np.array([np.nan, 0], dtype=np.complex128),
        np.array([1, 1], dtype=np.complex128),
    ],
    ids=["non-finite", "non-normalized"],
)
def test_evaluate_preserves_native_initial_state_validation(vector: np.ndarray) -> None:
    state = QuantumStateVector(1, vector=vector)

    with pytest.raises(InvalidCircuitError) as raised:
        evaluate_state_to_vector(state, device="cpu")

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


def test_evaluate_preserves_native_width_validation() -> None:
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))
    state._vector = np.array([1], dtype=np.complex128)

    with pytest.raises(InvalidCircuitError, match="shape"):
        evaluate_state_to_vector(state, device="cpu", precision="f64")


def test_quri_casts_before_admission_while_python_validates_original_dtype() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    native = CircuitBuilder(2).x(0).build()
    backing = np.full(8, np.nan + 3j, dtype=np.complex128)
    vector = backing[6::-2]
    vector[:] = (1, 1j * 2**-10, 0, 1j * 2.0**-150)
    vector.flags.writeable = False
    qsv = QuantumStateVector(2, vector=vector, circuit=circuit)

    # Revised mass is 1+2**-20 in f32, within 1e-5. The original f64 mass
    # differs from 1 by more than 1e-12. Poison in backing is not logical data.
    with pytest.raises(InvalidCircuitError, match="normalized") as native_error:
        Simulator("cpu", "f32").run(native, initial_state=vector)
    with pytest.raises(InvalidCircuitError, match="normalized") as quri_error:
        evaluate_state_to_vector(qsv, device="cpu", precision="f64")
    for error in (native_error.value, quri_error.value):
        assert (error.error_code, error.category) == ("invalid_input", "invalid")

    actual = evaluate_state_to_vector(qsv, device="cpu", precision="f32")
    assert actual.vector.dtype == np.complex128
    assert tuple(actual.circuit.gates) == ()
    np.testing.assert_array_equal(actual.vector, (1j * 2**-10, 1, 0, 0))
    np.testing.assert_array_equal(vector, (1, 1j * 2**-10, 0, 1j * 2.0**-150))
    assert not vector.flags.writeable and backing.flags.writeable


@pytest.mark.parametrize(
    ("precision", "dtype", "tail"),
    [
        ("f32", np.complex64, 0.0),
        ("f64", np.complex128, 2.0**-150),
    ],
)
def test_quri_widening_keeps_selected_precision(precision, dtype, tail) -> None:
    # 2**-150 is half the smallest positive binary32, ties-to-even gives 0.
    vector = np.array([0, 1j, 2.0**-150, 0], dtype=np.complex128)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    native = CircuitBuilder(2).x(0).build()
    with pytest.raises(UnsupportedCapabilityError, match="dtype") as rejected:
        Simulator("cpu", "f32").run(native, initial_state=vector)
    assert (rejected.value.error_code, rejected.value.category) == (
        "unsupported_capability",
        "unsupported",
    )

    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    evaluated = evaluate_state_to_vector(state, device="cpu", precision=precision)
    raw = (
        Simulator("cpu", precision)
        .run(native, initial_state=np.array([0, 1j, tail, 0], dtype=dtype))
        .to_numpy()
    )
    assert raw.dtype == dtype
    assert evaluated.vector.dtype == np.complex128
    np.testing.assert_array_equal(raw, (1j, 0, 0, tail))
    np.testing.assert_array_equal(evaluated.vector, (1j, 0, 0, tail))


def test_evaluate_rejects_unsupported_state() -> None:
    with pytest.raises(UnsupportedStateError):
        evaluate_state_to_vector(object(), device="cpu")  # type: ignore[arg-type]


def test_evaluate_rejects_invalid_precision_without_fallback() -> None:
    state = GeneralCircuitQuantumState(1, _x_circuit())

    with pytest.raises(UnsupportedCapabilityError) as raised:
        evaluate_state_to_vector(state, device="cpu", precision="invalid")

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_evaluate_quantum_state_vector_rejects_invalid_precision_without_fallback() -> None:
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))

    with pytest.raises(UnsupportedCapabilityError) as raised:
        evaluate_state_to_vector(state, device="cpu", precision="invalid")

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_evaluate_circuit_quantum_state_routes_cuda_f32_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_circuit = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def _to_reusable_numpy(self, n_qubits: int) -> np.ndarray:
            assert n_qubits == 1
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or native_circuit,
    )
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    result = evaluate_state_to_vector(state, device="cuda", precision="f32")

    assert conversion_calls == [state.circuit]
    assert run_calls == [(native_circuit, None)]
    assert result.vector.dtype == np.complex128
    np.testing.assert_array_equal(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


def test_evaluate_quantum_state_vector_routes_cuda_with_owned_f32_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    native_circuit = object()
    conversion_calls: list[object] = []
    run_calls: list[tuple[object, np.ndarray | None]] = []

    class FakeState:
        def _to_reusable_numpy(self, n_qubits: int) -> np.ndarray:
            assert n_qubits == 1
            return np.array([0, 1], dtype=np.complex64)

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def run(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> FakeState:
            run_calls.append((circuit, initial_state))
            return FakeState()

    monkeypatch.setattr(
        state_module,
        "convert_circuit",
        lambda circuit: conversion_calls.append(circuit) or native_circuit,
    )
    monkeypatch.setattr(state_module, "Simulator", FakeSimulator)
    source_vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=source_vector, circuit=_x_circuit())
    original_vector = state.vector.copy()
    original_gates = tuple(state.circuit.gates)

    result = evaluate_state_to_vector(state, device="cuda", precision="f32")

    assert conversion_calls == [state.circuit]
    assert len(run_calls) == 1
    assert run_calls[0][0] is native_circuit
    initial_state = run_calls[0][1]
    assert initial_state is not None
    assert initial_state.dtype == np.complex64
    assert initial_state.flags.c_contiguous
    assert initial_state.flags.writeable
    assert initial_state is not state.vector
    np.testing.assert_array_equal(initial_state, original_vector.astype(np.complex64))
    initial_state[0] = 0
    np.testing.assert_array_equal(state.vector, original_vector)
    assert tuple(state.circuit.gates) == original_gates
    assert result.vector.dtype == np.complex128
    np.testing.assert_array_equal(result.vector, np.array([0, 1], dtype=np.complex128))
    assert tuple(result.circuit.gates) == ()


@pytest.mark.parametrize(
    ("error_type", "precision", "error_code", "category"),
    [
        (UnsupportedCapabilityError, "f64", "unsupported_capability", "unsupported"),
        (DeviceUnavailableError, "f32", "device_unavailable", "device"),
    ],
)
def test_evaluate_cuda_propagates_initialization_errors_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error_type: type[UnsupportedCapabilityError] | type[DeviceUnavailableError],
    precision: str,
    error_code: str,
    category: str,
) -> None:
    error = error_type("CUDA initialization failed")
    simulator_calls: list[tuple[str, str]] = []

    class FailingSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            simulator_calls.append((device, precision))
            raise error

    monkeypatch.setattr(state_module, "Simulator", FailingSimulator)
    state = GeneralCircuitQuantumState(1, _x_circuit())

    with pytest.raises(error_type) as raised:
        evaluate_state_to_vector(state, device="cuda", precision=precision)

    assert raised.value is error
    assert raised.value.error_code == error_code
    assert raised.value.category == category
    assert simulator_calls == [("cuda", precision)]


def test_evaluate_cuda_preserves_malformed_circuit_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ForbiddenSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("malformed CUDA state must not construct a Simulator")

    monkeypatch.setattr(state_module, "Simulator", ForbiddenSimulator)
    malformed_circuit = type(
        "MalformedCircuit",
        (),
        {"qubit_count": 1, "gates": (type("MalformedGate", (), {"name": "UnknownGate"})(),)},
    )()
    state = GeneralCircuitQuantumState(1)
    state._circuit = malformed_circuit  # type: ignore[assignment]

    with pytest.raises(CircuitConversionError):
        evaluate_state_to_vector(state, device="cuda")


def test_evaluate_accepts_bound_parametric_circuit() -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_ParametricRY_gate(0, theta)
    bound = source.bind_parameters([np.pi])

    result = evaluate_state_to_vector(
        GeneralCircuitQuantumState(1, bound),
        device="cpu",
        precision="f64",
    )

    np.testing.assert_allclose(
        result.vector,
        np.array([0, 1], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_state_evaluation_matches_cpu_for_both_state_inputs() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_RZ_gate(0, 0.37)
    circuit_state = GeneralCircuitQuantumState(1, circuit)
    vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    vector_state = QuantumStateVector(1, vector=vector, circuit=_x_circuit())
    source_vector = vector_state.vector.copy()
    source_gates = tuple(vector_state.circuit.gates)

    for state in (circuit_state, vector_state):
        expected = evaluate_state_to_vector(state, device="cpu", precision="f32")
        actual = evaluate_state_to_vector(state, device="cuda", precision="f32")

        assert actual.vector.dtype == np.complex128
        assert tuple(actual.circuit.gates) == ()
        np.testing.assert_allclose(actual.vector, expected.vector, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(
            evaluate_state_to_vector(actual, device="cuda", precision="f32").vector,
            actual.vector,
            atol=1e-5,
            rtol=1e-5,
        )

    np.testing.assert_array_equal(vector_state.vector, source_vector)
    assert tuple(vector_state.circuit.gates) == source_gates
    actual = evaluate_state_to_vector(vector_state, device="cuda", precision="f64")
    assert actual.vector.dtype == np.complex128
    np.testing.assert_allclose(actual.vector, source_vector[::-1], atol=1e-12, rtol=0)
    print("CUDA-QURI-STATE-001 observed: CQS,QSV,f64")


def test_estimator_accepts_quantum_state_vector() -> None:
    from quri_parts.core.operator import pauli_label

    estimate = qulomb_quri.create_vector_estimator(device="cpu")(
        pauli_label("Z0"),
        QuantumStateVector(1),
    )

    assert estimate.value == 1.0 + 0.0j


@pytest.mark.requires_metal
def test_evaluate_quantum_state_vector_supports_metal_f32() -> None:
    state = QuantumStateVector(
        1,
        vector=np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128),
        circuit=_x_circuit(),
    )

    result = evaluate_state_to_vector(state, device="metal", precision="f32")

    np.testing.assert_allclose(
        result.vector,
        np.array([1j / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize(("precision", "k"), [("f32", 9), ("f64", 21)])
def test_accepted_state_is_not_normalized(precision: str, k: int) -> None:
    # Two qubits distinguish a falsely inserted identity-phase command on the
    # empty builder: it leaves the probabilities unchanged but can erase -0.0.
    values = np.array([complex(1.0, -0.0), complex(-0.0, 2.0**-k), 0, 0])
    result = evaluate_state_to_vector(
        QuantumStateVector(2, vector=values), device="cpu", precision=precision
    )
    np.testing.assert_array_equal(result.vector.view(np.uint64), values.view(np.uint64))
    assert not np.shares_memory(result.vector, values)
    repeated = evaluate_state_to_vector(result, device="cpu", precision=precision)
    assert not result.circuit.gates and not repeated.circuit.gates
    assert not repeated.vector.flags.writeable
    np.testing.assert_array_equal(repeated.vector.view(np.uint64), result.vector.view(np.uint64))
    assert not np.shares_memory(repeated.vector, result.vector)


@pytest.mark.parametrize(
    ("device", "precision", "k"),
    [
        ("cpu", "f32", 17),
        ("cpu", "f64", 40),
        pytest.param("metal", "f32", 17, marks=pytest.mark.requires_metal),
    ],
)
def test_reuse_budget_applies_only_to_returned_state(device: str, precision: str, k: int) -> None:
    # This near-unitary is admitted in both precisions. One application to |0>
    # has radial excess 2^-k, below the change budget but over the mass tolerance.
    scale = 1 + 2.0**-k
    gate = [[1j * scale, 0], [0, 1]]
    circuit = QuantumCircuit(1)
    circuit.add_UnitaryMatrix_gate([0], gate)
    source = GeneralCircuitQuantumState(1, circuit)
    basis = QuantumStateVector(1, vector=[1, 0])
    options = {"device": device, "precision": precision}
    output = evaluate_state_to_vector(source, **options)
    np.testing.assert_array_equal(output.vector, [1j, 0])
    repeated = evaluate_state_to_vector(output, **options)
    assert not output.circuit.gates and not repeated.circuit.gates
    np.testing.assert_array_equal(repeated.vector.view(np.uint64), output.vector.view(np.uint64))
    single = qulomb_quri.create_vector_overlap_estimator(**options)
    weighted = qulomb_quri.create_vector_overlap_weighted_sum_estimator(**options)
    assert single(source, basis).value == scale**2
    assert weighted([source], [basis], [1j]).value == 1j * scale**2
    if device == "cpu":
        with qulomb_quri.create_vector_estimator(**options) as estimate:
            assert estimate(PAULI_IDENTITY, source).value == scale**2
    with pytest.raises(InvalidCircuitError, match="normalized"):
        evaluate_state_to_vector(QuantumStateVector(1, vector=[1j * scale, 0]), **options)
    # Twice is too far: preserving the phase is no excuse to hide this change.
    circuit.add_UnitaryMatrix_gate([0], gate)
    with pytest.raises(ExecutionError) as error:
        evaluate_state_to_vector(GeneralCircuitQuantumState(1, circuit), **options)
    assert (error.value.error_code, error.value.category) == ("backend_execution_failed", "runtime")


@pytest.mark.parametrize(
    ("precision", "imag", "angle"),
    [("f32", 0.0031622, 0.03), ("f64", 0.99993e-6, 1.28)],
)
def test_near_boundary_rotation_allows_same_precision_reuse(precision, imag, angle):
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, angle)
    state = QuantumStateVector(1, vector=[1, 1j * imag], circuit=circuit)
    result = evaluate_state_to_vector(state, device="cpu", precision=precision)
    repeated = evaluate_state_to_vector(result, device="cpu", precision=precision)
    np.testing.assert_array_equal(repeated.vector, result.vector)
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    expected = np.array([c - 1j * imag * s, s + 1j * imag * c]) / np.sqrt(1 + imag**2)
    np.testing.assert_allclose(
        result.vector, expected, atol=1e-5 if precision == "f32" else 1e-12, rtol=0
    )


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_named_rotation_repairs_only_the_returned_state() -> None:
    # QURI's generic unitary matrix is an f64 payload. Exercise a named gate
    # supported by CUDA f32 instead, with an accepted input near the norm limit.
    angle, imag = 0.03, 0.0031622
    initial = np.array([1, 1j * imag], dtype=np.complex64)
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, angle)
    source = QuantumStateVector(1, vector=initial, circuit=circuit)
    options = {"device": "cuda", "precision": "f32"}
    accepted = evaluate_state_to_vector(QuantumStateVector(1, vector=initial), **options)
    np.testing.assert_array_equal(accepted.vector, initial)

    native = Simulator(**options).run(qulomb_quri.convert_circuit(circuit), initial_state=initial)
    raw = native.to_numpy().astype(np.complex128)
    with pytest.raises(InvalidCircuitError, match="normalized"):
        evaluate_state_to_vector(QuantumStateVector(1, vector=raw), **options)
    reusable = evaluate_state_to_vector(source, **options)
    assert 0 < np.linalg.norm(reusable.vector - raw) <= 1e-5
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    expected = np.array([c - 1j * imag * s, s + 1j * imag * c]) / np.sqrt(1 + imag**2)
    np.testing.assert_allclose(reusable.vector, expected, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(
        evaluate_state_to_vector(reusable, **options).vector, reusable.vector
    )

    basis = QuantumStateVector(1, vector=[1, 0])
    raw_overlap = abs(complex(raw[0])) ** 2
    single = qulomb_quri.create_vector_overlap_estimator(**options)
    weighted = qulomb_quri.create_vector_overlap_weighted_sum_estimator(**options)
    assert single(source, basis).value == pytest.approx(raw_overlap, abs=1e-14, rel=0)
    assert weighted([source], [basis], [1 + 2j]).value == pytest.approx(
        (1 + 2j) * raw_overlap, abs=1e-14, rel=0
    )
    native_copy = native._to_reusable_numpy(1)
    np.testing.assert_array_equal(native_copy, reusable.vector)
    np.testing.assert_array_equal(native.to_numpy_view(), raw)
    assert not np.shares_memory(native_copy, native.to_numpy_view())


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_cuda_repair_must_also_pass_its_f32_mass_check() -> None:
    # Moving the peak to the first basis index changes what the CUDA f32
    # sequential sum can resolve. Normalizing in f64 alone is insufficient.
    n_qubits = 12
    initial = np.full(1 << n_qubits, 8e-5, dtype=np.complex64)
    initial[-1] = np.float32(0.9999918937683105)
    circuit = QuantumCircuit(n_qubits)
    for target in range(n_qubits):
        circuit.add_X_gate(target)
    circuit.add_RY_gate(0, 0.002)
    options = {"device": "cuda", "precision": "f32"}
    native = Simulator(**options).run(qulomb_quri.convert_circuit(circuit), initial_state=initial)
    assert 1e-5 < native.norm() - 1 < 2e-5
    source = QuantumStateVector(n_qubits, vector=initial, circuit=circuit)
    with pytest.raises(ExecutionError) as error:
        evaluate_state_to_vector(source, **options)
    assert (error.value.error_code, error.value.category) == ("backend_execution_failed", "runtime")


@pytest.mark.parametrize(("precision", "dtype"), [("f32", np.complex64), ("f64", np.complex128)])
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("values", [[0, 1, 0, 0], [0.6, 0, 0.8j, 0]])
def test_run_circuit_preserves_initial_amplitudes(precision, dtype, empty, values) -> None:
    circuit = QuantumCircuit(2)
    if not empty:
        circuit.add_X_gate(0)
    initial = np.array(values, dtype=np.complex128)
    expected = evaluate_state_to_vector(
        QuantumStateVector(2, vector=initial, circuit=circuit), device="cpu", precision=precision
    )
    actual = qulomb_quri.run_circuit(circuit, initial, device="cpu", precision=precision)
    assert actual.dtype == dtype
    assert not np.shares_memory(actual, initial)
    np.testing.assert_array_equal(initial, values)
    np.testing.assert_allclose(actual, expected.vector)
    np.testing.assert_allclose(actual, initial if empty else initial[[1, 0, 3, 2]])


@pytest.mark.parametrize("initial", [[1, 0], [[1, 0], [0, 0]], [0, 0, 1, 1]])
def test_run_circuit_rejects_invalid_initial_state(initial) -> None:
    with pytest.raises(InvalidCircuitError):
        qulomb_quri.run_circuit(QuantumCircuit(2), initial, device="cpu")


@pytest.mark.parametrize("measured", [{}, {0: 0}, {1: 1}, {0: 0, 1: 1}, {1: 1, 0: 1}])
def test_bell_marginal_probability(measured) -> None:
    vector = np.array([1, 0, 0, 1j]) / np.sqrt(2)
    expected = sum(0.5 for bit in (0, 1) if all(value == bit for value in measured.values()))
    assert qulomb_quri.get_marginal_probability(vector, measured) == pytest.approx(expected)


@pytest.mark.parametrize("measured", [{}, {2: 1, 0: 0}, {0: 1, 2: 0}, {1: 0}])
def test_marginal_probability_sums_matching_basis_masses(measured) -> None:
    vector = np.arange(8) + 1j
    expected = sum(
        abs(amplitude) ** 2
        for basis, amplitude in enumerate(vector)
        if all((basis >> index) & 1 == value for index, value in measured.items())
    )
    assert qulomb_quri.get_marginal_probability(vector, measured) == pytest.approx(expected)


@pytest.mark.parametrize("measured", [{-1: 0}, {2: 1}, {0: 2}, {1: -1}, {0: 0.5}, {0.5: 0}])
def test_marginal_probability_rejects_invalid_measurements(measured) -> None:
    with pytest.raises(ValueError):
        qulomb_quri.get_marginal_probability([1, 0, 0, 0], measured)


@pytest.mark.parametrize("vector", [[], [1, 0, 0], [[1, 0], [0, 0]]])
def test_marginal_probability_rejects_invalid_vector_shape(vector) -> None:
    with pytest.raises(ValueError):
        qulomb_quri.get_marginal_probability(vector, {})


@pytest.mark.parametrize(
    "device", os.environ.get("QULOMB_TEST_PRECISION_DEVICES", "cpu").split(",")
)
@pytest.mark.parametrize(("precision", "tol"), [("f32", 2e-6), ("f64", 1e-13)])
def test_overlap_reentry_across_folded_rows(device: str, precision: str, tol: float) -> None:
    # 2048 lanes require an eight-way stage before the final block.
    options = {"device": device, "precision": precision}
    vector = np.zeros(4096, dtype=np.complex128)
    vector[[0, 257, 2048, 4095]] = [0.5, 0.5j, -0.5j, -0.5]
    circuit = QuantumCircuit(12)
    circuit.add_X_gate(11)
    state = QuantumStateVector(12, vector=vector, circuit=circuit)
    returned = evaluate_state_to_vector(state, **options)
    np.testing.assert_allclose(returned.vector, np.roll(vector, 2048), atol=tol, rtol=0)
    basis = GeneralCircuitQuantumState(12)
    weighted = qulomb_quri.create_vector_overlap_weighted_sum_estimator(**options)
    # Reusing a previous bra, dropping a pair or forgetting conjugation changes the result.
    assert weighted([state, returned], [returned, basis], [1j, -3]).value == pytest.approx(
        1j - 0.75, abs=tol
    )
    assert weighted([state, returned], [basis, returned], [1j, -3]).value == pytest.approx(
        0.25j - 3, abs=tol
    )
