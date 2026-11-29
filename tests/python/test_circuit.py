from __future__ import annotations

from collections.abc import Callable
from numbers import Real
from typing import Literal

import numpy as np
import pytest
from qulomb import Circuit, ExecutionError, InvalidCircuitError
from qulomb import circuit as circuit_module
from qulomb.circuit import CircuitBuilder

ScalarGateCall = Callable[[CircuitBuilder, object], CircuitBuilder]


@pytest.mark.parametrize("n_clbits", [True, 1.5, -1])
def test_classical_width_rejects_bool_non_integer_and_negative(n_clbits: object) -> None:
    with pytest.raises(InvalidCircuitError) as raised:
        CircuitBuilder(1, n_clbits=n_clbits).build()  # type: ignore[arg-type]
    assert raised.value.error_code == "invalid_input"


@pytest.mark.parametrize(
    ("targets", "cbits"),
    [
        ([], []),
        ([0], [0, 1]),
        ([0, 0], [0, 1]),
        ([0, 1], [0, 0]),
        ([0.5], [0]),
        ([True], [0]),
        ([2], [0]),
        ([0], [0.5]),
        ([0], [True]),
        ([0], [2]),
    ],
    ids=[
        "empty",
        "unequal",
        "duplicate-target",
        "duplicate-cbit",
        "non-integer-target",
        "bool-target",
        "target-range",
        "non-integer-cbit",
        "bool-cbit",
        "cbit-range",
    ],
)
def test_measurement_validation_uses_invalid_circuit_taxonomy(
    targets: object,
    cbits: object,
) -> None:
    with pytest.raises(InvalidCircuitError) as raised:
        CircuitBuilder(2, n_clbits=2).measure(targets, cbits).build()  # type: ignore[arg-type]
    assert raised.value.error_code == "invalid_input"


class _RuntimeErrorReal:
    def __float__(self) -> float:
        raise RuntimeError("boom")


Real.register(_RuntimeErrorReal)


class _StatefulFloatReal:
    def __init__(self) -> None:
        self._calls = 0

    def __float__(self) -> float:
        self._calls += 1
        if self._calls == 1:
            return 0.5
        raise RuntimeError("boom")


Real.register(_StatefulFloatReal)


class _ClassAccessError:
    @property
    def __class__(self) -> type[object]:
        raise RuntimeError("boom")


class _HostileArray:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        del dtype, copy
        raise self._error


class _ResourceFailure(RuntimeError):
    def __init__(self, requested_bytes: int) -> None:
        super().__init__("allocator details must not leak")
        self.error_code = "resource_allocation_failed"
        self.requested_bytes = requested_bytes


class _ResourceFailureBuilder:
    def __init__(self, n_qubits: int, n_clbits: int = 0) -> None:
        del n_qubits, n_clbits

    def x(self, target: int) -> None:
        del target
        raise _ResourceFailure(64)

    def build(self) -> object:
        raise _ResourceFailure(128)


@pytest.mark.parametrize(
    ("operation", "requested_bytes"),
    [("append", 64), ("build", 128)],
)
def test_native_resource_failures_are_public_execution_errors(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
    requested_bytes: int,
) -> None:
    monkeypatch.setattr(circuit_module, "NativeCircuitBuilder", _ResourceFailureBuilder)

    with pytest.raises(ExecutionError, match=r"^resource allocation failed$") as raised:
        builder = CircuitBuilder(1)
        if operation == "append":
            builder.x(0)
        else:
            builder.build()

    assert raised.value.error_code == "resource_allocation_failed"
    assert raised.value.category == "resource"
    assert raised.value.requested_bytes == requested_bytes
    assert "allocator details" not in str(raised.value)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize(
    ("gate", "parameter", "apply_gate"),
    [
        ("rx", "angle", lambda circuit, value: circuit.rx(0, value)),
        ("ry", "angle", lambda circuit, value: circuit.ry(0, value)),
        ("rz", "angle", lambda circuit, value: circuit.rz(0, value)),
        ("u1", "lambda", lambda circuit, value: circuit.u1(0, value)),
        ("u2", "phi", lambda circuit, value: circuit.u2(0, value, 0.2)),
        ("u2", "lambda", lambda circuit, value: circuit.u2(0, 0.1, value)),
        ("u3", "theta", lambda circuit, value: circuit.u3(0, value, 0.2, 0.3)),
        ("u3", "phi", lambda circuit, value: circuit.u3(0, 0.1, value, 0.3)),
        ("u3", "lambda", lambda circuit, value: circuit.u3(0, 0.1, 0.2, value)),
    ],
)
def test_scalar_gate_parameters_must_be_finite(
    value: float,
    gate: str,
    parameter: str,
    apply_gate: ScalarGateCall,
) -> None:
    with pytest.raises(
        InvalidCircuitError,
        match=rf"{gate} {parameter} must be a finite real number",
    ):
        apply_gate(CircuitBuilder(1), value)


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize(
    ("gate", "parameter", "apply_gate"),
    [
        ("rx", "angle", lambda circuit, value: circuit.rx(0, value)),
        ("ry", "angle", lambda circuit, value: circuit.ry(0, value)),
        ("rz", "angle", lambda circuit, value: circuit.rz(0, value)),
        ("u1", "lambda", lambda circuit, value: circuit.u1(0, value)),
        ("u2", "phi", lambda circuit, value: circuit.u2(0, value, 0.2)),
        ("u2", "lambda", lambda circuit, value: circuit.u2(0, 0.1, value)),
        ("u3", "theta", lambda circuit, value: circuit.u3(0, value, 0.2, 0.3)),
        ("u3", "phi", lambda circuit, value: circuit.u3(0, 0.1, value, 0.3)),
        ("u3", "lambda", lambda circuit, value: circuit.u3(0, 0.1, 0.2, value)),
    ],
)
def test_scalar_gate_parameters_reject_bool(
    value: bool,
    gate: str,
    parameter: str,
    apply_gate: ScalarGateCall,
) -> None:
    with pytest.raises(
        InvalidCircuitError,
        match=rf"{gate} {parameter} must be a real number",
    ):
        apply_gate(CircuitBuilder(1), value)


@pytest.mark.parametrize("value", [1, 0.25, np.float32(0.5)])
@pytest.mark.parametrize(
    "apply_gate",
    [
        lambda circuit, value: circuit.rx(0, value),
        lambda circuit, value: circuit.ry(0, value),
        lambda circuit, value: circuit.rz(0, value),
        lambda circuit, value: circuit.u1(0, value),
        lambda circuit, value: circuit.u2(0, value, value),
        lambda circuit, value: circuit.u3(0, value, value, value),
    ],
)
def test_scalar_gate_parameters_accept_finite_real_values(
    value: object,
    apply_gate: ScalarGateCall,
) -> None:
    assert isinstance(apply_gate(CircuitBuilder(1), value).build(), Circuit)


def test_scalar_gate_parameter_rejects_integer_too_large_for_native_float() -> None:
    with pytest.raises(
        InvalidCircuitError,
        match="rx angle must be a finite real number",
    ):
        CircuitBuilder(1).rx(0, 10**10000).build()


@pytest.mark.parametrize(
    ("gate", "parameter", "apply_gate"),
    [
        ("rx", "angle", lambda circuit, value: circuit.rx(0, value)),
        ("ry", "angle", lambda circuit, value: circuit.ry(0, value)),
        ("rz", "angle", lambda circuit, value: circuit.rz(0, value)),
        ("u1", "lambda", lambda circuit, value: circuit.u1(0, value)),
        ("u2", "phi", lambda circuit, value: circuit.u2(0, value, 0.2)),
        ("u2", "lambda", lambda circuit, value: circuit.u2(0, 0.1, value)),
        ("u3", "theta", lambda circuit, value: circuit.u3(0, value, 0.2, 0.3)),
        ("u3", "phi", lambda circuit, value: circuit.u3(0, 0.1, value, 0.3)),
        ("u3", "lambda", lambda circuit, value: circuit.u3(0, 0.1, 0.2, value)),
    ],
)
def test_scalar_gate_parameters_normalize_real_conversion_errors(
    gate: str,
    parameter: str,
    apply_gate: ScalarGateCall,
) -> None:
    with pytest.raises(
        InvalidCircuitError,
        match=rf"^{gate} {parameter} must be a finite real number$",
    ) as excinfo:
        apply_gate(CircuitBuilder(1), _RuntimeErrorReal())

    assert excinfo.value.__cause__ is None


def test_scalar_gate_parameters_normalize_class_access_errors() -> None:
    with pytest.raises(
        InvalidCircuitError,
        match=r"^rx angle must be a finite real number$",
    ) as excinfo:
        CircuitBuilder(1).rx(0, _ClassAccessError())

    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize(
    ("gate", "parameter", "apply_gate"),
    [
        ("rx", "angle", lambda circuit, value: circuit.rx(0, value)),
        ("ry", "angle", lambda circuit, value: circuit.ry(0, value)),
        ("rz", "angle", lambda circuit, value: circuit.rz(0, value)),
        ("u1", "lambda", lambda circuit, value: circuit.u1(0, value)),
        ("u2", "phi", lambda circuit, value: circuit.u2(0, value, 0.2)),
        ("u2", "lambda", lambda circuit, value: circuit.u2(0, 0.1, value)),
        ("u3", "theta", lambda circuit, value: circuit.u3(0, value, 0.2, 0.3)),
        ("u3", "phi", lambda circuit, value: circuit.u3(0, 0.1, value, 0.3)),
        ("u3", "lambda", lambda circuit, value: circuit.u3(0, 0.1, 0.2, value)),
    ],
)
def test_scalar_gate_parameters_pass_normalized_float_to_native(
    gate: str,
    parameter: str,
    apply_gate: ScalarGateCall,
) -> None:
    value = _StatefulFloatReal()

    assert isinstance(apply_gate(CircuitBuilder(1), value).build(), Circuit)
    assert value._calls == 1


def test_builder_gate_append_is_mutable_and_fluent() -> None:
    circuit = CircuitBuilder(2)

    returned = circuit.h(0).cnot(0, 1).rz(1, 0.25)

    assert returned is circuit
    assert isinstance(circuit.build(), Circuit)


class _ExplodingIndex:
    def __index__(self) -> int:
        raise RuntimeError("boom")


@pytest.mark.parametrize("value", [-1, 1 << 200, _ExplodingIndex()])
def test_qubit_indices_are_normalized_before_native_extraction(value: object) -> None:
    with pytest.raises(InvalidCircuitError, match="qubit index") as raised:
        CircuitBuilder(2).x(value)  # type: ignore[arg-type]

    assert raised.value.error_code == "invalid_input"


def test_native_gate_keywords_match_stub_lambda_spelling() -> None:
    from qulomb._native import NativeCircuitBuilder

    builder = NativeCircuitBuilder(1)
    builder.u1(target=0, lambda_=0.1)
    builder.u2(target=0, phi=0.2, lambda_=0.3)
    builder.u3(target=0, theta=0.4, phi=0.5, lambda_=0.6)
    builder.unitary_matrix_f64(
        targets=[0],
        matrix=np.array([0.0, 1.0, 1.0, 0.0], dtype=np.complex128),
    )

    assert builder.build() is not None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_unitary_matrix_finite_validation_is_preserved(value: float) -> None:
    matrix = np.array([[1.0, 0.0], [0.0, value]], dtype=np.complex64)

    with pytest.raises(
        InvalidCircuitError,
        match="unitary_matrix values must be finite",
    ):
        CircuitBuilder(1).unitary_matrix((0,), matrix).build()


@pytest.mark.parametrize(
    "error",
    [RuntimeError("boom"), OverflowError("boom"), KeyError("boom")],
)
def test_unitary_matrix_normalizes_hostile_array_errors(error: Exception) -> None:
    with pytest.raises(
        InvalidCircuitError,
        match="unitary_matrix values must be numeric",
    ) as raised:
        CircuitBuilder(1).unitary_matrix((0,), _HostileArray(error)).build()

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


def test_unitary_matrix_does_not_reclassify_memory_error() -> None:
    with pytest.raises(MemoryError, match="resource exhausted"):
        CircuitBuilder(1).unitary_matrix(
            (0,),
            _HostileArray(MemoryError("resource exhausted")),
        )


@pytest.mark.parametrize(
    ("matrix", "expected_precision"),
    [
        (np.eye(2, dtype=np.float16), "f64"),
        (np.eye(2, dtype=np.int16), "f64"),
        (np.eye(2, dtype=np.bool_), "f64"),
        (np.array([[1, 0], [0, 1]], dtype=object), "f64"),
        (((1, 0), (0, 1)), "f64"),
    ],
    ids=["float16", "integer", "bool", "object", "sequence"],
)
def test_unitary_matrix_promotes_public_inputs_to_f64(
    monkeypatch: pytest.MonkeyPatch,
    matrix: object,
    expected_precision: Literal["f32", "f64"],
) -> None:
    calls: list[str] = []

    class SpyBuilder:
        def __init__(self, n_qubits: int) -> None:
            assert n_qubits == 1

        def unitary_matrix(self, targets: list[int], matrix: np.ndarray) -> None:
            del targets, matrix
            calls.append("f32")

        def unitary_matrix_f64(self, targets: list[int], matrix: np.ndarray) -> None:
            del targets, matrix
            calls.append("f64")

    monkeypatch.setattr(circuit_module, "NativeCircuitBuilder", SpyBuilder)

    CircuitBuilder(1).unitary_matrix((0,), matrix)

    assert calls == [expected_precision]


@pytest.mark.parametrize(
    "dtype",
    [
        *(
            [np.dtype(np.longdouble)]
            if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize
            else []
        ),
        *(
            [np.dtype(np.clongdouble)]
            if np.dtype(np.clongdouble).itemsize > np.dtype(np.complex128).itemsize
            else []
        ),
    ],
    ids=lambda dtype: dtype.name,
)
def test_unitary_matrix_rejects_public_dtype_wider_than_f64(dtype: np.dtype) -> None:
    with pytest.raises(
        InvalidCircuitError,
        match="dtype must not exceed float64 precision",
    ) as raised:
        CircuitBuilder(1).unitary_matrix((0,), np.eye(2, dtype=dtype)).build()

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"
