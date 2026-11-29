"""Immutable circuit model for the test-support NumPy reference simulator."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real
from typing import Literal, SupportsFloat, SupportsIndex, cast

import numpy as np
from qulomb_quri._generated_gate_compatibility import (
    DIRECT_CONCRETE_QURI_NAMES,
    EXPLICITLY_UNSUPPORTED_QURI_NAMES,
)

# The reference model keeps its semantic gate implementation independent;
# compatibility classification is sourced from the repository-owned catalog.
CANONICAL_DIRECT_QURI_NAMES = DIRECT_CONCRETE_QURI_NAMES
CANONICAL_UNSUPPORTED_QURI_NAMES = EXPLICITLY_UNSUPPORTED_QURI_NAMES

_USIZE_BITS = np.dtype(np.uintp).itemsize * 8

GateKind = Literal[
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdag",
    "t",
    "tdag",
    "rx",
    "ry",
    "rz",
    "sqrtx",
    "sqrtxdag",
    "sqrty",
    "sqrtydag",
    "global_phase",
    "pauli",
    "pauli_rotation",
    "multi_controlled",
    "u1",
    "u2",
    "u3",
    "cnot",
    "cz",
    "swap",
    "toffoli",
    "unitary_matrix",
    "measurement",
]


def _is_integral(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


def _safe_index_summary(index: int) -> str:
    """Format an integer without overflowing Python's decimal conversion limit."""
    try:
        return str(index)
    except ValueError:
        sign = "negative" if index < 0 else "non-negative"
        return f"<{sign} integer; bit length={index.bit_length()}>"


def _normalize_index(value: object, *, field: str) -> int:
    if not _is_integral(value):
        raise ValueError(f"{field} must be an integer: {value}")
    try:
        normalized = int(cast(SupportsIndex, value))
    except Exception:  # noqa: BLE001 - foreign Integral implementations may fail conversion
        raise ValueError(f"{field} must be an integer: {value}") from None
    if normalized < 0 or normalized >= 1 << _USIZE_BITS:
        raise ValueError(
            f"{field} is outside the portable usize range: {_safe_index_summary(normalized)}"
        )
    return normalized


def _normalize_targets(targets: Sequence[int]) -> tuple[int, ...]:
    try:
        return tuple(_normalize_index(target, field="qubit index") for target in targets)
    except TypeError:
        raise ValueError("unitary_matrix targets must be a sequence of integers") from None


MatrixPrecision = Literal["f32", "f64"]


@dataclass(frozen=True)
class MatrixPayload:
    """Immutable unitary payload with its source precision retained."""

    precision: MatrixPrecision
    values: tuple[tuple[complex, ...], ...]

    def __post_init__(self) -> None:
        """Validate the public tag and canonicalize values at the IR boundary."""
        if self.precision not in ("f32", "f64"):
            raise ValueError(f"unsupported matrix precision: {self.precision}")
        object.__setattr__(
            self,
            "values",
            _canonical_matrix_values(self.values, precision=self.precision),
        )

    @property
    def dtype(self) -> np.dtype:
        """Return the NumPy complex dtype represented by this payload tag."""
        return np.dtype(np.complex64 if self.precision == "f32" else np.complex128)


def _canonical_matrix_values(
    values: object, *, precision: MatrixPrecision
) -> tuple[tuple[complex, ...], ...]:
    """Convert payload values once to the dtype selected by ``precision``."""
    dtype = np.complex64 if precision == "f32" else np.complex128
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(values, dtype=dtype)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - foreign array/object conversions are untrusted
        raise ValueError("unitary_matrix values must be complex-compatible") from None
    if array.ndim != 2:
        raise ValueError("unitary_matrix shape must be 2x2 for one target or 4x4 for two targets")
    if not np.all(np.isfinite(array)):
        raise ValueError("unitary_matrix values must be finite")
    return tuple(tuple(complex(value) for value in row) for row in array)


def _normalize_matrix(matrix: object) -> MatrixPayload:
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            source = np.asarray(matrix)
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - foreign array/object conversions are untrusted
        raise ValueError("unitary_matrix values must be complex-compatible") from None
    if source.ndim != 2:
        raise ValueError("unitary_matrix shape must be 2x2 for one target or 4x4 for two targets")
    source_dtype = source.dtype
    max_itemsize = (
        np.dtype(np.float64).itemsize
        if source_dtype.kind == "f"
        else np.dtype(np.complex128).itemsize
    )
    if source_dtype.kind in "fc" and source_dtype.itemsize > max_itemsize:
        raise ValueError("unitary_matrix dtype must not exceed float64 precision")
    precision: MatrixPrecision = (
        "f32" if source_dtype in (np.dtype(np.complex64), np.dtype(np.float32)) else "f64"
    )
    return MatrixPayload(
        precision=precision,
        values=cast(tuple[tuple[complex, ...], ...], source),
    )


def _f64(value: object, *, field: str) -> float:
    try:
        normalized = float(cast(SupportsFloat, value))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{field} must be a real number") from None
    if not isfinite(normalized):
        raise ValueError(f"{field} must be finite")
    return normalized


def _normalize_gate_payload(gate: Gate) -> Gate:
    target = _normalize_index(gate.target, field="qubit index")
    control = None if gate.control is None else _normalize_index(gate.control, field="qubit index")
    controls = tuple(
        _normalize_index(control_index, field="qubit index") for control_index in gate.controls
    )
    targets = _normalize_targets(gate.targets)
    angle = gate.angle
    params = gate.params
    paulis = tuple(gate.paulis)
    matrix = gate.matrix
    if gate.kind in ("rx", "ry", "rz"):
        if angle is None:
            raise ValueError(f"{gate.kind} gates require an angle")
        angle = _f64(angle, field=f"{gate.kind} angle")
    if gate.kind in ("u1", "u2", "u3"):
        params = tuple(_f64(param, field=f"{gate.kind} parameters") for param in gate.params)
    if gate.kind in ("global_phase", "pauli_rotation"):
        if angle is None:
            raise ValueError(f"{gate.kind} gates require an angle")
        angle = _f64(angle, field=f"{gate.kind} angle")
    if gate.kind in ("unitary_matrix", "multi_controlled"):
        matrix = (
            gate.matrix
            if isinstance(gate.matrix, MatrixPayload)
            else _normalize_matrix(gate.matrix)
        )
        if gate.kind == "unitary_matrix":
            target = targets[0]
    return Gate(
        gate.kind,
        target,
        control=control,
        angle=angle,
        params=tuple(params),
        paulis=paulis,
        controls=controls,
        targets=targets,
        matrix=matrix,
    )


@dataclass(frozen=True)
class Gate:
    """Immutable gate payload for the NumPy reference simulator."""

    kind: GateKind
    target: int
    control: int | None = None
    angle: float | None = None
    params: tuple[float, ...] = ()
    paulis: tuple[str, ...] = ()
    controls: tuple[int, ...] = ()
    targets: tuple[int, ...] = ()
    matrix: MatrixPayload | tuple[tuple[complex, ...], ...] = ()


@dataclass(frozen=True)
class Circuit:
    """Immutable reference circuit used as the correctness oracle."""

    n_qubits: int
    gates: tuple[Gate, ...] = ()
    n_clbits: int = 0

    def __post_init__(self) -> None:
        if not _is_integral(self.n_qubits):
            raise ValueError("n_qubits must be a positive integer")
        try:
            normalized_n_qubits = int(self.n_qubits)
        except Exception:  # noqa: BLE001 - foreign Integral implementations may fail conversion
            raise ValueError("n_qubits must be a positive integer") from None
        if normalized_n_qubits <= 0:
            raise ValueError("n_qubits must be a positive integer")
        if normalized_n_qubits >= _USIZE_BITS:
            raise ValueError(f"n_qubits must be smaller than {_USIZE_BITS}")
        object.__setattr__(self, "n_qubits", normalized_n_qubits)
        if not _is_integral(self.n_clbits):
            raise ValueError("n_clbits must be a non-negative integer")
        try:
            normalized_n_clbits = int(self.n_clbits)
        except Exception:  # noqa: BLE001 - foreign Integral implementations may fail conversion
            raise ValueError("n_clbits must be a non-negative integer") from None
        if normalized_n_clbits < 0:
            raise ValueError("n_clbits must be a non-negative integer")
        object.__setattr__(self, "n_clbits", normalized_n_clbits)

        gates = tuple(self.gates)
        for gate in gates:
            self._validate_gate(gate)
        object.__setattr__(self, "gates", tuple(_normalize_gate_payload(gate) for gate in gates))

    def _validate_qubit(self, qubit: int) -> None:
        if not _is_integral(qubit):
            raise ValueError(f"qubit index must be an integer: {qubit}")
        try:
            normalized_qubit = int(qubit)
        except Exception:  # noqa: BLE001 - foreign Integral implementations may fail conversion
            raise ValueError(f"qubit index must be an integer: {qubit}") from None
        if not 0 <= normalized_qubit < self.n_qubits:
            raise ValueError(f"qubit index out of range: {_safe_index_summary(normalized_qubit)}")

    def _validate_gate(self, gate: Gate) -> None:
        if not isinstance(gate, Gate):
            raise ValueError("gates must be Gate instances")
        if gate.kind == "measurement":
            if not gate.targets or len(gate.targets) != len(gate.controls):
                raise ValueError("measurement targets and cbits must be non-empty and equal")
            if len(set(gate.targets)) != len(gate.targets) or len(set(gate.controls)) != len(
                gate.controls
            ):
                raise ValueError("measurement targets and cbits must be unique")
            for target in gate.targets:
                self._validate_qubit(target)
            for cbit in gate.controls:
                if not _is_integral(cbit):
                    raise ValueError("measurement classical bit must be an integer")
                normalized_cbit = int(cbit)
                if normalized_cbit < 0 or normalized_cbit >= self.n_clbits:
                    raise ValueError("measurement classical bit out of range")
            return
        self._validate_qubit(gate.target)

        if gate.kind in (
            "x",
            "y",
            "z",
            "h",
            "s",
            "sdag",
            "t",
            "tdag",
            "sqrtx",
            "sqrtxdag",
            "sqrty",
            "sqrtydag",
        ):
            if (
                gate.control is not None
                or gate.angle is not None
                or gate.params
                or gate.paulis
                or gate.controls
                or gate.targets
                or gate.matrix
            ):
                raise ValueError(f"{gate.kind} gates only take a target")
            return

        if gate.kind == "global_phase":
            if (
                gate.control is not None
                or gate.params
                or gate.controls
                or gate.targets
                or gate.matrix
                or gate.paulis
            ):
                raise ValueError("global_phase gates only take an angle")
            if gate.angle is None:
                raise ValueError("global_phase gates require an angle")
            _f64(gate.angle, field="global_phase angle")
            return

        if gate.kind in ("pauli", "pauli_rotation"):
            if gate.control is not None or gate.params or gate.controls or gate.matrix:
                raise ValueError(f"{gate.kind} gates require targets and paulis")
            if not gate.targets or len(gate.targets) != len(gate.paulis):
                raise ValueError("pauli targets and paulis must be non-empty and have equal length")
            for target in gate.targets:
                self._validate_qubit(target)
            if len(set(gate.targets)) != len(gate.targets):
                raise ValueError("pauli targets must be unique")
            if any(pauli not in ("X", "Y", "Z") for pauli in gate.paulis):
                raise ValueError("pauli labels must be one of X, Y, Z")
            if gate.kind == "pauli_rotation":
                if gate.angle is None:
                    raise ValueError("pauli_rotation gates require an angle")
                _f64(gate.angle, field="pauli_rotation angle")
            elif gate.angle is not None:
                raise ValueError("pauli gates do not take an angle")
            return

        if gate.kind == "multi_controlled":
            if gate.angle is not None or gate.params or gate.targets or gate.paulis:
                raise ValueError("multi_controlled gates require controls, target and matrix")
            if not gate.controls or len(set(gate.controls)) != len(gate.controls):
                raise ValueError("multi_controlled gates require unique controls")
            for control in gate.controls:
                self._validate_qubit(control)
            self._validate_qubit(gate.target)
            if gate.target in gate.controls:
                raise ValueError("multi_controlled controls and target must be distinct")
            matrix = (
                gate.matrix
                if isinstance(gate.matrix, MatrixPayload)
                else _normalize_matrix(gate.matrix)
            )
            if len(matrix.values) != 2 or any(len(row) != 2 for row in matrix.values):
                raise ValueError("multi_controlled matrix must be 2x2")
            array = np.asarray(matrix.values, dtype=matrix.dtype)
            if not np.allclose(
                array.conj().T @ array,
                np.eye(2, dtype=matrix.dtype),
                atol=1e-5,
                rtol=1e-5,
            ):
                raise ValueError("multi_controlled matrix must be unitary")
            return

        if gate.kind in ("rx", "ry", "rz"):
            if (
                gate.control is not None
                or gate.params
                or gate.controls
                or gate.targets
                or gate.matrix
            ):
                raise ValueError(f"{gate.kind} gates do not take a control")
            if gate.angle is None:
                raise ValueError(f"{gate.kind} gates require an angle")
            if not _is_real(gate.angle):
                raise ValueError(f"{gate.kind} angle must be a real number")
            _f64(gate.angle, field=f"{gate.kind} angle")
            return

        if gate.kind in ("u1", "u2", "u3"):
            expected_params = {"u1": 1, "u2": 2, "u3": 3}[gate.kind]
            if gate.control is not None or gate.angle is not None or gate.controls or gate.targets:
                raise ValueError(f"{gate.kind} gates only take a target and parameters")
            if len(gate.params) != expected_params:
                raise ValueError(f"{gate.kind} gates require {expected_params} parameters")
            if not all(_is_real(param) for param in gate.params):
                raise ValueError(f"{gate.kind} parameters must be real numbers")
            for param in gate.params:
                _f64(param, field=f"{gate.kind} parameters")
            return

        if gate.kind in ("cnot", "cz"):
            if gate.control is None or gate.params or gate.controls or gate.targets or gate.matrix:
                raise ValueError(f"{gate.kind} gates require a control")
            self._validate_qubit(gate.control)
            if gate.control == gate.target:
                raise ValueError("control and target must differ")
            if gate.angle is not None:
                raise ValueError(f"{gate.kind} gates do not take an angle")
            return

        if gate.kind == "swap":
            if gate.control is None or gate.params or gate.controls or gate.targets or gate.matrix:
                raise ValueError("swap gates require a second target")
            self._validate_qubit(gate.control)
            if gate.control == gate.target:
                raise ValueError("swap targets must differ")
            if gate.angle is not None:
                raise ValueError("swap gates do not take an angle")
            return

        if gate.kind == "toffoli":
            if (
                gate.control is not None
                or gate.angle is not None
                or gate.params
                or gate.targets
                or gate.matrix
            ):
                raise ValueError("toffoli gates require controls and target")
            if len(gate.controls) != 2:
                raise ValueError("toffoli gates require two controls")
            for control in gate.controls:
                self._validate_qubit(control)
            if len({*gate.controls, gate.target}) != 3:
                raise ValueError("toffoli qubits must be distinct")
            return

        if gate.kind == "unitary_matrix":
            if gate.control is not None or gate.angle is not None or gate.params or gate.controls:
                raise ValueError("unitary_matrix gates require targets and matrix")
            self._validate_unitary_matrix(gate.targets, gate.matrix)
            return

        raise ValueError(f"unsupported gate kind: {gate.kind}")

    def _validate_unitary_matrix(
        self,
        targets: tuple[int, ...],
        matrix: MatrixPayload | tuple[tuple[complex, ...], ...],
    ) -> None:
        if not targets:
            raise ValueError("unitary_matrix requires at least one target")
        for target in targets:
            self._validate_qubit(target)
        if len(set(targets)) != len(targets):
            raise ValueError("unitary_matrix targets must differ")
        dim = 1 << len(targets)
        if not isinstance(matrix, MatrixPayload):
            matrix = _normalize_matrix(matrix)
        if len(matrix.values) != dim or any(len(row) != dim for row in matrix.values):
            raise ValueError("unitary_matrix shape must be dim x dim where dim=2**targets.len()")
        with np.errstate(over="ignore", invalid="ignore"):
            array = np.asarray(matrix.values, dtype=matrix.dtype)
        if not np.all(np.isfinite(array)):
            raise ValueError("unitary_matrix values must be finite")
        if not np.allclose(
            array.conj().T @ array, np.eye(dim, dtype=matrix.dtype), atol=1e-5, rtol=1e-5
        ):
            raise ValueError("unitary_matrix must be unitary within atol=1e-5 rtol=1e-5")

    def x(self, target: int) -> Circuit:
        """Return a circuit with an `X` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("x", target)), self.n_clbits)

    def measure(self, targets: int | Sequence[int], cbits: int | Sequence[int]) -> Circuit:
        """Return a circuit with a mid-circuit measurement appended."""
        normalized_targets = self._normalize_measurement_operand(
            targets,
            field="measurement targets",
        )
        normalized_cbits = self._normalize_measurement_operand(
            cbits,
            field="measurement cbits",
        )
        if not normalized_targets or len(normalized_targets) != len(normalized_cbits):
            raise ValueError("measurement targets and cbits must be non-empty and equal")
        if len(set(normalized_targets)) != len(normalized_targets) or len(
            set(normalized_cbits)
        ) != len(normalized_cbits):
            raise ValueError("measurement targets and cbits must be non-empty, equal, and unique")
        for target in normalized_targets:
            self._validate_qubit(target)
        for cbit in normalized_cbits:
            if cbit < 0 or cbit >= self.n_clbits:
                raise ValueError("measurement classical bit out of range")
        return Circuit(
            self.n_qubits,
            (
                *self.gates,
                Gate(
                    "measurement",
                    0,
                    targets=normalized_targets,
                    controls=normalized_cbits,
                ),
            ),
            self.n_clbits,
        )

    @staticmethod
    def _normalize_measurement_operand(
        value: object,
        *,
        field: str,
    ) -> tuple[int, ...]:
        if _is_integral(value):
            return (int(cast(SupportsIndex, value)),)
        if isinstance(value, bool) or not isinstance(value, Sequence):
            raise ValueError(f"{field} must be an integer or sequence")
        try:
            values = tuple(value)
        except Exception:  # noqa: BLE001 - hostile public sequences may fail iteration
            raise ValueError(f"{field} must be an integer or sequence") from None
        normalized: list[int] = []
        for item in values:
            if not _is_integral(item):
                raise ValueError(f"{field} must contain only integers")
            normalized.append(int(cast(SupportsIndex, item)))
        return tuple(normalized)

    def h(self, target: int) -> Circuit:
        """Return a circuit with an `H` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("h", target)), self.n_clbits)

    def y(self, target: int) -> Circuit:
        """Return a circuit with a `Y` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("y", target)), self.n_clbits)

    def z(self, target: int) -> Circuit:
        """Return a circuit with a `Z` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("z", target)), self.n_clbits)

    def s(self, target: int) -> Circuit:
        """Return a circuit with an `S` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("s", target)), self.n_clbits)

    def sdag(self, target: int) -> Circuit:
        """Return a circuit with an `Sdag` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("sdag", target)), self.n_clbits)

    def t(self, target: int) -> Circuit:
        """Return a circuit with a `T` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("t", target)), self.n_clbits)

    def tdag(self, target: int) -> Circuit:
        """Return a circuit with a `Tdag` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("tdag", target)), self.n_clbits)

    def rx(self, target: int, angle: float) -> Circuit:
        """Return a circuit with an `RX` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("rx", target, angle=angle)), self.n_clbits)

    def ry(self, target: int, angle: float) -> Circuit:
        """Return a circuit with an `RY` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("ry", target, angle=angle)), self.n_clbits)

    def rz(self, target: int, angle: float) -> Circuit:
        """Return a circuit with an `RZ` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("rz", target, angle=angle)), self.n_clbits)

    def sqrtx(self, target: int) -> Circuit:
        """Return a circuit with a `sqrtX` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("sqrtx", target)), self.n_clbits)

    def sqrty(self, target: int) -> Circuit:
        """Return a circuit with a `sqrtY` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("sqrty", target)), self.n_clbits)

    def sqrtxdag(self, target: int) -> Circuit:
        """Return a circuit with an adjoint `sqrtX` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("sqrtxdag", target)), self.n_clbits)

    def sqrtydag(self, target: int) -> Circuit:
        """Return a circuit with an adjoint `sqrtY` gate appended."""
        self._validate_qubit(target)
        return Circuit(self.n_qubits, (*self.gates, Gate("sqrtydag", target)), self.n_clbits)

    def global_phase(self, phi: float) -> Circuit:
        """Return a circuit with a global phase gate appended."""
        return Circuit(
            self.n_qubits, (*self.gates, Gate("global_phase", 0, angle=phi)), self.n_clbits
        )

    def pauli(self, targets: Sequence[int], paulis: Sequence[str]) -> Circuit:
        """Return a circuit with a tensor-product Pauli gate appended."""
        normalized_targets = _normalize_targets(targets)
        return Circuit(
            self.n_qubits,
            (
                *self.gates,
                Gate(
                    "pauli", normalized_targets[0], targets=normalized_targets, paulis=tuple(paulis)
                ),
            ),
        )

    def pauli_rotation(
        self, targets: Sequence[int], paulis: Sequence[str], angle: float
    ) -> Circuit:
        """Return a circuit with a Pauli rotation appended."""
        normalized_targets = _normalize_targets(targets)
        return Circuit(
            self.n_qubits,
            (
                *self.gates,
                Gate(
                    "pauli_rotation",
                    normalized_targets[0],
                    angle=angle,
                    targets=normalized_targets,
                    paulis=tuple(paulis),
                ),
            ),
        )

    def multi_controlled(self, controls: Sequence[int], target: int, matrix: object) -> Circuit:
        """Return a circuit with an all-ones multi-controlled matrix gate appended."""
        normalized_controls = tuple(
            _normalize_index(control, field="control index") for control in controls
        )
        self._validate_qubit(target)
        normalized_matrix = _normalize_matrix(matrix)
        if normalized_matrix.values and len(normalized_matrix.values) != 2:
            raise ValueError("multi_controlled matrix must be 2x2")
        return Circuit(
            self.n_qubits,
            (
                *self.gates,
                Gate(
                    "multi_controlled",
                    target,
                    controls=normalized_controls,
                    matrix=normalized_matrix,
                ),
            ),
        )

    def u1(self, target: int, lambda_: float) -> Circuit:
        """Return a circuit with a `U1` gate appended."""
        self._validate_qubit(target)
        return Circuit(
            self.n_qubits, (*self.gates, Gate("u1", target, params=(lambda_,))), self.n_clbits
        )

    def u2(self, target: int, phi: float, lambda_: float) -> Circuit:
        """Return a circuit with a `U2` gate appended."""
        self._validate_qubit(target)
        return Circuit(
            self.n_qubits, (*self.gates, Gate("u2", target, params=(phi, lambda_))), self.n_clbits
        )

    def u3(self, target: int, theta: float, phi: float, lambda_: float) -> Circuit:
        """Return a circuit with a `U3` gate appended."""
        self._validate_qubit(target)
        return Circuit(
            self.n_qubits,
            (*self.gates, Gate("u3", target, params=(theta, phi, lambda_))),
        )

    def cnot(self, control: int, target: int) -> Circuit:
        """Return a circuit with a `CNOT` gate appended."""
        self._validate_qubit(control)
        self._validate_qubit(target)
        if control == target:
            raise ValueError("control and target must differ")
        return Circuit(
            self.n_qubits, (*self.gates, Gate("cnot", target, control=control)), self.n_clbits
        )

    def cz(self, control: int, target: int) -> Circuit:
        """Return a circuit with a `CZ` gate appended."""
        self._validate_qubit(control)
        self._validate_qubit(target)
        if control == target:
            raise ValueError("control and target must differ")
        return Circuit(
            self.n_qubits, (*self.gates, Gate("cz", target, control=control)), self.n_clbits
        )

    def swap(self, target1: int, target2: int) -> Circuit:
        """Return a circuit with a `SWAP` gate appended."""
        self._validate_qubit(target1)
        self._validate_qubit(target2)
        if target1 == target2:
            raise ValueError("swap targets must differ")
        return Circuit(
            self.n_qubits, (*self.gates, Gate("swap", target1, control=target2)), self.n_clbits
        )

    def toffoli(self, control1: int, control2: int, target: int) -> Circuit:
        """Return a circuit with a `TOFFOLI` gate appended."""
        self._validate_qubit(control1)
        self._validate_qubit(control2)
        self._validate_qubit(target)
        if len({control1, control2, target}) != 3:
            raise ValueError("toffoli qubits must be distinct")
        return Circuit(
            self.n_qubits,
            (*self.gates, Gate("toffoli", target, controls=(control1, control2))),
        )

    def unitary_matrix(self, targets: Sequence[int], matrix: object) -> Circuit:
        """Return a circuit with a 1q or 2q `UnitaryMatrix` gate appended."""
        normalized_targets = _normalize_targets(targets)
        normalized_matrix = _normalize_matrix(matrix)
        self._validate_unitary_matrix(normalized_targets, normalized_matrix)
        return Circuit(
            self.n_qubits,
            (
                *self.gates,
                Gate(
                    "unitary_matrix",
                    normalized_targets[0],
                    targets=normalized_targets,
                    matrix=normalized_matrix,
                ),
            ),
        )
