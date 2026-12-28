"""Public quantum-circuit builder and immutable execution snapshot."""

from __future__ import annotations

import sys
from collections.abc import Callable, Sequence
from math import isfinite
from operator import index
from typing import TYPE_CHECKING, Literal, SupportsFloat, SupportsIndex, cast

import numpy as np

from ._error_translation import raise_public_native_error as _raise_public_native_error
from ._native import NativeCircuit, NativeCircuitBuilder, NativeParametricCircuitBuilder
from .errors import InvalidCircuitError

if TYPE_CHECKING:
    from ._native import _GateRecord

_MAX_QUBIT_COUNT = sys.maxsize.bit_length()
_CIRCUIT_SNAPSHOT_TOKEN = object()


def _normalize_integer(value: object, *, name: str, minimum: int, maximum: int) -> int:
    """Normalize one Python index without leaking ``__index__`` failures."""
    if isinstance(value, bool):
        if name == "n_qubits":
            raise InvalidCircuitError("n_qubits must be a positive integer")
        raise InvalidCircuitError(f"{name} must be an integer")
    try:
        normalized = index(cast(SupportsIndex, value))
    except Exception:  # noqa: BLE001 - hostile public values must not leak raw errors.
        raise InvalidCircuitError(f"{name} must be an integer") from None
    if normalized < minimum or normalized > maximum:
        if name == "n_qubits":
            if normalized <= 0:
                raise InvalidCircuitError("n_qubits must be a positive integer")
            raise InvalidCircuitError("n_qubits is too large")
        raise InvalidCircuitError(f"{name} out of range: {normalized}")
    return normalized


def _is_real(value: object) -> bool:
    # ``numbers.Real`` accepts NumPy real scalars while excluding complex
    # numbers. Import lazily to keep hostile ``__class__`` access contained.
    from numbers import Real

    return isinstance(value, Real) and not isinstance(value, bool)


def _validate_finite_real(gate: str, parameter: str, value: object) -> float:
    try:
        is_real = _is_real(value)
    except Exception:  # noqa: BLE001 - hostile public values must not leak raw instance errors.
        raise InvalidCircuitError(f"{gate} {parameter} must be a finite real number") from None
    if not is_real:
        raise InvalidCircuitError(f"{gate} {parameter} must be a real number")
    try:
        normalized = float(cast(SupportsFloat, value))
        finite = isfinite(normalized)
    except Exception:  # noqa: BLE001 - hostile public values must not leak raw conversion errors.
        raise InvalidCircuitError(f"{gate} {parameter} must be a finite real number") from None
    if not finite:
        raise InvalidCircuitError(f"{gate} {parameter} must be a finite real number")
    return normalized


def _normalize_paulis(paulis: Sequence[str]) -> list[str]:
    try:
        normalized = list(paulis)
    except Exception:  # noqa: BLE001
        raise InvalidCircuitError("paulis must be a sequence of X, Y, Z labels") from None
    if any(not isinstance(pauli, str) or pauli not in {"X", "Y", "Z"} for pauli in normalized):
        raise InvalidCircuitError("pauli labels must be one of X, Y, Z")
    return normalized


def _translate_invalid_circuit_error(exc: ValueError) -> InvalidCircuitError:
    return InvalidCircuitError(str(exc), error_code="invalid_input", category="invalid")


def _matrix_precision(dtype: np.dtype) -> Literal["f32", "f64"]:
    """Classify a matrix dtype without narrowing values wider than f64."""
    max_itemsize = (
        np.dtype(np.float64).itemsize if dtype.kind == "f" else np.dtype(np.complex128).itemsize
    )
    if dtype.kind in "fc" and dtype.itemsize > max_itemsize:
        raise InvalidCircuitError(
            "unitary_matrix dtype must not exceed float64 precision",
            error_code="invalid_input",
            category="invalid",
        )
    return "f32" if dtype in (np.dtype(np.complex64), np.dtype(np.float32)) else "f64"


_ControlledSource = tuple[str, tuple[float, ...]] | None


class CircuitBuilder:
    """Mutable fluent builder; gate methods append and return this builder.

    `build()` returns an independent immutable `Circuit`; this builder remains
    usable. Invalid widths, indices, parameters, or matrices raise
    `InvalidCircuitError`. See the
    [builder contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
    """

    __slots__ = ("_builder", "_controlled_sources", "_n_clbits", "_n_qubits")

    def __init__(self, n_qubits: int, n_clbits: int = 0) -> None:
        """Create registers with positive `n_qubits` and nonnegative `n_clbits`.

        Classical bits start at zero in `Simulator.run_shots`; bit 0 is LSB.
        Integer widths exclude `bool`; invalid widths raise `InvalidCircuitError`.
        """
        normalized_width = _normalize_integer(
            n_qubits,
            name="n_qubits",
            minimum=1,
            maximum=_MAX_QUBIT_COUNT,
        )
        normalized_clbits = _normalize_integer(
            n_clbits,
            name="n_clbits",
            minimum=0,
            maximum=sys.maxsize,
        )
        self._controlled_sources: list[_ControlledSource] = []
        try:
            self._builder = (
                NativeCircuitBuilder(normalized_width)
                if normalized_clbits == 0
                else NativeCircuitBuilder(normalized_width, normalized_clbits)
            )
        except ValueError as exc:
            raise _translate_invalid_circuit_error(exc) from exc
        self._n_qubits = normalized_width
        self._n_clbits = normalized_clbits

    @property
    def n_qubits(self) -> int:
        """Return the quantum register width."""
        return self._n_qubits

    @property
    def n_clbits(self) -> int:
        """Return the classical register width."""
        return self._n_clbits

    def _normalize_qubit(self, qubit: object) -> int:
        return _normalize_integer(
            qubit,
            name="qubit index",
            minimum=0,
            maximum=self._n_qubits - 1,
        )

    def _normalize_targets(self, targets: Sequence[int]) -> list[int]:
        try:
            return [self._normalize_qubit(target) for target in targets]
        except InvalidCircuitError:
            raise
        except Exception:  # noqa: BLE001 - normalize hostile iterables.
            raise InvalidCircuitError(
                "unitary_matrix targets must be a sequence of integers"
            ) from None

    def _append(self, native_method: Callable[..., None], *args: object) -> CircuitBuilder:
        try:
            native_method(*args)
        except (RuntimeError, MemoryError) as exc:
            _raise_public_native_error(exc)
        except ValueError as exc:
            raise _translate_invalid_circuit_error(exc) from exc
        return self

    def measure(self, targets: int | Sequence[int], cbits: int | Sequence[int]) -> CircuitBuilder:
        """Append paired qubit-to-classical-bit measurements; return this builder.

        Pass integer indices or equal-length nonempty sequences; each sequence
        must have distinct indices within its register. Invalid pairs raise
        `InvalidCircuitError`. Use `Simulator.run_shots` to sample and collapse;
        the last write to each bit remains in the final classical counts.
        See the [shot contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#sampling-and-measurements).
        """
        target_list = self._normalize_measurement_operand(
            targets,
            name="measurement targets",
            normalize=self._normalize_qubit,
        )
        cbit_list = self._normalize_measurement_operand(
            cbits,
            name="measurement cbits",
            normalize=lambda cbit: _normalize_integer(
                cbit,
                name="classical bit",
                minimum=0,
                maximum=self._n_clbits - 1,
            ),
        )
        return self._append(self._builder.measure, target_list, cbit_list)

    @staticmethod
    def _normalize_measurement_operand(
        value: object,
        *,
        name: str,
        normalize: Callable[[object], int],
    ) -> list[int]:
        if isinstance(value, bool):
            return [normalize(value)]
        try:
            scalar = index(cast(SupportsIndex, value))
        except TypeError:
            scalar = None
        except Exception:  # noqa: BLE001 - hostile ``__index__`` implementations.
            raise InvalidCircuitError(f"{name} must be an integer or sequence") from None
        if scalar is not None:
            return [normalize(value)]
        if not isinstance(value, Sequence):
            raise InvalidCircuitError(f"{name} must be an integer or sequence")
        try:
            values = list(value)
        except Exception:  # noqa: BLE001 - hostile public sequences may fail iteration.
            raise InvalidCircuitError(f"{name} must be an integer or sequence") from None
        return [normalize(item) for item in values]

    def build(self) -> Circuit:
        """Build an immutable circuit snapshot while keeping this builder usable."""
        try:
            native = self._builder.build()
        except (RuntimeError, MemoryError) as exc:
            _raise_public_native_error(exc)
        except ValueError as exc:
            raise _translate_invalid_circuit_error(exc) from exc
        return _circuit_snapshot(
            native, self._n_qubits, self._n_clbits, tuple(self._controlled_sources)
        )

    def x(self, target: int) -> CircuitBuilder:
        """Append an ``X`` gate and return this circuit."""
        return self._append(self._builder.x, self._normalize_qubit(target))

    def y(self, target: int) -> CircuitBuilder:
        """Append a ``Y`` gate and return this circuit."""
        return self._append(self._builder.y, self._normalize_qubit(target))

    def z(self, target: int) -> CircuitBuilder:
        """Append a ``Z`` gate and return this circuit."""
        return self._append(self._builder.z, self._normalize_qubit(target))

    def h(self, target: int) -> CircuitBuilder:
        """Append an ``H`` gate and return this circuit."""
        return self._append(self._builder.h, self._normalize_qubit(target))

    def s(self, target: int) -> CircuitBuilder:
        """Append an ``S`` gate and return this circuit."""
        return self._append(self._builder.s, self._normalize_qubit(target))

    def sdag(self, target: int) -> CircuitBuilder:
        """Append an ``Sdag`` gate and return this circuit."""
        return self._append(self._builder.sdag, self._normalize_qubit(target))

    def t(self, target: int) -> CircuitBuilder:
        """Append a ``T`` gate and return this circuit."""
        return self._append(self._builder.t, self._normalize_qubit(target))

    def tdag(self, target: int) -> CircuitBuilder:
        """Append a ``Tdag`` gate and return this circuit."""
        return self._append(self._builder.tdag, self._normalize_qubit(target))

    def rx(self, target: int, angle: float) -> CircuitBuilder:
        """Append an ``RX`` gate and return this circuit."""
        normalized_angle = _validate_finite_real("rx", "angle", angle)
        return self._append(self._builder.rx, self._normalize_qubit(target), normalized_angle)

    def ry(self, target: int, angle: float) -> CircuitBuilder:
        """Append an ``RY`` gate and return this circuit."""
        normalized_angle = _validate_finite_real("ry", "angle", angle)
        return self._append(self._builder.ry, self._normalize_qubit(target), normalized_angle)

    def rz(self, target: int, angle: float) -> CircuitBuilder:
        """Append an ``RZ`` gate and return this circuit."""
        normalized_angle = _validate_finite_real("rz", "angle", angle)
        return self._append(self._builder.rz, self._normalize_qubit(target), normalized_angle)

    def sqrtx(self, target: int) -> CircuitBuilder:
        """Append a ``sqrtX`` gate and return this circuit."""
        return self._append(self._builder.sqrtx, self._normalize_qubit(target))

    def sqrty(self, target: int) -> CircuitBuilder:
        """Append a ``sqrtY`` gate and return this circuit."""
        return self._append(self._builder.sqrty, self._normalize_qubit(target))

    def sqrtxdag(self, target: int) -> CircuitBuilder:
        """Append an adjoint ``sqrtX`` gate and return this circuit."""
        return self._append(self._builder.sqrtxdag, self._normalize_qubit(target))

    def sqrtydag(self, target: int) -> CircuitBuilder:
        """Append an adjoint ``sqrtY`` gate and return this circuit."""
        return self._append(self._builder.sqrtydag, self._normalize_qubit(target))

    def global_phase(self, phi: float) -> CircuitBuilder:
        """Append a global phase in radians and return this circuit."""
        return self._append(
            self._builder.global_phase,
            _validate_finite_real("global_phase", "phi", phi),
        )

    def pauli(self, targets: Sequence[int], paulis: Sequence[str]) -> CircuitBuilder:
        """Append ordered tensor-product Pauli factors; return this builder.

        Pair distinct nonempty `targets` with an equal-length sequence of
        `X` / `Y` / `Z` labels. Invalid inputs raise `InvalidCircuitError`.
        See the [builder contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
        """
        normalized_targets = self._normalize_targets(targets)
        normalized_paulis = _normalize_paulis(paulis)
        return self._append(self._builder.pauli, normalized_targets, normalized_paulis)

    def pauli_rotation(
        self, targets: Sequence[int], paulis: Sequence[str], angle: float
    ) -> CircuitBuilder:
        """Append `exp(-i * angle * P / 2)` in radians; return this builder.

        `targets` / `paulis` follow `pauli`; `angle` is a finite real excluding
        `bool`. Invalid inputs raise `InvalidCircuitError`. See the
        [builder contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
        """
        normalized_targets = self._normalize_targets(targets)
        normalized_paulis = _normalize_paulis(paulis)
        normalized_angle = _validate_finite_real("pauli_rotation", "angle", angle)
        return self._append(
            self._builder.pauli_rotation,
            normalized_targets,
            normalized_paulis,
            normalized_angle,
        )

    def _multi_controlled(
        self, controls: Sequence[int], target: int, matrix: object, source: _ControlledSource = None
    ) -> CircuitBuilder:
        """Append an all-ones multi-controlled one-qubit matrix gate."""
        try:
            normalized_controls = [self._normalize_qubit(control) for control in controls]
            normalized_target = self._normalize_qubit(target)
            array = np.asarray(matrix, dtype=np.complex128)
            if array.shape != (2, 2):
                raise InvalidCircuitError("multi_controlled matrix must be 2x2")
            if not np.all(np.isfinite(array)):
                raise InvalidCircuitError("multi_controlled matrix values must be finite")
            flattened = array.reshape(-1)
        except InvalidCircuitError:
            raise
        except Exception as exc:
            raise InvalidCircuitError("multi_controlled matrix must be numeric") from exc
        self._append(
            self._builder.multi_controlled,
            normalized_controls,
            normalized_target,
            flattened.real.tolist(),
            flattened.imag.tolist(),
        )
        # Matrix coefficients alone cannot recover the original rotation angle.
        self._controlled_sources.append(source)
        return self

    def u1(self, target: int, lambda_: float) -> CircuitBuilder:
        """Append a ``U1`` gate and return this circuit."""
        normalized_lambda = _validate_finite_real("u1", "lambda", lambda_)
        return self._append(self._builder.u1, self._normalize_qubit(target), normalized_lambda)

    def u2(self, target: int, phi: float, lambda_: float) -> CircuitBuilder:
        """Append a ``U2`` gate and return this circuit."""
        normalized_phi = _validate_finite_real("u2", "phi", phi)
        normalized_lambda = _validate_finite_real("u2", "lambda", lambda_)
        return self._append(
            self._builder.u2,
            self._normalize_qubit(target),
            normalized_phi,
            normalized_lambda,
        )

    def u3(self, target: int, theta: float, phi: float, lambda_: float) -> CircuitBuilder:
        """Append a ``U3`` gate and return this circuit."""
        normalized_theta = _validate_finite_real("u3", "theta", theta)
        normalized_phi = _validate_finite_real("u3", "phi", phi)
        normalized_lambda = _validate_finite_real("u3", "lambda", lambda_)
        return self._append(
            self._builder.u3,
            self._normalize_qubit(target),
            normalized_theta,
            normalized_phi,
            normalized_lambda,
        )

    def cnot(self, control: int, target: int) -> CircuitBuilder:
        """Append a ``CNOT`` gate and return this circuit."""
        return self._append(
            self._builder.cnot,
            self._normalize_qubit(control),
            self._normalize_qubit(target),
        )

    def cz(self, control: int, target: int) -> CircuitBuilder:
        """Append a ``CZ`` gate and return this circuit."""
        return self._append(
            self._builder.cz,
            self._normalize_qubit(control),
            self._normalize_qubit(target),
        )

    def swap(self, target1: int, target2: int) -> CircuitBuilder:
        """Append a ``SWAP`` gate and return this circuit."""
        return self._append(
            self._builder.swap,
            self._normalize_qubit(target1),
            self._normalize_qubit(target2),
        )

    def toffoli(self, control1: int, control2: int, target: int) -> CircuitBuilder:
        """Append a ``TOFFOLI`` gate and return this circuit."""
        return self._append(
            self._builder.toffoli,
            self._normalize_qubit(control1),
            self._normalize_qubit(control2),
            self._normalize_qubit(target),
        )

    def unitary_matrix(self, targets: Sequence[int], matrix: object) -> CircuitBuilder:
        """Append an owned arbitrary-arity unitary; return this builder.

        `targets` preserves local matrix bit order. The matrix must have exact
        shape `(2**len(targets), 2**len(targets))`, finite values, and be nearly
        unitary; malformed inputs raise `InvalidCircuitError`. Caller mutation
        after append does not affect the circuit. See the
        [matrix contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
        """
        normalized_targets = self._normalize_targets(targets)
        try:
            array = np.asarray(matrix)
            dimension = 2 ** len(normalized_targets)
            if array.shape != (dimension, dimension):
                raise InvalidCircuitError(
                    "unitary_matrix shape must be square with dimension 2**len(targets)"
                )
            precision = _matrix_precision(array.dtype)
            if precision == "f32":
                flattened = array.astype(np.complex64, copy=False).reshape(-1)
                native_method = self._builder.unitary_matrix
            else:
                # Python numeric literals and QURI's tuple payloads normalize to
                # complex128.  Keep that precision rather than silently narrowing.
                flattened = array.astype(np.complex128, copy=False).reshape(-1)
                native_method = self._builder.unitary_matrix_f64
            # Keep the typed complex buffer until the private PyO3 boundary.
            # The native builder splits and copies it into its owned circuit
            # snapshot, so caller mutation after this method returns cannot
            # affect it.
            matrix_buffer = flattened
        except InvalidCircuitError:
            raise
        except MemoryError:
            raise
        except Exception as exc:
            raise InvalidCircuitError(
                "unitary_matrix values must be numeric",
                error_code="invalid_input",
                category="invalid",
            ) from exc
        return self._append(
            native_method,
            normalized_targets,
            matrix_buffer,
        )


class Circuit:
    """Immutable validated quantum-circuit snapshot created by `CircuitBuilder.build`."""

    __slots__ = ("_controlled_sources", "_n_clbits", "_n_qubits", "_native", "_snapshot_token")
    _controlled_sources: tuple[_ControlledSource, ...]
    _native: NativeCircuit
    _n_qubits: int
    _n_clbits: int
    _snapshot_token: object
    __hash__ = None

    def __new__(cls, *args: object, **kwargs: object) -> Circuit:
        """Reject direct construction; use `CircuitBuilder.build`.

        @private
        """
        del cls, args, kwargs
        raise TypeError("Circuit objects are created by CircuitBuilder.build()")

    def __setattr__(self, name: str, value: object) -> None:
        del value
        raise AttributeError("Circuit is immutable")

    def __delattr__(self, name: str) -> None:
        del name
        raise AttributeError("Circuit is immutable")

    @property
    def n_qubits(self) -> int:
        """Return the quantum register width."""
        return self._n_qubits

    @property
    def n_clbits(self) -> int:
        """Return the classical register width."""
        return self._n_clbits

    def _gate_records(self) -> tuple[list[_GateRecord], tuple[_ControlledSource, ...]]:
        """Copy gate data in application order for the QURI adapter."""
        return self._native.gate_records(), self._controlled_sources

    @staticmethod
    def _compile_rotations(
        n_qubits: int,
        operations: Sequence[Circuit | tuple[str, list[int], list[str]]],
    ) -> Callable[[Sequence[float]], Circuit]:
        """Interleave static circuit runs with one positional slot per rotation."""
        count = sum(not isinstance(op, Circuit) for op in operations)
        try:
            builder = NativeParametricCircuitBuilder(n_qubits, count)
            rotations = {"RX": builder.rx, "RY": builder.ry, "RZ": builder.rz}
            slot = 0
            for op in operations:
                if isinstance(op, Circuit):
                    builder.append_circuit(op._native)
                    continue
                axis, targets, paulis = op
                if axis == "PauliRotation":
                    builder.pauli_rotation(targets, paulis, slot)
                else:
                    rotations[axis](targets[0], slot)
                slot += 1
            plan = builder.snapshot()
        except ValueError as exc:
            raise _translate_invalid_circuit_error(exc) from exc

        sources = tuple(
            source
            for op in operations
            if isinstance(op, Circuit)
            for source in op._controlled_sources
        )

        def bind(values: Sequence[float]) -> Circuit:
            try:
                return _circuit_snapshot(plan.bind(list(values)), n_qubits, 0, sources)
            except ValueError as exc:
                raise _translate_invalid_circuit_error(exc) from exc

        return bind

    def _normalize_qubit(self, qubit: object) -> int:
        """Normalize one qubit index for internal simulator validation."""
        return _normalize_integer(
            qubit,
            name="qubit index",
            minimum=0,
            maximum=self._n_qubits - 1,
        )


def _circuit_snapshot(
    native: NativeCircuit,
    n_qubits: int,
    n_clbits: int,
    controlled_sources: tuple[_ControlledSource, ...] = (),
) -> Circuit:
    """Create the immutable snapshot owned by ``CircuitBuilder.build``."""
    circuit = object.__new__(Circuit)
    object.__setattr__(circuit, "_controlled_sources", controlled_sources)
    object.__setattr__(circuit, "_native", native)
    object.__setattr__(circuit, "_n_qubits", n_qubits)
    object.__setattr__(circuit, "_n_clbits", n_clbits)
    object.__setattr__(circuit, "_snapshot_token", _CIRCUIT_SNAPSHOT_TOKEN)
    return circuit
