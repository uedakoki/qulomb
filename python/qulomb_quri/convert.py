"""Circuit conversion helpers for QURI Parts interoperability."""

from __future__ import annotations

from cmath import exp
from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from operator import index as operator_index
from struct import calcsize
from types import MappingProxyType
from typing import SupportsFloat, SupportsIndex, cast

from qulomb import Circuit, CircuitBuilder, InvalidCircuitError
from quri_parts.circuit import ImmutableQuantumCircuit, QuantumCircuit, QuantumGate, UnitaryMatrix

from ._generated_gate_compatibility import (
    BIND_TO_CONCRETE_QURI_NAMES,
    EXPLICITLY_UNSUPPORTED_QURI_NAMES,
    QURI_GATE_SPECS,
    CompatibilityClass,
    QuriGateSpec,
)
from ._types import CircuitLike, GateLike, ParametricCircuitLike, _ShotCircuitLike
from .errors import (
    CircuitConversionError,
    UnsupportedGateError,
)
from .errors import (
    _safe_value_summary as _safe_quri_value_summary,
)

_PAULI_LABELS = MappingProxyType({1: "X", 2: "Y", 3: "Z"})
_USIZE_MAX = (1 << (calcsize("P") * 8)) - 1
_BIND_TO_CONCRETE_PARAMETRIC_NAMES = frozenset(name.upper() for name in BIND_TO_CONCRETE_QURI_NAMES)


class _QuriPayloadError(ValueError):
    """Internal marker for catalog payload errors that need gate context."""


def _matrix_for_multi_controlled(name: str, parameters: tuple[float, ...]) -> list[list[complex]]:
    half = parameters[0] / 2 if parameters else 0.0
    if name == "MCX":
        return [[0, 1], [1, 0]]
    if name == "MCY":
        return [[0, -1j], [1j, 0]]
    if name == "MCZ":
        return [[1, 0], [0, -1]]
    if name == "MCH":
        value = 2**-0.5
        return [[value, value], [value, -value]]
    if name in {"MCS", "MCSdag", "MCT", "MCTdag", "MCSqrtX", "MCSqrtXdag", "MCSqrtY", "MCSqrtYdag"}:
        phase = {
            "MCS": 1j,
            "MCSdag": -1j,
            "MCT": complex(2**-0.5, 2**-0.5),
            "MCTdag": complex(2**-0.5, -(2**-0.5)),
        }.get(name)
        if phase is not None:
            return [[1, 0], [0, phase]]
        if name == "MCSqrtX":
            return [[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]]
        if name == "MCSqrtXdag":
            return [[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]]
        if name == "MCSqrtY":
            return [[0.5 + 0.5j, -0.5 - 0.5j], [0.5 + 0.5j, 0.5 + 0.5j]]
        return [[0.5 - 0.5j, 0.5 - 0.5j], [-0.5 + 0.5j, 0.5 - 0.5j]]
    if name == "MCRX":
        sine, cosine = __import__("math").sin(half), __import__("math").cos(half)
        return [[cosine, -1j * sine], [-1j * sine, cosine]]
    if name == "MCRY":
        sine, cosine = __import__("math").sin(half), __import__("math").cos(half)
        return [[cosine, -sine], [sine, cosine]]
    if name == "MCRZ":
        import cmath

        return [[cmath.exp(-1j * half), 0], [0, cmath.exp(1j * half)]]
    if name == "MCU1":
        import cmath

        return [[1, 0], [0, cmath.exp(1j * parameters[0])]]
    raise CircuitConversionError(f"unsupported QURI multi-controlled gate: {name}")


def _multi_controlled_gate(
    targets: list[int],
    controls: list[int],
    matrix: list[list[complex]],
    source: tuple[str, tuple[float, ...]] | None,
) -> QuantumGate:
    if source is not None:
        name, params = source
        if _matrix_for_multi_controlled(name, params) == matrix:
            return QuantumGate(name, targets, controls, params=params)
    else:
        for name, spec in QURI_GATE_SPECS.items():
            if (
                name.startswith("MC")
                and not spec.parameter_shape
                and _matrix_for_multi_controlled(name, ()) == matrix
            ):
                return QuantumGate(name, targets, controls)
    raise UnsupportedGateError("cannot exactly represent MultiControlled matrix in QURI")


def circuit_from_qulomb(circuit: Circuit) -> ImmutableQuantumCircuit:
    """Copy a concrete Qulomb circuit into an immutable QURI circuit.

    Global phase is preserved by a scalar unitary on qubit zero. Measurement
    and multi-controlled matrices without an exact named QURI representation
    raise `UnsupportedGateError`.
    """
    if not isinstance(circuit, Circuit):
        raise CircuitConversionError("expected an immutable Qulomb Circuit")
    result = QuantumCircuit(circuit.n_qubits, circuit.n_clbits)
    records, controlled_sources = circuit._gate_records()
    sources = iter(controlled_sources)
    for name, targets, controls, params, paulis, entries in records:
        if name == "Measurement":
            raise UnsupportedGateError("Measurement is only supported by the shot runner")
        if name == "GlobalPhase":
            scalar = exp(1j * params[0])
            gate = UnitaryMatrix([0], [[scalar, 0], [0, scalar]])
        elif name in {"UnitaryMatrix", "MultiControlled"}:
            dim = 1 << len(targets)
            matrix = [
                [complex(re, im) for re, im in entries[i : i + dim]]
                for i in range(0, len(entries), dim)
            ]
            gate = (
                UnitaryMatrix(targets, matrix)
                if name == "UnitaryMatrix"
                else _multi_controlled_gate(targets, controls, matrix, next(sources))
            )
        else:
            gate = QuantumGate(name, targets, controls, params=params, pauli_ids=paulis)
        result.add_gate(gate)
    return result.freeze()


def _arity_bounds(arity: int | tuple[int, int | None]) -> tuple[int, int | None]:
    return (arity, arity) if isinstance(arity, int) else arity


def _validate_quri_qubit_arity(
    arity: int | tuple[int, int | None], count: int, *, field: str
) -> None:
    minimum, maximum = _arity_bounds(arity)
    if count >= minimum and (maximum is None or count <= maximum):
        return
    if field == "target":
        if minimum == maximum == 1:
            message = "expected one target"
        elif minimum == maximum == 2:
            message = "expected two targets"
        elif (minimum, maximum) == (1, 2):
            message = "expected one or two targets"
        else:
            message = f"expected {minimum} targets"
    else:
        message = "expected one control" if minimum == 1 else f"expected {minimum} controls"
    raise _QuriPayloadError(message)


def _quri_parameter_count(spec: QuriGateSpec) -> int:
    shape = spec.parameter_shape
    if shape is None:
        return 0
    if shape == "angle":
        return 1
    if isinstance(shape, tuple):
        return len(shape)
    raise AssertionError(f"specialized parameter shape reached simple conversion: {shape}")


def _read_and_validate_targets(
    gate: GateLike, *, name: str, spec: QuriGateSpec, circuit_gate_index: int
) -> tuple[int, ...]:
    targets = _normalize_quri_qubit_indices(
        _require_attr(gate, "target_indices", gate_name=name),
        gate_name=name,
        circuit_gate_index=circuit_gate_index,
        field="target",
    )
    _validate_quri_qubit_arity(spec.target_arity, len(targets), field="target")
    return targets


def _read_and_validate_controls(
    gate: GateLike, *, name: str, spec: QuriGateSpec, circuit_gate_index: int
) -> tuple[int, ...]:
    # Zero-control structural gates may omit the unused attribute. If it is
    # present, validate it instead of silently dropping the declared controls.
    if spec.control_arity == 0:
        try:
            payload = getattr(gate, "control_indices", ())
        except Exception as exc:
            raise CircuitConversionError(
                f"invalid QURI gate payload for {name}: unable to read control_indices"
            ) from exc
    else:
        payload = _require_attr(gate, "control_indices", gate_name=name)
    controls = _normalize_quri_qubit_indices(
        payload,
        gate_name=name,
        circuit_gate_index=circuit_gate_index,
        field="control",
    )
    _validate_quri_qubit_arity(spec.control_arity, len(controls), field="control")
    return controls


def _read_and_validate_parameters(
    gate: GateLike, *, name: str, spec: QuriGateSpec, circuit_gate_index: int
) -> tuple[float, ...]:
    raw_parameters = _read_quri_parameters(
        gate, gate_name=name, circuit_gate_index=circuit_gate_index
    )
    _validate_quri_parameter_count(_quri_parameter_count(spec), len(raw_parameters))
    return _normalize_quri_scalar_parameters(
        raw_parameters,
        gate_name=name,
        circuit_gate_index=circuit_gate_index,
    )


def _convert_simple_gate(
    builder: CircuitBuilder,
    gate: GateLike,
    *,
    name: str,
    spec: QuriGateSpec,
    circuit_gate_index: int,
) -> CircuitBuilder:
    """Convert a regular gate entirely from generated catalog metadata."""
    control_minimum, _ = _arity_bounds(spec.control_arity)
    controls = (
        _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        if control_minimum
        else ()
    )

    # QURI historically reports malformed multi-parameter U payloads before
    # target arity.  The generated tuple shape identifies that family without
    # maintaining a second gate-name or dispatch table.
    validate_parameters_first = (
        isinstance(spec.parameter_shape, tuple) and len(spec.parameter_shape) > 1
    )
    parameters = (
        _read_and_validate_parameters(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        if validate_parameters_first
        else ()
    )
    targets = _read_and_validate_targets(
        gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
    )
    if not validate_parameters_first and spec.parameter_shape is not None:
        parameters = _read_and_validate_parameters(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )

    if not control_minimum:
        controls = _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )

    if spec.builder_method is None:
        raise AssertionError(f"direct gate lacks builder method: {name}")
    method = getattr(builder, spec.builder_method)
    return method(*controls, *targets, *parameters)


def _controlled_matrix(
    builder: CircuitBuilder,
    controls: Sequence[int],
    target: int,
    matrix: object,
    source: tuple[str, tuple[float, ...]] | None = None,
) -> CircuitBuilder:
    if controls:
        return builder._multi_controlled(controls, target, matrix, source)
    return builder.unitary_matrix([target], matrix)


def _apply_to_pair(
    builder: CircuitBuilder,
    targets: tuple[int, ...],
    controls: tuple[int, ...],
    left: int,
    right: int,
    matrix: object,
) -> None:
    """Conjugate a one-bit operation to act on just two local basis states."""
    difference = left ^ right
    pivot = difference.bit_length() - 1
    target = targets[pivot]
    others = tuple(bit for i, bit in enumerate(targets) if i != pivot)
    # CNOTs make the labels agree outside the pivot. Negative controls
    # then select the common label without allocating a dense matrix.
    flips = tuple(bit for i, bit in enumerate(targets[:pivot]) if difference >> i & 1)
    common = right if left >> pivot & 1 else left
    zeros = tuple(bit for i, bit in enumerate(targets) if i != pivot and not common >> i & 1)
    for bit in flips:
        builder.cnot(target, bit)
    for bit in zeros:
        builder.x(bit)
    _controlled_matrix(builder, controls + others, target, matrix)
    for bit in zeros:
        builder.x(bit)
    for bit in flips:
        builder.cnot(target, bit)


def _append_permutation(
    builder: CircuitBuilder,
    gate: GateLike,
    targets: tuple[int, ...],
    controls: tuple[int, ...],
    circuit_gate_index: int,
    qubit_count: int,
) -> CircuitBuilder:
    bits = targets + controls
    if len(set(bits)) != len(bits) or max(bits) >= qubit_count:
        raise _QuriPayloadError("targets and controls must be distinct and in range")
    permutation = _require_attr(gate, "permutation", gate_name="Permutation")
    table = _normalize_quri_qubit_indices(
        _require_attr(permutation, "table", gate_name="Permutation"),
        gate_name="Permutation",
        circuit_gate_index=circuit_gate_index,
        field="table",
    )
    if len(table) != 1 << len(targets) or len(set(table)) != len(table) or max(table) >= len(table):
        raise _QuriPayloadError("expected a permutation of all target basis indices")
    values = _normalize_quri_qubit_indices(
        _require_attr(gate, "control_values", gate_name="Permutation"),
        gate_name="Permutation",
        circuit_gate_index=circuit_gate_index,
        field="control value",
    )
    if len(values) != len(controls) or any(value > 1 for value in values):
        raise _QuriPayloadError("expected one binary value per control")
    diagonal = _require_attr(permutation, "diagonal", gate_name="Permutation")
    phases: list[complex] = []
    if diagonal is not None:
        try:
            phases = [complex(value) for value in cast(Iterable[complex], diagonal)]
        except Exception as exc:
            raise _QuriPayloadError("invalid phase diagonal") from exc
        if len(phases) != len(table) or not all(abs(abs(z) - 1) <= 1e-6 for z in phases):
            raise _QuriPayloadError("expected one unit phase per output")
        phases = [z / abs(z) for z in phases]

    zeros = tuple(bit for bit, value in zip(controls, values, strict=True) if not value)
    for bit in zeros:
        builder.x(bit)
    # Each cycle (a b c ...) is the sequence of swaps (a b), (a c), ...
    visited = bytearray(len(table))
    for start, destination in enumerate(table):
        if visited[start]:
            continue
        while destination != start:
            _apply_to_pair(builder, targets, controls, start, destination, [[0, 1], [1, 0]])
            visited[destination] = 1
            destination = table[destination]
    for index in range(0, len(phases), 2):
        even, odd = phases[index : index + 2]
        if even != 1 or odd != 1:
            _apply_to_pair(builder, targets, controls, index, index + 1, [[even, 0], [0, odd]])
    for bit in zeros:
        builder.x(bit)
    return builder


def _convert_direct_gate(
    builder: CircuitBuilder,
    gate: GateLike,
    *,
    name: str,
    spec: QuriGateSpec,
    circuit_gate_index: int,
    qubit_count: int,
) -> CircuitBuilder:
    if name == "Permutation":
        targets = _read_and_validate_targets(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        controls = _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        return _append_permutation(
            builder, gate, targets, controls, circuit_gate_index, qubit_count
        )
    if spec.builder_method == "identity":
        targets = _read_and_validate_targets(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        controls = _normalize_quri_qubit_indices(
            _require_attr(gate, "control_indices", gate_name=name),
            gate_name=name,
            circuit_gate_index=circuit_gate_index,
            field="control",
        )
        parameters = _read_quri_parameters(
            gate, gate_name=name, circuit_gate_index=circuit_gate_index
        )
        if controls or parameters:
            raise _QuriPayloadError("Identity expects one target, no controls, and no parameters")
        if targets[0] >= qubit_count:
            raise _QuriPayloadError("target out of range")
        return builder
    if name in {"Pauli", "PauliRotation"}:
        targets = _read_and_validate_targets(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        try:
            raw_pauli_ids = _require_attr(gate, "pauli_ids", gate_name=name)
            pauli_ids = tuple(cast(Iterable[object], raw_pauli_ids))
        except (TypeError, ValueError) as exc:
            raise CircuitConversionError(
                f"invalid QURI gate payload for {name}: missing pauli_ids"
            ) from exc
        labels_list: list[str] = []
        for value in pauli_ids:
            try:
                valid_id = type(value) is int or (
                    not isinstance(value, bool) and isinstance(value, Integral)
                )
                label = _PAULI_LABELS.get(cast(int, value), "") if valid_id else ""
            except Exception:  # noqa: BLE001 - foreign IDs must normalize to adapter errors
                label = ""
            labels_list.append(label)
        labels = tuple(labels_list)
        if not targets or len(labels) != len(targets) or not all(labels):
            raise _QuriPayloadError("Pauli targets and pauli_ids must have equal non-empty length")
        if name == "Pauli":
            return builder.pauli(targets, labels)
        parameters = _normalize_quri_scalar_parameters(
            _read_quri_parameters(gate, gate_name=name, circuit_gate_index=circuit_gate_index),
            gate_name=name,
            circuit_gate_index=circuit_gate_index,
        )
        if len(parameters) != 1:
            raise _QuriPayloadError("expected one parameter")
        return builder.pauli_rotation(targets, labels, parameters[0])
    if spec.builder_method == "unitary_matrix":
        targets = _normalize_quri_qubit_indices(
            _require_attr(gate, "target_indices", gate_name=name),
            gate_name=name,
            circuit_gate_index=circuit_gate_index,
            field="target",
        )
        matrix = _require_attr(gate, "unitary_matrix", gate_name=name)
        _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        return builder.unitary_matrix(targets, matrix)
    control_minimum, control_maximum = _arity_bounds(spec.control_arity)
    if control_minimum == 1 and control_maximum is None:
        controls = _read_and_validate_controls(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        targets = _read_and_validate_targets(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        parameters = _read_and_validate_parameters(
            gate, name=name, spec=spec, circuit_gate_index=circuit_gate_index
        )
        return _controlled_matrix(
            builder,
            controls,
            targets[0],
            _matrix_for_multi_controlled(name, parameters),
            (name, parameters),
        )
    return _convert_simple_gate(
        builder,
        gate,
        name=name,
        spec=spec,
        circuit_gate_index=circuit_gate_index,
    )


def _require_attr(value: object, attr: str, *, gate_name: str) -> object:
    try:
        return getattr(value, attr)
    except Exception as exc:
        raise CircuitConversionError(
            f"invalid QURI gate payload for {gate_name}: missing {attr}"
        ) from exc


def _validate_quri_parameter_count(expected: int, actual: int) -> None:
    if actual == expected:
        return
    message = "expected one parameter" if expected == 1 else f"expected {expected} parameters"
    raise _QuriPayloadError(message)


def _invalid_quri_scalar_parameter_error(
    *,
    gate_name: str,
    circuit_gate_index: int,
    parameter_index: int,
    value: object,
) -> CircuitConversionError:
    value_summary = _safe_quri_value_summary(value)
    return CircuitConversionError(
        f"invalid QURI gate payload for {gate_name} "
        f"at circuit gate index {circuit_gate_index}: "
        f"parameter index {parameter_index} must be a finite real number, got {value_summary}"
    )


def _invalid_quri_qubit_index_error(
    *,
    gate_name: str,
    circuit_gate_index: int,
    field: str,
    element_index: int,
    value: object,
) -> CircuitConversionError:
    value_summary = _safe_quri_value_summary(value)
    return CircuitConversionError(
        f"invalid QURI gate payload for {gate_name} "
        f"at circuit gate index {circuit_gate_index}: "
        f"{field} index {element_index} must be a non-negative integer, got {value_summary}"
    )


def _is_quri_supported_scalar_value(
    value: object,
    *,
    gate_name: str,
    circuit_gate_index: int,
    parameter_index: int,
) -> bool:
    try:
        return not isinstance(value, bool) and isinstance(value, Real)
    except Exception:  # noqa: BLE001 - type checks on foreign values must normalize to adapter errors
        raise _invalid_quri_scalar_parameter_error(
            gate_name=gate_name,
            circuit_gate_index=circuit_gate_index,
            parameter_index=parameter_index,
            value=value,
        ) from None


def _normalize_quri_scalar_parameters(
    parameters: Sequence[object],
    *,
    gate_name: str,
    circuit_gate_index: int,
) -> tuple[float, ...]:
    normalized: list[float] = []
    for parameter_index, value in enumerate(parameters):
        if not _is_quri_supported_scalar_value(
            value,
            gate_name=gate_name,
            circuit_gate_index=circuit_gate_index,
            parameter_index=parameter_index,
        ):
            raise _invalid_quri_scalar_parameter_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                parameter_index=parameter_index,
                value=value,
            )
        try:
            float_value = float(cast(SupportsFloat, value))
        except Exception:  # noqa: BLE001 - float conversion failures must normalize to adapter errors
            raise _invalid_quri_scalar_parameter_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                parameter_index=parameter_index,
                value=value,
            ) from None
        if not isfinite(float_value):
            raise _invalid_quri_scalar_parameter_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                parameter_index=parameter_index,
                value=value,
            )
        normalized.append(float_value)
    return tuple(normalized)


def _normalize_quri_qubit_indices(
    values: object,
    *,
    gate_name: str,
    circuit_gate_index: int,
    field: str,
) -> tuple[int, ...]:
    try:
        raw_indices = tuple(cast(Iterable[object], values))
    except Exception:  # noqa: BLE001 - malformed index containers must normalize to adapter errors
        raise CircuitConversionError(
            f"invalid QURI gate payload for {gate_name} "
            f"at circuit gate index {circuit_gate_index}: unable to read {field}_indices"
        ) from None

    normalized: list[int] = []
    for element_index, value in enumerate(raw_indices):
        if type(value) is int and 0 <= value <= _USIZE_MAX:
            normalized.append(value)
            continue
        try:
            is_supported_integer = not isinstance(value, bool) and isinstance(value, Integral)
        except Exception:  # noqa: BLE001 - type checks on foreign values must normalize
            raise _invalid_quri_qubit_index_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                field=field,
                element_index=element_index,
                value=value,
            ) from None
        if not is_supported_integer:
            raise _invalid_quri_qubit_index_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                field=field,
                element_index=element_index,
                value=value,
            )
        try:
            normalized_index = int(value)
        except Exception:  # noqa: BLE001 - int conversion failures must normalize
            raise _invalid_quri_qubit_index_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                field=field,
                element_index=element_index,
                value=value,
            ) from None
        if normalized_index < 0 or normalized_index > _USIZE_MAX:
            raise _invalid_quri_qubit_index_error(
                gate_name=gate_name,
                circuit_gate_index=circuit_gate_index,
                field=field,
                element_index=element_index,
                value=value,
            )
        normalized.append(normalized_index)
    return tuple(normalized)


def _validate_shot_measurements(
    gates: Sequence[object], *, qubit_count: int, cbit_count: int
) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Validate shot-only Measurement payloads before creating a native builder."""
    validated: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    for circuit_gate_index, gate in enumerate(gates):
        try:
            catalog_name = cast(GateLike, gate).name
        except Exception as exc:
            raise CircuitConversionError("invalid QURI gate payload: missing name") from exc
        if catalog_name != "Measurement":
            continue
        targets = _normalize_quri_qubit_indices(
            _require_attr(gate, "target_indices", gate_name=catalog_name),
            gate_name=catalog_name,
            circuit_gate_index=circuit_gate_index,
            field="target",
        )
        cbits = _normalize_quri_qubit_indices(
            _require_attr(gate, "classical_indices", gate_name=catalog_name),
            gate_name=catalog_name,
            circuit_gate_index=circuit_gate_index,
            field="classical",
        )
        if not targets or len(targets) != len(cbits):
            raise CircuitConversionError(
                "invalid QURI gate payload for Measurement: invalid input: "
                "measurement targets and cbits must be non-empty and have equal length"
            )
        if len(set(targets)) != len(targets) or len(set(cbits)) != len(cbits):
            raise CircuitConversionError(
                "invalid QURI gate payload for Measurement: invalid input: "
                "measurement targets and cbits must be unique"
            )
        if any(target >= qubit_count for target in targets):
            raise CircuitConversionError(
                "invalid QURI gate payload for Measurement: "
                f"qubit index out of range: {max(targets)}"
            )
        if any(cbit >= cbit_count for cbit in cbits):
            raise CircuitConversionError(
                "invalid QURI gate payload for Measurement: "
                f"classical bit out of range: {max(cbits)}"
            )
        validated[circuit_gate_index] = (targets, cbits)
    return validated


def _read_quri_parameters(
    gate: GateLike,
    *,
    gate_name: str,
    circuit_gate_index: int,
) -> tuple[object, ...]:
    try:
        return tuple(gate.params)
    except Exception:  # noqa: BLE001 - malformed gate payload errors must not leak
        raise CircuitConversionError(
            f"invalid QURI gate payload for {gate_name} "
            f"at circuit gate index {circuit_gate_index}: unable to read params"
        ) from None


def _validated_parametric_binding_values(
    parameter_values: Sequence[float], *, expected_count: int
) -> tuple[float, ...]:
    if isinstance(parameter_values, (str, bytes, bytearray, Mapping)):
        raise CircuitConversionError(
            "invalid QURI parametric binding values: expected a positional sequence"
        )
    try:
        positional_values = tuple(parameter_values)
    except Exception:  # noqa: BLE001 - malformed foreign sequences normalize at the adapter boundary
        raise CircuitConversionError(
            "invalid QURI parametric binding values: expected a positional sequence"
        ) from None
    if len(positional_values) != expected_count:
        raise CircuitConversionError(
            "invalid QURI parametric binding values: "
            f"expected {expected_count} values, got {len(positional_values)}"
        )
    values: list[float] = []
    for index, value in enumerate(positional_values):
        message = (
            f"invalid QURI parametric binding values: expected finite real number at index {index}"
        )
        try:
            is_supported_real = not isinstance(value, bool) and isinstance(value, Real)
        except Exception:  # noqa: BLE001 - type checks on foreign values must normalize
            raise CircuitConversionError(message) from None
        if not is_supported_real:
            raise CircuitConversionError(message)
        try:
            float_value = float(value)
            is_finite = isfinite(float_value)
        except Exception:  # noqa: BLE001 - foreign numeric conversion failures must normalize
            raise CircuitConversionError(message) from None
        if not is_finite:
            raise CircuitConversionError(message)
        values.append(float_value)
    return tuple(values)


def _validate_parametric_gate_names(
    gates: Sequence[object],
    *,
    reject_explicitly_unsupported: bool = False,
    suppress_attribute_error_cause: bool = False,
) -> tuple[str, ...]:
    """Normalize parametric gate names and enforce the generated allowlist.

    The concrete helper and the private native bridge intentionally share the
    same parametric-family rule.  ``Measurement`` remains a concrete-helper
    post-binding rejection for compatibility, while the native bridge keeps
    its established pre-binding rejection by opting into the explicit
    unsupported catalog check.
    """
    names: list[str] = []
    for gate in gates:
        try:
            gate_name = cast(GateLike, gate).name
        except Exception as exc:
            error = CircuitConversionError("invalid QURI parametric gate payload: missing name")
            if suppress_attribute_error_cause:
                raise error from None
            raise error from exc
        if not isinstance(gate_name, str):
            raise CircuitConversionError(
                "invalid QURI parametric gate payload: name must be a string"
            )
        normalized = gate_name.upper()
        if reject_explicitly_unsupported and gate_name in EXPLICITLY_UNSUPPORTED_QURI_NAMES:
            raise UnsupportedGateError(f"unsupported QURI gate: {gate_name}")
        if (
            normalized.startswith("PARAMETRIC")
            and normalized not in _BIND_TO_CONCRETE_PARAMETRIC_NAMES
        ):
            raise UnsupportedGateError(f"unsupported QURI parametric gate: {gate_name}")
        names.append(gate_name)
    return tuple(names)


def _validate_parametric_parameter_count(parameter_count: object) -> int:
    """Normalize a QURI parameter count before binding or native planning."""
    if isinstance(parameter_count, bool) or not isinstance(parameter_count, Integral):
        raise CircuitConversionError(
            "invalid QURI parametric circuit payload: parameter_count must be a "
            "non-negative integer"
        )
    if parameter_count < 0:
        raise CircuitConversionError(
            "invalid QURI parametric circuit payload: parameter_count must be a "
            "non-negative integer"
        )
    return int(parameter_count)


def _gate_name(gate: GateLike) -> str:
    try:
        name = gate.name
    except Exception as exc:
        raise CircuitConversionError("invalid QURI gate payload: missing name") from exc
    if not isinstance(name, str):
        raise CircuitConversionError("invalid QURI gate payload: name must be a string")
    return name


def _append_concrete_gate(
    builder: CircuitBuilder, gate: GateLike, name: str, circuit_gate_index: int
) -> CircuitBuilder:
    spec = QURI_GATE_SPECS.get(name)
    if spec is None or spec.classification is not CompatibilityClass.DIRECT_CONCRETE:
        raise UnsupportedGateError(f"unsupported QURI gate: {name}")
    try:
        return _convert_direct_gate(
            builder,
            gate,
            name=spec.quri_name,
            spec=spec,
            circuit_gate_index=circuit_gate_index,
            qubit_count=builder.n_qubits,
        )
    except CircuitConversionError:
        raise
    except (_QuriPayloadError, InvalidCircuitError) as exc:
        raise CircuitConversionError(
            f"invalid QURI gate payload for {spec.quri_name}: {exc}"
        ) from exc


def convert_gate(quri_gate: QuantumGate | GateLike, builder: CircuitBuilder) -> CircuitBuilder:
    """Append a concrete QURI gate and return the same builder.

    Indices refer to the builder's qubits. Unsupported gates, including
    measurements and unbound gates, raise `UnsupportedGateError`. Malformed
    gates raise `CircuitConversionError` before changing the builder.
    """
    if not isinstance(builder, CircuitBuilder):
        raise TypeError("builder must be a CircuitBuilder")
    gate = cast(GateLike, quri_gate)
    return _append_concrete_gate(builder, gate, _gate_name(gate), 0)


def _convert_circuit(quri_circuit: CircuitLike, *, allow_measurement: bool) -> Circuit:
    """Convert a QURI circuit, optionally using the private shot route."""
    try:
        qubit_count = quri_circuit.qubit_count
    except Exception as exc:
        raise CircuitConversionError("invalid QURI circuit payload: missing qubit_count") from exc
    validated_measurements: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}
    if allow_measurement:
        try:
            gates = tuple(quri_circuit.gates)
        except Exception as exc:
            raise CircuitConversionError(
                "invalid QURI circuit payload: unable to read gates"
            ) from exc
        try:
            normalized_qubit_count = operator_index(cast(SupportsIndex, qubit_count))
            cbit_count = cast(_ShotCircuitLike, quri_circuit).cbit_count
            normalized_cbit_count = operator_index(cast(SupportsIndex, cbit_count))
            validated_measurements = _validate_shot_measurements(
                gates,
                qubit_count=normalized_qubit_count,
                cbit_count=normalized_cbit_count,
            )
            builder = CircuitBuilder(qubit_count, cbit_count)
        except CircuitConversionError:
            raise
        except Exception as exc:
            raise CircuitConversionError(f"invalid QURI circuit payload: {exc}") from exc
    else:
        try:
            builder = CircuitBuilder(qubit_count, getattr(quri_circuit, "cbit_count", 0))
        except Exception as exc:
            raise CircuitConversionError(f"invalid QURI circuit payload: {exc}") from exc
        try:
            gates = tuple(quri_circuit.gates)
        except Exception as exc:
            raise CircuitConversionError(
                "invalid QURI circuit payload: unable to read gates"
            ) from exc
    for circuit_gate_index, gate in enumerate(gates):
        name = _gate_name(gate)
        if allow_measurement and name == "Measurement":
            targets, cbits = validated_measurements[circuit_gate_index]
            try:
                builder.measure(targets, cbits)
            except InvalidCircuitError as exc:
                raise CircuitConversionError(
                    f"invalid QURI gate payload for {name}: {exc}"
                ) from exc
        else:
            _append_concrete_gate(builder, gate, name, circuit_gate_index)
    return builder.build()


class _CompiledCircuit(QuantumCircuit):
    """Preserve the native snapshot through QURI state construction."""

    _snapshot: Circuit
    _source: ImmutableQuantumCircuit

    def __new__(cls, circuit: ImmutableQuantumCircuit, snapshot: Circuit) -> _CompiledCircuit:
        instance = cast(
            _CompiledCircuit,
            super().__new__(cls, circuit.qubit_count, circuit.cbit_count, circuit.gates),
        )
        instance._source = circuit
        instance._snapshot = snapshot
        return instance

    def freeze(self) -> _CompiledCircuit:
        # Unbound QuantumCircuit methods bypass the Python mutation guards.
        if self != self._source:
            raise CircuitConversionError("compiled circuit was modified")
        return self

    def __reduce__(
        self,
    ) -> tuple[
        Callable[[ImmutableQuantumCircuit], ImmutableQuantumCircuit], tuple[ImmutableQuantumCircuit]
    ]:
        self.freeze()
        return compile_circuit, (self._source,)

    def __getattribute__(self, name: str) -> object:
        # QURI only supports subclass construction through its mutable circuit.
        if name.startswith("add_") or name in {"extend", "measure"}:
            raise AttributeError("compiled circuits are immutable")
        return super().__getattribute__(name)

    def __iadd__(self, gates: object) -> _CompiledCircuit:
        raise TypeError("compiled circuits are immutable")

    @property
    def qulomb_circuit(self) -> Circuit:
        self.freeze()
        return self._snapshot


def compile_circuit(circuit: ImmutableQuantumCircuit) -> ImmutableQuantumCircuit:
    """Freeze and convert once for repeated vector sampling and estimation.

    The returned QURI circuit owns an immutable Qulomb circuit. Use
    `convert_circuit` to access it, or `get_mutable_copy` to edit a copy.
    No simulator, device, or execution state is retained.
    """
    if isinstance(circuit, _CompiledCircuit):
        return circuit.freeze()
    frozen = circuit.freeze()
    return _CompiledCircuit(frozen, convert_circuit(cast(CircuitLike, frozen)))


def convert_circuit(quri_circuit: CircuitLike) -> Circuit:
    """Return an independent immutable Qulomb `Circuit` from a QURI circuit.

    Unsupported gates raise `UnsupportedGateError`; malformed indices, scalar
    parameters, or matrix payloads raise `CircuitConversionError`. Measurement
    uses the separate `create_shot_runner` route. See the
    [conversion contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts)
    and its generated gate catalog.
    """
    if isinstance(quri_circuit, _CompiledCircuit):
        return quri_circuit.qulomb_circuit
    return _convert_circuit(quri_circuit, allow_measurement=False)


def _convert_shot_circuit(quri_circuit: _ShotCircuitLike) -> Circuit:
    """Convert a QURI circuit for the private native shot route."""
    return _convert_circuit(quri_circuit, allow_measurement=True)


def convert_parametric_circuit(
    quri_circuit: ParametricCircuitLike,
    parameter_values: Sequence[float],
) -> Circuit:
    """Bind once in QURI positional order and return an immutable Qulomb `Circuit`.

    `parameter_values` must match parameter count and contain finite real values
    excluding `bool`. Invalid input/binding raises `CircuitConversionError`;
    unsupported gate families raise `UnsupportedGateError`. No backend executes
    during conversion. See the
    [binding contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    from .parametric import _CompiledParametricCircuit

    if isinstance(quri_circuit, _CompiledParametricCircuit):
        return quri_circuit.bind(parameter_values)

    try:
        gates = tuple(quri_circuit.gates)
    except Exception:  # noqa: BLE001 - malformed foreign circuits normalize at the adapter boundary
        raise CircuitConversionError(
            "invalid QURI parametric circuit payload: unable to read gates"
        ) from None
    _validate_parametric_gate_names(
        gates,
        suppress_attribute_error_cause=False,
    )

    try:
        parameter_count = quri_circuit.parameter_count
    except Exception as exc:
        raise CircuitConversionError(
            "invalid QURI parametric circuit payload: missing parameter_count"
        ) from exc
    normalized_parameter_count = _validate_parametric_parameter_count(parameter_count)
    binding_values = _validated_parametric_binding_values(
        parameter_values, expected_count=normalized_parameter_count
    )

    try:
        bound_circuit = quri_circuit.bind_parameters(binding_values)
    except CircuitConversionError:
        raise
    except Exception as exc:
        raise CircuitConversionError("parametric binding failed") from exc
    return convert_circuit(bound_circuit)
