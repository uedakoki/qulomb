"""Lower QURI NoiseModel entries to the private density-matrix request."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite, isnan, sqrt
from numbers import Integral
from struct import calcsize
from typing import SupportsComplex, SupportsFloat, SupportsIndex, cast

import numpy as np
from numpy.typing import ArrayLike
from qulomb import ExecutionError, Precision, UnsupportedCapabilityError
from quri_parts.circuit import ImmutableQuantumCircuit
from quri_parts.circuit.noise import GateNoiseInstruction, NoiseModel

from .errors import CircuitConversionError, UnsupportedGateError

type _ChannelApplication = tuple[int, tuple[int, ...], np.ndarray]
type _ScheduledNoise = tuple[int, tuple[int, ...], GateNoiseInstruction]
type _ChannelSpec = tuple[int, tuple[int, ...], int]


@dataclass(frozen=True, slots=True)
class _NoisePlan:
    scheduled: tuple[_ScheduledNoise, ...]
    shapes: dict[int, tuple[int, int, bool]]
    payloads: dict[int, object]
    channel_specs: tuple[_ChannelSpec, ...]
    adapter_owned_bytes: int


_USIZE_MAX = (1 << (calcsize("P") * 8)) - 1
_COMPLEX128_BYTES = np.dtype(np.complex128).itemsize
_PAULI = (
    np.array([[1, 0], [0, 1]], dtype=np.complex128),
    np.array([[0, 1], [1, 0]], dtype=np.complex128),
    np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    np.array([[1, 0], [0, -1]], dtype=np.complex128),
)


def _resource_allocation_error(exc: MemoryError) -> ExecutionError:
    return ExecutionError(
        "resource allocation failed",
        error_code="resource_allocation_failed",
    )


def _parameter_values(noise: GateNoiseInstruction, count: int) -> tuple[float, ...]:
    try:
        raw_values = tuple(noise.params)
        if any(isinstance(value, bool) for value in raw_values):
            raise ValueError
        values = tuple(float(value) for value in raw_values)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI noise parameters") from exc
    if len(values) != count or any(isnan(value) for value in values):
        raise CircuitConversionError(
            f"invalid QURI noise parameters for {noise.name}: expected {count} values"
        )
    return values


def _probability_values(noise: GateNoiseInstruction) -> tuple[float, ...]:
    try:
        values = tuple(float(value) for value in noise.prob_list)
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI probabilities for {noise.name}") from exc
    if not values or any(not isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise CircuitConversionError(f"invalid QURI probabilities for {noise.name}")
    if sum(values) - 1.0 > 1e-8:
        raise CircuitConversionError(f"invalid QURI probabilities for {noise.name}")
    return values


def _qubit_count(noise: GateNoiseInstruction) -> int:
    try:
        value = noise.qubit_count
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError
        count = int(value)
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI noise arity for {noise.name}") from exc
    if count <= 0 or count >= _USIZE_MAX.bit_length():
        raise CircuitConversionError(f"invalid QURI noise arity for {noise.name}")
    return count


def _matrix_shape(matrix: object) -> tuple[int, ...]:
    try:
        shape = getattr(matrix, "shape", None)
        if shape is not None:
            return tuple(int(dimension) for dimension in shape)
        matrix_rows = cast(Sequence[Sequence[object]], matrix)
        rows = len(matrix_rows)
        columns = len(matrix_rows[0]) if rows else 0
        return (rows, columns)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI noise matrix shape") from exc


def _matrix_payload_count(noise: GateNoiseInstruction, payload: object, dimension: int) -> int:
    try:
        if isinstance(payload, np.ndarray):
            if payload.ndim != 3 or payload.shape[1:] != (dimension, dimension):
                raise ValueError
            count = int(payload.shape[0])
        else:
            matrices = cast(Sequence[object], payload)
            count = len(matrices)
            if any(_matrix_shape(matrix) != (dimension, dimension) for matrix in matrices):
                raise ValueError
    except CircuitConversionError:
        raise
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI matrix payload for {noise.name}") from exc
    if count <= 0:
        raise CircuitConversionError(f"invalid QURI matrix payload for {noise.name}")
    return count


def _channel_shape(
    noise: GateNoiseInstruction, payloads: dict[int, object]
) -> tuple[int, int, bool]:
    if not isinstance(noise, GateNoiseInstruction):
        raise CircuitConversionError("invalid QURI NoiseModel gate-noise payload")
    name = noise.name
    supported_names = {
        "BitFlipNoise",
        "PhaseFlipNoise",
        "BitPhaseFlipNoise",
        "DepolarizingNoise",
        "PauliNoise",
        "GeneralDepolarizingNoise",
        "ProbabilisticNoise",
        "KrausNoise",
        "ResetNoise",
        "PhaseDampingNoise",
        "AmplitudeDampingNoise",
        "PhaseAmplitudeDampingNoise",
        "ThermalRelaxationNoise",
    }
    if name not in supported_names:
        raise UnsupportedCapabilityError(
            f"unsupported QURI gate noise: {name}",
            error_code="unsupported_capability",
            category="unsupported",
        )

    arity = _qubit_count(noise)
    dimension = 1 << arity
    if name in {"BitFlipNoise", "PhaseFlipNoise", "BitPhaseFlipNoise", "DepolarizingNoise"}:
        if arity != 1:
            raise CircuitConversionError(f"invalid QURI noise arity for {name}")
        (probability,) = _parameter_values(noise, 1)
        if not 0.0 <= probability <= 1.0:
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
        count = 4 if name in {"BitPhaseFlipNoise", "DepolarizingNoise"} else 2
        return count, dimension, True
    if name in {"PauliNoise", "GeneralDepolarizingNoise"}:
        try:
            pauli_lists = noise.pauli_list
            probabilities = _probability_values(noise)
            if len(pauli_lists) != len(probabilities) or not pauli_lists:
                raise ValueError
            for ids in pauli_lists:
                values = tuple(ids)
                if len(values) != arity or any(
                    isinstance(value, bool)
                    or not isinstance(value, Integral)
                    or not 0 <= int(value) <= 3
                    for value in values
                ):
                    raise ValueError
        except CircuitConversionError:
            raise
        except Exception as exc:
            raise CircuitConversionError(f"invalid QURI Pauli payload for {name}") from exc
        count = len(pauli_lists) + (sum(probabilities) < 1.0)
        return count, dimension, True
    if name == "ProbabilisticNoise":
        probabilities = _probability_values(noise)
        if abs(sum(probabilities) - 1.0) > 1e-8:
            raise CircuitConversionError(f"invalid QURI probabilities for {name}")
        matrices = noise.gate_matrices
        payloads[id(noise)] = matrices
        count = _matrix_payload_count(noise, matrices, dimension)
        if count != len(probabilities):
            raise CircuitConversionError(f"invalid QURI matrix payload for {name}")
        return count, dimension, True

    if name == "ResetNoise":
        p0, p1 = _parameter_values(noise, 2)
        if not 0.0 <= p0 <= 1.0 or not 0.0 <= p1 <= 1.0 or p0 + p1 > 1.0:
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
    elif name == "PhaseDampingNoise":
        (probability,) = _parameter_values(noise, 1)
        if not 0.0 <= probability <= 1.0:
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
    elif name == "AmplitudeDampingNoise":
        amplitude, excited = _parameter_values(noise, 2)
        if not 0.0 <= amplitude <= 1.0 or not 0.0 <= excited <= 1.0:
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
    elif name == "PhaseAmplitudeDampingNoise":
        phase, amplitude, excited = _parameter_values(noise, 3)
        if (
            not 0.0 <= phase <= 1.0
            or not 0.0 <= amplitude <= 1.0
            or phase + amplitude > 1.0
            or not 0.0 <= excited <= 1.0
        ):
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
    elif name == "ThermalRelaxationNoise":
        t1, t2, gate_time, excited = _parameter_values(noise, 4)
        if t1 <= 0.0 or t2 <= 0.0 or t2 > 2.0 * t1 or gate_time < 0.0 or not 0.0 <= excited <= 1.0:
            raise CircuitConversionError(f"invalid QURI noise parameters for {name}")
    payload = noise.kraus_operators
    payloads[id(noise)] = payload
    count = _matrix_payload_count(noise, payload, dimension)
    borrowed = (
        isinstance(payload, np.ndarray)
        and payload.dtype == np.dtype(np.complex128)
        and payload.flags.c_contiguous
    )
    return count, dimension, not borrowed


def _validate_kraus_noise(
    noise: GateNoiseInstruction,
    payload: object,
    dimension: int,
    precision: Precision,
    *,
    probabilities: tuple[float, ...] | None = None,
) -> None:
    """Reject malformed channel matrices before support and memory preflight."""
    try:
        operators = cast(
            Sequence[Sequence[Sequence[SupportsComplex | SupportsFloat | SupportsIndex | str]]],
            payload,
        )
        operator_count = len(operators)
        if probabilities is not None and len(probabilities) != operator_count:
            raise ValueError

        def value(operator: int, row: int, column: int) -> complex:
            number = complex(operators[operator][row][column])
            if probabilities is not None:
                number *= sqrt(probabilities[operator])
            real, imaginary = number.real, number.imag
            if precision is Precision.F32:
                with np.errstate(over="ignore", invalid="ignore"):
                    real = float(np.float32(real))
                    imaginary = float(np.float32(imaginary))
            if not isfinite(real) or not isfinite(imaginary):
                raise ValueError
            return complex(real, imaginary)

        for operator in range(operator_count):
            for row in range(dimension):
                for column in range(dimension):
                    value(operator, row, column)

        tolerance = 1e-5 if precision is Precision.F32 else 1e-10
        for row in range(dimension):
            for column in range(dimension):
                real = fsum(
                    left.real * right.real + left.imag * right.imag
                    for operator in range(operator_count)
                    for inner in range(dimension)
                    for left, right in [
                        (value(operator, inner, row), value(operator, inner, column))
                    ]
                )
                imaginary = fsum(
                    left.real * right.imag - left.imag * right.real
                    for operator in range(operator_count)
                    for inner in range(dimension)
                    for left, right in [
                        (value(operator, inner, row), value(operator, inner, column))
                    ]
                )
                expected = 1.0 if row == column else 0.0
                if (
                    not isfinite(real)
                    or not isfinite(imaginary)
                    or abs(real - expected) > tolerance
                    or abs(imaginary) > tolerance
                ):
                    raise ValueError
    except CircuitConversionError:
        raise
    except Exception as exc:
        raise CircuitConversionError(
            f"invalid or non-trace-preserving QURI channel payload for {noise.name}"
        ) from exc


def _validate_memory_limit(max_memory_bytes: int | None) -> None:
    if max_memory_bytes is None:
        return
    if type(max_memory_bytes) is not int or max_memory_bytes < 0 or max_memory_bytes > _USIZE_MAX:
        raise CircuitConversionError(
            "max_memory_bytes must be a non-negative platform-sized integer"
        )


def _noise_pairs(value: object) -> tuple[tuple[tuple[int, ...], GateNoiseInstruction], ...]:
    try:
        pairs = tuple(cast(Sequence[tuple[Sequence[int], GateNoiseInstruction]], value))
        normalized = tuple((tuple(targets), noise) for targets, noise in pairs)
        if any(not isinstance(noise, GateNoiseInstruction) for _, noise in normalized):
            raise TypeError
        return normalized
    except Exception as exc:
        raise CircuitConversionError("invalid QURI NoiseModel resolver result") from exc


def _target_indices(targets: Sequence[object]) -> tuple[int, ...]:
    try:
        if any(isinstance(target, bool) or not isinstance(target, Integral) for target in targets):
            raise TypeError
        indices = tuple(int(cast(Integral, target)) for target in targets)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI noise target indices") from exc
    return indices


def _append_noise_pairs(
    applications: list[_ScheduledNoise],
    boundary: int,
    pairs: object,
    *,
    qubit_count: int,
) -> None:
    for targets, noise in _noise_pairs(pairs):
        channel_targets = _target_indices(targets)
        arity = _qubit_count(noise)
        # A single-qubit selector is a filter, not an ordered joint target.
        if noise.name == "PauliNoise" and arity > 1 and noise.qubit_indices:
            try:
                channel_targets = _target_indices(noise.qubit_indices)
            except Exception as exc:
                raise CircuitConversionError("invalid QURI Pauli target indices") from exc
        if (
            not channel_targets
            or len(channel_targets) != arity
            or len(set(channel_targets)) != len(channel_targets)
            or any(target < 0 or target >= qubit_count for target in channel_targets)
        ):
            raise CircuitConversionError("QURI noise targets do not match channel arity")
        applications.append((boundary, channel_targets, noise))


def _scheduled_noise(
    noise_model: NoiseModel,
    quri_circuit: ImmutableQuantumCircuit,
    *,
    qubit_count: int,
) -> list[_ScheduledNoise]:
    try:
        circuit_noises = noise_model.noises_for_circuit()
        gates = tuple(quri_circuit.gates)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI NoiseModel or circuit payload") from exc

    applications: list[_ScheduledNoise] = []
    native_boundary = 0
    for gate in gates:
        try:
            if gate.name == "Permutation":
                raise UnsupportedGateError("Permutation has no single native noise boundary")
            gate_qubits = tuple(gate.control_indices) + tuple(gate.target_indices)
            _append_noise_pairs(
                applications,
                native_boundary,
                circuit_noises.noises_for_depth(gate_qubits, quri_circuit),
                qubit_count=qubit_count,
            )
            gate_name = gate.name
            if gate_name != "Identity":
                native_boundary += 1
            _append_noise_pairs(
                applications,
                native_boundary,
                noise_model.noises_for_gate(gate),
                qubit_count=qubit_count,
            )
            _append_noise_pairs(
                applications,
                native_boundary,
                circuit_noises.noises_for_gate(gate, quri_circuit),
                qubit_count=qubit_count,
            )
        except (CircuitConversionError, UnsupportedCapabilityError):
            raise
        except Exception as exc:
            raise CircuitConversionError("QURI NoiseModel placement failed") from exc

    try:
        _append_noise_pairs(
            applications,
            native_boundary,
            circuit_noises.noises_for_depth(tuple(range(qubit_count)), quri_circuit),
            qubit_count=qubit_count,
        )
    except (CircuitConversionError, UnsupportedCapabilityError):
        raise
    except Exception as exc:
        raise CircuitConversionError("QURI NoiseModel terminal placement failed") from exc
    return applications


def _kraus_payload(noise: GateNoiseInstruction, payload: object) -> tuple[np.ndarray, bool]:
    try:
        operators = np.asarray(payload, dtype=np.complex128, order="C")
        if operators.ndim != 3:
            raise ValueError
        borrowed = (
            isinstance(payload, np.ndarray)
            and payload.dtype == np.dtype(np.complex128)
            and payload.flags.c_contiguous
        )
        return operators, not borrowed
    except MemoryError as exc:
        raise _resource_allocation_error(exc) from exc
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI Kraus payload for {noise.name}") from exc


def _pauli_payload(noise: GateNoiseInstruction) -> np.ndarray:
    try:
        pauli_lists = noise.pauli_list
        probabilities = _probability_values(noise)
        arity = _qubit_count(noise)
        dimension = 1 << arity
        residual = 1.0 - sum(probabilities)
        operator_count = len(probabilities) + (residual > 0.0)
        operators = np.empty((operator_count, dimension, dimension), dtype=np.complex128, order="C")
        for operator_index, (ids, probability) in enumerate(
            zip(pauli_lists, probabilities, strict=True)
        ):
            flip_mask = y_mask = z_mask = y_count = 0
            for qubit, raw_id in enumerate(ids):
                pauli_id = int(raw_id)
                if pauli_id in (1, 2):
                    flip_mask |= 1 << qubit
                if pauli_id == 2:
                    y_mask |= 1 << qubit
                    y_count += 1
                elif pauli_id == 3:
                    z_mask |= 1 << qubit
            matrix = operators[operator_index]
            matrix.fill(0.0)
            scale = sqrt(probability)
            y_phase = (1j) ** y_count
            for column in range(dimension):
                phase = y_phase
                if ((column & (y_mask | z_mask)).bit_count() & 1) != 0:
                    phase = -phase
                matrix[column ^ flip_mask, column] = scale * phase
        if residual > 0.0:
            identity = operators[-1]
            identity.fill(0.0)
            np.fill_diagonal(identity, sqrt(residual))
        return operators
    except MemoryError as exc:
        raise _resource_allocation_error(exc) from exc
    except CircuitConversionError:
        raise
    except Exception as exc:
        raise CircuitConversionError(f"invalid QURI Pauli noise payload for {noise.name}") from exc


def _probabilistic_payload(noise: GateNoiseInstruction, matrices: object) -> np.ndarray:
    try:
        probabilities = _probability_values(noise)
        count = len(probabilities)
        dimension = 1 << _qubit_count(noise)
        operators = np.empty((count, dimension, dimension), dtype=np.complex128, order="C")
        operator_matrices = cast(Sequence[ArrayLike], matrices)
        for index, (matrix, probability) in enumerate(
            zip(operator_matrices, probabilities, strict=True)
        ):
            np.copyto(operators[index], matrix, casting="unsafe")
            np.multiply(operators[index], sqrt(probability), out=operators[index])
        return operators
    except MemoryError as exc:
        raise _resource_allocation_error(exc) from exc
    except CircuitConversionError:
        raise
    except Exception as exc:
        raise CircuitConversionError(
            f"invalid QURI probabilistic payload for {noise.name}"
        ) from exc


def _kraus_operators(
    noise: GateNoiseInstruction, payload: object | None = None
) -> tuple[np.ndarray, bool]:
    name = noise.name
    if name == "PauliNoise" or name == "GeneralDepolarizingNoise":
        return _pauli_payload(noise), True
    if name == "ProbabilisticNoise":
        matrices = noise.gate_matrices if payload is None else payload
        return _probabilistic_payload(noise, matrices), True
    if name in {
        "KrausNoise",
        "ResetNoise",
        "PhaseDampingNoise",
        "AmplitudeDampingNoise",
        "PhaseAmplitudeDampingNoise",
        "ThermalRelaxationNoise",
    }:
        matrices = noise.kraus_operators if payload is None else payload
        return _kraus_payload(noise, matrices)
    if name in {"BitFlipNoise", "PhaseFlipNoise", "BitPhaseFlipNoise", "DepolarizingNoise"}:
        (probability,) = _parameter_values(noise, 1)
        if name == "BitFlipNoise":
            terms = ((1.0 - probability, _PAULI[0]), (probability, _PAULI[1]))
        elif name == "PhaseFlipNoise":
            terms = ((1.0 - probability, _PAULI[0]), (probability, _PAULI[3]))
        elif name == "BitPhaseFlipNoise":
            terms = (
                ((1.0 - probability) ** 2, _PAULI[0]),
                (probability * (1.0 - probability), _PAULI[1]),
                (probability * (1.0 - probability), _PAULI[3]),
                (probability**2, _PAULI[2]),
            )
        else:
            terms = (
                (1.0 - probability, _PAULI[0]),
                (probability / 3.0, _PAULI[1]),
                (probability / 3.0, _PAULI[2]),
                (probability / 3.0, _PAULI[3]),
            )
        operators = np.empty((len(terms), 2, 2), dtype=np.complex128, order="C")
        for index, (weight, matrix) in enumerate(terms):
            np.copyto(operators[index], matrix)
            np.multiply(operators[index], sqrt(weight), out=operators[index])
        return operators, True
    raise UnsupportedCapabilityError(
        f"unsupported QURI gate noise: {name}",
        error_code="unsupported_capability",
        category="unsupported",
    )


def _plan_noise_model(
    noise_model: NoiseModel,
    quri_circuit: ImmutableQuantumCircuit,
    *,
    qubit_count: int,
    max_memory_bytes: int | None = None,
    precision: Precision | str = Precision.F32,
) -> _NoisePlan:
    """Validate borrowed QURI noise inputs and describe their native payloads."""
    _validate_memory_limit(max_memory_bytes)
    try:
        normalized_precision = Precision(precision)
    except (TypeError, ValueError) as exc:
        raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc

    scheduled = _scheduled_noise(noise_model, quri_circuit, qubit_count=qubit_count)
    shapes: dict[int, tuple[int, int, bool]] = {}
    payloads: dict[int, object] = {}
    noise_by_id: dict[int, GateNoiseInstruction] = {}
    for _, _, noise in scheduled:
        key = id(noise)
        if key not in shapes:
            shapes[key] = _channel_shape(noise, payloads)
            noise_by_id[key] = noise
    for key, noise in noise_by_id.items():
        if noise.name == "ProbabilisticNoise":
            _validate_kraus_noise(
                noise,
                payloads[key],
                shapes[key][1],
                normalized_precision,
                probabilities=_probability_values(noise),
            )
        elif noise.name in {
            "KrausNoise",
            "ResetNoise",
            "PhaseDampingNoise",
            "AmplitudeDampingNoise",
            "PhaseAmplitudeDampingNoise",
            "ThermalRelaxationNoise",
        }:
            _validate_kraus_noise(noise, payloads[key], shapes[key][1], normalized_precision)

    adapter_owned_bytes = sum(
        operator_count * dimension * dimension * _COMPLEX128_BYTES
        for operator_count, dimension, owned in shapes.values()
        if owned
    )
    channel_specs = tuple(
        (boundary, targets, shapes[id(noise)][0]) for boundary, targets, noise in scheduled
    )
    return _NoisePlan(
        scheduled=tuple(scheduled),
        shapes=shapes,
        payloads=payloads,
        channel_specs=channel_specs,
        adapter_owned_bytes=adapter_owned_bytes,
    )


def _materialize_noise_plan(
    plan: _NoisePlan,
) -> tuple[tuple[_ChannelApplication, ...], int]:
    """Create the validated Kraus arrays after density memory preflight."""
    applications: list[_ChannelApplication] = []
    converted: dict[int, tuple[np.ndarray, bool]] = {}
    adapter_owned_bytes = 0
    for boundary, targets, noise in plan.scheduled:
        key = id(noise)
        if key not in converted:
            matrices, owned = _kraus_operators(noise, plan.payloads.get(key))
            expected_count, dimension, _ = plan.shapes[key]
            if matrices.shape != (expected_count, dimension, dimension):
                raise CircuitConversionError(f"invalid QURI Kraus payload for {noise.name}")
            converted[key] = (matrices, owned)
            if owned:
                adapter_owned_bytes += matrices.nbytes
        applications.append((boundary, targets, converted[key][0]))
    if adapter_owned_bytes != plan.adapter_owned_bytes:
        raise CircuitConversionError("QURI noise payload size changed during density preflight")
    return tuple(applications), adapter_owned_bytes
