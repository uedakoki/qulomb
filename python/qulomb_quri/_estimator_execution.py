"""Private execution paths for the QURI estimator adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from math import isfinite
from typing import Any, cast

import numpy as np
from qulomb import Precision, Simulator, StateVector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import PAULI_IDENTITY, Operator, PauliLabel
from quri_parts.core.state import CircuitQuantumState

from ._estimator_result import InternalAccelerationEstimate
from ._types import CircuitLike, CircuitStateLike
from .convert import convert_circuit
from .errors import BackendContractError, UnsupportedOperatorError


def _apply_pauli_term(state: np.ndarray, term: tuple[tuple[str, int], ...]) -> np.ndarray:
    result = state.copy()
    for pauli, qubit in term:
        if pauli == "I":
            continue
        if pauli == "Z":
            for index in range(len(result)):
                if (index >> qubit) & 1:
                    result[index] *= -1
        elif pauli == "X":
            swapped = result.copy()
            for index in range(len(result)):
                swapped[index ^ (1 << qubit)] = result[index]
            result = swapped
        elif pauli == "Y":
            swapped = result.copy()
            for index in range(len(result)):
                bit = (index >> qubit) & 1
                phase = 1j if bit == 0 else -1j
                swapped[index ^ (1 << qubit)] = phase * result[index]
            result = swapped
        else:
            raise UnsupportedOperatorError(f"unsupported Pauli operator: {pauli}")
    return result


def _run_circuit_state(
    *,
    device: str,
    precision: Precision | str = "f32",
    state: CircuitQuantumState,
) -> StateVector:
    return Simulator(device=device, precision=precision).run(
        convert_circuit(cast(CircuitLike, state.circuit))
    )


def _expect_terms(
    statevector: np.ndarray,
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
) -> tuple[complex, tuple[complex, ...]]:
    value = 0.0 + 0.0j
    term_expectations: list[complex] = []
    for term, coeff in terms:
        expectation = complex(np.vdot(statevector, _apply_pauli_term(statevector, term)))
        term_expectations.append(expectation)
        value += coeff * expectation
    return complex(value), tuple(term_expectations)


def _is_z_only_term(term: tuple[tuple[str, int], ...]) -> bool:
    return all(pauli in {"I", "Z"} for pauli, _ in term)


def _rotated_probability_circuit(
    circuit: CircuitLike,
    term: tuple[tuple[str, int], ...],
    *,
    qubit_count: int,
) -> CircuitLike:
    rotation = QuantumCircuit(qubit_count)
    for pauli, qubit in term:
        if pauli in {"I", "Z"}:
            continue
        if pauli == "X":
            rotation.add_H_gate(qubit)
        elif pauli == "Y":
            rotation.add_Sdag_gate(qubit)
            rotation.add_H_gate(qubit)
        else:
            raise UnsupportedOperatorError(f"unsupported Pauli operator: {pauli}")
    return cast(CircuitLike, cast(Any, circuit) + rotation)


def _probability_parity_expectation(
    probabilities: np.ndarray,
    term: tuple[tuple[str, int], ...],
) -> complex:
    measured_qubits = tuple(qubit for pauli, qubit in term if pauli != "I")
    if not measured_qubits:
        return 1.0 + 0.0j

    expectation = 0.0
    for index, probability in enumerate(probabilities):
        parity = 0
        for qubit in measured_qubits:
            parity ^= (index >> qubit) & 1
        expectation += float(probability) * (-1.0 if parity else 1.0)
    return complex(expectation)


def _is_identity_term(term: tuple[tuple[str, int], ...]) -> bool:
    return all(pauli == "I" for pauli, _ in term)


def _validated_backend_expectations(
    values: object,
    *,
    expected_count: int,
    capability: str,
) -> tuple[complex, ...]:
    try:
        raw_values = tuple(cast(Sequence[object], values))
    except Exception:  # noqa: BLE001 - backend payloads must normalize to contract errors
        raise BackendContractError(
            f"{capability} backend returned an invalid expectation payload"
        ) from None
    if len(raw_values) != expected_count:
        raise BackendContractError(f"{capability} backend returned an invalid expectation count")

    normalized: list[complex] = []
    try:
        for value in raw_values:
            expectation = complex(cast(Any, value))
            if not isfinite(expectation.real) or not isfinite(expectation.imag):
                raise ValueError
            normalized.append(expectation)
    except Exception:  # noqa: BLE001 - backend payloads must normalize to contract errors
        raise BackendContractError(
            f"{capability} backend returned a non-finite or non-numeric expectation"
        ) from None
    if len(normalized) != expected_count:
        raise BackendContractError(f"{capability} backend returned an invalid expectation count")
    return tuple(normalized)


def _estimate_converted_terms(
    *,
    device: str,
    precision: Precision | str = "f32",
    state: CircuitQuantumState,
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
    metrics: Mapping[str, object],
) -> InternalAccelerationEstimate:
    # Validate the source once even when every term is identity.  Each rotated
    # term then receives its own mutable circuit so measurement-basis gates do
    # not leak into later terms.
    source_circuit = cast(CircuitLike, state.circuit)
    convert_circuit(source_circuit)
    simulator: Any = None
    value = 0.0 + 0.0j
    term_expectations: list[complex] = []
    host_device_transfer_seconds = 0.0
    transferred_probability_bytes = 0
    probability_vector_size_bytes = 0

    for term, coeff in terms:
        if _is_identity_term(term):
            expectation = 1.0 + 0.0j
        else:
            if simulator is None:
                simulator = Simulator(device=device, precision=precision)
            probabilities, transfer_seconds = simulator._probabilities(
                convert_circuit(
                    _rotated_probability_circuit(
                        source_circuit,
                        term,
                        qubit_count=state.qubit_count,
                    )
                )
            )
            expectation = _probability_parity_expectation(probabilities, term)
            host_device_transfer_seconds += transfer_seconds
            transferred_probability_bytes += int(probabilities.nbytes)
            probability_vector_size_bytes = max(
                probability_vector_size_bytes,
                int(probabilities.nbytes),
            )
        term_expectations.append(expectation)
        value += coeff * expectation

    estimate_metrics = dict(metrics)
    readback_boundary = "probability_vector" if transferred_probability_bytes > 0 else "no_readback"
    estimate_metrics.update(
        {
            "output_boundary": "scalar",
            "readback_boundary": readback_boundary,
            "materialization_boundary": readback_boundary,
            "estimated_readback_bytes": transferred_probability_bytes,
            "actual_readback_bytes": transferred_probability_bytes,
            "host_device_transfer_seconds": host_device_transfer_seconds,
            "probability_vector_size_bytes": probability_vector_size_bytes,
            "transferred_probability_bytes": transferred_probability_bytes,
            "pauli_evaluation_boundary": "backend_probability_vector_host_parity",
        }
    )
    return InternalAccelerationEstimate(
        value=value,
        metrics=estimate_metrics,
        term_expectations=tuple(term_expectations),
    )


def _estimate_native_z_only_term(
    *,
    device: str,
    precision: Precision | str = "f32",
    state: CircuitQuantumState,
    term: tuple[tuple[str, int], ...],
    coeff: complex,
    capability: str,
) -> InternalAccelerationEstimate:
    converted_circuit = convert_circuit(cast(CircuitLike, state.circuit))
    if not _is_z_only_term(term):
        raise UnsupportedOperatorError(
            "single_term_z_only_native_reduction supports only identity and Z Pauli terms"
        )

    z_qubits = tuple(qubit for pauli, qubit in term if pauli == "Z")
    simulator = Simulator(device=device, precision=precision)
    prepared = simulator._prepare_state(converted_circuit)
    try:
        expectation, transfer_seconds, transfer_bytes, _dispatch_count, _temporary_bytes = (
            prepared._single_term_z_expectation(z_qubits)
        )
    except BaseException:
        with suppress(BaseException):
            prepared.close()
        raise
    else:
        prepared.close()
    scalar_readback_bytes = max(
        transfer_bytes,
        np.dtype(np.float64 if precision == "f64" else np.float32).itemsize,
    )
    term_expectation = complex(expectation)
    return InternalAccelerationEstimate(
        value=coeff * term_expectation,
        metrics={
            "output_boundary": "scalar",
            "readback_boundary": "scalar",
            "materialization_boundary": "scalar",
            "term_count": 1,
            "capability": capability,
            "host_device_transfer_seconds": transfer_seconds,
            "estimated_readback_bytes": scalar_readback_bytes,
            "actual_readback_bytes": scalar_readback_bytes,
            "probability_vector_size_bytes": 0,
            "transferred_probability_bytes": 0,
            "scalar_readback_bytes": scalar_readback_bytes,
            "pauli_evaluation_boundary": "backend_scalar_z_parity_reduction",
        },
        term_expectations=(term_expectation,),
    )


def _estimate_native_z_only_terms(
    *,
    device: str,
    precision: Precision | str = "f32",
    state: CircuitStateLike,
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
    capability: str,
    prepared_state: object | None = None,
) -> InternalAccelerationEstimate:
    # Borrowed state was already converted and validated by the estimator owner.
    converted_circuit = convert_circuit(state.circuit) if prepared_state is None else None

    z_qubit_terms: list[tuple[int, ...]] = []
    for term, _ in terms:
        if not _is_z_only_term(term):
            raise UnsupportedOperatorError(
                "multi_term_z_only_native_reduction supports only identity and Z Pauli terms"
            )
        z_qubit_terms.append(tuple(qubit for pauli, qubit in term if pauli == "Z"))

    if not z_qubit_terms:
        resolved_expectations = ()
        value = sum(
            (
                coeff * expectation
                for expectation, (_, coeff) in zip(resolved_expectations, terms, strict=True)
            ),
            start=0.0 + 0.0j,
        )
        return InternalAccelerationEstimate(
            value=complex(value),
            metrics={
                "output_boundary": "scalar",
                "materialization_boundary": "no_readback",
                "readback_boundary": "no_readback",
                "term_count": len(terms),
                "non_identity_term_count": 0,
                "capability": capability,
                "host_device_transfer_seconds": 0.0,
                "estimated_readback_bytes": 0,
                "actual_readback_bytes": 0,
                "small_vector_readback_bytes": 0,
                "transferred_probability_bytes": 0,
                "pauli_evaluation_boundary": "adapter_zero_short_circuit",
            },
            term_expectations=resolved_expectations,
        )

    simulator = (
        None if prepared_state is not None else Simulator(device=device, precision=precision)
    )
    owns_prepared = prepared_state is None
    if prepared_state is not None:
        prepared = cast(Any, prepared_state)
    else:
        prepared = cast(Any, simulator)._prepare_state(converted_circuit)

    if len(z_qubit_terms) == 1:
        z_qubits = z_qubit_terms[0]
        try:
            (
                backend_expectation,
                transfer_seconds,
                transfer_bytes,
                _dispatch_count,
                _temporary_bytes,
            ) = prepared._single_term_z_expectation(z_qubits)
        except BaseException:
            if owns_prepared:
                with suppress(BaseException):
                    prepared.close()
            raise
        else:
            if owns_prepared:
                prepared.close()
        normalized_backend_expectations = _validated_backend_expectations(
            (backend_expectation,),
            expected_count=1,
            capability=capability,
        )
        readback_bytes = max(
            transfer_bytes,
            np.dtype(np.float64 if precision == "f64" else np.float32).itemsize,
        )
        resolved_expectations = normalized_backend_expectations
        value = sum(
            (
                coeff * expectation
                for expectation, (_, coeff) in zip(resolved_expectations, terms, strict=True)
            ),
            start=0.0 + 0.0j,
        )
        return InternalAccelerationEstimate(
            value=complex(value),
            metrics={
                "output_boundary": "scalar",
                "materialization_boundary": "scalar",
                "readback_boundary": "scalar",
                "term_count": len(terms),
                "non_identity_term_count": int(bool(z_qubits)),
                "capability": capability,
                "host_device_transfer_seconds": transfer_seconds,
                "estimated_readback_bytes": readback_bytes,
                "actual_readback_bytes": readback_bytes,
                "probability_vector_size_bytes": 0,
                "small_vector_readback_bytes": 0,
                "transferred_probability_bytes": 0,
                "scalar_readback_bytes": readback_bytes,
                "pauli_evaluation_boundary": "backend_scalar_z_parity_reduction",
            },
            term_expectations=resolved_expectations,
        )

    try:
        (
            backend_expectations,
            transfer_seconds,
            transfer_bytes,
            _dispatch_count,
            _temporary_bytes,
        ) = prepared._multi_term_z_expectations(tuple(z_qubit_terms))
    except BaseException:
        if owns_prepared:
            with suppress(BaseException):
                prepared.close()
        raise
    else:
        if owns_prepared:
            prepared.close()
    readback_bytes = max(
        transfer_bytes,
        len(z_qubit_terms) * np.dtype(np.float64 if precision == "f64" else np.float32).itemsize,
    )
    normalized_backend_expectations = _validated_backend_expectations(
        backend_expectations,
        expected_count=len(z_qubit_terms),
        capability=capability,
    )

    resolved_expectations = normalized_backend_expectations
    value = sum(
        (
            coeff * expectation
            for expectation, (_, coeff) in zip(resolved_expectations, terms, strict=True)
        ),
        start=0.0 + 0.0j,
    )
    return InternalAccelerationEstimate(
        value=complex(value),
        metrics={
            "output_boundary": "scalar",
            "materialization_boundary": "small_vector",
            "readback_boundary": "small_vector",
            "term_count": len(terms),
            "non_identity_term_count": sum(bool(term) for term in z_qubit_terms),
            "capability": capability,
            "host_device_transfer_seconds": transfer_seconds,
            "estimated_readback_bytes": readback_bytes,
            "actual_readback_bytes": readback_bytes,
            "small_vector_readback_bytes": readback_bytes,
            "probability_vector_size_bytes": 0,
            "transferred_probability_bytes": 0,
            "pauli_evaluation_boundary": "backend_small_vector_z_parity_reduction",
        },
        term_expectations=resolved_expectations,
    )


def _estimate_native_general_pauli_terms(
    *,
    device: str,
    precision: Precision | str,
    state: CircuitStateLike,
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
    capability: str,
    prepared_state: object | None = None,
) -> InternalAccelerationEstimate:
    # Borrowed state was already converted and validated by the estimator owner.
    converted_circuit = convert_circuit(state.circuit) if prepared_state is None else None

    backend_terms: list[tuple[tuple[str, int], ...]] = []
    for term, _ in terms:
        backend_term = tuple((pauli, qubit) for pauli, qubit in term if pauli != "I")
        backend_terms.append(backend_term)

    if not backend_terms:
        resolved_expectations = ()
        value = sum(
            (
                coeff * expectation
                for expectation, (_, coeff) in zip(resolved_expectations, terms, strict=True)
            ),
            start=0.0 + 0.0j,
        )
        return InternalAccelerationEstimate(
            value=complex(value),
            metrics={
                "output_boundary": "scalar",
                "materialization_boundary": "no_readback",
                "readback_boundary": "no_readback",
                "term_count": len(terms),
                "non_identity_term_count": 0,
                "capability": capability,
                "precision": precision,
                "host_device_transfer_seconds": 0.0,
                "estimated_readback_bytes": 0,
                "actual_readback_bytes": 0,
                "small_vector_readback_bytes": 0,
                "transferred_probability_bytes": 0,
                "pauli_evaluation_boundary": "adapter_zero_short_circuit",
            },
            term_expectations=resolved_expectations,
        )

    simulator = (
        None if prepared_state is not None else Simulator(device=device, precision=precision)
    )
    owns_prepared = prepared_state is None
    if prepared_state is not None:
        prepared = cast(Any, prepared_state)
    else:
        prepared = cast(Any, simulator)._prepare_state(converted_circuit)
    try:
        (
            backend_expectations,
            transfer_seconds,
            transfer_bytes,
            _dispatch_count,
            _temporary_bytes,
        ) = prepared._general_pauli_expectations(tuple(backend_terms))
    except BaseException:
        if owns_prepared:
            with suppress(BaseException):
                prepared.close()
        raise
    else:
        if owns_prepared:
            prepared.close()
    readback_bytes = max(
        transfer_bytes,
        len(backend_terms) * np.dtype(np.float64 if precision == "f64" else np.float32).itemsize,
    )
    normalized_backend_expectations = _validated_backend_expectations(
        backend_expectations,
        expected_count=len(backend_terms),
        capability=capability,
    )

    resolved_expectations = normalized_backend_expectations
    value = sum(
        (
            coeff * expectation
            for expectation, (_, coeff) in zip(resolved_expectations, terms, strict=True)
        ),
        start=0.0 + 0.0j,
    )
    return InternalAccelerationEstimate(
        value=complex(value),
        metrics={
            "output_boundary": "scalar",
            "materialization_boundary": "small_vector",
            "readback_boundary": "small_vector",
            "term_count": len(terms),
            "non_identity_term_count": sum(bool(term) for term in backend_terms),
            "capability": capability,
            "precision": precision,
            "host_device_transfer_seconds": transfer_seconds,
            "estimated_readback_bytes": readback_bytes,
            "actual_readback_bytes": readback_bytes,
            "small_vector_readback_bytes": readback_bytes,
            "probability_vector_size_bytes": 0,
            "transferred_probability_bytes": 0,
            "pauli_evaluation_boundary": "backend_small_vector_general_pauli_reduction",
        },
        term_expectations=resolved_expectations,
    )


_SINGLE_PAULI_IDS = {
    "X": 1,
    "Y": 2,
    "Z": 3,
}


def _quri_pauli_label(term: tuple[tuple[str, int], ...]) -> PauliLabel:
    if _is_identity_term(term):
        return PAULI_IDENTITY
    try:
        return PauliLabel.from_index_and_pauli_list(
            [qubit for pauli, qubit in term if pauli != "I"],
            [_SINGLE_PAULI_IDS[pauli] for pauli, _ in term if pauli != "I"],
        )
    except KeyError as exc:
        raise UnsupportedOperatorError(f"unsupported Pauli operator: {exc.args[0]}") from exc


def _grouped_probability_expectation(
    probabilities: np.ndarray,
    reconstructor: Callable[[int], int],
) -> complex:
    expectation = 0.0
    for index, probability in enumerate(probabilities):
        expectation += float(probability) * reconstructor(index)
    return complex(expectation)


def _estimate_grouped_converted_terms(
    *,
    device: str,
    precision: Precision | str = "f32",
    state: CircuitQuantumState,
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
    metrics: Mapping[str, object],
) -> InternalAccelerationEstimate:
    convert_circuit(cast(CircuitLike, state.circuit))

    quri_labels = tuple(_quri_pauli_label(term) for term, _ in terms)
    term_indices_by_label: dict[PauliLabel, list[int]] = {}
    for index, label in enumerate(quri_labels):
        term_indices_by_label.setdefault(label, []).append(index)

    non_identity_operator = Operator()
    for label in term_indices_by_label:
        if label != PAULI_IDENTITY:
            non_identity_operator.add_term(label, 1.0)

    term_expectations: list[complex | None] = [
        1.0 + 0.0j if label == PAULI_IDENTITY else None for label in quri_labels
    ]
    host_device_transfer_seconds = 0.0
    transferred_probability_bytes = 0
    probability_vector_size_bytes = 0
    measurement_group_count = 0

    if non_identity_operator:
        simulator = Simulator(device=device, precision=precision)
        measurements = bitwise_commuting_pauli_measurement(non_identity_operator)
        for measurement in measurements:
            if not any(label != PAULI_IDENTITY for label in measurement.pauli_set):
                continue
            measurement_group_count += 1
            probabilities, transfer_seconds = simulator._probabilities(
                convert_circuit(cast(CircuitLike, state.circuit + measurement.measurement_circuit))
            )
            host_device_transfer_seconds += transfer_seconds
            transferred_probability_bytes += int(probabilities.nbytes)
            probability_vector_size_bytes = max(
                probability_vector_size_bytes,
                int(probabilities.nbytes),
            )
            for label in measurement.pauli_set:
                if label == PAULI_IDENTITY:
                    continue
                expectation = _grouped_probability_expectation(
                    probabilities,
                    measurement.pauli_reconstructor_factory(label),
                )
                for term_index in term_indices_by_label[label]:
                    term_expectations[term_index] = expectation

    value = 0.0 + 0.0j
    resolved_expectations: list[complex] = []
    for expectation, (_, coeff) in zip(term_expectations, terms, strict=True):
        if expectation is None:
            raise UnsupportedOperatorError("QURI measurement grouping did not cover a Pauli term")
        resolved_expectations.append(expectation)
        value += coeff * expectation

    estimate_metrics = dict(metrics)
    readback_boundary = "probability_vector" if transferred_probability_bytes > 0 else "no_readback"
    estimate_metrics.update(
        {
            "output_boundary": "scalar",
            "readback_boundary": readback_boundary,
            "materialization_boundary": readback_boundary,
            "estimated_readback_bytes": transferred_probability_bytes,
            "actual_readback_bytes": transferred_probability_bytes,
            "host_device_transfer_seconds": host_device_transfer_seconds,
            "probability_vector_size_bytes": probability_vector_size_bytes,
            "transferred_probability_bytes": transferred_probability_bytes,
            "probability_readback_count": measurement_group_count,
            "measurement_group_count": measurement_group_count,
            "pauli_evaluation_boundary": "backend_probability_vector_quri_reconstructor",
        }
    )
    return InternalAccelerationEstimate(
        value=value,
        metrics=estimate_metrics,
        term_expectations=tuple(resolved_expectations),
    )
