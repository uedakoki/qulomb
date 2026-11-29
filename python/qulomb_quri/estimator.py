"""Statevector estimator facade for QURI Parts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from typing import Any, cast

import numpy as np
from qulomb import Precision, Simulator
from quri_parts.core.estimator import Estimate
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector

from . import _estimator_execution as _execution
from ._estimator_result import (
    ExactEstimate,
    InternalAccelerationEstimate,
    _to_exact_estimate,
)
from ._types import CircuitLike, CircuitStateLike
from .convert import convert_circuit
from .errors import BackendContractError, UnsupportedOperatorError, UnsupportedStateError
from .operator import _validate_term_indices_within_state, convert_operator
from .state import _convert_state, evaluate_state_to_vector

type _EstimatorState = CircuitQuantumState | QuantumStateVector


def _require_circuit_quantum_state(state: CircuitStateLike) -> CircuitQuantumState:
    """Validate the public estimator's supported QURI state boundary."""
    if not isinstance(state, CircuitQuantumState):
        raise UnsupportedStateError("only CircuitQuantumState is supported in the MVP")
    return state


def _require_estimator_state(state: object) -> _EstimatorState:
    """Validate the public estimator's supported state union."""
    if isinstance(state, (CircuitQuantumState, QuantumStateVector)):
        return state
    raise UnsupportedStateError(
        "only CircuitQuantumState and QuantumStateVector are supported in the MVP"
    )


def _term_structure_key(term: tuple[tuple[str, int], ...]) -> tuple[tuple[str, int], ...]:
    """Return the stable term-shape key used by benchmark dispatch metadata."""
    return tuple(sorted(term, key=lambda item: (item[1], item[0])))


class _VectorEstimator:
    """Private callable owner for one estimator's retained prepared state."""

    __slots__ = ("_cached_prepared", "_cached_state", "_closed", "_device", "_precision")

    def __init__(self, *, device: str, precision: Precision | str = "f32") -> None:
        self._device = device
        self._precision = precision
        self._cached_state: _EstimatorState | None = None
        self._cached_prepared: Any | None = None
        self._closed = False

    def _require_open(self) -> None:
        if self._closed:
            raise BackendContractError(
                "estimator is closed",
                error_code="invalid_input",
                category="invalid",
            )

    def _release_cached(self) -> None:
        prepared = self._cached_prepared
        self._cached_prepared = None
        self._cached_state = None
        if prepared is not None:
            prepared.close()

    def _release_cached_best_effort(self) -> None:
        with suppress(BaseException):
            self._release_cached()

    def _prepare_for(self, state: _EstimatorState) -> None:
        if self._cached_state is state and self._cached_prepared is not None:
            return
        self._release_cached()
        if isinstance(state, QuantumStateVector):
            # Convert the circuit before constructing the backend so malformed
            # QURI payloads retain precedence over capability failures.  The
            # selected backend must then validate device/precision before the
            # potentially large owned state-vector copy.
            converted_circuit = convert_circuit(cast(CircuitLike, state.circuit))
        else:
            converted_circuit = convert_circuit(cast(CircuitLike, state.circuit))
            initial_state = None
        simulator = Simulator(device=self._device, precision=self._precision)
        if isinstance(state, QuantumStateVector):
            _, initial_state = _convert_state(
                state,
                self._precision,
                converted_circuit=converted_circuit,
            )
        prepare_args = (
            (converted_circuit,) if initial_state is None else (converted_circuit, initial_state)
        )
        prepared = simulator._prepare_state(*prepare_args)
        self._cached_prepared = prepared
        self._cached_state = state

    def __call__(self, operator: object, state: CircuitStateLike) -> ExactEstimate:
        self._require_open()
        quri_state = _require_estimator_state(state)
        converted = convert_operator(operator)
        _validate_term_indices_within_state(converted.terms, qubit_count=quri_state.qubit_count)
        all_z_only = all(_execution._is_z_only_term(term) for term, _ in converted.terms)
        if converted.terms:
            self._prepare_for(quri_state)
        else:
            self._release_cached()
        try:
            if all_z_only:
                estimate = _execution._estimate_native_z_only_terms(
                    device=self._device,
                    precision=self._precision,
                    state=cast(CircuitStateLike, quri_state),
                    terms=converted.terms,
                    capability="multi_term_z_only_native_reduction",
                    prepared_state=self._cached_prepared,
                )
            else:
                estimate = _execution._estimate_native_general_pauli_terms(
                    device=self._device,
                    precision=self._precision,
                    state=cast(CircuitStateLike, quri_state),
                    terms=converted.terms,
                    capability="general_pauli_native_reduction",
                    prepared_state=self._cached_prepared,
                )
        except BaseException:
            self._release_cached_best_effort()
            raise
        return _to_exact_estimate(estimate)

    def close(self) -> None:
        """Close the retained private state; repeated calls are successful."""
        if self._closed:
            return
        self._closed = True
        self._release_cached()

    def __enter__(self) -> _VectorEstimator:
        self._require_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        del exc_value, traceback
        if exc_type is None:
            self.close()
            return
        with suppress(BaseException):
            self.close()

    def __del__(self) -> None:
        with suppress(BaseException):
            self.close()


def create_vector_estimator(
    *, device: str, precision: Precision | str = "f32"
) -> Callable[[object, CircuitStateLike], ExactEstimate]:
    """Return `estimator(operator, state) -> ExactEstimate` with zero error.

    Pass a QURI `PauliLabel` / `Operator` and `CircuitQuantumState` /
    `QuantumStateVector`. Backend/precision validation is lazy. The callable
    retains one prepared state for consecutive calls with the same state
    object; changing state or execution failure releases it. Use idempotent
    `estimator.close()` or `with create_vector_estimator(...) as estimator:`
    to release it; calling after close raises `BackendContractError` with
    `error_code="invalid_input"`. Invalid/unsupported input and backend errors
    propagate. See the [estimator contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    return _VectorEstimator(device=device, precision=precision)


def _require_overlap_pair(
    ket: object,
    bra: object,
) -> tuple[_EstimatorState, _EstimatorState]:
    """Validate a state pair before either state is evaluated."""
    ket_state = _require_estimator_state(ket)
    bra_state = _require_estimator_state(bra)
    if ket_state.qubit_count != bra_state.qubit_count:
        raise ValueError(
            "ket and bra qubit counts must match "
            f"({ket_state.qubit_count} != {bra_state.qubit_count})"
        )
    return ket_state, bra_state


def create_vector_overlap_estimator(
    *, device: str, precision: Precision | str = "f32"
) -> Callable[[_EstimatorState, _EstimatorState], Estimate[float]]:
    """Create an exact magnitude-squared state overlap estimator.

    Call `estimator(ket, bra)` with `CircuitQuantumState` / `QuantumStateVector`
    of equal qubit counts; mismatch raises `ValueError`, unsupported state raises
    `UnsupportedStateError`. Each input is evaluated once on the selected backend.
    Full host vectors are used without retaining backend resources. The returned
    estimate is ``abs(vdot(bra, ket)) ** 2`` with zero statistical error.
    See the [overlap contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise).
    """

    def estimate(
        ket: _EstimatorState,
        bra: _EstimatorState,
    ) -> Estimate[float]:
        ket_state, bra_state = _require_overlap_pair(ket, bra)
        ket_vector = evaluate_state_to_vector(ket_state, device=device, precision=precision).vector
        bra_vector = evaluate_state_to_vector(bra_state, device=device, precision=precision).vector
        value = float(abs(np.vdot(bra_vector, ket_vector)) ** 2)
        return cast(Estimate[float], ExactEstimate(value=value))

    return estimate


def create_vector_overlap_weighted_sum_estimator(
    *, device: str, precision: Precision | str = "f32"
) -> Callable[
    [Sequence[_EstimatorState], Sequence[_EstimatorState], Sequence[complex]],
    Estimate[complex],
]:
    """Create an exact weighted sum of magnitude-squared state overlaps.

    Call `estimator(kets, bras, weights)` with QURI circuit/vector states and
    complex weights. The three input sequences must have equal lengths; otherwise
    `ValueError` is raised. Each ket/bra pair must
    have equal qubit counts, and each state is evaluated once on the selected
    backend. The empty input returns zero with zero statistical error.
    No backend resources are retained between calls. See the
    [overlap contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise).
    """

    def estimate(
        kets: Sequence[_EstimatorState],
        bras: Sequence[_EstimatorState],
        weights: Sequence[complex],
    ) -> Estimate[complex]:
        if len(kets) != len(bras) or len(kets) != len(weights):
            raise ValueError("kets, bras, and weights must have the same length")

        for ket, bra in zip(kets, bras, strict=True):
            _require_overlap_pair(ket, bra)

        total = 0j
        for ket, bra, weight in zip(kets, bras, weights, strict=True):
            ket_vector = evaluate_state_to_vector(ket, device=device, precision=precision).vector
            bra_vector = evaluate_state_to_vector(bra, device=device, precision=precision).vector
            overlap_squared = float(abs(np.vdot(bra_vector, ket_vector)) ** 2)
            total += weight * overlap_squared

        return cast(Estimate[complex], ExactEstimate(value=total))

    return estimate


def estimate_with_internal_acceleration(
    operator: object,
    state: CircuitStateLike,
    *,
    device: str,
    capability: str,
    precision: str = "f32",
) -> InternalAccelerationEstimate:
    """Evaluate an explicit internal acceleration capability boundary.

    Strict capability shape checks are preserved for staged internal
    acceleration benchmarks. Native reduction capabilities may select an
    internal execution precision without changing the public estimator API.
    """
    quri_state = _require_circuit_quantum_state(state)
    converted = convert_operator(operator)
    _validate_term_indices_within_state(converted.terms, qubit_count=quri_state.qubit_count)
    if capability == "single_term_z_only_probability_readback":
        if len(converted.terms) != 1:
            raise UnsupportedOperatorError(
                "single_term_z_only_probability_readback requires exactly one Pauli term"
            )
        term, _ = converted.terms[0]
        if not _execution._is_z_only_term(term):
            raise UnsupportedOperatorError(
                "single_term_z_only_probability_readback supports only identity and Z Pauli terms"
            )
        return _execution._estimate_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "term_count": 1,
                "capability": capability,
            },
        )

    if capability == "single_term_z_only_native_reduction":
        if len(converted.terms) != 1:
            raise UnsupportedOperatorError(
                "single_term_z_only_native_reduction requires exactly one Pauli term"
            )
        term, coeff = converted.terms[0]
        if not _execution._is_z_only_term(term):
            raise UnsupportedOperatorError(
                "single_term_z_only_native_reduction supports only identity and Z Pauli terms"
            )
        return _execution._estimate_native_z_only_term(
            device=device,
            precision=precision,
            state=quri_state,
            term=term,
            coeff=coeff,
            capability=capability,
        )

    if capability == "multi_term_z_only_native_reduction":
        return _execution._estimate_native_z_only_terms(
            device=device,
            precision=precision,
            state=cast(CircuitStateLike, quri_state),
            terms=converted.terms,
            capability=capability,
        )

    if capability == "general_pauli_native_reduction":
        return _execution._estimate_native_general_pauli_terms(
            device=device,
            precision=precision,
            state=cast(CircuitStateLike, quri_state),
            terms=converted.terms,
            capability=capability,
        )

    if capability == "general_pauli_operator":
        return _execution._estimate_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "term_count": len(converted.terms),
                "capability": capability,
            },
        )

    if capability == "same_state_pauli_per_term_readback":
        return _execution._estimate_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "term_evaluation_mode": "same_state_per_term_readback",
                "term_count": len(converted.terms),
                "capability": capability,
            },
        )

    if capability == "same_state_pauli_grouped_readback":
        return _execution._estimate_grouped_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "term_evaluation_mode": "same_state_grouped_readback",
                "hamiltonian_grouping_strategy": "quri_bitwise_commuting",
                "term_count": len(converted.terms),
                "capability": capability,
            },
        )

    if capability == "hamiltonian_per_term_readback":
        structure_keys = {_term_structure_key(term) for term, _ in converted.terms}
        return _execution._estimate_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "evaluation_scope": "hamiltonian",
                "hamiltonian_grouping_strategy": "none_per_term_probability_readback",
                "term_count": len(converted.terms),
                "term_structure_key_count": len(structure_keys),
                "benchmark_metric_surface": "hamiltonian_term_structure",
                "capability": capability,
            },
        )

    if capability == "hamiltonian_grouped_readback":
        structure_keys = {_term_structure_key(term) for term, _ in converted.terms}
        return _execution._estimate_grouped_converted_terms(
            device=device,
            precision=precision,
            state=quri_state,
            terms=converted.terms,
            metrics={
                "materialization_boundary": "probability_vector",
                "evaluation_scope": "hamiltonian",
                "hamiltonian_grouping_strategy": "quri_bitwise_commuting",
                "term_count": len(converted.terms),
                "term_structure_key_count": len(structure_keys),
                "benchmark_metric_surface": "hamiltonian_grouped_readback",
                "capability": capability,
            },
        )

    raise UnsupportedOperatorError(f"unsupported internal acceleration capability: {capability}")
