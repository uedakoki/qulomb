"""Ordered QURI expectation batches."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import repeat
from typing import cast

from qulomb import Circuit, Precision, Simulator
from quri_parts.core.estimator import (
    ConcurrentParametricQuantumEstimator,
    ConcurrentQuantumEstimator,
    create_concurrent_parametric_estimator_from_concurrent_estimator,
)
from quri_parts.core.state import (
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

from ._estimator_execution import _validated_backend_expectations, _weighted_expectations
from ._estimator_result import ExactEstimate
from ._types import CircuitLike
from .convert import convert_circuit
from .errors import BackendContractError
from .estimator import _EstimatorState, _require_estimator_state, _VectorEstimator
from .operator import PauliOperator, _validate_term_indices_within_state, convert_operator

type _BatchRow = tuple[Circuit | None, PauliOperator]
_MAX_ROWS = 64


def _reduce(simulator: Simulator, rows: list[_BatchRow]) -> list[ExactEstimate]:
    payload = [
        (circuit, tuple(tuple((p, q) for p, q in term if p != "I") for term, _ in op.terms))
        for circuit, op in rows
    ]
    values = simulator._estimate_batch(payload)
    if len(values) != len(rows):
        raise BackendContractError("backend returned an invalid batch length")
    results = []
    for (_, op), raw in zip(rows, values, strict=True):
        expectations = _validated_backend_expectations(
            raw, expected_count=len(op.terms), capability="estimate_batch"
        )
        results.append(ExactEstimate(_weighted_expectations(expectations, op.terms)))
    return results


def create_concurrent_vector_estimator(
    *, device: str, precision: Precision | str = "f32"
) -> ConcurrentQuantumEstimator[_EstimatorState]:
    """Estimate paired or broadcast operators and states in input order.

    Pass two nonempty sequences of equal length or a singleton on either side.
    Circuit states share a native call for up to 64 rows and reuse consecutive
    identical state objects. Explicit initial vectors use scalar preparation to
    avoid holding multiple amplitude copies. Resources are local to one call.
    """

    def estimate(
        operators: Sequence[object], states: Sequence[_EstimatorState]
    ) -> list[ExactEstimate]:
        n, m = len(operators), len(states)
        if not n:
            raise ValueError("No operator specified.")
        if not m:
            raise ValueError("No state specified.")
        if n != m and min(n, m) != 1:
            # Preserve the upstream helper's exact diagnostic, including its spacing.
            raise ValueError(f"Number of operators ({n}) does not matchnumber of states ({m}).")

        results: list[ExactEstimate] = []
        pending: list[_BatchRow] = []
        simulator: Simulator | None = None
        previous: _EstimatorState | None = None

        def flush() -> None:
            nonlocal pending
            if pending and simulator is not None:
                rows, pending = pending, []
                results.extend(_reduce(simulator, rows))

        state_rows = repeat(next(iter(states)), n) if m == 1 else states
        operator_rows = repeat(next(iter(operators)), m) if n == 1 else operators
        try:
            for operator, raw_state in zip(operator_rows, state_rows, strict=False):
                state = _require_estimator_state(raw_state)
                if isinstance(state, QuantumStateVector):
                    # Flush before copying an initial vector or evaluating its operator.
                    flush()
                    with _VectorEstimator(device=device, precision=precision) as scalar:
                        results.append(scalar(operator, state))
                    continue
                op = convert_operator(operator)
                _validate_term_indices_within_state(op.terms, qubit_count=state.qubit_count)
                if not op.terms:
                    flush()
                    convert_circuit(cast(CircuitLike, state.circuit))
                    results.append(ExactEstimate(0j))
                    continue
                circuit = None
                if not pending or state is not previous:
                    circuit = convert_circuit(cast(CircuitLike, state.circuit))
                if simulator is None:
                    simulator = Simulator(device=device, precision=precision)
                pending.append((circuit, op))
                previous = state
                if len(pending) == _MAX_ROWS:
                    flush()
        except Exception:
            # An earlier execution failure takes precedence over a later bad input.
            flush()
            raise
        flush()
        return results

    return estimate


def create_concurrent_parametric_vector_estimator(
    *, device: str, precision: Precision | str = "f32"
) -> ConcurrentParametricQuantumEstimator[
    ParametricCircuitQuantumState | ParametricQuantumStateVector
]:
    """Bind all parameter points in QURI order and estimate the resulting batch."""
    return create_concurrent_parametric_estimator_from_concurrent_estimator(
        create_concurrent_vector_estimator(device=device, precision=precision)
    )
