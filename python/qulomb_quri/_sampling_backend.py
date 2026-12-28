"""Private execution and payload bridge for the QURI samplers.

The public sampler facade owns conversion, validation, seed streams,
capability dispatch, and fallback decisions.  This module owns only the work
performed after that dispatch: invoking the Qulomb simulator, sampling on the
host, and validating or adapting backend payloads. Each primitive constructs
the concrete simulator for that call.
"""

from __future__ import annotations

from numbers import Integral
from struct import calcsize
from typing import Protocol

import numpy as np
from qulomb import Circuit, Precision, Simulator

from ._types import IdealSamplerResult, SamplerResult
from .errors import BackendContractError


def probability_vector(
    device: str,
    circuit: Circuit,
    *,
    precision: Precision | str = "f32",
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Execute the probability-vector backend primitive."""
    simulator = Simulator(device=device, precision=precision)
    if initial_state is None:
        return simulator._probabilities(circuit)
    return simulator._probabilities(circuit, initial_state)


def native_sample_counts(
    device: str,
    circuit: Circuit,
    shots: int,
    seed: int,
    *,
    precision: Precision | str = "f32",
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Execute native sampling through the compact production bridge."""
    simulator = Simulator(device=device, precision=precision)
    if initial_state is None:
        return simulator._sample_compact_counts(circuit, shots, seed)
    return simulator._sample_compact_counts(circuit, shots, seed, initial_state)


def native_ideal_counts(
    device: str,
    circuit: Circuit,
    shots: int,
    *,
    precision: Precision | str = "f32",
    initial_state: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Execute the native deterministic weighted-count primitive."""
    simulator = Simulator(device=device, precision=precision)
    if initial_state is None:
        return simulator._ideal_counts(circuit, shots)
    return simulator._ideal_counts(circuit, shots, initial_state)


class _RandomGenerator(Protocol):
    """Minimal host RNG surface needed for multinomial sampling."""

    def multinomial(self, n: int, pvals: np.ndarray, /) -> np.ndarray: ...


def host_sample_counts(
    rng: _RandomGenerator,
    probabilities: np.ndarray,
    shots: int,
) -> SamplerResult:
    """Sample directly into one dense count vector."""
    dense_counts = rng.multinomial(shots, probabilities)
    return {index: int(count) for index, count in enumerate(dense_counts) if int(count) > 0}


def _expected_basis_count(circuit: Circuit, *, boundary: str) -> int:
    try:
        qubit_count = circuit.n_qubits
        supported = not isinstance(qubit_count, bool) and isinstance(qubit_count, Integral)
        normalized_qubit_count = int(qubit_count)
    except Exception:  # noqa: BLE001 - backend contract errors must not leak foreign failures
        raise BackendContractError(
            f"{boundary} backend payload cannot be matched to the circuit width"
        ) from None
    if not supported or normalized_qubit_count < 0 or normalized_qubit_count >= calcsize("P") * 8:
        raise BackendContractError(
            f"{boundary} backend payload cannot be matched to the circuit width"
        )
    return 1 << normalized_qubit_count


def require_backend_vector(
    payload: object,
    *,
    circuit: Circuit,
    boundary: str,
    dtype_kind: str,
) -> np.ndarray:
    """Validate the shape and dtype of one backend vector payload."""
    if not isinstance(payload, np.ndarray):
        raise BackendContractError(f"{boundary} backend returned a non-array payload")
    if payload.ndim != 1:
        raise BackendContractError(f"{boundary} backend returned a non-vector payload")
    expected_count = _expected_basis_count(circuit, boundary=boundary)
    if payload.shape != (expected_count,):
        raise BackendContractError(
            f"{boundary} backend returned an invalid vector length: "
            f"expected {expected_count}, got {payload.shape[0]}"
        )
    if dtype_kind == "floating":
        valid_dtype = np.issubdtype(payload.dtype, np.floating)
    elif dtype_kind == "integer":
        valid_dtype = np.issubdtype(payload.dtype, np.integer) and not np.issubdtype(
            payload.dtype, np.bool_
        )
    else:  # pragma: no cover - private helper invariant
        raise AssertionError(f"unsupported backend dtype kind: {dtype_kind}")
    if not valid_dtype:
        raise BackendContractError(
            f"{boundary} backend returned an invalid dtype {payload.dtype}; "
            f"expected {dtype_kind} values"
        )
    return payload


def validated_probability_vector(
    payload: object,
    *,
    circuit: Circuit,
    precision: Precision | str | None = None,
) -> np.ndarray:
    """Validate and normalize a probability-vector backend payload."""
    probabilities = require_backend_vector(
        payload,
        circuit=circuit,
        boundary="probability_vector",
        dtype_kind="floating",
    )
    if not bool(np.all(np.isfinite(probabilities))):
        raise BackendContractError("probability_vector backend returned non-finite values")
    if bool(np.any(probabilities < 0.0)):
        raise BackendContractError("probability_vector backend returned negative values")
    total = float(np.sum(probabilities, dtype=np.float64))
    if precision is None:
        tolerance = 1e-5 if probabilities.dtype.itemsize <= 4 else 1e-12
    else:
        tolerance = 1e-5 if Precision(precision) is Precision.F32 else 1e-12
    if not np.isfinite(total) or not np.isclose(
        total,
        1.0,
        rtol=tolerance,
        atol=tolerance,
    ):
        raise BackendContractError(
            "probability_vector backend returned values that are not normalized"
        )
    normalized = probabilities.astype(np.float64, copy=True)
    normalized /= total
    return normalized


def validated_sample_counts(
    payload: object,
    *,
    circuit: Circuit,
    shots: int,
) -> np.ndarray:
    """Validate a dense integer count payload against its requested shots."""
    counts = require_backend_vector(
        payload,
        circuit=circuit,
        boundary="sample_counts",
        dtype_kind="integer",
    )
    if bool(np.any(counts < 0)):
        raise BackendContractError("sample_counts backend returned negative values")
    can_sum_in_uint64 = counts.dtype.itemsize <= 4 and counts.size <= 2**32
    if type(counts) is np.ndarray and can_sum_in_uint64:
        total = int(np.sum(counts, dtype=np.uint64))
    else:
        total = 0
        for count in counts:
            total += int(count)
            if total > shots:
                break
    if total != shots:
        raise BackendContractError(
            "sample_counts backend returned counts that do not sum to the requested shots"
        )
    return counts


def validated_ideal_counts(
    payload: object,
    *,
    circuit: Circuit,
    shots: int,
) -> np.ndarray:
    """Validate a dense floating weighted-count payload against its shots."""
    counts = require_backend_vector(
        payload,
        circuit=circuit,
        boundary="ideal_counts",
        dtype_kind="floating",
    )
    if not bool(np.all(np.isfinite(counts))):
        raise BackendContractError("ideal_counts backend returned non-finite values")
    if bool(np.any(counts < 0.0)):
        raise BackendContractError("ideal_counts backend returned negative values")
    total = float(np.sum(counts, dtype=np.float64))
    tolerance = 1e-5 if counts.dtype.itemsize <= 4 else 1e-12
    if not np.isfinite(total) or not np.isclose(
        total,
        float(shots),
        rtol=tolerance,
        atol=tolerance,
    ):
        raise BackendContractError(
            "ideal_counts backend returned counts that do not sum to the requested shots"
        )
    return counts


def adapt_sample_result(payload: np.ndarray) -> SamplerResult:
    """Adapt a validated dense integer payload to the public sparse mapping."""
    if type(payload) is np.ndarray:
        return {int(i): int(payload[i]) for i in np.flatnonzero(payload)}
    return {i: int(count) for i, count in enumerate(payload) if int(count) > 0}


def adapt_ideal_result(payload: np.ndarray) -> IdealSamplerResult:
    """Adapt a validated dense weighted payload to the public sparse mapping."""
    return {index: float(count) for index, count in enumerate(payload) if float(count) > 0.0}


def host_ideal_result(
    probabilities: np.ndarray,
    shots: int,
    *,
    use_python_float_multiplication: bool = False,
) -> IdealSamplerResult:
    """Weight a validated host probability vector for the ideal result."""
    return {
        index: (
            float(probability) * shots
            if use_python_float_multiplication
            else float(probability * shots)
        )
        for index, probability in enumerate(probabilities)
        if probability > 0.0
    }


__all__ = [
    "adapt_ideal_result",
    "adapt_sample_result",
    "host_ideal_result",
    "host_sample_counts",
    "native_ideal_counts",
    "native_sample_counts",
    "probability_vector",
    "require_backend_vector",
    "validated_ideal_counts",
    "validated_probability_vector",
    "validated_sample_counts",
]
