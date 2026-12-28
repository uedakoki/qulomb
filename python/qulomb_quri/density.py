"""NoiseModel-backed density-matrix adapters for QURI Parts."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
from qulomb import (
    Circuit,
    ExecutionError,
    Precision,
    Simulator,
    UnsupportedCapabilityError,
)
from quri_parts.circuit import ImmutableQuantumCircuit
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.sampling import ConcurrentSampler
from quri_parts.core.state import CircuitQuantumState, QuantumStateVector

from . import _sampling_backend
from ._density_noise import _materialize_noise_plan, _plan_noise_model
from ._estimator_result import ExactEstimate
from ._types import CircuitLike, IdealSamplerResult, SamplerResult
from .convert import convert_circuit
from .errors import (
    BackendContractError,
    CircuitConversionError,
    UnsupportedStateError,
    _invalid_sampler_shots,
    _validate_sampler_shots,
)
from .estimator import _general_estimator, _GeneralEstimator
from .operator import _validate_term_indices_within_state, convert_operator
from .sampler import _MAX_HOST_SAMPLE_SHOTS, _concurrent_sampler, _general_sampler, _GeneralSampler

type _State = CircuitQuantumState | QuantumStateVector


def _resource_allocation_error(exc: MemoryError) -> ExecutionError:
    return ExecutionError(
        "resource allocation failed",
        error_code="resource_allocation_failed",
    )


def _initial_state(
    state: _State,
    precision: Precision | str,
) -> tuple[np.ndarray | None, np.dtype | None, int]:
    if isinstance(state, CircuitQuantumState):
        return None, None, 0
    try:
        source = np.asarray(state.vector)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI state-vector payload") from exc
    if source.ndim != 1:
        raise CircuitConversionError("QURI state vector must have rank 1")
    try:
        normalized_precision = Precision(precision)
    except (TypeError, ValueError) as exc:
        raise UnsupportedCapabilityError(f"unsupported precision: {precision}") from exc
    dtype = np.dtype(np.complex64 if normalized_precision is Precision.F32 else np.complex128)
    owned_bytes = 0 if source.dtype == dtype else source.size * dtype.itemsize
    return source, dtype, owned_bytes


def _materialize_initial_state(
    source: np.ndarray | None,
    dtype: np.dtype | None,
) -> np.ndarray | None:
    if source is None or dtype is None:
        return None
    try:
        if source.dtype == dtype:
            array = np.ndarray.view(source, np.ndarray).view()
        else:
            array = np.array(source, dtype=dtype, order="C", copy=True)
        array.flags.writeable = False
        return array
    except MemoryError as exc:
        raise _resource_allocation_error(exc) from exc
    except Exception as exc:
        raise CircuitConversionError("invalid QURI state-vector payload") from exc


def _density_request(
    quri_circuit: CircuitLike,
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str,
    initial_state: _State | None,
    max_memory_bytes: int | None,
    probabilities: bool,
    pauli_terms: Sequence[Sequence[tuple[str, int]]] = (),
) -> tuple[np.ndarray | None, tuple[float, ...], float, Circuit]:
    circuit = convert_circuit(quri_circuit)
    plan = _plan_noise_model(
        noise_model,
        cast(ImmutableQuantumCircuit, quri_circuit),
        qubit_count=circuit.n_qubits,
        max_memory_bytes=max_memory_bytes,
        precision=precision,
    )
    state_source: np.ndarray | None = None
    state_dtype: np.dtype | None = None
    state_bytes = 0
    if initial_state is not None:
        state_source, state_dtype, state_bytes = _initial_state(initial_state, precision)
    adapter_owned_bytes = plan.adapter_owned_bytes + state_bytes
    normalized_terms = tuple(tuple(term) for term in pauli_terms)
    Simulator._preflight_density_matrix(
        circuit,
        device=device,
        precision=precision,
        initial_state=state_source,
        channel_specs=plan.channel_specs,
        probabilities=probabilities,
        pauli_terms=normalized_terms,
        max_memory_bytes=max_memory_bytes,
        adapter_owned_bytes=adapter_owned_bytes,
    )
    applications, materialized_channel_bytes = _materialize_noise_plan(plan)
    if materialized_channel_bytes + state_bytes != adapter_owned_bytes:
        raise CircuitConversionError("QURI density payload size changed after preflight")
    statevector = _materialize_initial_state(state_source, state_dtype)
    output, expectations, trace = Simulator._run_density_matrix(
        circuit,
        device=device,
        precision=precision,
        initial_state=statevector,
        channel_applications=applications,
        probabilities=probabilities,
        pauli_terms=normalized_terms,
        max_memory_bytes=max_memory_bytes,
        adapter_owned_bytes=adapter_owned_bytes,
    )
    return output, expectations, trace, circuit


def _validated_probabilities(
    probabilities: object,
    *,
    circuit: Circuit,
    precision: Precision | str,
) -> np.ndarray:
    if probabilities is None:
        raise BackendContractError("density sampler backend omitted probabilities")
    return _sampling_backend.validated_probability_vector(
        probabilities,
        circuit=circuit,
        precision=precision,
    )


def _density_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str,
    seed: int | None,
    max_memory_bytes: int | None,
    state_sampler: bool,
    ideal: bool,
) -> Callable[[object, int], SamplerResult | IdealSamplerResult]:
    rng = np.random.default_rng(seed) if not ideal else None

    def sampler(source: object, shots: int) -> SamplerResult | IdealSamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        if normalized_shots > _MAX_HOST_SAMPLE_SHOTS:
            raise _invalid_sampler_shots(
                normalized_shots,
                reason=f"non-negative integer up to {_MAX_HOST_SAMPLE_SHOTS} for host sampling",
            )
        if state_sampler:
            if not isinstance(source, (CircuitQuantumState, QuantumStateVector)):
                raise UnsupportedStateError(
                    "only CircuitQuantumState and QuantumStateVector are supported"
                )
            quri_circuit = cast(CircuitLike, source.circuit)
            initial_state: _State | None = source
        else:
            quri_circuit = cast(CircuitLike, source)
            initial_state = None
        probabilities, _, _, circuit = _density_request(
            quri_circuit,
            noise_model,
            device=device,
            precision=precision,
            initial_state=initial_state,
            max_memory_bytes=max_memory_bytes,
            probabilities=True,
        )
        validated = _validated_probabilities(probabilities, circuit=circuit, precision=precision)
        if ideal:
            return _sampling_backend.host_ideal_result(validated, normalized_shots)
        if rng is None:  # pragma: no cover - factory invariant.
            raise AssertionError("stochastic density sampler requires an RNG")
        return _sampling_backend.host_sample_counts(rng, validated, normalized_shots)

    return sampler


def create_density_matrix_estimator(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> Callable[[object, _State], ExactEstimate]:
    """Return `estimator(operator, state) -> ExactEstimate` for a fixed NoiseModel.

    Accepts QURI Pauli operators and `CircuitQuantumState` / `QuantumStateVector`;
    `.error` is zero. Native resources are call-scoped. Invalid/unsupported input,
    resource-limit, and backend errors propagate. See the
    [density contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise)
    for channels, precision, and `max_memory_bytes` peak accounting.
    """

    def estimator(operator: object, state: _State) -> ExactEstimate:
        converted_operator = convert_operator(operator)
        if not isinstance(state, (CircuitQuantumState, QuantumStateVector)):
            raise UnsupportedStateError(
                "only CircuitQuantumState and QuantumStateVector are supported"
            )
        _validate_term_indices_within_state(
            converted_operator.terms,
            qubit_count=state.qubit_count,
        )
        quri_circuit = cast(CircuitLike, state.circuit)
        terms = tuple(
            tuple((pauli, qubit) for pauli, qubit in term if pauli != "I")
            for term, _ in converted_operator.terms
            if any(pauli != "I" for pauli, _ in term)
        )
        _, expectations, trace, _ = _density_request(
            quri_circuit,
            noise_model,
            device=device,
            precision=precision,
            initial_state=state,
            max_memory_bytes=max_memory_bytes,
            probabilities=False,
            pauli_terms=terms,
        )
        expectation_iter = iter(expectations)
        value = sum(
            (
                coefficient
                * (
                    complex(trace)
                    if all(pauli == "I" for pauli, _ in term)
                    else complex(next(expectation_iter))
                )
                for term, coefficient in converted_operator.terms
            ),
            start=0.0 + 0.0j,
        )
        return ExactEstimate(value=complex(value), error=0.0)

    return estimator


def create_general_density_matrix_estimator(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> _GeneralEstimator:
    """Return a QURI general estimator for a fixed density-matrix noise model.

    QURI binds each parameter point and evaluates inputs in order. Native
    resources and the memory limit apply to each individual estimate.
    """
    estimator = create_density_matrix_estimator(
        noise_model, device=device, precision=precision, max_memory_bytes=max_memory_bytes
    )
    return _general_estimator(estimator)


def create_density_matrix_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> Callable[[CircuitLike, int], SamplerResult]:
    """Return `sampler(circuit, shots) -> dict[int, int]` for a fixed NoiseModel.

    Retains only factory configuration/RNG; execution resources are call-scoped.
    Invalid shots raise `SamplerInputError`; zero shots returns `{}` before work.
    See the [density contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise)
    for supported inputs, resource limits, and propagated errors.
    """
    return cast(
        Callable[[CircuitLike, int], SamplerResult],
        _density_sampler(
            noise_model,
            device=device,
            precision=precision,
            seed=seed,
            max_memory_bytes=max_memory_bytes,
            state_sampler=False,
            ideal=False,
        ),
    )


def create_density_matrix_ideal_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> Callable[[CircuitLike, int], IdealSamplerResult]:
    """Return `sampler(circuit, shots) -> dict[int, float]` for a fixed NoiseModel.

    Weights are deterministic probabilities scaled by shots; no RNG or backend
    resource is retained. Shot validation and errors follow
    `create_density_matrix_sampler`. See the
    [density contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise).
    """
    return cast(
        Callable[[CircuitLike, int], IdealSamplerResult],
        _density_sampler(
            noise_model,
            device=device,
            precision=precision,
            seed=None,
            max_memory_bytes=max_memory_bytes,
            state_sampler=False,
            ideal=True,
        ),
    )


def create_density_matrix_state_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> Callable[[_State, int], SamplerResult]:
    """Return `sampler(state, shots) -> dict[int, int]` for QURI circuit/vector states.

    The fixed NoiseModel and attached circuit are applied once without mutating
    input. RNG/errors follow `create_density_matrix_sampler`; no state or backend
    resource is retained. See the
    [density contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise).
    """
    return cast(
        Callable[[_State, int], SamplerResult],
        _density_sampler(
            noise_model,
            device=device,
            precision=precision,
            seed=seed,
            max_memory_bytes=max_memory_bytes,
            state_sampler=True,
            ideal=False,
        ),
    )


def create_density_matrix_ideal_state_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> Callable[[_State, int], IdealSamplerResult]:
    """Return `sampler(state, shots) -> dict[int, float]` for QURI circuit/vector states.

    Input ownership follows `create_density_matrix_state_sampler`; deterministic
    weights/errors follow `create_density_matrix_ideal_sampler`. No backend
    resource is retained. See the
    [density contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#state-evaluation-overlap-and-noise).
    """
    return cast(
        Callable[[_State, int], IdealSamplerResult],
        _density_sampler(
            noise_model,
            device=device,
            precision=precision,
            seed=None,
            max_memory_bytes=max_memory_bytes,
            state_sampler=True,
            ideal=True,
        ),
    )


def create_general_density_matrix_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> _GeneralSampler:
    """Return a QURI density-matrix sampler for circuits, states and parametric inputs.

    Circuit and state calls each advance their own RNG initialized with the same seed.
    """
    return _general_sampler(
        create_density_matrix_sampler(
            noise_model,
            device=device,
            seed=seed,
            precision=precision,
            max_memory_bytes=max_memory_bytes,
        ),
        create_density_matrix_state_sampler(
            noise_model,
            device=device,
            seed=seed,
            precision=precision,
            max_memory_bytes=max_memory_bytes,
        ),
    )


def create_general_density_matrix_ideal_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> _GeneralSampler:
    """Return a QURI ideal density-matrix sampler for circuits, states and parametric inputs.

    Counts are probabilities multiplied by shots.
    """
    return _general_sampler(
        create_density_matrix_ideal_sampler(
            noise_model, device=device, precision=precision, max_memory_bytes=max_memory_bytes
        ),
        create_density_matrix_ideal_state_sampler(
            noise_model, device=device, precision=precision, max_memory_bytes=max_memory_bytes
        ),
    )


def create_concurrent_density_matrix_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
    max_memory_bytes: int | None = None,
) -> ConcurrentSampler:
    """Return ordered density-matrix counts for an iterable of (circuit, shots) pairs.

    One sampler processes requests sequentially and keeps its RNG across batches.
    """
    return _concurrent_sampler(
        create_density_matrix_sampler(
            noise_model,
            device=device,
            seed=seed,
            precision=precision,
            max_memory_bytes=max_memory_bytes,
        )
    )
