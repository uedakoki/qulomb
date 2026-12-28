"""Sampler adapters for QURI Parts."""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterable, Mapping
from typing import cast

import numpy as np
from qulomb import (
    Circuit,
    Precision,
    Simulator,
    UnsupportedCapabilityError,
)
from quri_parts.circuit import ImmutableQuantumCircuit
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.sampling import (
    ConcurrentSampler,
    ConcurrentStateSampler,
    GeneralSampler,
    Sampler,
    StateSampler,
)
from quri_parts.core.state import (
    CircuitQuantumState,
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

from . import _sampling_backend
from ._density_noise import _materialize_noise_plan, _plan_noise_model
from ._sampling_backend import host_sample_counts as _host_sample_counts
from ._sampling_backend import validated_ideal_counts as _validated_ideal_counts
from ._sampling_backend import validated_probability_vector as _validated_probability_vector
from ._sampling_backend import validated_sample_counts as _validated_sample_counts
from ._types import CircuitLike, IdealSamplerResult, SamplerResult, ShotResult, _ShotCircuitLike
from .convert import _convert_shot_circuit, convert_circuit
from .errors import (
    _invalid_sampler_shots,
    _validate_sampler_seed,
    _validate_sampler_shots,
)
from .state import _convert_state

_SAMPLER_TRANSFER_BOUNDARIES = {
    "probability_calculation": "Simulator._probabilities",
    "sampling": "probability_vector_only",
    "stochastic_validation": "distribution_only",
}
_MAX_NATIVE_SAMPLE_SHOTS = int(np.iinfo(np.uint32).max)
_MAX_NATIVE_IDEAL_SHOTS = 1 << 24
_MAX_HOST_SAMPLE_SHOTS = int(np.iinfo(np.int64).max)
NATIVE_SAMPLER_UNAVAILABLE = "native_sampler_unavailable"


def _validate_host_sample_shots(shots: int) -> None:
    if shots > _MAX_HOST_SAMPLE_SHOTS:
        raise _invalid_sampler_shots(
            shots,
            reason=f"non-negative integer up to {_MAX_HOST_SAMPLE_SHOTS} for host sampling",
        )


def _sample_native_circuit(
    device: str,
    precision: Precision | str,
    rng: np.random.Generator,
    circuit: Circuit,
    shots: int,
    initial_state: np.ndarray | None = None,
) -> SamplerResult:
    """Sample one converted circuit after its shot count is checked."""
    native_device = device in {"cpu", "metal"}
    cpu_f64 = device == "cpu" and (
        precision is Precision.F64 or (isinstance(precision, str) and precision == "f64")
    )
    if native_device and not cpu_f64 and shots <= _MAX_NATIVE_SAMPLE_SHOTS:
        native_seed = int(rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        try:
            if initial_state is None:
                dense_counts, _, _ = _sampling_backend.native_sample_counts(
                    device,
                    circuit,
                    shots,
                    native_seed,
                    precision=precision,
                )
            else:
                dense_counts, _, _ = _sampling_backend.native_sample_counts(
                    device,
                    circuit,
                    shots,
                    native_seed,
                    precision=precision,
                    initial_state=initial_state,
                )
        except UnsupportedCapabilityError as exc:
            if exc.capability_code != NATIVE_SAMPLER_UNAVAILABLE:
                raise
            # Only this exact structured capability discriminator may use the
            # same-backend probability path.
            if initial_state is None:
                probabilities, _ = _sampling_backend.probability_vector(
                    device, circuit, precision=precision
                )
            else:
                probabilities, _ = _sampling_backend.probability_vector(
                    device,
                    circuit,
                    precision=precision,
                    initial_state=initial_state,
                )
            validated_probabilities = _validated_probability_vector(
                probabilities,
                circuit=circuit,
            )
            return _host_sample_counts(rng, validated_probabilities, shots)
        dense_counts = _validated_sample_counts(
            dense_counts,
            circuit=circuit,
            shots=shots,
        )
        return _sampling_backend.adapt_sample_result(dense_counts)

    if initial_state is None:
        probabilities, _ = _sampling_backend.probability_vector(
            device, circuit, precision=precision
        )
    else:
        probabilities, _ = _sampling_backend.probability_vector(
            device,
            circuit,
            precision=precision,
            initial_state=initial_state,
        )
    validated_probabilities = _validated_probability_vector(probabilities, circuit=circuit)
    return _host_sample_counts(rng, validated_probabilities, shots)


def _validate_shot_runner_shots(shots: object) -> int:
    """Apply the native ``run_shots`` request limit at the adapter boundary."""
    normalized_shots = _validate_sampler_shots(shots)
    if normalized_shots > sys.maxsize:
        raise _invalid_sampler_shots(
            normalized_shots,
            reason=f"non-negative integer up to {sys.maxsize}",
        )
    return normalized_shots


def create_shot_runner(
    *, device: str, precision: Precision | str = "f32"
) -> Callable[..., ShotResult]:
    """Return `runner(circuit, shots, *, seed=None) -> ShotResult`.

    QURI `Measurement` pairs source-order targets and classical indices within
    the circuit's declared `cbit_count`. `result.classical_counts` maps final
    classical integers (bit 0 is LSB) to counts after native collapse. Invalid
    shots/uint64 seed raises `SamplerInputError`; malformed measurement raises
    `CircuitConversionError`. Zero shots returns empty counts before conversion
    or backend work. Resources are call-scoped and backend errors propagate.
    See the [shot runner contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#native-quri-shot-runner).
    """

    def runner(
        circuit: CircuitLike,
        shots: int,
        *,
        seed: int | None = None,
    ) -> ShotResult:
        normalized_shots = _validate_shot_runner_shots(shots)
        normalized_seed = _validate_sampler_seed(seed)
        if normalized_shots == 0:
            return ShotResult(classical_counts={})
        native_circuit = _convert_shot_circuit(cast(_ShotCircuitLike, circuit))
        counts = Simulator(device=device, precision=precision).run_shots(
            native_circuit,
            normalized_shots,
            seed=normalized_seed,
        )
        return ShotResult(classical_counts=counts)

    return runner


def create_vector_sampler(
    *, device: str, seed: int | None = None, precision: Precision | str = "f32"
) -> Callable[[CircuitLike, int], SamplerResult]:
    """Return `sampler(circuit, shots) -> dict[int, int]` for QURI circuits.

    Basis keys use qubit 0 as LSB. The callable retains its RNG, but no backend
    resource; the same seed and sequential call sequence reproduce results.
    Invalid shots raise `SamplerInputError`; zero shots returns `{}` before
    conversion/backend/RNG work. Conversion and backend errors propagate.
    See the [sampler contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    rng = np.random.default_rng(seed)

    def sampler(circuit: CircuitLike, shots: int) -> SamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        _validate_host_sample_shots(normalized_shots)
        native_circuit = convert_circuit(circuit)
        return _sample_native_circuit(
            device,
            precision,
            rng,
            native_circuit,
            normalized_shots,
        )

    return sampler


def create_vector_state_sampler(
    *, device: str, seed: int | None = None, precision: Precision | str = "f32"
) -> StateSampler[CircuitQuantumState | QuantumStateVector]:
    """Return `sampler(state, shots) -> dict[int, int]` for QURI states.

    Accepts `CircuitQuantumState` / `QuantumStateVector`; the latter is copied
    at selected precision and its circuit is applied once. RNG/zero-shot/error
    semantics follow `create_vector_sampler`, without retaining state/resources.
    See the [state sampler contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    rng = np.random.default_rng(seed)

    def state_sampler(
        state: CircuitQuantumState | QuantumStateVector,
        shots: int,
    ) -> SamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        _validate_host_sample_shots(normalized_shots)
        native_circuit, initial_state = _convert_state(state, precision)
        return _sample_native_circuit(
            device,
            precision,
            rng,
            native_circuit,
            normalized_shots,
            initial_state,
        )

    return state_sampler


def _stochastic_trajectory_counts(
    noise_model: NoiseModel,
    quri_circuit: CircuitLike,
    native_circuit: Circuit,
    shots: int,
    *,
    device: str,
    precision: Precision | str,
    rng: np.random.Generator,
    initial_state: np.ndarray | None = None,
) -> SamplerResult:
    plan = _plan_noise_model(
        noise_model,
        cast(ImmutableQuantumCircuit, quri_circuit),
        qubit_count=native_circuit.n_qubits,
        precision=precision,
    )
    applications, _ = _materialize_noise_plan(plan)
    simulator = Simulator(device=device, precision=precision)
    seed = int(rng.bit_generator.random_raw())
    rows = simulator._run_trajectory(
        native_circuit,
        shots,
        seed,
        initial_state,
        applications,
    )
    return {int(index): int(count) for index, count in rows}


def create_stochastic_vector_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
) -> Callable[[CircuitLike, int], SamplerResult]:
    """Return `sampler(circuit, shots) -> dict[int, int]` for a fixed NoiseModel.

    Retains its RNG with the sequential seed semantics of `create_vector_sampler`;
    trajectories and resources are call-scoped. Invalid shots raise
    `SamplerInputError`; zero shots returns `{}` before conversion/backend/RNG work.
    See the [noise and error contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    rng = np.random.default_rng(seed)

    def sampler(circuit: CircuitLike, shots: int) -> SamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        native_circuit = convert_circuit(circuit)
        return _stochastic_trajectory_counts(
            noise_model,
            circuit,
            native_circuit,
            normalized_shots,
            device=device,
            precision=precision,
            rng=rng,
        )

    return sampler


def create_stochastic_vector_state_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
) -> StateSampler[CircuitQuantumState | QuantumStateVector]:
    """Return `sampler(state, shots) -> dict[int, int]` for QURI circuit/vector states.

    Copy/application follows `create_vector_state_sampler`; RNG, zero-shot, and
    error semantics follow `create_stochastic_vector_sampler`. No state/backend
    resource is retained. See the
    [noise contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    rng = np.random.default_rng(seed)

    def state_sampler(
        state: CircuitQuantumState | QuantumStateVector,
        shots: int,
    ) -> SamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        native_circuit, initial_state = _convert_state(state, precision)
        return _stochastic_trajectory_counts(
            noise_model,
            cast(CircuitLike, state.circuit),
            native_circuit,
            normalized_shots,
            device=device,
            precision=precision,
            rng=rng,
            initial_state=initial_state,
        )

    return state_sampler


def create_concurrent_vector_sampler(
    *, device: str, seed: int | None = None, precision: Precision | str = "f32"
) -> ConcurrentSampler:
    """Return `sampler(circuit_shots)` for an iterable of `(circuit, shots)`.

    Eagerly returns an ordered list of counts by sequentially invoking one
    `create_vector_sampler`; empty input returns `[]`. No parallel execution or
    additional resource owner is created. See the
    [concurrent contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    return _concurrent_sampler(create_vector_sampler(device=device, seed=seed, precision=precision))


def _concurrent_sampler(sampler: Callable[[CircuitLike, int], SamplerResult]) -> ConcurrentSampler:
    def concurrent_sampler(
        circuit_shots: Iterable[tuple[ImmutableQuantumCircuit, int]],
    ) -> list[SamplerResult]:
        return [sampler(cast(CircuitLike, circuit), shots) for circuit, shots in circuit_shots]

    return concurrent_sampler


def create_concurrent_vector_state_sampler(
    *, device: str, seed: int | None = None, precision: Precision | str = "f32"
) -> ConcurrentStateSampler[CircuitQuantumState | QuantumStateVector]:
    """Return `sampler(state_shots)` for an iterable of `(state, shots)`.

    Eagerly returns counts in input order through one `create_vector_state_sampler`,
    with its RNG, errors, and call-scoped resources; empty input returns `[]`.
    See the [state sampler contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    sampler = create_vector_state_sampler(device=device, seed=seed, precision=precision)

    def concurrent_sampler(
        state_shots: Iterable[tuple[CircuitQuantumState | QuantumStateVector, int]],
    ) -> Iterable[Mapping[int, int | float]]:
        return [sampler(state, shots) for state, shots in state_shots]

    return concurrent_sampler


def _ideal_result_from_circuit(
    device: str,
    precision: Precision | str,
    circuit: Circuit,
    shots: int,
    *,
    initial_state: np.ndarray | None = None,
    use_host_float_weighting: bool = False,
) -> IdealSamplerResult:
    if device == "metal" and not use_host_float_weighting:
        if initial_state is None:
            weighted_counts, _, _ = _sampling_backend.native_ideal_counts(
                device,
                circuit,
                shots,
                precision=precision,
            )
        else:
            weighted_counts, _, _ = _sampling_backend.native_ideal_counts(
                device,
                circuit,
                shots,
                precision=precision,
                initial_state=initial_state,
            )
        weighted_counts = _validated_ideal_counts(
            weighted_counts,
            circuit=circuit,
            shots=shots,
        )
        return _sampling_backend.adapt_ideal_result(weighted_counts)
    if initial_state is None:
        probabilities, _ = _sampling_backend.probability_vector(
            device, circuit, precision=precision
        )
    else:
        probabilities, _ = _sampling_backend.probability_vector(
            device,
            circuit,
            precision=precision,
            initial_state=initial_state,
        )
    probabilities = _validated_probability_vector(probabilities, circuit=circuit)
    return _sampling_backend.host_ideal_result(
        probabilities,
        shots,
        use_python_float_multiplication=use_host_float_weighting,
    )


def create_vector_ideal_sampler(
    *, device: str, precision: Precision | str = "f32"
) -> Callable[[CircuitLike, int], IdealSamplerResult]:
    """Return `sampler(circuit, shots) -> dict[int, float]` for QURI circuits.

    Values are deterministic probability weights scaled by shots, with no RNG
    or retained backend resource. Invalid shots raise `SamplerInputError`; zero
    shots returns `{}` before conversion/backend work. See the
    [ideal sampler contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """

    def sampler(circuit: CircuitLike, shots: int) -> IdealSamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        use_host_float_weighting = device == "metal" and normalized_shots > _MAX_NATIVE_IDEAL_SHOTS
        if device != "metal" or use_host_float_weighting:
            _validate_host_sample_shots(normalized_shots)
        native_circuit = convert_circuit(circuit)
        return _ideal_result_from_circuit(
            device,
            precision,
            native_circuit,
            normalized_shots,
            use_host_float_weighting=use_host_float_weighting,
        )

    return sampler


def create_vector_ideal_state_sampler(
    *, device: str, precision: Precision | str = "f32"
) -> StateSampler[CircuitQuantumState | QuantumStateVector]:
    """Return `sampler(state, shots) -> dict[int, float]` for QURI states.

    Accepts `CircuitQuantumState` / `QuantumStateVector` with the copy/application
    contract of `create_vector_state_sampler` and weights/errors of
    `create_vector_ideal_sampler`. No state/resource is retained. See the
    [ideal state contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """

    def state_sampler(
        state: CircuitQuantumState | QuantumStateVector,
        shots: int,
    ) -> IdealSamplerResult:
        normalized_shots = _validate_sampler_shots(shots)
        if normalized_shots == 0:
            return {}
        use_host_float_weighting = device == "metal" and normalized_shots > _MAX_NATIVE_IDEAL_SHOTS
        if device != "metal" or use_host_float_weighting:
            _validate_host_sample_shots(normalized_shots)
        native_circuit, initial_state = _convert_state(state, precision)
        return _ideal_result_from_circuit(
            device,
            precision,
            native_circuit,
            normalized_shots,
            initial_state=initial_state,
            use_host_float_weighting=use_host_float_weighting,
        )

    return state_sampler


type _GeneralSampler = GeneralSampler[
    CircuitQuantumState | QuantumStateVector,
    ParametricCircuitQuantumState | ParametricQuantumStateVector,
]


def _general_sampler(
    sampler: Callable[[CircuitLike, int], SamplerResult | IdealSamplerResult],
    state_sampler: StateSampler[CircuitQuantumState | QuantumStateVector],
) -> _GeneralSampler:
    return GeneralSampler(cast(Sampler, sampler), state_sampler)


def create_general_vector_sampler(
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
) -> _GeneralSampler:
    """Return a QURI state-vector sampler for circuits, states and parametric inputs.

    Circuit and state calls each advance their own RNG initialized with the same seed.
    """
    return _general_sampler(
        create_vector_sampler(device=device, seed=seed, precision=precision),
        create_vector_state_sampler(device=device, seed=seed, precision=precision),
    )


def create_general_vector_ideal_sampler(
    *,
    device: str,
    precision: Precision | str = "f32",
) -> _GeneralSampler:
    """Return a QURI ideal state-vector sampler for circuits, states and parametric inputs.

    Counts are probabilities multiplied by shots.
    """
    return _general_sampler(
        create_vector_ideal_sampler(device=device, precision=precision),
        create_vector_ideal_state_sampler(device=device, precision=precision),
    )


def create_general_stochastic_vector_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
) -> _GeneralSampler:
    """Return a QURI stochastic trajectory sampler for circuits, states and parametric inputs.

    Circuit and state calls each advance their own RNG initialized with the same seed.
    """
    return _general_sampler(
        create_stochastic_vector_sampler(
            noise_model, device=device, seed=seed, precision=precision
        ),
        create_stochastic_vector_state_sampler(
            noise_model, device=device, seed=seed, precision=precision
        ),
    )


def create_concurrent_stochastic_vector_sampler(
    noise_model: NoiseModel,
    *,
    device: str,
    seed: int | None = None,
    precision: Precision | str = "f32",
) -> ConcurrentSampler:
    """Return ordered stochastic trajectory counts for an iterable of (circuit, shots) pairs.

    One sampler processes requests sequentially and keeps its RNG across batches.
    """
    return _concurrent_sampler(
        create_stochastic_vector_sampler(noise_model, device=device, seed=seed, precision=precision)
    )
