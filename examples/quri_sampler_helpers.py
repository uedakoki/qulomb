"""Compose QURI Parts sampler helpers with Qulomb."""

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
from qulomb_quri import (
    create_concurrent_vector_sampler,
    create_concurrent_vector_state_sampler,
    create_vector_ideal_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import (
    ImmutableQuantumCircuit,
    LinearMappedParametricQuantumCircuit,
    QuantumCircuit,
)
from quri_parts.core.estimator.sampling import create_general_sampling_estimator
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling import (
    GeneralSampler,
    create_concurrent_parametric_sampler_from_concurrent_sampler,
    create_parametric_sampler_from_sampler,
    create_parametric_state_sampler_from_state_sampler,
)
from quri_parts.core.sampling.shots_allocator import create_equipartition_shots_allocator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)


def main(device: str = "cpu", precision: str = "f32") -> dict[str, Any]:
    """Run QURI's parametric, concurrent, and state-sampler helpers."""
    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)

    parametric_shots = 512
    sampler = create_vector_sampler(device=device, seed=7, precision=precision)
    parametric_sampler = create_parametric_sampler_from_sampler(cast(Any, sampler))
    parametric_counts = parametric_sampler(
        cast(Any, parametric_circuit), parametric_shots, [np.pi / 2]
    )
    np.testing.assert_equal(sum(parametric_counts.values()), parametric_shots)
    np.testing.assert_allclose(
        parametric_counts.get(1, 0) / parametric_shots,
        0.5,
        atol=0.15,
        rtol=0.0,
    )

    zero_circuit = QuantumCircuit(1)
    one_circuit = QuantumCircuit(1)
    one_circuit.add_X_gate(0)
    plus_circuit = QuantumCircuit(1)
    plus_circuit.add_H_gate(0)

    concurrent_shots = 128
    concurrent_sampler = create_concurrent_vector_sampler(
        device=device, seed=11, precision=precision
    )
    concurrent_counts = cast(
        list[dict[int, int]],
        concurrent_sampler(
            [
                (cast(Any, zero_circuit), concurrent_shots),
                (cast(Any, one_circuit), concurrent_shots),
                (cast(Any, plus_circuit), concurrent_shots),
            ]
        ),
    )
    np.testing.assert_equal(isinstance(concurrent_counts, list), True)
    np.testing.assert_equal(concurrent_counts[0], {0: concurrent_shots})
    np.testing.assert_equal(concurrent_counts[1], {1: concurrent_shots})
    np.testing.assert_equal(
        [sum(counts.values()) for counts in concurrent_counts],
        [concurrent_shots] * 3,
    )
    np.testing.assert_allclose(
        concurrent_counts[2].get(1, 0) / concurrent_shots,
        0.5,
        atol=0.2,
        rtol=0.0,
    )

    concurrent_parametric_sampler = create_concurrent_parametric_sampler_from_concurrent_sampler(
        cast(Any, concurrent_sampler)
    )
    concurrent_parametric_counts = cast(
        list[dict[int, int]],
        concurrent_parametric_sampler(
            cast(Any, parametric_circuit),
            [(concurrent_shots, [0.0]), (concurrent_shots, [np.pi])],
        ),
    )
    np.testing.assert_equal(
        concurrent_parametric_counts,
        [{0: concurrent_shots}, {1: concurrent_shots}],
    )

    state_sampler = create_vector_state_sampler(device=device, seed=13, precision=precision)
    state_circuit = QuantumCircuit(1)
    state_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1,
        vector=np.array([np.sqrt(0.75), 0.5], dtype=np.complex128),
        circuit=state_circuit,
    )
    state_counts = state_sampler(vector_state, concurrent_shots)
    np.testing.assert_equal(sum(state_counts.values()), concurrent_shots)
    np.testing.assert_allclose(
        state_counts.get(1, 0) / concurrent_shots,
        0.75,
        atol=0.15,
        rtol=0.0,
    )
    ideal_state_counts = create_vector_ideal_state_sampler(device=device, precision=precision)(
        vector_state, concurrent_shots
    )
    np.testing.assert_allclose(
        [ideal_state_counts[0], ideal_state_counts[1]],
        [0.25 * concurrent_shots, 0.75 * concurrent_shots],
        atol=0.1,
        rtol=0.0,
    )

    parametric_state = ParametricQuantumStateVector(
        1,
        parametric_circuit,
        vector=np.array([1.0, 0.0], dtype=np.complex128),
    )
    parametric_state_sampler = create_parametric_state_sampler_from_state_sampler(
        cast(Any, state_sampler)
    )
    parametric_state_counts = parametric_state_sampler(
        cast(Any, parametric_state), concurrent_shots, [np.pi / 2]
    )
    np.testing.assert_equal(sum(parametric_state_counts.values()), concurrent_shots)
    np.testing.assert_allclose(
        parametric_state_counts.get(1, 0) / concurrent_shots,
        0.5,
        atol=0.15,
        rtol=0.0,
    )

    general_sampler = GeneralSampler(cast(Any, sampler), cast(Any, state_sampler))
    general_state_counts = general_sampler(vector_state, concurrent_shots)
    np.testing.assert_equal(sum(general_state_counts.values()), concurrent_shots)

    concurrent_state_sampler = create_concurrent_vector_state_sampler(
        device=device, seed=17, precision=precision
    )
    concurrent_state_counts = cast(
        list[dict[int, int]],
        concurrent_state_sampler(
            [
                (cast(Any, vector_state), concurrent_shots),
                (cast(Any, GeneralCircuitQuantumState(1, zero_circuit)), concurrent_shots),
            ]
        ),
    )
    np.testing.assert_equal(
        [sum(counts.values()) for counts in concurrent_state_counts],
        [concurrent_shots, concurrent_shots],
    )
    np.testing.assert_equal(concurrent_state_counts[1], {0: concurrent_shots})

    estimator_circuit = QuantumCircuit(1)
    estimator_circuit.add_RY_gate(0, np.pi / 3)
    estimator_state = GeneralCircuitQuantumState(1, estimator_circuit)
    parametric_state = ParametricCircuitQuantumState(1, parametric_circuit)
    estimator_shots = 1024

    recorded_batches: list[tuple[tuple[int, ...], tuple[dict[int, int], ...]]] = []

    def recording_concurrent_sampler(
        requests: Iterable[tuple[ImmutableQuantumCircuit, int]],
    ) -> list[dict[int, int]]:
        request_list = list(requests)
        counts = cast(list[dict[int, int]], concurrent_sampler(request_list))
        recorded_batches.append(
            (
                tuple(shots for _, shots in request_list),
                tuple(dict(result) for result in counts),
            )
        )
        return counts

    sampling_estimator = create_general_sampling_estimator(
        estimator_shots,
        cast(Any, recording_concurrent_sampler),
        bitwise_commuting_pauli_measurement,
        create_equipartition_shots_allocator(),
    )
    z0 = pauli_label("Z0")
    estimate = sampling_estimator(z0, cast(Any, estimator_state))
    observed_counts = recorded_batches[-1][1][0]
    value_from_counts = (observed_counts.get(0, 0) - observed_counts.get(1, 0)) / estimator_shots
    np.testing.assert_equal(recorded_batches[-1][0], (estimator_shots,))
    np.testing.assert_equal(sum(observed_counts.values()), estimator_shots)
    np.testing.assert_allclose(estimate.value.real, value_from_counts, atol=1e-12, rtol=0.0)

    expected_value = np.cos(np.pi / 3)
    np.testing.assert_allclose(estimate.value.real, expected_value, atol=0.15, rtol=0.0)
    np.testing.assert_equal(np.isfinite(estimate.error) and estimate.error > 0.0, True)
    expected_error = np.sqrt(max(0.0, 1.0 - value_from_counts**2) / estimator_shots)
    np.testing.assert_allclose(estimate.error, expected_error, atol=1e-12, rtol=1e-12)

    parametric_estimate = sampling_estimator.parametric_estimator(
        z0, cast(Any, parametric_state), [np.pi / 3]
    )
    concurrent_estimates = list(
        sampling_estimator.concurrent_estimator(
            [z0],
            [
                GeneralCircuitQuantumState(1, zero_circuit),
                GeneralCircuitQuantumState(1, one_circuit),
            ],
        )
    )
    concurrent_parametric_estimates = list(
        sampling_estimator.concurrent_parametric_estimator(
            z0, cast(Any, parametric_state), [[0.0], [np.pi]]
        )
    )
    np.testing.assert_allclose(parametric_estimate.value.real, expected_value, atol=0.15, rtol=0.0)
    np.testing.assert_allclose(
        [result.value.real for result in concurrent_estimates],
        [1.0, -1.0],
        atol=1e-12,
        rtol=0.0,
    )
    np.testing.assert_allclose(
        [result.value.real for result in concurrent_parametric_estimates],
        [1.0, -1.0],
        atol=1e-12,
        rtol=0.0,
    )

    values = {
        "parametric_counts": dict(parametric_counts),
        "concurrent_counts": tuple(dict(counts) for counts in concurrent_counts),
        "concurrent_parametric_counts": tuple(
            dict(counts) for counts in concurrent_parametric_counts
        ),
        "state_counts": dict(state_counts),
        "ideal_state_counts": dict(ideal_state_counts),
        "parametric_state_counts": dict(parametric_state_counts),
        "general_state_counts": dict(general_state_counts),
        "concurrent_state_counts": tuple(dict(counts) for counts in concurrent_state_counts),
        "sampling_value": estimate.value,
        "sampling_error": estimate.error,
        "sampling_parametric_value": parametric_estimate.value,
        "sampling_concurrent_values": tuple(result.value for result in concurrent_estimates),
        "sampling_concurrent_parametric_values": tuple(
            result.value for result in concurrent_parametric_estimates
        ),
    }

    print(f"QURI sampler helpers ({device}, {precision})")
    print("parametric RY(pi/2) counts:")
    for basis, count in sorted(values["parametric_counts"].items()):
        print(f"  |{basis:01b}>: {count}")
    print("concurrent counts (zero, one, plus):")
    for index, counts in enumerate(values["concurrent_counts"]):
        print(f"  circuit {index}: {counts}")
    print("concurrent-parametric counts (theta=0, pi):")
    for index, counts in enumerate(values["concurrent_parametric_counts"]):
        print(f"  parameter set {index}: {counts}")
    print("state sampler QSV counts:", values["state_counts"])
    print("ideal state sampler weights:", values["ideal_state_counts"])
    print("parametric state sampler counts:", values["parametric_state_counts"])
    print("concurrent state sampler counts:", values["concurrent_state_counts"])
    print(
        "sampling estimator <Z0>: "
        f"value={values['sampling_value'].real:+.6f}, "
        f"error={values['sampling_error']:.6f}"
    )
    return values


if __name__ == "__main__":
    main()
