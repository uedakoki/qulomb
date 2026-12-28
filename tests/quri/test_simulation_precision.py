"""Run the public simulation matrix on every explicitly selected device."""

from __future__ import annotations

import os

import numpy as np
import pytest
import qulomb_quri as quri
from qulomb import (
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import AmplitudeDampingNoise, BitFlipNoise, KrausNoise, NoiseModel
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

from tests.support.marginal import assert_marginal_preserves_small_weights
from tests.support.sampling import sample_distribution_tolerance

pytestmark = [
    pytest.mark.parametrize(
        "device", os.environ.get("QULOMB_TEST_PRECISION_DEVICES", "cpu").split(",")
    ),
    pytest.mark.parametrize("precision", ["f32", "f64"]),
]


def _tol(precision: str) -> float:
    return 1e-12 if precision == "f64" else 1e-5


def _check_counts(counts, shots, expected):
    assert sum(counts.values()) == shots
    assert set(counts) <= set(expected)
    bound = sample_distribution_tolerance(shots, len(expected))
    for key, probability in expected.items():
        assert counts.get(key, 0) / shots == pytest.approx(probability, abs=bound)


def test_sampling_and_job_order(device, precision):
    options = dict(device=device, precision=precision)
    bell = QuantumCircuit(2)
    bell.add_H_gate(0)
    bell.add_CNOT_gate(0, 1)
    basis = QuantumCircuit(2)
    basis.add_X_gate(1)
    compiled = quri.compile_circuit(basis)
    initial = QuantumStateVector(2, vector=[0, 1, 0, 0], circuit=basis)
    requests = [(compiled, 7), (bell, 0), (QuantumCircuit(2), 3), (compiled, 5)]
    assert quri.create_concurrent_vector_sampler(**options)(requests) == [
        {2: 7},
        {},
        {0: 3},
        {2: 5},
    ]
    general = quri.create_general_vector_sampler(**options, seed=42)
    assert general(initial, 5) == {3: 5}
    assert general(basis, 4) == {2: 4}
    assert quri.create_general_vector_ideal_sampler(**options)(initial, 7) == {3: 7.0}
    backend = quri.QulombSamplingBackend(**options, seed=42)
    first = backend.sample(bell, 1024)
    assert backend.sample(basis, 6).result().counts == {2: 6}
    counts = first.result().counts
    assert counts == quri.create_vector_sampler(**options, seed=42)(bell, 1024)
    _check_counts(counts, 1024, {0: 0.5, 3: 0.5})
    ideal = quri.create_vector_ideal_sampler(**options)(bell, 7)
    reference = quri.create_vector_ideal_sampler(device="cpu", precision=precision)(bell, 7)
    assert ideal == pytest.approx(reference, abs=_tol(precision))
    assert ideal == pytest.approx({0: 3.5, 3: 3.5}, abs=_tol(precision))


def test_bell_collapse_and_overwrite(device, precision):
    circuit = QuantumCircuit(2, 6)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    circuit.measure(0, 5)
    circuit.measure(1, 1)
    circuit.add_X_gate(0)
    circuit.measure(0, 1)
    circuit.measure(1, 3)
    shots = 256
    reference = quri.create_shot_runner(device="cpu", precision=precision)(circuit, shots, seed=17)
    assert set(reference.classical_counts) == {2, 40}
    run = quri.create_shot_runner(device=device, precision=precision)
    counts = run(circuit, shots, seed=17).classical_counts
    builder = CircuitBuilder(2, 6).h(0).cnot(0, 1).measure([0], [5]).measure([1], [1])
    snapshot = builder.x(0).measure([0], [1]).measure([1], [3]).build()
    native = Simulator(device, precision).run_shots(snapshot, shots, seed=17)
    assert native == counts
    _check_counts(counts, shots, {key: 0.5 for key in reference.classical_counts})


def test_complex_kraus_trace_and_observables(device, precision):
    circuit = CircuitBuilder(1).h(0).build()
    phase = np.array([np.diag([1, 1j])], dtype=np.complex128)
    damping = np.array(
        [[[1, 0], [0, np.sqrt(0.7)]], [[0, np.sqrt(0.3)], [0, 0]]], dtype=np.complex128
    )

    def execute(target):
        return Simulator._run_density_matrix(
            circuit,
            device=target,
            precision=precision,
            channel_applications=((1, (0,), phase), (1, (0,), damping)),
            probabilities=True,
            pauli_terms=((("Y", 0),), (("Z", 0),)),
        )

    probs, values, trace = execute(device)
    expected_probs, expected_values, expected_trace = execute("cpu")
    tol = _tol(precision)
    assert trace == pytest.approx(expected_trace, abs=tol)
    assert trace == pytest.approx(1, abs=tol)
    assert probs == pytest.approx(expected_probs, abs=tol)
    assert values == pytest.approx(expected_values, abs=tol)
    assert values == pytest.approx((np.sqrt(0.7), 0.3), abs=tol)


def test_noisy_sampling_and_estimation(device, precision):
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=[0, 1j], circuit=circuit)
    noise = NoiseModel([AmplitudeDampingNoise(0.37, 0.0), BitFlipNoise(0.2)])
    options = dict(device=device, precision=precision)
    cpu = dict(device="cpu", precision=precision)
    reference = quri.create_density_matrix_ideal_sampler(noise, **cpu)(circuit, 1)
    actual = quri.create_density_matrix_ideal_sampler(noise, **options)(circuit, 1)
    assert actual == pytest.approx(reference, abs=_tol(precision))
    _check_counts(
        quri.create_density_matrix_sampler(noise, **options, seed=3)(circuit, 512), 512, reference
    )
    z = pauli_label("Z0")
    estimate = quri.create_density_matrix_estimator(noise, **options)(z, state)
    expected = quri.create_density_matrix_estimator(noise, **cpu)(z, state)
    assert estimate.value == pytest.approx(expected.value, abs=_tol(precision))
    state_reference = quri.create_density_matrix_ideal_state_sampler(noise, **cpu)(state, 1)
    for factory, source, probabilities in (
        (quri.create_stochastic_vector_sampler, circuit, reference),
        (quri.create_stochastic_vector_state_sampler, state, state_reference),
    ):
        counts = factory(noise, **options, seed=19)(source, 512)
        assert counts == factory(noise, **options, seed=19)(source, 512)
        _check_counts(counts, 512, probabilities)
    for p, key in ((0.0, 1), (1.0, 0)):
        sampler = quri.create_stochastic_vector_sampler(NoiseModel([BitFlipNoise(p)]), **options)
        assert sampler(circuit, 8) == {key: 8}


def test_density_rejections(device, precision):
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    options = dict(device=device, precision=precision, max_memory_bytes=1)
    with pytest.raises(ExecutionError) as error:
        quri.create_density_matrix_ideal_sampler(NoiseModel(), **options)(circuit, 1)
    assert error.value.error_code == "resource_limit_exceeded"
    assert error.value.limit_bytes == 1
    invalid = NoiseModel([KrausNoise([np.eye(2).tolist()] * 2)])
    with pytest.raises(InvalidCircuitError):
        quri.create_density_matrix_ideal_sampler(invalid, **options)(circuit, 1)


def test_overlap_marginal_and_batch(device, precision):
    options = dict(device=device, precision=precision)
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, 0.715)
    state = GeneralCircuitQuantumState(1, circuit)
    zero = GeneralCircuitQuantumState(1)
    vector = quri.evaluate_state_to_vector(state, **options).vector
    p = np.cos(0.715 / 2) ** 2
    tol = _tol(precision)
    assert quri.get_marginal_probability(vector, {0: 0}) == pytest.approx(p, abs=tol)
    overlap = quri.create_vector_overlap_estimator(**options)
    assert overlap(state, zero).value == pytest.approx(p, abs=tol)
    weighted = quri.create_vector_overlap_weighted_sum_estimator(**options)
    assert weighted([state, zero], [zero, zero], [1j, -1]).value == pytest.approx(
        1j * p - 1, abs=tol
    )
    batch = quri.create_concurrent_vector_estimator(**options)
    estimates = batch([pauli_label("Z0")], [state, zero, state])
    assert [x.value for x in estimates] == pytest.approx([2 * p - 1, 1, 2 * p - 1], abs=tol)


def test_vm(device, precision):
    if device == "cpu":
        pytest.importorskip("quri_vm")
    from qulomb_quri.vm import QulombSimulator
    from quri_vm.vm import VM

    simulator = QulombSimulator(device=device, precision=precision)
    vm = VM(logical_circuit_simulator=simulator)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    z = pauli_label("Z0")
    assert vm.sample(circuit, 3) == {1: 3}
    assert vm.estimate(z, state).value == pytest.approx(-1)
    noise = NoiseModel([BitFlipNoise(1.0)])
    assert simulator.sample(circuit, 3, noise_model=noise) == {0: 3}
    assert simulator.estimate(z, state, noise_model=noise).value == pytest.approx(1)


def test_unavailable_device_does_not_fall_back(device, precision, monkeypatch):
    if device == "cpu":
        pytest.skip("GPU availability only")
    if device == "cuda":
        monkeypatch.setenv("QULOMB_FORCE_CUDA_UNAVAILABLE", "1")
    elif device == "vulkan":
        monkeypatch.delenv("QULOMB_VULKAN_ADAPTER", raising=False)
    else:
        pytest.fail(f"unexpected Linux GPU {device}")
    options = dict(device=device, precision=precision)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    measured = QuantumCircuit(1, 1)
    measured.measure(0, 0)
    noise = NoiseModel([BitFlipNoise(0.5)])
    with pytest.raises(DeviceUnavailableError):
        quri.create_vector_sampler(**options)(circuit, 1)
    with pytest.raises(DeviceUnavailableError):
        quri.create_shot_runner(**options)(measured, 1)
    with pytest.raises(DeviceUnavailableError):
        quri.create_density_matrix_ideal_sampler(noise, **options)(circuit, 1)
    with pytest.raises(DeviceUnavailableError):
        quri.create_stochastic_vector_sampler(noise, **options)(circuit, 1)


def test_prepared_marginal_order_and_reuse(device, precision):
    circuit = CircuitBuilder(3).x(0).h(2).build()
    with Simulator(device, precision)._prepare_state(circuit) as state:
        for subset, expected in (
            ((2, 0), (0, 0, 0.5, 0.5)),
            ((0, 2), (0, 0.5, 0, 0.5)),
            ((), (1,)),
        ):
            actual = state._marginal_probabilities(subset)[0]
            assert actual == pytest.approx(expected, abs=_tol(precision))
        assert state._accounting()["actual_readback_bytes"] == 9 * (8 if precision == "f64" else 4)


def test_marginal_preserves_small_weights(device, precision):
    assert_marginal_preserves_small_weights(device, precision)


def test_no_measurement_needs_no_rng_index(device, precision):
    if device not in ("cuda", "vulkan"):
        pytest.skip("Only CUDA and Vulkan use the GPU shot index checked here.")
    shots = 2**32 + 1
    simulator = Simulator(device, precision)
    assert simulator.run_shots(CircuitBuilder(1).x(0).build(), shots) == {0: shots}
    with pytest.raises(InvalidCircuitError):
        simulator.run_shots(CircuitBuilder(1, 1).measure([0], [0]).build(), shots)
