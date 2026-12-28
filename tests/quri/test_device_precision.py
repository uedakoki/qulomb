"""Independent state-vector and QURI precision checks for explicitly requested devices."""

from __future__ import annotations

import os

import numpy as np
import pytest
from qulomb import CircuitBuilder, DeviceUnavailableError, Simulator
from qulomb_quri import (
    create_density_matrix_estimator,
    create_stochastic_vector_sampler,
    create_vector_estimator,
    create_vector_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise
from quri_parts.circuit.noise.noise_model import NoiseModel
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

pytestmark = pytest.mark.parametrize(
    "device", os.environ.get("QULOMB_TEST_PRECISION_DEVICES", "cpu").split(",")
)


def test_f64_preserves_complex_cancellation(device: str) -> None:
    epsilon = 2.0**-40
    initial = np.array([1, 1 - epsilon, 1j, (-1 + epsilon) * 1j], dtype=np.complex128)
    initial /= np.linalg.norm(initial)
    actual = (
        Simulator(device, "f64")
        .run(CircuitBuilder(2).h(0).build(), initial_state=initial)
        .to_numpy()
    )
    expected = np.array(
        [
            initial[0] + initial[1],
            initial[0] - initial[1],
            initial[2] + initial[3],
            initial[2] - initial[3],
        ]
    ) / np.sqrt(2)
    assert actual.dtype == np.complex128
    assert actual[1].real != 0 and actual[2].imag != 0
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_complex_rotation_and_mixed_pauli_sum(device: str, precision: str) -> None:
    dtype = np.complex128 if precision == "f64" else np.complex64
    atol = 1e-12 if precision == "f64" else 1e-5
    angle = 0.317 + 2.0**-32
    initial = np.array([1 + 2j, -3j, 2.5, -0.75j], dtype=np.complex128)
    initial /= np.linalg.norm(initial)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    h = (x + z) / np.sqrt(2)
    rz = np.diag(np.exp([-0.5j * angle, 0.5j * angle]))
    expected = (np.kron(np.eye(2), rz @ h) @ initial)[[0, 3, 2, 1]]
    simulator = Simulator(device, precision)
    circuit = CircuitBuilder(2).h(0).rz(0, angle).cnot(0, 1).build()
    for run in (simulator.run, simulator._run_unfused):
        actual = run(circuit, initial_state=initial.astype(dtype)).to_numpy()
        assert actual.dtype == dtype
        np.testing.assert_allclose(actual, expected, atol=atol, rtol=0)

    gates = QuantumCircuit(2)
    gates.add_H_gate(0)
    gates.add_RZ_gate(0, angle)
    gates.add_CNOT_gate(0, 1)
    state = QuantumStateVector(2, vector=initial, circuit=gates)
    observable = Operator({pauli_label("X0 Y1"): 0.37, pauli_label("Z0 X1"): -0.82j})
    matrix = 0.37 * np.kron(y, x) - 0.82j * np.kron(x, z)
    with create_vector_estimator(device=device, precision=precision) as estimate:
        value = estimate(observable, state).value
    np.testing.assert_allclose(value, np.vdot(expected, matrix @ expected), atol=atol, rtol=0)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_multi_workgroup_pauli_reduction(device: str, precision: str) -> None:
    rng = np.random.default_rng(1117)
    vector = rng.normal(size=4096) + 1j * rng.normal(size=4096)
    vector /= np.linalg.norm(vector)
    state = QuantumStateVector(12, vector=vector)
    indices = np.arange(len(vector))
    signs = 1 - 2 * (((indices >> 11) ^ (indices >> 5)) & 1)
    flipped = indices ^ (1 << 11) ^ 1
    expected = np.vdot(vector[flipped], 1j * signs * vector)
    with create_vector_estimator(device=device, precision=precision) as estimate:
        actual = estimate(pauli_label("X0 Z5 Y11"), state).value
    np.testing.assert_allclose(actual, expected, atol=1e-12 if precision == "f64" else 1e-5, rtol=0)


def test_unavailable_gpu_never_falls_back(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if device not in ("cuda", "vulkan"):
        pytest.skip("requires a GPU build")
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    noise = NoiseModel([BitFlipNoise(0.2)])
    state = GeneralCircuitQuantumState(1, circuit)
    if device == "cuda":
        monkeypatch.setenv("QULOMB_FORCE_CUDA_UNAVAILABLE", "1")
    else:
        monkeypatch.delenv("QULOMB_VULKAN_ADAPTER", raising=False)
    for precision in ("f32", "f64"):
        with pytest.raises(DeviceUnavailableError):
            create_vector_sampler(device=device, precision=precision)(circuit, 2)
        with pytest.raises(DeviceUnavailableError):
            create_stochastic_vector_sampler(noise, device=device, precision=precision)(circuit, 2)
        with pytest.raises(DeviceUnavailableError):
            create_density_matrix_estimator(noise, device=device, precision=precision)(
                pauli_label("Z0"), state
            )
