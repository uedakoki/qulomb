import numpy as np
import pytest
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, NoiseModel
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_logical_circuit_vm(precision):
    pytest.importorskip("quri_vm")
    from qulomb_quri.vm import QulombSimulator
    from quri_vm.simulator import LogicalCircuitSimulator
    from quri_vm.vm import VM

    simulator = QulombSimulator(device="cpu", precision=precision)
    assert isinstance(simulator, LogicalCircuitSimulator)
    vm = VM(logical_circuit_simulator=simulator)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    observable = pauli_label("Z0")

    assert vm.sample(circuit, 7) == {1: 7}
    estimate = vm.estimate(observable, state)
    assert estimate.value == pytest.approx(-1)
    assert estimate.error == 0

    noise = NoiseModel([BitFlipNoise(1.0)])
    assert simulator.sample(circuit, 7, noise_model=noise) == {0: 7}
    noisy = simulator.estimate(observable, state, noise_model=noise)
    assert noisy.value == pytest.approx(1)
    assert noisy.error == 0

    vector = QuantumStateVector(1, vector=np.array([0, 1j]), circuit=circuit)
    assert vm.estimate(observable, vector).value == pytest.approx(1)
    assert simulator.estimate(observable, vector, noise_model=noise).value == pytest.approx(-1)


def test_vm_exit_preserves_original_error(monkeypatch):
    pytest.importorskip("quri_vm")
    from qulomb_quri import estimator
    from qulomb_quri.errors import UnsupportedStateError
    from qulomb_quri.vm import QulombSimulator

    simulator = QulombSimulator(device="cpu")
    state = GeneralCircuitQuantumState(1)
    exits = []
    close = estimator._VectorEstimator.close

    def fail_close(owner):
        exits.append(owner)
        close(owner)
        raise RuntimeError("cleanup")

    monkeypatch.setattr(estimator._VectorEstimator, "close", fail_close)
    with pytest.raises(RuntimeError, match="cleanup"):
        simulator.estimate(pauli_label("Z0"), state)
    with pytest.raises(UnsupportedStateError):
        simulator.estimate(pauli_label("Z0"), object())
    assert len(exits) == 2


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vm_arch_logical_circuit_uses_backend_noise(precision):
    pytest.importorskip("quri_vm")
    from unittest.mock import Mock

    from qulomb_quri.vm import QulombSimulator
    from quri_vm.vm import VM
    from quri_vm.vm_backend import LoweringLevel, VMBackend

    backend = Mock(spec=VMBackend)
    backend.lowering_levels = [LoweringLevel.ArchLogicalCircuit]
    backend.noise_model = NoiseModel([BitFlipNoise(1.0)])
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    backend.transpile.return_value = circuit
    vm = VM(
        vm_backend=backend,
        logical_circuit_simulator=QulombSimulator(device="cpu", precision=precision),
    )
    source = QuantumCircuit(1)
    source.add_H_gate(0)
    assert vm.sample(source, 7) == {0: 7}
    estimate = vm.estimate(pauli_label("Z0"), GeneralCircuitQuantumState(1, source))
    assert estimate.value == pytest.approx(1)
    assert estimate.error == 0
    assert backend.transpile.call_count == 2
    backend.sample.assert_not_called()
