import numpy as np
import pytest
from qulacs import QuantumCircuit as QulacsCircuit
from qulacs import QuantumState
from qulomb import CircuitBuilder, Simulator

from tests.support.qulomb_reference import Circuit as RefCircuit
from tests.support.qulomb_reference import Simulator as RefSimulator

_RZ_ANGLE = 0.37
_RX_ANGLE = 0.31
_RY_ANGLE = -0.27


def _qulacs_mixed_state() -> np.ndarray:
    circuit = QulacsCircuit(2)
    circuit.add_H_gate(0)
    # Qulacs uses the opposite RZ angle sign convention for the same matrix.
    circuit.add_RZ_gate(0, -_RZ_ANGLE)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_X_gate(1)
    state = QuantumState(2)
    circuit.update_quantum_state(state)
    return state.get_vector().astype(np.complex64)


def test_mixed_state_matches_reference_and_qulacs_cpu() -> None:
    qulomb_circuit = CircuitBuilder(2).h(0).rz(0, _RZ_ANGLE).cnot(0, 1).x(1).build()
    reference_circuit = RefCircuit(2).h(0).rz(0, _RZ_ANGLE).cnot(0, 1).x(1)

    actual = Simulator(device="cpu").run(qulomb_circuit).to_numpy()
    expected_reference = RefSimulator().run(reference_circuit)
    expected_qulacs = _qulacs_mixed_state()

    np.testing.assert_allclose(actual, expected_reference, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(actual, expected_qulacs, atol=1e-5, rtol=1e-5)


@pytest.mark.requires_metal
def test_mixed_state_matches_all_formal_mvp_backends() -> None:
    qulomb_circuit = CircuitBuilder(2).h(0).rz(0, _RZ_ANGLE).cnot(0, 1).x(1).build()
    reference_circuit = RefCircuit(2).h(0).rz(0, _RZ_ANGLE).cnot(0, 1).x(1)

    cpu = Simulator(device="cpu").run(qulomb_circuit).to_numpy()
    metal = Simulator(device="metal").run(qulomb_circuit).to_numpy()
    expected_reference = RefSimulator().run(reference_circuit)
    expected_qulacs = _qulacs_mixed_state()

    np.testing.assert_allclose(metal, cpu, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(metal, expected_reference, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(metal, expected_qulacs, atol=1e-5, rtol=1e-5)


def _qulacs_extended_state() -> np.ndarray:
    circuit = QulacsCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_Y_gate(0)
    circuit.add_Z_gate(0)
    circuit.add_S_gate(0)
    circuit.add_Sdag_gate(0)
    circuit.add_T_gate(0)
    circuit.add_Tdag_gate(0)
    circuit.add_RX_gate(0, -_RX_ANGLE)
    circuit.add_RY_gate(0, -_RY_ANGLE)
    circuit.add_RZ_gate(0, -_RZ_ANGLE)
    circuit.add_CZ_gate(0, 1)
    circuit.add_SWAP_gate(0, 1)
    state = QuantumState(2)
    circuit.update_quantum_state(state)
    return state.get_vector().astype(np.complex64)


def test_extended_state_matches_reference_and_qulacs_cpu() -> None:
    qulomb_circuit = (
        CircuitBuilder(2)
        .h(0)
        .y(0)
        .z(0)
        .s(0)
        .sdag(0)
        .t(0)
        .tdag(0)
        .rx(0, _RX_ANGLE)
        .ry(0, _RY_ANGLE)
        .rz(0, _RZ_ANGLE)
        .cz(0, 1)
        .swap(0, 1)
        .build()
    )
    reference_circuit = (
        RefCircuit(2)
        .h(0)
        .y(0)
        .z(0)
        .s(0)
        .sdag(0)
        .t(0)
        .tdag(0)
        .rx(0, _RX_ANGLE)
        .ry(0, _RY_ANGLE)
        .rz(0, _RZ_ANGLE)
        .cz(0, 1)
        .swap(0, 1)
    )

    actual = Simulator(device="cpu").run(qulomb_circuit).to_numpy()
    expected_reference = RefSimulator().run(reference_circuit)
    expected_qulacs = _qulacs_extended_state()

    np.testing.assert_allclose(actual, expected_reference, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(actual, expected_qulacs, atol=1e-5, rtol=1e-5)
