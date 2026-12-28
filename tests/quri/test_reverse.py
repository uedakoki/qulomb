from __future__ import annotations

from typing import cast

import numpy as np
import pytest
from qulomb import Circuit, CircuitBuilder, Simulator
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    circuit_from_qulomb,
    compile_parametric_circuit,
    convert_circuit,
    convert_gate,
)
from qulomb_quri._types import CircuitLike
from quri_parts.circuit import ParametricQuantumCircuit, QuantumCircuit, QuantumGate


def test_empty_snapshot_preserves_unused_registers() -> None:
    builder = CircuitBuilder(5, 3)
    snapshot = builder.build()
    builder.x(0)
    exported = circuit_from_qulomb(snapshot)
    assert (exported.qubit_count, exported.cbit_count) == (5, 3)
    assert not exported.gates
    assert exported.freeze() is exported
    reimported = convert_circuit(cast(CircuitLike, exported))
    assert (reimported.n_qubits, reimported.n_clbits) == (5, 3)


def test_ordinary_reimport_preserves_both_register_widths() -> None:
    exported = circuit_from_qulomb(CircuitBuilder(5, 3).x(1).build())
    assert (exported.qubit_count, exported.cbit_count) == (5, 3)
    reimported = convert_circuit(cast(CircuitLike, exported))
    assert (reimported.n_qubits, reimported.n_clbits) == (5, 3)


def test_concrete_gates_preserve_order_operands_and_parameters() -> None:
    source = QuantumCircuit(5)
    for name in (
        "X",
        "Y",
        "Z",
        "H",
        "S",
        "Sdag",
        "T",
        "Tdag",
        "SqrtX",
        "SqrtXdag",
        "SqrtY",
        "SqrtYdag",
    ):
        source.add_gate(QuantumGate(name, [2]))
    source.add_RX_gate(3, 0.37)
    source.add_RY_gate(0, -0.24)
    source.add_RZ_gate(2, 0.11)
    source.add_U1_gate(1, 0.12)
    source.add_U2_gate(3, 0.18, -0.32)
    source.add_U3_gate(0, 0.19, -0.06, 0.17)
    source.add_CNOT_gate(2, 1)
    source.add_CZ_gate(1, 3)
    source.add_SWAP_gate(3, 0)
    source.add_TOFFOLI_gate(3, 1, 2)
    source.add_Pauli_gate([3, 0, 2], [2, 1, 3])
    source.add_PauliRotation_gate([3, 0, 2], [3, 2, 1], -0.75)
    result = circuit_from_qulomb(convert_circuit(cast(CircuitLike, source)))
    assert result.qubit_count == 5
    for gate, expected in zip(result.gates, source.gates, strict=True):
        assert gate.name == expected.name
        assert gate.target_indices == expected.target_indices
        assert gate.control_indices == expected.control_indices
        assert gate.params == expected.params
        assert gate.pauli_ids == expected.pauli_ids


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_matrix_and_global_phase_preserve_complex_amplitudes(dtype: type) -> None:
    matrix = np.roll(np.eye(8, dtype=dtype), 1, axis=0)
    matrix[1, 0] = np.exp(0.413j)
    circuit = (
        CircuitBuilder(5)
        .h(1)
        .global_phase(-0.37)
        .unitary_matrix([3, 0, 1], matrix)
        .cnot(3, 2)
        .build()
    )
    exported = circuit_from_qulomb(circuit)
    assert tuple(exported.gates[2].target_indices) == (3, 0, 1)
    np.testing.assert_array_equal(exported.gates[2].unitary_matrix, matrix)
    simulator = Simulator("cpu", "f64")
    expected = simulator.run(circuit).to_numpy()
    actual = simulator.run(convert_circuit(cast(CircuitLike, exported))).to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("name", ["MCX", "MCSqrtYdag", "MCRX", "MCRY", "MCRZ", "MCU1"])
@pytest.mark.parametrize("angle", [0.0, 0.1, 8.0, -10.0])
def test_multi_controlled_gate_roundtrip(name: str, angle: float) -> None:
    params = [angle] if name.startswith(("MCR", "MCU")) else []
    gate = QuantumGate(name, [1], [3, 0], params=params)
    source = QuantumCircuit(4, gates=[gate])
    exported = circuit_from_qulomb(convert_circuit(cast(CircuitLike, source)))
    assert exported.gates[0] == gate


def test_unsupported_operations_are_not_discarded() -> None:
    with pytest.raises(UnsupportedGateError, match="Measurement"):
        circuit_from_qulomb(CircuitBuilder(2, 1).h(0).measure(0, 0).build())
    unknown = CircuitBuilder(2)._multi_controlled([0], 1, [[0, 1j], [1j, 0]]).build()
    with pytest.raises(UnsupportedGateError, match="MultiControlled"):
        circuit_from_qulomb(unknown)
    with pytest.raises(CircuitConversionError, match="immutable"):
        circuit_from_qulomb(cast(Circuit, CircuitBuilder(1)))


def test_bound_circuit_keeps_controlled_gates_across_static_runs() -> None:
    first = QuantumGate("MCRY", [2], [0, 1], params=[0.2])
    last = QuantumGate("MCU1", [1], [2, 0], params=[8.0])
    circuit = ParametricQuantumCircuit(3)
    circuit.add_gate(first)
    circuit.add_ParametricRX_gate(1)
    circuit.add_gate(last)
    compiled = compile_parametric_circuit(circuit)
    for angle in (0.4, -0.5):
        exported = circuit_from_qulomb(compiled.bind([angle]))
        assert tuple(exported.gates) == (first, QuantumGate("RX", [1], params=[angle]), last)


def test_reimport_preserves_every_column_with_controls_phase_and_dense_gate() -> None:
    controlled = QuantumGate("MCRY", [1], [2, 0], params=[0.73])
    source = QuantumCircuit(3, 2, gates=[controlled])
    source.add_RZ_gate(2, 0.31)
    builder = CircuitBuilder(3, 2).global_phase(-0.47)
    for gate in source.gates:
        convert_gate(gate, builder)
    matrix = np.roll(np.eye(4, dtype=np.complex128), 1, axis=0)
    matrix[1, 0] = 1j
    original = builder.unitary_matrix([2, 0], matrix).build()
    restored = convert_circuit(cast(CircuitLike, circuit_from_qulomb(original)))
    assert (restored.n_qubits, restored.n_clbits) == (3, 2)
    simulator = Simulator("cpu", "f64")
    for column in np.eye(8, dtype=np.complex128):
        expected = simulator.run(original, initial_state=column).to_numpy()
        actual = simulator.run(restored, initial_state=column).to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-14)
