"""Finite public CPU evidence for the retained host-state ownership contract."""

from typing import Literal

import numpy as np
from qulomb import Simulator
from qulomb_quri import convert_circuit, evaluate_state_to_vector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import GeneralCircuitQuantumState


def assert_retained_state_view(precision: Literal["f32", "f64"]) -> None:
    """Keep only a derived buffer export while independent results change."""
    dtype, power, limit = (
        (np.complex64, 17, 1e-5) if precision == "f32" else (np.complex128, 40, 1e-12)
    )
    scale = 1 + 2.0**-power
    circuit = QuantumCircuit(1)
    circuit.add_UnitaryMatrix_gate([0], [[1j * scale, 0], [0, 1]])
    source = GeneralCircuitQuantumState(1, circuit)
    sim = Simulator("cpu", precision)
    raw = sim.run(convert_circuit(circuit))
    direct = raw.to_numpy_view()
    second = raw.to_numpy_view()
    independent = raw.to_numpy()
    assert not direct.flags.writeable and not second.flags.writeable
    assert np.shares_memory(direct, second), "read-only copies are not zero-copy host views"
    assert independent.flags.writeable and not np.shares_memory(direct, independent)
    np.testing.assert_array_equal(direct, np.array([1j * scale, 0], dtype=dtype))

    reverse = direct[::-1]
    assert np.shares_memory(reverse, direct)
    expected_old_bytes = np.array([0, 1j * scale], dtype=dtype).tobytes()
    with memoryview(reverse) as export:
        assert export.readonly
        del direct, second, reverse, raw

        next_generation = sim.run(convert_circuit(QuantumCircuit(1)))
        np.testing.assert_array_equal(
            next_generation.to_numpy_view(), np.array([1, 0], dtype=dtype)
        )
        independent[:] = 13j

        returned = evaluate_state_to_vector(source, device="cpu", precision=precision)
        np.testing.assert_array_equal(returned.vector, np.array([1j, 0]))
        assert 0 < np.linalg.norm(returned.vector - np.array([1j * scale, 0])) <= limit
        repeated = evaluate_state_to_vector(returned, device="cpu", precision=precision)
        np.testing.assert_array_equal(
            repeated.vector.view(np.uint64), returned.vector.view(np.uint64)
        )
        assert export.tobytes() == expected_old_bytes


if __name__ == "__main__":
    assert_retained_state_view("f32")
    assert_retained_state_view("f64")
    print("Retained host-state alias and same-native QURI re-entry: CPU f32/f64 PASS")
