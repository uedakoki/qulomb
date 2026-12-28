"""Exact dyadic dense test: noncanonical targets, independent block oracle."""

import numpy as np
from qulomb import CircuitBuilder, Simulator
from qulomb_quri import evaluate_state_to_vector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import QuantumStateVector

# q2 is a spectator. Build reference by enumerating block columns by their
# labeled bits (nonzero independent complex inputs) instead of kernel indexing.
targets = (4, 1, 3, 0)
phase = (1, 1j, -1, -1j)


def _entry(row: int, column: int) -> complex:
    parity = (-1) ** ((row & column).bit_count())
    return parity * phase[(row + row // 4) % 4] * phase[(2 * column + column // 2) % 4] / 4


coefficients = np.array([[_entry(r, c) for c in range(16)] for r in range(16)])
np.testing.assert_array_equal(coefficients.conj().T @ coefficients, np.eye(16))

initial = np.zeros(32, dtype=np.complex128)
initial[[0, 4, 17, 21]] = (0.5, 0.5j, -0.5, -0.5j)
expected = np.zeros_like(initial)
placement = [tuple(int(bit) for bit in f"{i:04b}"[::-1]) for i in range(16)]
for spectator in (0, 4):
    global_rows = [
        spectator + sum(b * 2**q for b, q in zip(bits, targets, strict=True)) for bits in placement
    ]
    for local, global_row in enumerate(global_rows):
        expected[global_row] = sum(_entry(local, j) * initial[global_rows[j]] for j in range(16))

checks = 0
for dtype in (np.complex64, np.complex128):
    payload = np.asarray(coefficients, dtype=dtype).copy()
    circuit = CircuitBuilder(5).unitary_matrix(targets, payload).build()
    payload[:, :] = 0  # native owns and snapshots after append.
    for precision in ("f32", "f64"):
        simulator = Simulator(device="cpu", precision=precision)
        vector = initial.astype(np.complex64 if precision == "f32" else np.complex128)
        np.testing.assert_array_equal(
            simulator.run(circuit, initial_state=vector).to_numpy(), expected
        )
        np.testing.assert_array_equal(
            simulator._run_unfused(circuit, initial_state=vector).to_numpy(), expected
        )
        checks += 2
source = QuantumCircuit(5)
source.add_UnitaryMatrix_gate(targets, coefficients)
state = QuantumStateVector(5, vector=initial, circuit=source)
for precision in ("f32", "f64"):
    np.testing.assert_array_equal(
        evaluate_state_to_vector(state, device="cpu", precision=precision).vector, expected
    )
    checks += 1
print("dense exact CPU / QURI:", checks, "checks, nonzero amplitudes", np.count_nonzero(expected))
