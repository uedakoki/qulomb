"""Observe multi-controlled gates through explicit-device public QURI routes."""

import argparse

import numpy as np
from numpy.typing import NDArray
from qulomb import CircuitBuilder, Simulator
from qulomb_quri import (
    convert_circuit,
    create_density_matrix_ideal_state_sampler,
    create_stochastic_vector_sampler,
    create_vector_ideal_state_sampler,
)
from quri_parts.circuit import QuantumCircuit, QuantumGate
from quri_parts.circuit.noise import NoiseModel
from quri_parts.core.state import QuantumStateVector

QUBITS = 4
TARGET = 1
CONTROLS = (3, 0, 2)
ROOT_Y = (0.5 + 0.5j) * np.array([[1, -1], [1, 1]])


def expected(
    initial: NDArray[np.complex128],
    controls: tuple[int, ...] = CONTROLS,
    matrix: NDArray[np.complex128] = ROOT_Y,
) -> NDArray[np.complex128]:
    """Compute each output row independently from its logical bit positions."""

    def component(index: int) -> np.complex128:
        bits = f"{index:0{QUBITS}b}"[::-1]
        if not all(bits[q] == "1" for q in controls):
            return initial[index]
        zero = int((bits[:TARGET] + "0" + bits[TARGET + 1 :])[::-1], 2)
        one = int((bits[:TARGET] + "1" + bits[TARGET + 1 :])[::-1], 2)
        return matrix[int(bits[TARGET])] @ initial[[zero, one]]

    return np.array([component(index) for index in range(initial.size)])


def main() -> None:
    """Run the finite witness without automatic device selection or fallback."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda", "metal"), default="cpu")
    device = parser.parse_args().device
    source = QuantumCircuit(QUBITS)
    source.add_gate(QuantumGate(name="MCSqrtY", target_indices=(TARGET,), control_indices=CONTROLS))
    circuit = convert_circuit(source)
    initial = 0.25 * np.array([1, 1, 1, 1, 1, 1j, 1, 1j, 1, -1, 1, -1, -1j, 1, -1j, -1])
    wanted = expected(initial)
    simulator = Simulator(device=device, precision="f32")
    for run in (simulator.run, simulator._run_unfused):
        actual = run(circuit, initial_state=initial.astype(np.complex64)).to_numpy()
        np.testing.assert_array_equal(actual, wanted)
    print(f"{device} f32 optimized and unfused: all {len(wanted)} amplitudes match")
    if device == "cpu":
        simulator = Simulator(device=device, precision="f64")
        for run in (simulator.run, simulator._run_unfused):
            actual = run(circuit, initial_state=initial).to_numpy()
            np.testing.assert_array_equal(actual, wanted)
        print("CPU f64 optimized and unfused: all amplitudes match")
    if np.count_nonzero(wanted != initial) != 2:
        raise ValueError("fixture did not change both amplitudes of the active pair")
    for name, wrong in (
        *(
            (
                f"missing control {control}",
                expected(initial, tuple(q for q in CONTROLS if q != control)),
            )
            for control in CONTROLS
        ),
        ("transpose", expected(initial, matrix=ROOT_Y.T)),
        ("conjugation", expected(initial, matrix=ROOT_Y.conj())),
    ):
        mismatches = np.count_nonzero(wrong != wanted)
        if not mismatches:
            raise ValueError(f"negative control escaped: {name}")
        print(f"{name}: {mismatches} differing amplitudes")

    # H on the high qubit exposes phase that raw probabilities would hide.
    source.add_H_gate(3)
    state = QuantumStateVector(QUBITS, vector=initial, circuit=source)
    weights = {0: 4, 2: 4, 4: 2, 5: 5, 6: 2, 7: 1, 9: 4, 11: 4, 12: 2, 13: 1, 14: 2, 15: 1}
    for sampler in (
        create_vector_ideal_state_sampler(device=device),
        create_density_matrix_ideal_state_sampler(NoiseModel(), device=device),
    ):
        actual = sampler(state, 32)
        if actual.keys() != weights.keys():
            raise ValueError(f"expected keys {list(weights)}, received {list(actual)}")
        np.testing.assert_allclose(
            [actual[key] for key in weights], list(weights.values()), atol=1e-5, rtol=1e-5
        )
    print(f"{device}: vector and density public ideal weights agree with the independent fixture")

    fixed = QuantumCircuit(QUBITS)
    for control in CONTROLS:
        fixed.add_X_gate(control)
    fixed.add_gate(QuantumGate(name="MCY", target_indices=(TARGET,), control_indices=CONTROLS))
    trajectory = create_stochastic_vector_sampler(NoiseModel(), device=device, seed=7)
    result = trajectory(fixed, 4)
    if result != {15: 4}:
        raise ValueError(f"expected selected branch {{15: 4}}, received {result}")
    print(f"{device}: stochastic vector terminal key matches the enabled MCY branch")

    measured = CircuitBuilder(QUBITS, 2)
    for control in CONTROLS:
        measured.x(control)
    measured._multi_controlled(CONTROLS, TARGET, [[0, -1j], [1j, 0]])
    measured.measure([TARGET], [1])
    counts = Simulator(device=device, precision="f32").run_shots(measured.build(), 4, seed=7)
    if counts != {2: 4}:
        raise ValueError(f"expected classical target bit {{2: 4}}, received {counts}")
    print(f"{device}: native shot runner commits the selected MCY target to cbit 1")


if __name__ == "__main__":
    main()
