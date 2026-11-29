"""Compute exact QURI CQS and QSV overlaps on a selected Qulomb backend."""

import numpy as np
from qulomb_quri import (
    create_vector_overlap_estimator,
    create_vector_overlap_weighted_sum_estimator,
)
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator import create_parametric_overlap_weighted_sum_estimator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
    QuantumStateVector,
)


def main(device: str = "cpu", precision: str = "f32") -> tuple[float, complex, complex]:
    """Run exact, weighted, and parametric overlap examples.

    Pass ``device="cuda", precision="f32"`` to use the experimental CUDA overlap path.
    """
    h_circuit = QuantumCircuit(1)
    h_circuit.add_H_gate(0)
    plus = GeneralCircuitQuantumState(1, h_circuit)
    zero = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    exact = create_vector_overlap_estimator(device=device, precision=precision)
    exact_value = exact(zero, plus).value

    initial_vector = np.array([np.sqrt(0.6), 1j * np.sqrt(0.4)], dtype=np.complex128)
    vector_circuit = QuantumCircuit(1)
    vector_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(1, vector=initial_vector, circuit=vector_circuit)
    vector_overlap = exact(zero, vector_state).value

    weighted = create_vector_overlap_weighted_sum_estimator(device=device, precision=precision)
    weighted_value = weighted(
        [zero, plus, vector_state],
        [zero, zero, zero],
        [1 + 2j, 3, -0.5j],
    ).value

    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    parametric_state = ParametricCircuitQuantumState(1, parametric_circuit)
    parametric_weighted = create_parametric_overlap_weighted_sum_estimator(weighted)
    parametric_value = parametric_weighted(
        (parametric_state, [[0.0], [np.pi]]),
        (parametric_state, [[np.pi], [np.pi]]),
        [1 + 1j, -2j],
    ).value

    np.testing.assert_allclose(exact_value, 0.5, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(vector_overlap, 0.4, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(weighted_value, 2.5 + 1.8j, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(parametric_value, -2j, atol=1e-5, rtol=1e-5)
    print(f"overlap: {exact_value}")
    print(f"complex-initial-vector overlap: {vector_overlap}")
    print(f"weighted overlap: {weighted_value}")
    print(f"parametric weighted overlap: {parametric_value}")
    return exact_value, weighted_value, parametric_value


if __name__ == "__main__":
    main()
