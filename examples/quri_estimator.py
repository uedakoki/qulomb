"""Estimate QURI Parts operators with Qulomb."""

from typing import Any, cast

import numpy as np
from qulomb_quri import create_vector_estimator
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.core.estimator import create_parametric_estimator
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)


def main(device: str = "cpu") -> None:
    """Evaluate several expectation values on the selected backend."""
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    state = GeneralCircuitQuantumState(2, circuit)

    h2_like_operator = Operator()
    h2_like_operator.add_term(PAULI_IDENTITY, -1.052373245772859)
    h2_like_operator.add_term(pauli_label("Z0"), 0.39793742484318045)
    h2_like_operator.add_term(pauli_label("Z1"), -0.39793742484318045)
    h2_like_operator.add_term(pauli_label("Z0 Z1"), -0.01128010425623538)

    # Pass device="cuda" for the experimental CUDA f32 estimator path when available.
    estimator = create_vector_estimator(device=device, precision="f32")
    quri_state = cast(Any, state)
    estimates = {
        "<Z0>": estimator(pauli_label("Z0"), quri_state),
        "<Z1>": estimator(pauli_label("Z1"), quri_state),
        "<Z0 Z1>": estimator(pauli_label("Z0 Z1"), quri_state),
        "H2-like operator": estimator(h2_like_operator, quri_state),
    }

    print("QURI estimator on Bell state: H(0), CNOT(0, 1)")
    for label, estimate in estimates.items():
        print(f"{label}: value={estimate.value.real:+.6f}{estimate.value.imag:+.6f}j")

    concrete_qsv = QuantumStateVector(
        2,
        vector=np.array([1, 0, 0, 0], dtype=np.complex128),
        circuit=circuit,
    )
    qsv_estimate = estimator(pauli_label("Z0 Z1"), cast(Any, concrete_qsv))
    print(f"QSV <Z0 Z1>: value={qsv_estimate.value.real:+.6f}")

    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    initial_vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    parametric_state = ParametricQuantumStateVector(1, parametric_circuit, vector=initial_vector)
    parametric_source = parametric_state.vector.copy()
    parametric_base = create_vector_estimator(device="cpu", precision="f64")
    parametric_estimator = create_parametric_estimator(parametric_base)

    for params in ([0.0], [np.pi]):
        helper_estimate = parametric_estimator(pauli_label("Z0"), parametric_state, params)
        explicit_estimate = parametric_base(
            pauli_label("Z0"), parametric_state.bind_parameters(params)
        )
        if not np.allclose(helper_estimate.value, explicit_estimate.value):
            raise RuntimeError("parametric helper and explicit binding disagree")
        print(f"Parametric QSV {params}: value={helper_estimate.value.real:+.6f}")

    np.testing.assert_array_equal(parametric_state.vector, parametric_source)


if __name__ == "__main__":
    main()
