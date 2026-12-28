"""Cross-check current amplitudes at mixed batch and state re-entry boundaries."""

import numpy as np
import pytest
from qulomb_quri import (
    create_concurrent_vector_estimator,
    create_vector_estimator,
    create_vector_overlap_weighted_sum_estimator,
    evaluate_state_to_vector,
    get_marginal_probability,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector


@pytest.mark.parametrize(("precision", "tol"), [("f32", 2e-6), ("f64", 1e-14)])
def test_mixed_estimation_after_batch_flush(precision, tol):
    config = {"device": "cpu", "precision": precision}
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    zero = GeneralCircuitQuantumState(2)
    flipped = GeneralCircuitQuantumState(2, circuit)
    initial = QuantumStateVector(2, vector=[0.6, 0.8j, 0, 0], circuit=circuit)
    returned = evaluate_state_to_vector(initial, **config)
    np.testing.assert_allclose(returned.vector, [0, 0, 0.6, 0.8j], atol=tol, rtol=0)
    assert not tuple(returned.circuit.gates)
    assert get_marginal_probability(returned.vector, {0: 0}) == pytest.approx(0.36, abs=tol)
    assert get_marginal_probability(2 * returned.vector, {}) == pytest.approx(4, abs=4 * tol)

    # X on q1 reverses Z1, while the relative phase fixes <Y0> = 0.96.
    op = Operator({pauli_label("Z1"): 1, pauli_label("Y0"): 2j})
    target = -1 + 1.92j
    with create_vector_estimator(**config) as base:
        values = [base(op, state).value for state in [initial, zero, returned, flipped]]
    assert values == pytest.approx([target, 1, target, -1], abs=tol)

    batch = create_concurrent_vector_estimator(**config)
    states = [zero] * 64 + [flipped, initial, zero, returned, flipped]
    assert [r.value for r in batch([op], states)] == pytest.approx(
        [1] * 64 + [-1, target, 1, target, -1], abs=tol
    )

    # A bilinear dot gives 0.0784 for the first score instead of one.
    weighted = create_vector_overlap_weighted_sum_estimator(**config)
    value = weighted([initial, returned], [returned, flipped], [2j, -3]).value
    assert value == pytest.approx(2j - 1.08, abs=tol)
