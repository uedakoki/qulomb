"""A positive QURI boundary witness with independently labeled amplitudes."""

import os

import numpy as np
import pytest
from qulomb_quri import evaluate_state_to_vector
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import QuantumStateVector


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
                reason="requires the physical CUDA test gate",
            ),
        ),
        pytest.param("metal", marks=pytest.mark.requires_metal),
    ],
)
def test_quri_permutations_preserve_complex_amplitudes(device: str) -> None:
    """Controls, distinct targets and both components survive public conversion."""
    n = 5
    initial = np.zeros(2**n, dtype=np.complex128)
    source = [0, 1, 4, 17]
    values = [0.5, 0.5j, -0.5, -0.5j]
    initial[source] = values
    circuit = QuantumCircuit(n)
    circuit.add_CNOT_gate(0, 4)
    circuit.add_SWAP_gate(4, 2)
    circuit.add_TOFFOLI_gate(0, 2, 4)
    # Track labeled basis indices in order: CNOT sends 1/17 to 17/1,
    # SWAP sends 17/4 to 5/16, only 5 then has both Toffoli controls.
    target = [0, 21, 16, 1]
    expected = np.zeros_like(initial)
    expected[target] = values

    state = QuantumStateVector(n, vector=initial, circuit=circuit)
    got = evaluate_state_to_vector(state, device=device)
    np.testing.assert_array_equal(got.vector, expected)
    assert not tuple(got.circuit.gates)
    np.testing.assert_array_equal(state.vector, initial)
