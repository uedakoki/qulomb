"""Independent oracle for the two strict grouped estimator result paths."""

from enum import Enum
from math import cos, prod, sin

import numpy as np
import pytest
from qulomb import Simulator
from qulomb_quri import UnsupportedOperatorError
from qulomb_quri import _estimator_execution as execution
from qulomb_quri.estimator import estimate_with_internal_acceleration
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, SinglePauli, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState

ANGLES = ((0.37, 0.52), (-0.61, 0.23), (0.73, -0.39))
TERMS = ("Z2 Y0", "", "Y2 X0", "Y2 Z1", "Z2 Y0 Z1")
WEIGHTS = (2 + 3j, 0.5 - 0.25j, -1 + 2j, 2 - 1j, 3 + 0.75j)
CAPABILITIES = ("same_state_pauli_grouped_readback", "hamiltonian_grouped_readback")


def _state():
    circuit = QuantumCircuit(len(ANGLES))
    for q, (a, b) in enumerate(ANGLES):
        circuit.add_RY_gate(q, a)
        circuit.add_RZ_gate(q, b)
    return GeneralCircuitQuantumState(len(ANGLES), circuit)


def _component(axis, q):
    a, b = ANGLES[q]
    return {"X": sin(a) * cos(b), "Y": sin(a) * sin(b), "Z": cos(a)}[axis]


def _term_score(term):
    return prod(_component(p[0], int(p[1:])) for p in term.split())


def _probabilities(axes):
    # An independent product of the single-site Born distributions. The
    # basis integer uses q0 as its lowest bit.
    return [
        prod(
            (1 + (1 if ((basis >> q) & 1) == 0 else -1) * _component(axis, q)) / 2
            for q, axis in enumerate(axes)
        )
        for basis in range(1 << len(axes))
    ]


@pytest.mark.parametrize("capability", CAPABILITIES)
@pytest.mark.parametrize(("precision", "itemsize", "tol"), [("f32", 4, 1e-5), ("f64", 8, 1e-12)])
def test_strict_grouped_reconstruction_preserves_original_slots_and_batches(
    capability, precision, itemsize, tol, monkeypatch
):
    state = _state()
    labels = [pauli_label(t) if t else PAULI_IDENTITY for t in TERMS]
    operator = Operator(dict(zip(labels, WEIGHTS, strict=True)))
    original = Simulator._probabilities
    observed = []

    def record(simulator, circuit):
        probabilities, seconds = original(simulator, circuit)
        observed.append(probabilities)
        return probabilities, seconds

    monkeypatch.setattr(Simulator, "_probabilities", record)
    estimate = estimate_with_internal_acceleration(
        operator, state, device="cpu", capability=capability, precision=precision
    )
    term_scores = tuple(map(_term_score, TERMS))
    assert estimate.term_expectations == pytest.approx(term_scores, abs=tol, rel=0)
    assert estimate.value == pytest.approx(
        sum(w * v for w, v in zip(WEIGHTS, term_scores, strict=True)),
        abs=tol * sum(map(abs, WEIGHTS)),
        rel=0,
    )
    assert estimate.term_expectations[1] == 1
    # Each mixed group is compatible internally and conflicts on q2 with
    # every member of the other group, so order is unnecessary to compare.
    expected = [_probabilities("XZY"), _probabilities("YZZ")]
    assert len(observed) == 2 and all(p.dtype.itemsize == itemsize for p in observed)
    assert any(
        all(np.allclose(a, e, rtol=0, atol=tol) for a, e in zip(observed, order, strict=True))
        for order in (expected, expected[::-1])
    )
    assert estimate.metrics["measurement_group_count"] == 2
    assert estimate.metrics["probability_readback_count"] == 2
    assert estimate.metrics["probability_vector_size_bytes"] == 8 * itemsize
    assert estimate.metrics["transferred_probability_bytes"] == 16 * itemsize


def test_grouped_omitted_label_is_a_typed_failure_without_extra_readback(monkeypatch):
    original = execution.bitwise_commuting_pauli_measurement

    def omit(terms):
        # Deliberately incomplete trusted grouping response, not a claim that
        # the unmodified upstream can produce this partition.
        return [group for group in original(terms) if pauli_label("Y2 X0") not in group.pauli_set]

    monkeypatch.setattr(execution, "bitwise_commuting_pauli_measurement", omit)
    original_probs = Simulator._probabilities
    calls = []

    def count(simulator, circuit):
        calls.append(circuit)
        return original_probs(simulator, circuit)

    monkeypatch.setattr(Simulator, "_probabilities", count)
    operator = Operator({pauli_label("Y2 X0"): 1.0, pauli_label("Z2 Y0"): 1.0})
    with pytest.raises(UnsupportedOperatorError, match="did not cover a Pauli term"):
        estimate_with_internal_acceleration(
            operator, _state(), device="cpu", capability=CAPABILITIES[0], precision="f64"
        )
    assert len(calls) == 1


def test_grouped_identity_is_explicitly_one_without_estimating_raw_mass(monkeypatch):
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    def never(*args, **kwargs):
        pytest.fail("identity-only grouped estimation must not construct a simulator")

    monkeypatch.setattr(execution, "Simulator", never)
    result = estimate_with_internal_acceleration(
        PAULI_IDENTITY, state, device="cpu", capability=CAPABILITIES[0], precision="f32"
    )
    assert (result.value, result.term_expectations) == (1, (1,))
    assert result.metrics["probability_readback_count"] == 0
    assert result.metrics["transferred_probability_bytes"] == 0


def test_grouped_restores_both_canonical_label_occurrences():
    explicit_identity = Enum("ExplicitIdentity", {"I": 0})

    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    state = GeneralCircuitQuantumState(2, circuit)
    basic = ((0, SinglePauli.Y),)
    alias = (*basic, (1, explicit_identity.I))
    result = estimate_with_internal_acceleration(
        {alias: 2 + 3j, basic: -1 + 0.5j},
        state,
        device="cpu",
        capability=CAPABILITIES[0],
        precision="f64",
    )
    assert result.metrics["probability_readback_count"] == 1
    assert result.term_expectations == pytest.approx((1, 1), abs=1e-12)
    assert result.value == pytest.approx(1 + 3.5j, abs=1e-12)


def test_grouped_tensor_uses_entangled_correlations_not_products_of_marginals():
    # (|00> + i|11>)/sqrt(2): either Y-X ordering exchanges the two
    # components with their relative phase intact, and ZZ acts as +1.
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_S_gate(1)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator(
        {
            pauli_label("X0 Y1"): 1 + 2j,
            pauli_label("X0"): 3,
            pauli_label("Z0 Z1"): -0.5j,
            pauli_label("Y0 X1"): -2,
        }
    )
    result = estimate_with_internal_acceleration(
        operator, state, device="cpu", capability=CAPABILITIES[0], precision="f64"
    )
    assert result.term_expectations == pytest.approx((1, 0, 1, 1), abs=1e-12)
    assert result.value == pytest.approx(-1 + 1.5j, abs=1e-12)
