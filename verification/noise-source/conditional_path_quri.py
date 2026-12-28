"""Cross-check the finite conditional branch fixture through public QURI."""

from hashlib import sha256
from importlib.metadata import version
from math import sqrt
from pathlib import Path

import numpy as np
from qulomb import _native
from qulomb_quri import (
    create_density_matrix_estimator,
    create_density_matrix_ideal_state_sampler,
    create_stochastic_vector_state_sampler,
)
from qulomb_quri._density_noise import _materialize_noise_plan, _plan_noise_model
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import KrausNoise, NoiseModel
from quri_parts.core.operator import PAULI_IDENTITY, pauli_label
from quri_parts.core.state import QuantumStateVector


def _require(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def _check() -> None:
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(2)
    circuit.add_CNOT_gate(2, 0)
    circuit.add_Identity_gate(2)

    # The middle zero term must remain in the operator list, not get selected.
    terms = [[[1, 0], [0, 0.5]], [[0, 0], [0, 0]], [[0, sqrt(0.75)], [0, 0]]]
    noise = KrausNoise(terms, qubit_indices=[2], target_gates=["Identity"])
    model = NoiseModel([noise])
    v = np.array([0.5, 0, 0.5j, 0, 0, 0.5j, 0, 0.5])
    original = v.copy()
    state = QuantumStateVector(3, vector=v, circuit=circuit)
    # From K0/CNOT/K0, K0/CNOT/K2, and K2/CNOT/K0 only. Unit
    # fractions are 1/64; phase coherence survives in just the first leaf.
    expected = {0: 19, 1: 12, 2: 19, 3: 12, 4: 1, 6: 1}
    for precision, tolerance in (("f32", 2e-6), ("f64", 1e-13)):
        plan = _plan_noise_model(model, circuit, qubit_count=3, precision=precision)
        actions, _ = _materialize_noise_plan(plan)
        _require(
            tuple((b, t) for b, t, _ in actions) == ((0, (2,)), (1, (2,))),
            "both omitted Identity placements must straddle the one actual CNOT",
        )
        for _, _, operators in actions:
            np.testing.assert_array_equal(operators, terms)
        ideal = create_density_matrix_ideal_state_sampler(model, device="cpu", precision=precision)
        result = ideal(state, 64)
        _require(result.keys() == expected.keys(), "public ideal terminal support")
        for k, n in expected.items():
            _require(abs(result[k] - n) <= tolerance, "public ideal terminal weight")
        estimate = create_density_matrix_estimator(model, device="cpu", precision=precision)
        for operator, value in ((PAULI_IDENTITY, 1), (pauli_label("Z1 Y2"), 0.25)):
            measured = estimate(operator, state)
            _require(abs(measured.value - value) <= tolerance and measured.error == 0, "Pauli")
        stochastic = create_stochastic_vector_state_sampler(
            model, device="cpu", precision=precision, seed=812
        )
        integer = stochastic(state, 64)
        _require(sum(integer.values()) == 64, "public integer shot mass")
        _require(integer.keys() <= expected.keys(), "public integer support only")
        np.testing.assert_array_equal(state.vector, original)
        np.testing.assert_array_equal(v, original)
        print(
            f"{precision} QURI diagonal keys and weights, raw trace and Z1 Y2, integer support PASS"
        )


if __name__ == "__main__":
    _require(
        all(
            version(pkg) == "0.30.0"
            for pkg in ("quri-parts-core", "quri-parts-circuit", "quri-parts-rust")
        ),
        "requires QURI 0.30.0",
    )
    p = Path(_native.__file__).resolve()
    print(f"CPU extension {p.name} sha256={sha256(p.read_bytes()).hexdigest()}")
    _check()
