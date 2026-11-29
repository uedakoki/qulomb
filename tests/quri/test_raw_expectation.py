"""Raw identity and mixed expectations on tiny exactly representable inputs."""

import numpy as np
import pytest
from qulomb import DeviceUnavailableError, InvalidCircuitError, Simulator
from qulomb_quri import create_vector_estimator
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, get_sparse_matrix, pauli_label
from quri_parts.core.state import QuantumStateVector


@pytest.mark.parametrize("device", ["cpu", "metal"])
@pytest.mark.parametrize("scale", [1.0, 1.000002])
def test_raw_expectations_match_promoted_oracle_and_apply_attached_circuit_once(device, scale):
    if device == "metal":
        try:
            Simulator(device=device)
        except DeviceUnavailableError as exc:
            pytest.skip(str(exc))
    vector = np.array([0.5, 0.5j, 0.5, 0.5], dtype=np.complex64) * np.float32(scale)
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=vector, circuit=circuit)
    # X0 swaps pairs exactly; applying it twice would restore the input.
    final = vector.astype(np.complex128)[[1, 0, 3, 2]]
    operators = [
        PAULI_IDENTITY,
        pauli_label("Z0"),
        Operator({PAULI_IDENTITY: -3, pauli_label("Z1"): 0.7}),
        Operator({PAULI_IDENTITY: -3, pauli_label("X0"): 0.2, pauli_label("Y0"): -0.4j}),
    ]
    with create_vector_estimator(device=device, precision="f32") as estimator:
        for operator in [*operators, PAULI_IDENTITY, pauli_label("Y0")]:
            expected = np.vdot(final, get_sparse_matrix(operator, 2) @ final)
            assert estimator(operator, state).value == pytest.approx(expected, abs=2e-7)
    np.testing.assert_array_equal(state.vector, vector)


def test_identity_keeps_f64_input_norm_validation_and_does_not_normalize():
    vector = np.array([1, 0], dtype=np.complex64) * np.float32(1.000002)
    state = QuantumStateVector(1, vector=vector)
    with (
        create_vector_estimator(device="cpu", precision="f64") as estimator,
        pytest.raises(InvalidCircuitError, match="normalized"),
    ):
        estimator(PAULI_IDENTITY, state)
    np.testing.assert_array_equal(state.vector, vector)


@pytest.mark.parametrize("value", [1.01, float("nan")])
@pytest.mark.parametrize(
    "operator", [PAULI_IDENTITY, Operator({PAULI_IDENTITY: 1, pauli_label("Z0"): 1})]
)
def test_identity_and_mixed_terms_keep_initial_state_validation(value, operator):
    state = QuantumStateVector(1, vector=np.array([value, 0], dtype=np.complex64))
    with (
        create_vector_estimator(device="cpu") as estimator,
        pytest.raises(InvalidCircuitError),
    ):
        estimator(operator, state)


def test_identity_reuses_prepared_owner_and_zero_releases_it(monkeypatch):
    import qulomb_quri.estimator as estimator_module

    events = []
    native = estimator_module.Simulator

    class CountingSimulator:
        def __init__(self, **kwargs):
            self.simulator = native(**kwargs)

        def _prepare_state(self, *args):
            events.append("prepare")
            return self.simulator._prepare_state(*args)

    monkeypatch.setattr(estimator_module, "Simulator", CountingSimulator)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex64), circuit=circuit)
    with create_vector_estimator(device="cpu") as estimator:
        assert estimator(PAULI_IDENTITY, state).value == 1
        assert estimator(pauli_label("Z0"), state).value == -1
        assert estimator(PAULI_IDENTITY, state).value == 1
        assert events == ["prepare"]
        assert estimator(Operator(), state).value == 0
        assert estimator(pauli_label("Z0"), state).value == -1
        assert events == ["prepare", "prepare"]
