"""Raw identity and mixed expectations on small state vectors."""

import os

import numpy as np
import pytest
from qulomb import (
    DeviceUnavailableError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb._prepared_state import _PreparedState
from qulomb_quri import OperatorConversionError, convert_circuit, create_vector_estimator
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


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        (Operator({PAULI_IDENTITY: 64}), 64 + 2**-36),
        (Operator({PAULI_IDENTITY: 64, pauli_label("Y0"): 1}), 64 + 2**-20 + 2**-36),
    ],
)
def test_f64_raw_identity_inside_norm_tolerance(operator, expected):
    # 64 amplifies the accepted norm defect above the absolute tolerance.
    state = QuantumStateVector(1, vector=np.array([1, 1j * 2**-21], dtype=np.complex128))
    with create_vector_estimator(device="cpu", precision="f64") as estimator:
        assert estimator(operator, state).value == pytest.approx(expected, abs=1e-12, rel=0)


@pytest.mark.parametrize(("precision", "atol"), [("f32", 5e-7), ("f64", 1e-12)])
@pytest.mark.parametrize("reverse", [False, True])
def test_mixed_pauli_coefficients_follow_terms(precision, atol, reverse):
    # The Y and Z expectations are 24/25 and -7/25 respectively.
    state = QuantumStateVector(1, vector=np.array([3, 4j]) / 5)
    terms = [(pauli_label("Y0"), 2 + 3j), (pauli_label("Z0"), -1 + 2j)]
    operator = Operator(dict(reversed(terms) if reverse else terms))
    with create_vector_estimator(device="cpu", precision=precision) as estimator:
        assert estimator(operator, state).value == pytest.approx((55 + 58j) / 25, abs=atol, rel=0)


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


@pytest.mark.parametrize(
    ("device", "precision", "exponent"),
    [
        ("cpu", "f32", 9),
        ("cpu", "f64", 21),
        pytest.param("metal", "f32", 9, marks=pytest.mark.requires_metal),
        pytest.param(
            "cuda",
            "f32",
            9,
            marks=pytest.mark.skipif(
                os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
                reason="requires the CUDA host-evidence gate",
            ),
        ),
    ],
)
@pytest.mark.parametrize("phase_sign", [-1, 1])
def test_produced_state_mass_phase_and_weighted_estimate(device, precision, exponent, phase_sign):
    epsilon = phase_sign * 2.0**-exponent
    delta = epsilon**2
    vector = np.array(
        [0.5, 0.5j, 0.5, 1j * epsilon, 0.5, 0, 0, 0],
        dtype=np.complex64 if precision == "f32" else np.complex128,
    )
    circuit = QuantumCircuit(3)
    circuit.add_CNOT_gate(0, 2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    options = {"device": device, "precision": precision}
    # The actual end-state support is 1:+1/2, 3:+1/2, 4:+i/2, 5:+1/2, 6:+iε.
    # The (1,4) and (3,6) pairs contribute with opposite signs to X0 Y2 and Y0 X2.
    expected = (1 + delta, 0.5 + epsilon, -0.5 - epsilon, -0.5 + delta)
    prepared = Simulator(**options)._prepare_state(convert_circuit(circuit), vector)
    try:
        batches = ((), (("X", 0), ("Y", 2)), (("Y", 0), ("X", 2)), (("Z", 0),))
        assert prepared._general_pauli_expectations(batches)[0] == expected
        if device == "cuda":
            # CUDA supports the Pauli batch, not ordered marginal readback.
            before = prepared._accounting()
            with pytest.raises(UnsupportedCapabilityError) as err:
                prepared._marginal_probabilities((2, 0))
            assert (err.value.error_code, err.value.category) == (
                "unsupported_capability",
                "unsupported",
            )
            assert prepared._accounting() == before
        else:
            assert prepared._marginal_probabilities((2, 0))[0] == (0, 0.25 + delta, 0.5, 0.25)
            assert prepared._marginal_probabilities((0, 2))[0] == (0, 0.5, 0.25 + delta, 0.25)
    finally:
        prepared.close()

    rows = [
        (PAULI_IDENTITY, 64),
        (pauli_label("X0 Y2"), 2 + 3j),
        (pauli_label("Y0 X2"), -1 + 2j),
        (pauli_label("Z0"), 3 - 4j),
    ]
    value = (
        64 * expected[0] + (2 + 3j) * expected[1] + (-1 + 2j) * expected[2] + (3 - 4j) * expected[3]
    )
    with create_vector_estimator(**options) as estimator:
        assert estimator(Operator({PAULI_IDENTITY: 64}), state).value == 64 * (1 + delta)
        for terms in (rows, list(reversed(rows))):
            result = estimator(Operator(dict(terms)), state)
            assert result.value == value
            assert result.error == 0
    np.testing.assert_array_equal(state.vector, vector)


@pytest.mark.parametrize(("precision", "k"), [("f32", 10), ("f64", 22)])
def test_sparse_operator_keeps_identity_in_the_native_middle_slot(precision, k, monkeypatch):
    # X0 maps the vector to (i*e, 1, 2*e, 0). Y0 Z1 acts on the low pair,
    # X0 X1 exchanges indices 1 and 2, Z1 changes the sign of high-pair mass.
    e = 2.0**-k
    circuit = QuantumCircuit(2)
    circuit.add_X_gate(0)
    state = QuantumStateVector(2, vector=np.array([1, 1j * e, 0, 2 * e]), circuit=circuit)
    operator = Operator(
        {
            pauli_label("Z1 Y0"): -2 + 1j,
            PAULI_IDENTITY: 3 + 4j,
            pauli_label("X1 X0"): -1 + 2j,
            pauli_label("Z1"): 2 - 3j,
        }
    )
    seen = []
    original = _PreparedState._general_pauli_expectations

    def observe(handle, terms):
        result = original(handle, terms)
        seen.append((terms, result[0]))
        return result

    monkeypatch.setattr(_PreparedState, "_general_pauli_expectations", observe)
    with create_vector_estimator(device="cpu", precision=precision) as estimator:
        estimate = estimator(operator, state)

    scores = (-2 * e, 1 + 5 * e**2, 4 * e, 1 - 3 * e**2)
    assert seen == [(((("Y", 0), ("Z", 1)), (), (("X", 0), ("X", 1)), (("Z", 1),)), scores)]
    assert estimate.value == sum(a * b for a, b in zip(operator.values(), scores, strict=True))
    assert estimate.error == 0.0


def test_sparse_operator_range_error_precedes_backend_initialization():
    state = QuantumStateVector(2)
    operator = Operator({pauli_label("Y0"): 1, PAULI_IDENTITY: 2, pauli_label("Z2"): 3})
    with (
        create_vector_estimator(device="not-a-device") as estimator,
        pytest.raises(OperatorConversionError, match=r"index 2.*\[0, 2\).*Z2") as raised,
    ):
        estimator(operator, state)
    assert (raised.value.error_code, raised.value.category) == ("invalid_input", "invalid")
