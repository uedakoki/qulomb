"""Shared QURI measurement-noise cases."""

import pytest
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, MeasurementNoise, NoiseModel, ResetNoise


@pytest.fixture(
    params=[
        pytest.param(("flip", (0,), 1), id="empty-flip-0"),
        pytest.param(("flip", (1,), 2), id="empty-flip-1"),
        pytest.param(("flip", (), 3), id="empty-flip-all"),
        pytest.param(("reset", None, 3), id="cnot-no-noise"),
        pytest.param(("reset", (0,), 2), id="cnot-reset-0"),
        pytest.param(("reset", (1,), 1), id="cnot-reset-1"),
        pytest.param(("reset", (), 0), id="cnot-reset-all"),
    ]
)
def measurement_noise_case(request: pytest.FixtureRequest):
    channel, selector, expected_basis = request.param
    circuit = QuantumCircuit(2)
    if channel == "reset":
        # Before CNOT, resetting q0 or q1 would yield 0 or 3 instead of 2 or 1.
        circuit.add_X_gate(0)
        circuit.add_CNOT_gate(0, 1)
    if selector is None:
        return circuit, NoiseModel(), (), expected_basis
    noise = ResetNoise(1.0, 0.0) if channel == "reset" else BitFlipNoise(1.0)
    model = NoiseModel([MeasurementNoise([noise], qubit_indices=selector)])
    return circuit, model, selector or (0, 1), expected_basis
