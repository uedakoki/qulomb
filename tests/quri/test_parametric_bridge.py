from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from qulomb import Circuit, Simulator, StateVector, UnsupportedDeviceError
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    convert_parametric_circuit,
)
from qulomb_quri._types import ParametricCircuitLike
from qulomb_quri.parametric import run_parametric


def _four_family_circuit():
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    circuit = LinearMappedParametricQuantumCircuit(3)
    first = circuit.add_parameter("first")
    second = circuit.add_parameter("second")
    circuit.add_H_gate(1)
    circuit.add_ParametricRX_gate(2, first)
    circuit.add_ParametricRY_gate(0, second)
    circuit.add_ParametricRZ_gate(1, first)
    circuit.add_ParametricPauliRotation_gate((2, 0), (1, 3), second)
    return circuit


def test_parametric_execution_preserves_quri_order_duplicate_slots_and_families() -> None:
    circuit = _four_family_circuit()
    values = (0.41, -0.23)

    actual = run_parametric(circuit, values).to_numpy()
    expected = Simulator(device="cpu").run(convert_parametric_circuit(circuit, values)).to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    swapped = run_parametric(circuit, values[::-1]).to_numpy()
    assert not np.allclose(actual, swapped, atol=1e-6, rtol=1e-6)


def test_parametric_execution_preserves_static_identity_order_and_zero_empty() -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    circuit = LinearMappedParametricQuantumCircuit(1)
    parameter = circuit.add_parameter("theta")
    circuit.add_X_gate(0)
    circuit.add_Identity_gate(0)
    circuit.add_ParametricRX_gate(0, parameter)
    circuit.add_Identity_gate(0)
    values = (0.37,)
    actual = run_parametric(circuit, values).to_numpy()
    expected = Simulator(device="cpu").run(convert_parametric_circuit(circuit, values)).to_numpy()
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)

    empty = LinearMappedParametricQuantumCircuit(1)
    empty.add_Identity_gate(0)
    result = run_parametric(empty, ()).to_numpy()
    np.testing.assert_allclose(result, np.array([1, 0], dtype=np.complex64))


@pytest.mark.parametrize("values", [(), (0.1,), (0.1, 0.2, 0.3), (0.1, float("nan"))])
def test_parametric_execution_rejects_wrong_or_nonfinite_vectors(
    values: tuple[float, ...],
) -> None:
    with pytest.raises(CircuitConversionError):
        run_parametric(_four_family_circuit(), values)


def test_parametric_execution_reports_unsupported_gate_before_binding() -> None:
    gate = type("UnsupportedParametricGate", (), {"name": "ParametricU1"})()
    circuit = type(
        "UnsupportedCircuit",
        (),
        {
            "gates": (gate,),
            "parameter_count": 1,
            "bind_parameters": lambda self, values: (_ for _ in ()).throw(
                AssertionError("binding must not run")
            ),
        },
    )()

    with pytest.raises(UnsupportedGateError, match=r"^unsupported QURI parametric gate"):
        run_parametric(circuit, [float("nan")])


def test_parametric_execution_binds_converts_and_runs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qulomb_quri.parametric as parametric
    from quri_parts.circuit import QuantumCircuit

    bound = QuantumCircuit(1)
    bound.add_X_gate(0)
    gate = type("ParametricRXGate", (), {"name": "ParametricRX"})()
    binding_calls: list[tuple[float, ...]] = []

    def bind(self: object, values: tuple[float, ...]) -> QuantumCircuit:
        del self
        binding_calls.append(values)
        return bound

    source = type(
        "TrackingParametricCircuit",
        (),
        {"gates": (gate,), "parameter_count": 2, "bind_parameters": bind},
    )()
    conversion_calls: list[object] = []
    run_calls: list[Circuit] = []
    original_convert = convert_parametric_circuit
    original_run = Simulator.run

    def convert_once(
        quri_circuit: ParametricCircuitLike,
        parameter_values: Sequence[float],
    ) -> Circuit:
        conversion_calls.append(quri_circuit)
        return original_convert(quri_circuit, parameter_values)

    def run_once(self: Simulator, circuit: Circuit) -> StateVector:
        run_calls.append(circuit)
        return original_run(self, circuit)

    monkeypatch.setattr(parametric, "convert_parametric_circuit", convert_once)
    monkeypatch.setattr(Simulator, "run", run_once)

    result = run_parametric(source, [0.2, -0.7])

    assert isinstance(result, StateVector)
    assert binding_calls == [(0.2, -0.7)]
    assert conversion_calls == [source]
    assert len(run_calls) == 1
    np.testing.assert_array_equal(result.to_numpy(), [0, 1])


def test_parametric_execution_forwards_device_and_precision_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qulomb_quri.parametric as parametric

    expected = UnsupportedDeviceError(
        "unsupported device: cuda",
        error_code="unsupported_capability",
        category="unsupported",
    )
    constructor_calls: list[tuple[str, str]] = []

    class RejectingSimulator:
        def __init__(self, device: str, precision: str) -> None:
            constructor_calls.append((device, precision))
            raise expected

    monkeypatch.setattr(parametric, "Simulator", RejectingSimulator)

    with pytest.raises(UnsupportedDeviceError) as excinfo:
        run_parametric(_four_family_circuit(), (0.41, -0.23), device="cuda", precision="f64")

    assert excinfo.value is expected
    assert constructor_calls == [("cuda", "f64")]


def test_parametric_execution_is_not_part_of_the_public_adapter_api() -> None:
    import qulomb_quri
    import qulomb_quri.parametric as parametric

    assert not hasattr(qulomb_quri, "run_parametric")
    assert not hasattr(parametric, "run_native_parametric")
    assert not hasattr(parametric, "build_native_parametric_circuit")
    assert not hasattr(parametric, "run_native_parametric_plan")


@pytest.mark.parametrize("linear", [False, True])
def test_compiled_parametric_reuses_structure_across_valid_and_invalid_points(
    monkeypatch: pytest.MonkeyPatch, linear: bool
) -> None:
    import qulomb_quri.convert as conversion
    from qulomb_quri import compile_parametric_circuit, convert_circuit
    from quri_parts.circuit import CONST, ParametricQuantumCircuit, ParametricQuantumCircuitProtocol
    from quri_parts.core.state import ParametricCircuitQuantumState

    if linear:
        circuit = _four_family_circuit()
        first, second = circuit.param_mapping.in_params
        circuit.add_ParametricRY_gate(1, {first: 2, second: -0.3, CONST: 0.31})
    else:
        circuit = ParametricQuantumCircuit(3)
        circuit.add_ParametricRY_gate(1)
        circuit.add_Identity_gate(2)
        circuit.add_H_gate(0)
        circuit.add_ParametricPauliRotation_gate((1, 0), (1, 2))
    circuit.add_CNOT_gate(0, 2)
    simulator = Simulator(device="cpu", precision="f64")
    points = ((0.42, -0.23), (-1.12, 0.9))
    expected = [simulator.run(convert_parametric_circuit(circuit, p)).to_numpy() for p in points]
    compiled = compile_parametric_circuit(circuit)
    assert isinstance(compiled, ParametricQuantumCircuitProtocol)
    state = ParametricCircuitQuantumState(3, compiled)
    circuit.add_X_gate(2)

    def reject_conversion(*args: object, **kwargs: object) -> None:
        pytest.fail("compiled parametric circuit was converted again")

    monkeypatch.setattr(conversion, "_convert_circuit", reject_conversion)
    snapshots = []
    for point, reference in zip(points, expected, strict=True):
        for bad in ((), (1,), (1, 2, 3), (np.nan, 0), (0, np.inf), (True, 0)):
            with pytest.raises(CircuitConversionError):
                compiled.bind(bad)
        bound = state.bind_parameters(point)
        for snapshot in (
            convert_parametric_circuit(compiled, point),
            convert_circuit(bound.circuit),
        ):
            snapshots.append((snapshot, reference))
            np.testing.assert_allclose(simulator.run(snapshot).to_numpy(), reference, atol=1e-12)

    # Replay after later successes and failures to catch aliased native storage.
    with pytest.raises(CircuitConversionError):
        compiled.bind([np.nan, 0])
    for snapshot, reference in snapshots:
        np.testing.assert_allclose(simulator.run(snapshot).to_numpy(), reference, atol=1e-12)


def test_compiled_parametric_rejects_overflow_in_affine_map() -> None:
    from qulomb_quri import compile_parametric_circuit
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    circuit = LinearMappedParametricQuantumCircuit(1)
    parameter = circuit.add_parameter("angle")
    circuit.add_ParametricRX_gate(0, {parameter: 2.0})
    compiled = compile_parametric_circuit(circuit)
    with pytest.raises(CircuitConversionError):
        compiled.bind([1e308])
    np.testing.assert_allclose(Simulator(device="cpu").run(compiled.bind([0])).to_numpy(), [1, 0])
