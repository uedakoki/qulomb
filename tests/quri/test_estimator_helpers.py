from __future__ import annotations

from contextlib import ExitStack
from math import cos, sin

import numpy as np
import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    Simulator,
    UnsupportedDeviceError,
)
from qulomb._native import cuda_feature_enabled
from qulomb_quri import (
    BackendContractError,
    OperatorConversionError,
    UnsupportedGateError,
    convert_circuit,
    create_concurrent_parametric_vector_estimator,
    create_density_matrix_estimator,
    create_general_density_matrix_estimator,
    create_general_vector_estimator,
    create_vector_estimator,
)
from quri_parts.circuit import CONST, LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, NoiseModel
from quri_parts.core.estimator import create_general_estimator_from_estimator
from quri_parts.core.estimator.gradient import (
    create_numerical_gradient_estimator,
    create_parameter_shift_gradient_estimator,
)
from quri_parts.core.estimator.hessian import create_parameter_shift_hessian_estimator
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

from examples.quri_estimator_helpers import main


def _require_cuda_runtime() -> None:
    if not cuda_feature_enabled():
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_standard_estimator_helpers_compose_on_cpu(precision: str) -> None:
    main(device="cpu", precision=precision)


@pytest.mark.requires_metal
def test_standard_estimator_helpers_compose_on_metal_f32() -> None:
    main(device="metal", precision="f32")


def test_standard_estimator_helpers_compose_on_cuda_f32() -> None:
    _require_cuda_runtime()
    main(device="cuda", precision="f32")


def test_general_estimator_propagates_cuda_unavailability_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = DeviceUnavailableError(
        "CUDA device is unavailable", error_code="device_unavailable", category="device"
    )
    simulator_calls: list[tuple[str, str]] = []

    class UnavailableSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            simulator_calls.append((device, precision))
            raise error

    monkeypatch.setattr(estimator_module, "Simulator", UnavailableSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda", precision="f32") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(DeviceUnavailableError) as raised:
            general_estimator(pauli_label("X0"), state)

    assert raised.value is error
    assert simulator_calls == [("cuda", "f32")]


def test_general_estimator_propagates_unsupported_gate_before_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_unsupported_gate(circuit: object) -> object:
        del circuit
        gate = type("UnsupportedGate", (), {"name": "UnknownGate"})()
        source = type("UnsupportedCircuit", (), {"qubit_count": 1, "gates": (gate,)})()
        return convert_circuit(source)

    class FailSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("unsupported gate must fail before backend construction")

    monkeypatch.setattr(estimator_module, "convert_circuit", reject_unsupported_gate)
    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(UnsupportedGateError, match="UnknownGate"):
            general_estimator(pauli_label("X0"), state)


def test_general_estimator_propagates_cuda_execution_error_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ExecutionError(
        "CUDA execution failed", error_code="backend_execution_failed", category="runtime"
    )

    class PreparedState:
        def _general_pauli_expectations(
            self, terms: tuple[tuple[tuple[str, int], ...], ...]
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            del terms
            raise error

        def close(self) -> None:
            pass

    class FailingSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")

        def _prepare_state(self, circuit: object) -> PreparedState:
            del circuit
            return PreparedState()

        def _probabilities(self, circuit: object) -> object:
            del circuit
            raise AssertionError("CUDA errors must not select probability fallback")

    monkeypatch.setattr(estimator_module, "Simulator", FailingSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    with create_vector_estimator(device="cuda", precision="f32") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        with pytest.raises(ExecutionError) as raised:
            general_estimator(pauli_label("X0"), state)

    assert raised.value is error


def test_general_estimator_preserves_wrapped_estimator_lifecycle() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    with create_vector_estimator(device="cpu", precision="f64") as estimator:
        general_estimator = create_general_estimator_from_estimator(estimator)
        assert general_estimator(pauli_label("X0"), state).value == pytest.approx(1.0)

    with pytest.raises(BackendContractError, match="estimator is closed"):
        general_estimator(pauli_label("X0"), state)


def _mixed_circuit() -> ParametricCircuitQuantumState:
    circuit = LinearMappedParametricQuantumCircuit(1)
    x, y = circuit.add_parameters("x", "y")
    circuit.add_ParametricRY_gate(0, {x: 1, y: 2, CONST: 0.125})
    circuit.add_ParametricRZ_gate(0, {x: 3, y: -1, CONST: -0.25})
    return ParametricCircuitQuantumState(1, circuit)


def _analytic_mixed(
    x: float, y: float, cx: complex, cy: complex, cz: complex
) -> tuple[complex, list[complex], list[list[complex]]]:
    # Bloch vector after RY(a), RZ(b): (sin(a) cos(b), sin(a) sin(b), cos(a)).
    a, b = x + 2 * y + 0.125, 3 * x - y - 0.25
    xy = cx * cos(b) + cy * sin(b)
    xy_prime = -cx * sin(b) + cy * cos(b)
    value = sin(a) * xy + cz * cos(a)
    da, db = cos(a) * xy - cz * sin(a), sin(a) * xy_prime
    daa, dab, dbb = -value, cos(a) * xy_prime, -sin(a) * xy
    directions = ((1, 3), (2, -1))
    return (
        value,
        [da * i + db * j for i, j in directions],
        [
            [daa * i * ki + dab * (i * kj + j * ki) + dbb * j * kj for ki, kj in directions]
            for i, j in directions
        ],
    )


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_estimator_helpers_keep_batch_order_and_mixed_derivatives(precision: str) -> None:
    state = _mixed_circuit()
    coefficients = (1 + 2j, -0.75 + 0.5j, 0.375 - 0.25j)
    operator = Operator(dict(zip(map(pauli_label, ["X0", "Y0", "Z0"]), coefficients, strict=True)))
    params = (0.37, -0.19)
    batch = [(0.18, 0.27), params, (-0.41, 0.26)]
    value, d1, d2 = _analytic_mixed(*params, *coefficients)
    delta = 0.125
    numerical = []
    for j in range(len(params)):
        plus, minus = list(params), list(params)
        plus[j] += delta / 2
        minus[j] -= delta / 2
        vplus = _analytic_mixed(*plus, *coefficients)[0]
        vminus = _analytic_mixed(*minus, *coefficients)[0]
        numerical.append((vplus - vminus) / delta)

    # Existing base tolerances. A row has affine coefficient mass at most 4;
    # Hessian rows use at most 4², and a centered difference has mass 2/delta.
    tolerance = 1e-5 if precision == "f32" else 1e-12
    with create_vector_estimator(device="cpu", precision=precision) as base:
        general = create_general_estimator_from_estimator(base)
        estimate = general(operator, state, params)
        assert estimate.value == pytest.approx(value, abs=tolerance)
        assert estimate.error == 0.0
        concurrent = general.concurrent_parametric_estimator
        results = list(general(operator, state, batch))
        native = create_concurrent_parametric_vector_estimator(device="cpu", precision=precision)
        assert list(native(operator, state, batch)) == results
        np.testing.assert_allclose(
            [r.value for r in results],
            [_analytic_mixed(*point, *coefficients)[0] for point in batch],
            atol=tolerance,
            rtol=0,
        )
        assert all(r.error == 0.0 for r in results)
        gradient = create_parameter_shift_gradient_estimator(concurrent)(operator, state, params)
        hessian = create_parameter_shift_hessian_estimator(concurrent)(operator, state, params)
        finite_diff = create_numerical_gradient_estimator(concurrent, delta)(
            operator, state, params
        )
        np.testing.assert_allclose(gradient.values, d1, atol=4 * tolerance, rtol=0)
        np.testing.assert_allclose(hessian.values, d2, atol=16 * tolerance, rtol=0)
        np.testing.assert_allclose(finite_diff.values, numerical, atol=16 * tolerance, rtol=0)
        assert gradient.error_matrix == finite_diff.error_matrix == [[0.0, 0.0], [0.0, 0.0]]
        assert hessian.error_tensor is None


def test_estimator_helpers_admission_and_first_leaf_failure() -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    z, bad = pauli_label("Z0"), pauli_label("Z1")
    seen = []
    with create_vector_estimator(device="cpu", precision="f64") as base:

        def observed(operator, bound_state):
            seen.append((operator, bound_state))
            return base(operator, bound_state)

        general = create_general_estimator_from_estimator(observed)
        with pytest.raises(ValueError, match="No operator specified"):
            general.concurrent_estimator([], [])
        with pytest.raises(ValueError, match="does not match"):
            general.concurrent_estimator([z, bad, z], [state, state])
        with pytest.raises(KeyError):
            general.concurrent_parametric_estimator(z, _mixed_circuit(), [(0.0, 0.0), (0.0,)])
        assert seen == []

        with pytest.raises(OperatorConversionError, match="outside the valid range") as caught:
            general.concurrent_estimator([z, bad, z], [state])
        assert (caught.value.error_code, caught.value.category) == ("invalid_input", "invalid")
        assert seen == [(z, state), (bad, state)]


@pytest.mark.parametrize("density", [False, True])
def test_general_factories_match_quri_dispatch(density: bool) -> None:
    zero = QuantumStateVector(1, vector=[1, 0])
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    one = GeneralCircuitQuantumState(1, circuit)
    z, x = pauli_label("Z0"), pauli_label("X0")
    parametric = _mixed_circuit()
    vector = ParametricQuantumStateVector(1, parametric.parametric_circuit, vector=[0, 1])
    points = [(0.0, 0.0), (0.4, -0.1)]
    with ExitStack() as stack:
        if density:
            model = NoiseModel()
            general = create_general_density_matrix_estimator(model, device="cpu", precision="f64")
            base = create_density_matrix_estimator(model, device="cpu", precision="f64")
        else:
            general = stack.enter_context(
                create_general_vector_estimator(device="cpu", precision="f64")
            )
            base = stack.enter_context(create_vector_estimator(device="cpu", precision="f64"))
        reference = create_general_estimator_from_estimator(base)
        assert general(z, one) == reference(z, one)
        assert general(z, one).value == pytest.approx(-1)
        assert general(z, parametric, points[0]) == reference(z, parametric, points[0])
        for args, expected in [
            ((z, [one, zero]), [-1, 1]),
            (([x, z], one), [0, -1]),
            (([z, x], [zero, one]), [1, 0]),
            ((z, parametric, points), [cos(0.125), cos(0.325)]),
            ((z, vector, points), [-cos(0.125), -cos(0.325)]),
        ]:
            estimates = list(general(*args))
            assert estimates == list(reference(*args))
            assert [e.value for e in estimates] == pytest.approx(expected, abs=1e-12)
            assert all(e.error == 0 for e in estimates)
        with pytest.raises(ValueError, match="does not match"):
            general([z, x, z], [zero, one])
        with pytest.raises(KeyError):
            general(z, parametric, [(0.0, 0.0), (0.0,)])


def test_general_vector_factory_closes_all_entry_points() -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    z = pauli_label("Z0")
    with create_general_vector_estimator(device="cpu") as general:
        assert general(z, state).value == pytest.approx(1)
    general.close()
    for args in [(z, state), ([z], state), (z, _mixed_circuit(), [(0.0, 0.0)])]:
        with pytest.raises(BackendContractError, match="estimator is closed"):
            general(*args)
    with pytest.raises(BackendContractError, match="estimator is closed"), general:
        pytest.fail("closed estimator must reject re-entry")


def test_general_density_factory_forwards_noise_and_memory_limit() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    model = NoiseModel([BitFlipNoise(1.0)])
    z = pauli_label("Z0")
    general = create_general_density_matrix_estimator(model, device="cpu")
    assert general(z, state).value == pytest.approx(1)
    limited = create_general_density_matrix_estimator(model, device="cpu", max_memory_bytes=1)
    with pytest.raises(ExecutionError) as raised:
        limited(z, state)
    assert raised.value.error_code == "resource_limit_exceeded"
