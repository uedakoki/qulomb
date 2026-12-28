from __future__ import annotations

import inspect

import qulomb
import qulomb_quri
from qulomb import ExecutionError, InvalidCircuitError, UnsupportedCapabilityError
from qulomb import circuit as circuit_module
from qulomb._protocols import Device as CanonicalDevice
from qulomb._protocols import Precision as CanonicalPrecision
from qulomb.circuit import CircuitBuilder


def _assert_exported_symbols_are_documented(module: object, exports: list[str]) -> None:
    for name in exports:
        exported = getattr(module, name)
        assert inspect.getdoc(exported), f"{module.__name__}.{name} must have a docstring"


def test_qulomb_exports_are_explicit_and_documented() -> None:
    assert qulomb.__all__ == [
        "Circuit",
        "CircuitBuilder",
        "Device",
        "DeviceUnavailableError",
        "ExecutionError",
        "InvalidCircuitError",
        "Precision",
        "Simulator",
        "StateVector",
        "UnsupportedCapabilityError",
        "UnsupportedDeviceError",
    ]
    _assert_exported_symbols_are_documented(qulomb, qulomb.__all__)
    assert qulomb.Device is CanonicalDevice
    assert qulomb.Precision is CanonicalPrecision
    assert {device.value for device in CanonicalDevice} == {"cpu", "metal", "cuda", "vulkan"}
    assert {precision.value for precision in CanonicalPrecision} == {"f32", "f64"}


def test_circuit_builder_is_exported_from_root_and_module() -> None:
    assert circuit_module.CircuitBuilder is CircuitBuilder
    assert qulomb.CircuitBuilder is CircuitBuilder
    assert "CircuitBuilder" in qulomb.__all__
    assert not hasattr(qulomb, "Executable")


def test_qulomb_quri_exports_are_explicit_and_documented() -> None:
    assert qulomb_quri.__all__ == [
        "BackendContractError",
        "CircuitConversionError",
        "ExactEstimate",
        "OperatorConversionError",
        "PauliOperator",
        "QulombSamplingBackend",
        "SamplerInputError",
        "ShotResult",
        "UnsupportedGateError",
        "UnsupportedOperatorError",
        "UnsupportedStateError",
        "circuit_from_qulomb",
        "compile_circuit",
        "compile_parametric_circuit",
        "convert_circuit",
        "convert_gate",
        "convert_operator",
        "convert_parametric_circuit",
        "create_concurrent_density_matrix_sampler",
        "create_concurrent_parametric_vector_estimator",
        "create_concurrent_stochastic_vector_sampler",
        "create_concurrent_vector_estimator",
        "create_concurrent_vector_sampler",
        "create_concurrent_vector_state_sampler",
        "create_density_matrix_estimator",
        "create_density_matrix_ideal_sampler",
        "create_density_matrix_ideal_state_sampler",
        "create_density_matrix_sampler",
        "create_density_matrix_state_sampler",
        "create_general_density_matrix_estimator",
        "create_general_density_matrix_ideal_sampler",
        "create_general_density_matrix_sampler",
        "create_general_stochastic_vector_sampler",
        "create_general_vector_estimator",
        "create_general_vector_ideal_sampler",
        "create_general_vector_sampler",
        "create_shot_runner",
        "create_stochastic_vector_sampler",
        "create_stochastic_vector_state_sampler",
        "create_vector_estimator",
        "create_vector_ideal_sampler",
        "create_vector_ideal_state_sampler",
        "create_vector_overlap_estimator",
        "create_vector_overlap_weighted_sum_estimator",
        "create_vector_sampler",
        "create_vector_state_sampler",
        "evaluate_state_to_vector",
        "get_marginal_probability",
        "run_circuit",
    ]
    _assert_exported_symbols_are_documented(qulomb_quri, qulomb_quri.__all__)


def test_quri_errors_reuse_the_public_structured_error_boundary() -> None:
    assert issubclass(qulomb_quri.BackendContractError, ExecutionError)
    assert issubclass(qulomb_quri.CircuitConversionError, InvalidCircuitError)
    assert issubclass(qulomb_quri.OperatorConversionError, InvalidCircuitError)
    assert issubclass(qulomb_quri.SamplerInputError, InvalidCircuitError)
    assert issubclass(qulomb_quri.UnsupportedStateError, UnsupportedCapabilityError)
