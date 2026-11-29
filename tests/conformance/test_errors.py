"""Public error, precedence, and no-fallback conformance cases."""

from __future__ import annotations

import pytest
from qulomb import (
    Device,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb.circuit import CircuitBuilder


@pytest.mark.parametrize(
    ("error_type", "error_code", "category"),
    [
        (InvalidCircuitError, "invalid_input", "invalid"),
        (UnsupportedCapabilityError, "unsupported_capability", "unsupported"),
        (ExecutionError, "resource_limit_exceeded", "resource"),
        (ExecutionError, "resource_allocation_failed", "resource"),
        (DeviceUnavailableError, "device_unavailable", "device"),
        (ExecutionError, "backend_execution_failed", "runtime"),
    ],
)
def test_public_error_metadata_has_stable_class_code_and_category(
    error_type,
    error_code: str,
    category: str,
) -> None:
    error = error_type(
        "contract failure",
        error_code=error_code,
        category=category,
    )

    assert isinstance(error, error_type)
    assert error.error_code == error_code
    assert error.category == category
    assert error.message == "contract failure"


def test_invalid_circuit_is_rejected_before_backend_execution() -> None:
    simulator = Simulator(device=Device.CPU)

    with pytest.raises(InvalidCircuitError) as raised:
        simulator.run(CircuitBuilder(1))  # type: ignore[arg-type]

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


def test_invalid_circuit_does_not_arrive_at_the_native_runner() -> None:
    class RecordingNativeSimulator:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, *_args: object) -> object:
            self.calls += 1
            raise AssertionError("invalid circuit reached the native runner")

    native = RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._precision = "f32"
    simulator._native = native

    with pytest.raises(InvalidCircuitError):
        simulator.run(CircuitBuilder(1))  # type: ignore[arg-type]

    assert native.calls == 0


@pytest.mark.parametrize("device", ["CPU", "Metal", "auto", "cuda:0", "bogus"])
def test_unknown_device_names_are_not_aliased_or_fallbacked(device: str) -> None:
    with pytest.raises(UnsupportedDeviceError) as raised:
        Simulator(device=device)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


@pytest.mark.parametrize("precision", ["F32", "F64", "float32", "double", "bogus"])
def test_unknown_precision_names_are_typed_unsupported(precision: str) -> None:
    with pytest.raises(UnsupportedCapabilityError) as raised:
        Simulator(device=Device.CPU, precision=precision)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_metal_unavailability_is_a_typed_failure_without_cpu_fallback(monkeypatch) -> None:
    monkeypatch.setenv("QULOMB_FORCE_METAL_UNAVAILABLE", "1")

    with pytest.raises(DeviceUnavailableError) as raised:
        Simulator(device=Device.METAL)

    assert raised.value.error_code == "device_unavailable"
    assert raised.value.category == "device"
    assert raised.value.message == "device unavailable: metal"


def test_unsupported_precision_precedes_metal_unavailability(monkeypatch) -> None:
    monkeypatch.setenv("QULOMB_FORCE_METAL_UNAVAILABLE", "1")

    with pytest.raises(UnsupportedCapabilityError) as raised:
        Simulator(device=Device.METAL, precision="f64")

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_unsupported_backend_rows_fail_with_structured_unsupported_error(
    unsupported_backend,
) -> None:
    with pytest.raises(UnsupportedCapabilityError) as raised:
        Simulator(
            device=unsupported_backend.device,
            precision=unsupported_backend.precision,
        )

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_native_runtime_details_are_sanitized_at_the_public_boundary() -> None:
    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            raise RuntimeError("allocator secret: do not expose")

    simulator = Simulator.__new__(Simulator)
    simulator._precision = "f32"
    simulator._native = RaisingNativeSimulator()

    with pytest.raises(ExecutionError) as raised:
        simulator.run(CircuitBuilder(1).build())

    assert raised.value.error_code == "backend_execution_failed"
    assert raised.value.category == "runtime"
    assert raised.value.message == "backend execution failed"
    assert "allocator secret" not in str(raised.value)
