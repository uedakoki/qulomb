"""Density bridge resource preflight contracts."""

from __future__ import annotations

import numpy as np
import pytest
import qulomb.simulator as simulator_module
from qulomb import (
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb._native import metal_feature_enabled, native_target_os


def test_strided_initial_state_reaches_native_resource_preflight_without_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state_length = 1 << 10
    backing = np.zeros(2 * state_length, dtype=np.complex64)
    initial_state = backing[::2]
    initial_state[0] = 1
    assert initial_state.flags.c_contiguous is False
    original_native = simulator_module.NativeDensitySimulator
    received_states: list[np.ndarray] = []

    class RecordingNativeDensitySimulator:
        def __init__(self, device: str, precision: str) -> None:
            self._native = original_native(device, precision)

        def run(self, *args: object) -> object:
            state32 = args[3]
            assert isinstance(state32, np.ndarray)
            assert np.shares_memory(state32, initial_state)
            assert state32.strides == initial_state.strides
            assert state32.flags.writeable is False
            received_states.append(state32)
            return self._native.run(*args)

    monkeypatch.setattr(simulator_module, "NativeDensitySimulator", RecordingNativeDensitySimulator)

    with pytest.raises(ExecutionError) as raised:
        Simulator._run_density_matrix(
            CircuitBuilder(10).build(),
            device="cpu",
            precision="f32",
            initial_state=initial_state,
            max_memory_bytes=1,
        )

    assert len(received_states) == 1
    assert raised.value.error_code == "resource_limit_exceeded"
    assert raised.value.category == "resource"
    assert raised.value.requested_bytes is not None
    assert raised.value.limit_bytes == 1
    assert raised.value.requested_bytes > 1
    assert initial_state.flags.writeable is True
    assert initial_state[0] == 1


def test_metal_density_preflight_keeps_capability_resource_and_build_order() -> None:
    circuit = CircuitBuilder(1).build()

    with pytest.raises(UnsupportedCapabilityError) as unsupported:
        Simulator._preflight_density_matrix(
            circuit,
            device="metal",
            precision="f64",
            max_memory_bytes=1,
        )
    assert unsupported.value.error_code == "unsupported_capability"

    with pytest.raises(ExecutionError) as resource:
        Simulator._preflight_density_matrix(
            circuit,
            device="metal",
            precision="f32",
            max_memory_bytes=1,
        )
    assert resource.value.error_code == "resource_limit_exceeded"
    assert resource.value.category == "resource"
    assert resource.value.requested_bytes is not None
    assert resource.value.requested_bytes > 1
    assert resource.value.limit_bytes == 1

    with pytest.raises(InvalidCircuitError) as invalid_channel:
        Simulator._run_density_matrix(
            circuit,
            device="metal",
            precision="f64",
            channel_applications=(
                (
                    0,
                    (0,),
                    np.array([[[0.5, 0.0], [0.0, 0.5]]], dtype=np.complex128),
                ),
            ),
            max_memory_bytes=1,
        )
    assert invalid_channel.value.error_code == "invalid_input"

    if not metal_feature_enabled() or native_target_os() != "macos":
        with pytest.raises(DeviceUnavailableError) as unavailable:
            Simulator._preflight_density_matrix(
                circuit,
                device="metal",
                precision="f32",
                max_memory_bytes=1_000_000,
            )
        assert unavailable.value.error_code == "device_unavailable"
        assert unavailable.value.category == "device"
