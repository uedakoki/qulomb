import os

import numpy as np
import pytest
from qulomb._native import (
    NativeCircuitBuilder,
    NativeSimulator,
    metal_feature_enabled,
    native_target_os,
)


def _circuit():
    return NativeCircuitBuilder(1).build()


def _amplitude_damping():
    operators = np.zeros((2, 2, 2), dtype=np.complex128)
    operators[0, 0, 0] = 1.0
    operators[0, 1, 1] = np.sqrt(0.75)
    operators[1, 0, 1] = 0.5
    return [(0, [0], operators)]


def test_native_trajectory_accepts_initial_state_and_repeats_seeded_branches():
    native = NativeSimulator("cpu", "f32")
    circuit = _circuit()
    applications = _amplitude_damping()
    seed = next(
        seed
        for seed in range(128)
        if native.run_trajectory(circuit, 1, seed, "basis", 1, channel_applications=applications)
        == [(0, 1)]
    )
    initial_state = np.asarray([0.0j, 1.0 + 0.0j], dtype=np.complex64)
    result = native.run_trajectory(
        circuit,
        1,
        seed,
        "f32_statevector",
        0,
        initial_state,
        channel_applications=applications,
    )
    assert result == [(0, 1)]
    assert native.run_trajectory(circuit, 3, 17, "basis", 1) == [(1, 3)]


def test_native_trajectory_zero_shots_precede_request_conversion():
    assert (
        NativeSimulator("cpu", "f32").run_trajectory(_circuit(), 0, initial_state_kind="unknown")
        == []
    )


def test_native_trajectory_maps_invalid_channel_to_value_error():
    invalid = [(0, [0], np.zeros((1, 2, 2), dtype=np.complex128))]
    with pytest.raises(ValueError, match="trace-preserving"):
        NativeSimulator("cpu", "f32").run_trajectory(_circuit(), 1, 1, channel_applications=invalid)


@pytest.mark.skipif(
    not metal_feature_enabled()
    or native_target_os() != "macos"
    or os.environ.get("QULOMB_FORCE_METAL_UNAVAILABLE") == "1",
    reason="requires an available Metal native extension",
)
def test_native_metal_trajectory_dispatches_nonunitary_channel():
    operators = np.zeros((2, 2, 2), dtype=np.complex128)
    operators[0, 0, 0] = 1.0
    operators[1, 0, 1] = 1.0
    result = NativeSimulator("metal", "f32").run_trajectory(
        _circuit(),
        3,
        19,
        "basis",
        1,
        channel_applications=[(0, [0], operators)],
    )
    assert result == [(0, 3)]
