"""Shared StateVector materialization and NumPy boundary conformance cases."""

from __future__ import annotations

import gc

import numpy as np
import pytest
from qulomb import CircuitBuilder, Precision, StateVector


def _tolerance(precision: Precision) -> float:
    return 1e-12 if precision is Precision.F64 else 1e-5


def test_supported_backend_readback_has_contract_dtype_shape_and_norm(
    supported_backend,
    backend_simulator,
) -> None:
    state = backend_simulator.run(CircuitBuilder(2).h(0).cnot(0, 1).build())
    expected_amplitude_dtype = (
        np.dtype(np.complex128)
        if supported_backend.precision is Precision.F64
        else np.dtype(np.complex64)
    )
    expected_probability_dtype = (
        np.dtype(np.float64)
        if supported_backend.precision is Precision.F64
        else np.dtype(np.float32)
    )

    copied = state.to_numpy()
    probabilities = state.probabilities()

    assert isinstance(state, StateVector)
    assert copied.shape == (4,)
    assert copied.dtype == expected_amplitude_dtype
    assert probabilities.shape == (4,)
    assert probabilities.dtype == expected_probability_dtype
    np.testing.assert_allclose(
        probabilities,
        np.array([0.5, 0, 0, 0.5], dtype=expected_probability_dtype),
        atol=_tolerance(supported_backend.precision),
        rtol=_tolerance(supported_backend.precision),
    )
    assert state.norm() == pytest.approx(1.0, abs=_tolerance(supported_backend.precision))


def test_supported_backend_view_is_readonly_and_copy_is_independent(
    supported_backend,
    backend_simulator,
) -> None:
    state = backend_simulator.run(CircuitBuilder(2).h(0).cnot(0, 1).build())
    view = state.to_numpy_view()
    copied = state.to_numpy()

    assert view.shape == (4,)
    assert view.dtype == copied.dtype
    assert view.flags.writeable is False
    assert np.shares_memory(view, state.to_numpy_view())
    assert copied.flags.writeable is True

    copied[0] = 0
    assert view[0] != copied[0]
    with pytest.raises(ValueError, match=r"read-only|assignment destination is read-only"):
        view[0] = 0


def test_supported_backend_view_keeps_host_owner_alive(backend_simulator) -> None:
    state = backend_simulator.run(CircuitBuilder(2).x(0).build())
    view = state.to_numpy_view()

    assert view.base is not None
    del state
    gc.collect()

    np.testing.assert_allclose(
        view,
        np.array([0, 1, 0, 0], dtype=np.complex64),
        atol=1e-5,
        rtol=1e-5,
    )


def test_supported_backend_statevector_has_no_public_resource_lifecycle_surface(
    backend_simulator,
) -> None:
    state = backend_simulator.run(CircuitBuilder(1).x(0).build())

    for name in (
        "shape",
        "size",
        "qubit_count",
        "precision",
        "array",
        "copy",
        "sample",
        "expectation",
        "close",
        "dispose",
        "__enter__",
        "__exit__",
        "device",
        "device_handle",
        "native_handle",
    ):
        assert not hasattr(state, name), f"StateVector must not expose {name}"
