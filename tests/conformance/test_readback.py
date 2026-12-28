"""Shared StateVector materialization and NumPy boundary conformance cases."""

from __future__ import annotations

import gc
import weakref

import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Precision, Simulator, StateVector
from qulomb_quri import BackendContractError, create_vector_estimator
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import Operator, pauli_label
from quri_parts.core.state import QuantumStateVector

from tests.support.state_ownership import assert_retained_state_view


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


def test_supported_backend_view_keeps_host_owner_alive(supported_backend, backend_simulator):
    dtype = np.complex128 if supported_backend.precision is Precision.F64 else np.complex64
    initial = np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=dtype)
    state = backend_simulator.run(CircuitBuilder(1).z(0).build(), initial)
    view = state.to_numpy_view()
    assert view.base is state._native
    assert view.dtype == dtype and memoryview(view).readonly
    with pytest.raises(ValueError):
        view.setflags(write=True)
    reverse = view[::-1]
    copied = state.to_numpy()
    assert not np.shares_memory(view, copied)
    copied[:] = 0
    initial[:] = 0
    assert state.norm() == 1
    np.testing.assert_array_equal(state.probabilities(), [0.5, 0.5])
    wrapper = weakref.ref(state)
    del view, state, backend_simulator
    gc.collect()

    assert wrapper() is None
    # Z0 changes the sign of amplitude 1 only; the extra slice reverses that order.
    np.testing.assert_array_equal(reverse, [-0.5 + 0.5j, 0.5 + 0.5j])


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_borrowed_buffer_survives_new_publication_and_quri_reentry(precision):
    assert_retained_state_view(precision)


def test_supported_backend_prepared_state_reuse_never_requests_full_readback(
    supported_backend, backend_simulator, monkeypatch
):
    def forbid_full_readback(*args, **kwargs):
        raise AssertionError("prepared-state operations must not use public host results")

    monkeypatch.setattr(Simulator, "run", forbid_full_readback)
    monkeypatch.setattr(Simulator, "_probabilities", forbid_full_readback)

    prepared = backend_simulator._prepare_state(CircuitBuilder(1).x(0).build())
    try:
        initial_accounting = prepared._accounting()
        assert initial_accounting["actual_readback_bytes"] == 0
        assert initial_accounting["estimated_readback_bytes"] == 0
        prepared._run_no_readback()
        assert prepared._accounting() == initial_accounting
        value, _, transfer_bytes, _, _ = prepared._single_term_z_expectation((0,))
        assert value == -1
        scalar_bytes = 8 if supported_backend.precision is Precision.F64 else 4
        assert transfer_bytes == (0 if supported_backend.name.startswith("cpu") else scalar_bytes)
        after = prepared._accounting()
        prepared._run_no_readback()
        assert prepared._accounting() == after
    finally:
        prepared.close()
    prepared.dispose()
    for operation in (
        prepared._run_no_readback,
        prepared._accounting,
        lambda: prepared._single_term_z_expectation((0,)),
    ):
        with pytest.raises(InvalidCircuitError) as error:
            operation()
        assert (error.value.error_code, error.value.category) == ("invalid_input", "invalid")

    gates = QuantumCircuit(1)
    gates.add_Z_gate(0)
    vector = np.array([0.5 + 0.5j, 0.5 - 0.5j])
    first = QuantumStateVector(1, vector=vector, circuit=gates)
    different = QuantumStateVector(1, vector=vector.conj(), circuit=gates)
    invalid = QuantumStateVector(1, vector=[0, 0], circuit=gates)
    term = pauli_label("Y0")
    owner = create_vector_estimator(
        device=supported_backend.device.value, precision=supported_backend.precision
    )
    with owner:
        assert owner(term, first).value == 1
        retained = owner._cached_prepared
        assert owner(term, first).value == 1
        assert owner._cached_prepared is retained
        with pytest.raises(InvalidCircuitError):
            owner(term, invalid)
        assert owner._cached_prepared is None
        with pytest.raises(InvalidCircuitError):
            retained._accounting()
        assert owner(term, different).value == -1
        assert owner(term, first).value == 1
        assert owner(Operator(), first).value == 0
        assert owner._cached_prepared is None
    with pytest.raises(BackendContractError) as error:
        owner(term, first)
    assert (error.value.error_code, error.value.category) == ("invalid_input", "invalid")
    np.testing.assert_array_equal(first.vector, [0.5 + 0.5j, 0.5 - 0.5j])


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
