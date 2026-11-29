"""Public StateVector copy, view, and lifetime contracts."""

from __future__ import annotations

import numpy as np
import pytest
from qulomb import Simulator
from qulomb.circuit import CircuitBuilder


@pytest.mark.parametrize(
    ("precision", "expected_dtype", "atol", "rtol"),
    [
        ("f32", np.complex64, 1e-5, 1e-5),
        ("f64", np.complex128, 1e-12, 1e-12),
    ],
)
def test_statevector_to_numpy_view_is_readonly_and_matches_copy(
    precision: str,
    expected_dtype: np.dtype,
    atol: float,
    rtol: float,
) -> None:
    state = Simulator(device="cpu", precision=precision).run(
        CircuitBuilder(2).h(0).cnot(0, 1).build()
    )

    view = state.to_numpy_view()
    copied = state.to_numpy()

    assert view.dtype == expected_dtype
    assert view.shape == (4,)
    assert view.flags.writeable is False
    second_view = state.to_numpy_view()
    assert np.shares_memory(view, second_view)
    np.testing.assert_allclose(view, copied, atol=atol, rtol=rtol)
    with pytest.raises(ValueError, match=r"read-only|assignment destination is read-only"):
        view[0] = 0


@pytest.mark.parametrize(
    ("precision", "expected_dtype", "atol", "rtol"),
    [
        ("f32", np.complex64, 1e-5, 1e-5),
        ("f64", np.complex128, 1e-12, 1e-12),
    ],
)
def test_statevector_to_numpy_view_uses_little_endian_ordering(
    precision: str,
    expected_dtype: np.dtype,
    atol: float,
    rtol: float,
) -> None:
    state = Simulator(device="cpu", precision=precision).run(CircuitBuilder(2).x(0).build())

    view = state.to_numpy_view()

    assert view.dtype == expected_dtype
    np.testing.assert_allclose(
        view,
        np.array([0, 1, 0, 0], dtype=expected_dtype),
        atol=atol,
        rtol=rtol,
    )


def test_statevector_probabilities_and_norm_are_independent_results() -> None:
    state = Simulator(device="cpu").run(CircuitBuilder(1).h(0).build())
    probabilities = state.probabilities()

    np.testing.assert_allclose(
        probabilities,
        np.array([0.5, 0.5], dtype=np.float32),
        atol=1e-5,
    )
    assert probabilities.shape == (2,)
    assert probabilities.dtype == np.float32
    assert isinstance(state.norm(), float)
    probabilities[0] = 0.0
    np.testing.assert_allclose(state.probabilities(), np.array([0.5, 0.5], dtype=np.float32))
    assert abs(state.norm() - 1.0) <= 1e-5
    assert state._host_device_transfer_seconds() == 0.0


def test_statevector_f64_norm_uses_compensated_accumulation() -> None:
    n_qubits = 18
    small_count = 100_000
    small_probability = 1e-16
    initial = np.zeros(1 << n_qubits, dtype=np.complex128)
    initial[0] = np.sqrt(0.5)
    initial[1 : small_count + 1] = np.sqrt(small_probability)
    initial[-1] = np.sqrt(0.5 - small_count * small_probability)

    state = Simulator(device="cpu", precision="f64").run(
        CircuitBuilder(n_qubits).build(), initial_state=initial
    )

    assert abs(state.norm() - 1.0) <= 1e-12


def test_statevector_f32_norm_promotes_scalars_before_accumulation() -> None:
    rng = np.random.default_rng(223)
    initial = (rng.normal(size=1 << 16) + 1j * rng.normal(size=1 << 16)).astype(np.complex64)
    initial /= np.sqrt(np.sum(np.abs(initial) ** 2, dtype=np.float64))
    initial = initial.astype(np.complex64)
    state = Simulator(device="cpu").run(CircuitBuilder(16).build(), initial_state=initial)
    materialized = state.to_numpy()
    oracle = sum(float(value.real) ** 2 + float(value.imag) ** 2 for value in materialized)

    assert abs(state.norm() - oracle) <= 1e-12
