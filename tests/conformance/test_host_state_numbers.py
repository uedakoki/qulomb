"""Independent checks for host-materialized amplitude and probability numbers."""

from fractions import Fraction
from math import inf, nextafter, sqrt

import numpy as np
import pytest
from qulomb import CircuitBuilder, Simulator


def _round_positive(value: Fraction, precision: str) -> Fraction:
    """Nearest-even for these nonnegative, finite normal/subnormal fixtures."""
    if not value:
        return value
    mantissa, smallest = (24, -149) if precision == "f32" else (53, -1074)
    power = value.numerator.bit_length() - value.denominator.bit_length()
    power -= value < Fraction(2) ** power
    step = Fraction(2) ** max(smallest, power - (mantissa - 1))
    return round(value / step) * step


def _probability(amplitude: complex, precision: str) -> Fraction:
    re2, im2 = (Fraction.from_float(x) ** 2 for x in (amplitude.real, amplitude.imag))
    return _round_positive(
        _round_positive(re2, precision) + _round_positive(im2, precision), precision
    )


@pytest.mark.parametrize(
    ("precision", "complex_type", "real_type"),
    [
        ("f32", np.complex64, np.float32),
        ("f64", np.complex128, np.float64),
    ],
)
def test_host_results_keep_basis_dtype_and_independent_output(precision, complex_type, real_type):
    initial = np.array([0.5, -0.5j, 0.5 + 0.5j, 0], dtype=complex_type)
    state = Simulator(device="cpu", precision=precision).run(
        CircuitBuilder(2).x(0).build(), initial_state=initial
    )
    expected = np.array([initial[i ^ 1] for i in range(4)], dtype=complex_type)
    copy = state.to_numpy()
    view = state.to_numpy_view()
    probabilities = state.probabilities()
    assert copy.shape == view.shape == probabilities.shape == (4,)
    assert copy.dtype == view.dtype == complex_type
    assert probabilities.dtype == real_type
    assert copy.flags.writeable and not view.flags.writeable
    np.testing.assert_array_equal(view, expected)
    np.testing.assert_array_equal(copy, expected)
    np.testing.assert_array_equal(
        probabilities, [float(_probability(complex(z), precision)) for z in expected]
    )
    assert state.norm() == 1.0
    copy[:] = 0
    probabilities[:] = 0
    np.testing.assert_array_equal(view, expected)
    assert state.norm() == 1.0


@pytest.mark.parametrize(
    ("precision", "complex_type", "part"),
    [
        ("f32", np.complex64, 2.0**-75),
        ("f64", np.complex128, 3.0 * 2.0**-539),
    ],
)
def test_host_probability_products_round_separately_at_the_subnormal_boundary(
    precision, complex_type, part
):
    tail = complex(part, part)
    state = Simulator(device="cpu", precision=precision).run(
        CircuitBuilder(1).build(), initial_state=np.array([1, tail], dtype=complex_type)
    )
    mathematical = 2 * Fraction.from_float(part) ** 2
    expected = _probability(tail, precision)
    assert expected != _round_positive(mathematical, precision)
    assert state.to_numpy_view()[1] == tail
    assert state.probabilities()[1] == float(expected)


@pytest.mark.parametrize(
    ("precision", "complex_type"),
    [
        ("f32", np.complex64),
        ("f64", np.complex128),
    ],
)
def test_host_norm_retains_small_terms_lost_by_ordinary_float_addition(precision, complex_type):
    state = Simulator(device="cpu", precision=precision).run(
        CircuitBuilder(2).build(),
        initial_state=np.array([1, 2.0**-27, 2.0**-27, 2.0**-27], dtype=complex_type),
    )
    exact_mass = 1 + 3 * Fraction(1, 1 << 54)
    ordinary = 0.0
    for item in state.probabilities():
        ordinary += float(item)
    assert ordinary == 1.0  # Do not use Python 3.13's compensated builtin sum.
    assert state.norm() == float(exact_mass) == nextafter(1.0, inf)


def test_f32_host_norm_does_not_sum_already_rounded_probabilities():
    state = Simulator(device="cpu", precision="f32").run(CircuitBuilder(1).h(0).build())
    h = _round_positive(Fraction.from_float(sqrt(0.5)), "f32")
    expected_mass = 2 * h**2
    rounded_probabilities = 2 * _round_positive(h**2, "f32")
    assert expected_mass != rounded_probabilities
    assert state.norm() == float(expected_mass)
    assert float(state.probabilities()[0]) + float(state.probabilities()[1]) == float(
        rounded_probabilities
    )
