"""Finite CPU f32/f64 return check; run in an isolated installed-wheel consumer."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from qulomb import CircuitBuilder, Simulator, _native


def _main() -> None:
    module = Path(_native.__file__).resolve()
    if not module.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit("native extension must come from the installed consumer")
    components = [(1, 1), (2, 2), (3, 3), (6, 0)]
    weights = [Fraction(re**2 + im**2, 64) for re, im in components]
    if len(set(weights)) != 4 or sum(weights) != 1:
        raise AssertionError("witness must be normalized with distinct basis weights")
    for precision, complex_type, float_type in (
        ("f32", np.complex64, np.float32),
        ("f64", np.complex128, np.float64),
    ):
        amplitudes = np.array([complex(re, im) / 8 for re, im in components], dtype=complex_type)
        expected = np.array([float(p) for p in weights], dtype=float_type)
        state = Simulator("cpu", precision).run(CircuitBuilder(2).build(), amplitudes)
        view = state.to_numpy_view()
        first = state.probabilities()
        second = state.probabilities()
        if (
            first.shape != (4,)
            or second.shape != (4,)
            or first.dtype != second.dtype
            or first.dtype != expected.dtype
        ):
            raise AssertionError("returned probability shape or precision changed")
        if not (first.flags.writeable and second.flags.writeable) or any(
            np.shares_memory(a, b) for a, b in ((first, second), (first, view), (second, view))
        ):
            raise AssertionError(
                "returned probability arrays do not have separate writable storage"
            )
        np.testing.assert_array_equal(first, expected)
        np.testing.assert_array_equal(second, expected)
        first[:] = -1
        np.testing.assert_array_equal(second, expected)
        second[:] = -2
        np.testing.assert_array_equal(first, -1)
        np.testing.assert_array_equal(state.probabilities(), expected)
        np.testing.assert_array_equal(view, amplitudes)
        norm = state.norm()
        if type(norm) is not float or norm != float(sum(weights)):
            raise AssertionError("exported scalar is not the raw squared norm")
        print(f"CPU {precision}: {expected.tolist()}, norm=1, independent results and owner intact")
    print(f"NumPy={np.__version__}; native={module}")


if __name__ == "__main__":
    _main()
