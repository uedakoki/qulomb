# ruff: noqa: S101
"""Replay the public CPU result boundary against one isolated wheel site."""

import argparse
import gc
from pathlib import Path

import numpy as np
from qulomb import CircuitBuilder, ExecutionError, Simulator, StateVector, _native


def check(site: Path, precision: str, *, fault: bool) -> None:
    """Check real native and public owners without replacing Python methods."""
    assert Path(_native.__file__).resolve().is_relative_to(site.resolve()), _native.__file__
    dtype = np.complex64 if precision == "f32" else np.complex128
    sim = Simulator("cpu", precision)
    first_circuit = CircuitBuilder(2).x(0).build()
    middle_circuit = CircuitBuilder(1).x(0).build()
    source = np.array([0.5, -0.5j, 0.5j, -0.5], dtype=dtype)
    initial = source.copy()
    expected_first = np.array([-0.5j, 0.5, -0.5, 0.5j], dtype=dtype)
    first = sim.run(first_circuit, source)
    first_view = first.to_numpy_view()
    assert type(first) is StateVector
    assert first_view.shape == (4,) and first_view.dtype == dtype
    assert not first_view.flags.writeable and first_view.base is not None
    # Record identity without retaining a second reference to the native owner.
    owner_id = id(first_view.base)
    # The input, returned copies, and surviving native view cannot alias.
    source[:] = 0
    first.to_numpy()[:] = 1
    np.testing.assert_array_equal(first_view, expected_first)
    del first
    gc.collect()
    middle_input = np.array([0.0, 1j], dtype=dtype)
    try:
        middle = sim.run(middle_circuit, middle_input)
    except ExecutionError as error:
        assert fault, error
        assert type(error) is ExecutionError
        assert error.error_code == "resource_allocation_failed"
        assert error.category == "resource" and error.message == "resource allocation failed"
        requested = 2 * np.dtype(dtype).itemsize
        assert error.requested_bytes == requested and error.limit_bytes is None
        cause = error.__cause__
        assert type(cause) is RuntimeError
        assert cause.requested_bytes == requested
        assert cause.category == "resource" and cause.error_code == error.error_code
        native_message = f"resource allocation failed for {requested} bytes"
        assert str(cause) == cause.message == native_message, (str(cause), cause.message)
    else:
        assert not fault, "host conversion failure was swallowed"
        middle_view = middle.to_numpy_view()
        assert middle_view.shape == (2,) and middle_view.dtype == dtype
        np.testing.assert_array_equal(middle_view, np.array([1j, 0.0], dtype=dtype))

    assert id(first_view.base) == owner_id
    np.testing.assert_array_equal(first_view, expected_first)

    # The exact call that failed at host conversion is usable on its next try.
    middle_retry = sim.run(middle_circuit, middle_input).to_numpy_view()
    assert middle_retry.shape == (2,) and middle_retry.dtype == dtype
    np.testing.assert_array_equal(middle_retry, np.array([1j, 0.0], dtype=dtype))

    # Repeating the original call returns an equal but distinct owner.
    retry = sim.run(first_circuit, initial)
    retry_view = retry.to_numpy_view()
    assert id(retry_view.base) != owner_id and not retry_view.flags.writeable
    assert not np.shares_memory(retry_view, first_view)
    np.testing.assert_array_equal(retry_view, expected_first)
    # A differently ordered result detects accidentally returning the old owner.
    different = sim.run(CircuitBuilder(2).x(1).build(), initial)
    expected_different = np.array([0.5j, -0.5, 0.5, -0.5j], dtype=dtype)
    np.testing.assert_array_equal(different.to_numpy(), expected_different)
    assert id(first_view.base) == owner_id
    np.testing.assert_array_equal(first_view, expected_first)
    print(f"{precision}: authentic raw {'output fault' if fault else 'success'} and retry PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("precision", choices=("f32", "f64"))
    parser.add_argument("--fault", action="store_true")
    args = parser.parse_args()
    check(args.site, args.precision, fault=args.fault)
