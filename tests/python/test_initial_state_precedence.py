"""Invalid initial-state inputs precede dtype and resource failures."""

from __future__ import annotations

import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Simulator, UnsupportedCapabilityError
from qulomb._protocols import InitialStateKind, Precision
from qulomb.simulator import _normalize_density_initial_state


def _execute(entry: str, precision: str, initial: np.ndarray) -> object:
    circuit = CircuitBuilder(1).build()
    if entry == "density_strided":
        initial = np.repeat(initial, 2, axis=-1)[..., ::2]
        assert not initial.flags.c_contiguous or initial.size == 1
    if entry.startswith("density"):
        return Simulator._run_density_matrix(
            circuit,
            device="cpu",
            precision=precision,
            initial_state=initial,
            max_memory_bytes=1,
        )
    simulator = Simulator("cpu", precision=precision)
    runner = getattr(simulator, entry)
    if entry in ("_sample_compact_counts", "_run_trajectory"):
        return runner(circuit, 1, 0, initial_state=initial)
    if entry == "_ideal_counts":
        return runner(circuit, 1, initial_state=initial)
    return runner(circuit, initial_state=initial)


@pytest.mark.parametrize(
    "entry",
    [
        "run",
        "_run_unfused",
        "_run_no_readback",
        "_prepare_state",
        "_probabilities",
        "_sample_compact_counts",
        "_ideal_counts",
        "_run_trajectory",
        "density",
        "density_strided",
    ],
)
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ([[1, 0]], "initial_state shape must be"),
        ([1], "initial_state shape must be"),
        ([np.nan, 0], "initial_state values must be finite"),
        ([np.inf, 0], "initial_state values must be finite"),
        ([1, 1], "initial_state must be normalized"),
    ],
)
def test_invalid_statevector_precedes_mismatched_dtype(
    entry: str, precision: str, values: list, message: str
) -> None:
    dtype = np.complex128 if precision == "f32" else np.complex64
    initial = np.array(values, dtype=dtype)
    with pytest.raises(InvalidCircuitError, match=message) as raised:
        _execute(entry, precision, initial)
    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize("entry", ["run", "density", "density_strided"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_valid_statevector_with_mismatched_dtype_remains_unsupported(
    entry: str, precision: str
) -> None:
    dtype = np.complex128 if precision == "f32" else np.complex64
    with pytest.raises(UnsupportedCapabilityError, match="dtype must match precision") as raised:
        _execute(entry, precision, np.array([1, 0], dtype=dtype))
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


@pytest.mark.parametrize(
    "entry",
    [
        "run",
        "_run_unfused",
        "_run_no_readback",
        "_prepare_state",
        "_probabilities",
        "_sample_compact_counts",
        "_ideal_counts",
        "_run_trajectory",
        "density",
        "density_strided",
    ],
)
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize(
    ("values", "error_type", "message"),
    [
        ([1, 0, 0], InvalidCircuitError, "initial_state shape must be"),
        ([np.nan, 0], InvalidCircuitError, "initial_state values must be finite"),
        ([np.inf, 0], InvalidCircuitError, "initial_state values must be finite"),
        ([1, 1], InvalidCircuitError, "initial_state must be normalized"),
        ([1, 0], UnsupportedCapabilityError, "dtype must match precision"),
    ],
)
def test_strided_mismatched_statevector_is_classified_without_contiguous_copy(
    monkeypatch: pytest.MonkeyPatch,
    entry: str,
    precision: str,
    values: list,
    error_type: type[ValueError],
    message: str,
) -> None:
    dtype = np.complex128 if precision == "f32" else np.complex64
    backing = np.repeat(np.array(values, dtype=dtype), 2)
    initial = backing[::2]
    before = backing.copy()
    asarray = np.asarray
    copy_attempts = []

    def fail_contiguous_copy(array, *args, **kwargs):
        if (
            isinstance(array, np.ndarray)
            and not array.flags.c_contiguous
            and kwargs.get("order") == "C"
        ):
            copy_attempts.append(array)
            raise MemoryError("injected contiguous-copy allocation failure")
        return asarray(array, *args, **kwargs)

    monkeypatch.setattr(np, "asarray", fail_contiguous_copy)
    with pytest.raises(error_type, match=message) as raised:
        _execute(entry, precision, initial)
    invalid = error_type is InvalidCircuitError
    assert raised.value.error_code == ("invalid_input" if invalid else "unsupported_capability")
    assert raised.value.category == ("invalid" if invalid else "unsupported")
    assert copy_attempts == []
    assert initial.flags.writeable is True
    assert backing.flags.writeable is True
    np.testing.assert_array_equal(backing, before)


def test_mismatched_strided_density_state_remains_borrowed() -> None:
    initial = np.array([1, 0, 0, 0], dtype=np.complex128)[::2]
    payload = _normalize_density_initial_state(initial, Precision.F32)
    assert payload.kind is InitialStateKind.F64_STATEVECTOR
    assert payload.statevector.dtype == np.complex128
    assert np.shares_memory(payload.statevector, initial)
    assert payload.statevector.strides == initial.strides
    assert payload.statevector.flags.writeable is False
    assert initial.flags.writeable is True


@pytest.mark.parametrize(
    ("dtype", "precision", "tolerance"),
    [(np.complex64, "f32", 1e-5), (np.complex128, "f64", 1e-12)],
)
@pytest.mark.parametrize("mismatched", [False, True])
@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_norm_tolerance_is_preserved_before_dtype_classification(
    dtype: type, precision: str, tolerance: float, mismatched: bool, scale: float
) -> None:
    initial = np.array([np.sqrt(1 + tolerance * scale), 0], dtype=dtype)
    if mismatched:
        precision = "f64" if precision == "f32" else "f32"
    if scale > 1:
        error_type = InvalidCircuitError
        error_code, category = "invalid_input", "invalid"
    elif mismatched:
        error_type = UnsupportedCapabilityError
        error_code, category = "unsupported_capability", "unsupported"
    else:
        state = _execute("run", precision, initial)
        np.testing.assert_array_equal(state.to_numpy(), initial)
        return
    with pytest.raises(error_type) as raised:
        _execute("run", precision, initial)
    assert raised.value.error_code == error_code
    assert raised.value.category == category
