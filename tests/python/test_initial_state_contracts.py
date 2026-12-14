"""Initial-state normalization and run-scoped ownership contracts."""

from __future__ import annotations

import numpy as np
import pytest
from qulomb import (
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb._protocols import InitialStateKind
from qulomb.circuit import CircuitBuilder


class _FakeNativeStateVector:
    def precision(self) -> str:
        return "f32"

    def to_numpy(self) -> np.ndarray:
        return np.array([1, 0], dtype=np.complex64)

    def to_numpy_view(self) -> np.ndarray:
        view = np.array([1, 0], dtype=np.complex64)
        view.flags.writeable = False
        return view

    def probabilities(self) -> np.ndarray:
        return np.array([1, 0], dtype=np.float32)

    def norm(self) -> float:
        return 1.0

    def host_device_transfer_seconds(self) -> float:
        return 0.0


class _RecordingNativeSimulator:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def run(self, *args: object) -> _FakeNativeStateVector:
        self.calls.append(args)
        return _FakeNativeStateVector()


def test_initial_state_protocol_normalizes_to_typed_native_arguments() -> None:
    simulator = Simulator(device="cpu", precision="f32")
    initial_state = simulator._prepare_initial_state(CircuitBuilder(1).build(), None)

    assert initial_state.kind is InitialStateKind.ZERO
    assert initial_state.native_args() == ("zero", 0, None, None)


def test_basis_initial_state_is_forwarded_after_python_normalization() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "metal"
    simulator._precision = "f32"
    simulator._native = native

    simulator.run(CircuitBuilder(2).build(), initial_state=2)

    assert native.calls[0][1:] == ("basis", 2, None, None)


def test_contiguous_statevector_is_readonly_at_the_native_boundary() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "metal"
    simulator._precision = "f32"
    simulator._native = native

    initial = np.array([0, 1], dtype=np.complex64)
    simulator.run(CircuitBuilder(1).build(), initial_state=initial)

    kind, basis_index, state32, state64 = native.calls[0][1:]
    assert kind == "f32_statevector"
    assert basis_index == 0
    assert isinstance(state32, np.ndarray)
    assert state32.dtype == np.complex64
    assert state32.flags.c_contiguous
    assert state32.flags.writeable is False
    assert initial.flags.writeable is True
    assert state64 is None
    np.testing.assert_array_equal(state32, initial)


def test_noncontiguous_statevector_is_copied_once_to_readonly_payload() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "metal"
    simulator._precision = "f32"
    simulator._native = native

    base = np.array([1, 0, 0, 0], dtype=np.complex64)
    initial = base[::2]
    assert initial.shape == (2,)
    assert initial.flags.c_contiguous is False

    simulator.run(CircuitBuilder(1).build(), initial_state=initial)

    payload = native.calls[0][3]
    assert isinstance(payload, np.ndarray)
    assert payload.flags.c_contiguous
    assert payload.flags.writeable is False
    assert not np.shares_memory(payload, initial)


def test_initial_state_validation_is_delegated_after_protocol_normalization() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "cpu"
    simulator._precision = "f32"
    simulator._native = native

    requests = (
        4,
        np.array([1, 0, 0, 0], dtype=np.complex64),
        np.array([np.nan, 0], dtype=np.complex64),
        np.array([1, 1], dtype=np.complex64),
    )
    for initial_state in requests:
        simulator.run(CircuitBuilder(1).build(), initial_state=initial_state)

    assert len(native.calls) == len(requests)
    assert native.calls[0][1:3] == ("basis", 4)
    assert native.calls[1][1] == "f32_statevector"
    assert native.calls[2][1] == "f32_statevector"
    assert native.calls[3][1] == "f32_statevector"


def test_initial_state_rank_is_rejected_before_native_protocol_extraction() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "cpu"
    simulator._precision = "f32"
    simulator._native = native

    with pytest.raises(InvalidCircuitError, match="initial_state shape must be"):
        simulator.run(
            CircuitBuilder(1).build(),
            initial_state=np.array([[1, 0]], dtype=np.complex64),
        )

    assert native.calls == []


@pytest.mark.parametrize("misreported", ["rank", "dtype"])
def test_ndarray_subclass_metadata_is_rechecked_before_native_execution(misreported: str) -> None:
    class MisreportedRank(np.ndarray):
        @property
        def ndim(self) -> int:
            return 1

    class MisreportedDtype(np.ndarray):
        @property
        def dtype(self) -> np.dtype:
            return np.dtype(np.complex128)

    if misreported == "rank":
        initial = np.array([[1, 0]], dtype=np.complex64).view(MisreportedRank)
    else:
        initial = np.array([1, 0], dtype=np.complex64).view(MisreportedDtype)
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "cpu"
    simulator._precision = "f32"
    simulator._native = native

    with pytest.raises(InvalidCircuitError) as caught:
        simulator.run(CircuitBuilder(1).build(), initial_state=initial)

    assert caught.value.error_code == "invalid_input"
    assert native.calls == []


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("readonly", [False, True])
def test_mismatched_statevector_dtype_reaches_native_validation_without_copy(
    precision: str, strided: bool, readonly: bool
) -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "metal"
    simulator._precision = precision
    simulator._native = native

    dtype = np.complex128 if precision == "f32" else np.complex64
    backing = np.array([0, 0, 0, 1] if strided else [1, 0], dtype=dtype)
    initial = backing[::-2] if strided else backing
    if readonly:
        initial.flags.writeable = False
    simulator.run(CircuitBuilder(1).build(), initial_state=initial)

    kind, basis_index, state32, state64 = native.calls[0][1:]
    assert kind == ("f64_statevector" if precision == "f32" else "f32_statevector")
    assert basis_index == 0
    payload = state64 if precision == "f32" else state32
    assert (state32 if precision == "f32" else state64) is None
    assert payload.dtype == dtype
    assert np.shares_memory(payload, initial)
    assert payload.strides == initial.strides
    assert payload.flags.writeable is False
    assert initial.flags.writeable is (not readonly)
    assert backing.flags.writeable is (strided or not readonly)
    np.testing.assert_array_equal(payload, initial)


def test_unsupported_initial_state_type_is_rejected_before_native_run() -> None:
    native = _RecordingNativeSimulator()
    simulator = Simulator.__new__(Simulator)
    simulator._device = "metal"
    simulator._precision = "f32"
    simulator._native = native

    with pytest.raises(UnsupportedCapabilityError, match="unsupported initial_state type"):
        simulator.run(CircuitBuilder(1).build(), initial_state=object())
    assert native.calls == []


def test_little_endian_basis_initial_state_is_accepted() -> None:
    state = Simulator(device="cpu").run(CircuitBuilder(2).x(0).build(), initial_state=2)

    np.testing.assert_allclose(state.to_numpy(), np.array([0, 0, 0, 1], dtype=np.complex64))


@pytest.mark.parametrize(
    ("initial_state", "error_type", "error_code"),
    [
        (-1, InvalidCircuitError, "invalid_input"),
        (4, InvalidCircuitError, "invalid_input"),
        (True, InvalidCircuitError, "invalid_input"),
        ("01", UnsupportedCapabilityError, "unsupported_capability"),
    ],
)
def test_invalid_basis_initial_state_has_typed_error(
    initial_state: object,
    error_type: type[ValueError],
    error_code: str,
) -> None:
    with pytest.raises(error_type) as raised:
        Simulator(device="cpu").run(CircuitBuilder(2).build(), initial_state=initial_state)
    assert raised.value.error_code == error_code
    assert raised.value.category == ("invalid" if error_code == "invalid_input" else "unsupported")


def test_precision_matched_statevector_is_copied_for_cpu_execution() -> None:
    initial = np.array([0, 1], dtype=np.complex64)
    state = Simulator(device="cpu").run(CircuitBuilder(1).h(0).build(), initial_state=initial)
    initial[:] = 0

    np.testing.assert_allclose(
        state.to_numpy(),
        np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64),
        atol=1e-5,
        rtol=1e-5,
    )


def test_large_valid_f32_statevector_initial_state_is_accepted() -> None:
    rng = np.random.default_rng(123)
    initial = (rng.normal(size=1 << 18) + 1j * rng.normal(size=1 << 18)).astype(np.complex64)
    initial /= np.sqrt(np.sum(np.abs(initial) ** 2, dtype=np.float64))
    initial = initial.astype(np.complex64)

    state = Simulator(device="cpu").run(CircuitBuilder(18).build(), initial_state=initial)

    assert state.to_numpy().dtype == np.complex64


def test_f64_statevector_initial_state_uses_complex128() -> None:
    initial = np.array([0, 1], dtype=np.complex128)
    state = Simulator(device="cpu", precision="f64").run(
        CircuitBuilder(1).h(0).build(), initial_state=initial
    )

    assert state.to_numpy().dtype == np.complex128
    np.testing.assert_allclose(
        state.to_numpy(),
        np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("initial_state", "message", "error_type", "error_code"),
    [
        (
            np.array([[1, 0]], dtype=np.complex64),
            "initial_state shape must be",
            InvalidCircuitError,
            "invalid_input",
        ),
        (
            np.array([1, 0, 0, 0], dtype=np.complex64),
            "initial_state shape must be",
            InvalidCircuitError,
            "invalid_input",
        ),
        (
            np.array([1, 0], dtype=np.complex128),
            "initial_state dtype must match precision",
            UnsupportedCapabilityError,
            "unsupported_capability",
        ),
        (
            np.array([1, 0], dtype=object),
            "initial_state dtype must match precision",
            UnsupportedCapabilityError,
            "unsupported_capability",
        ),
        (
            np.array([np.nan, 0], dtype=np.complex64),
            "initial_state values must be finite",
            InvalidCircuitError,
            "invalid_input",
        ),
        (
            np.array([1, 1], dtype=np.complex64),
            "initial_state must be normalized",
            InvalidCircuitError,
            "invalid_input",
        ),
    ],
)
def test_invalid_statevector_initial_state_has_typed_error(
    initial_state: np.ndarray,
    message: str,
    error_type: type[ValueError],
    error_code: str,
) -> None:
    with pytest.raises(error_type, match=message) as raised:
        Simulator(device="cpu").run(CircuitBuilder(1).build(), initial_state=initial_state)
    assert raised.value.error_code == error_code
