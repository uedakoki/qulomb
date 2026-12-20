"""Public statevector wrapper around native simulator output."""

from __future__ import annotations

import numpy as np

from ._error_translation import raise_public_native_error
from ._native import NativeStateVector


class StateVector:
    """Host-materialized result of `Simulator.run`, with no explicit close.

    GPU readback has completed before this object is returned. See the
    [result ownership contract](https://github.com/uedakoki/qulomb/blob/main/docs/api_reference.md).
    """

    def __init__(self, native: NativeStateVector) -> None:
        """Wrap a native statevector handle.

        @private
        """
        self._native = native

    def to_numpy(self) -> np.ndarray:
        """Return an independent writable amplitude copy, shape `(2**n,)`.

        Dtype is `complex64` / `complex128` for `f32` / `f64`; index bit 0 is
        qubit 0. Mutating the array leaves this state and its views unchanged.
        """
        return self._native.to_numpy()

    def _to_reusable_numpy(self, n_qubits: int) -> np.ndarray:
        """Return an owned copy checked for same-precision QURI re-entry."""
        try:
            return self._native.to_reusable_numpy(n_qubits)
        except (RuntimeError, MemoryError, ValueError) as exc:
            raise_public_native_error(exc)

    def to_numpy_view(self) -> np.ndarray:
        """Return a readonly zero-copy view of host amplitude storage.

        Shape, dtype, and ordering match `to_numpy`. The view retains its native
        storage owner and stays valid after this `StateVector` is deleted.
        """
        return self._native.to_numpy_view()

    def probabilities(self) -> np.ndarray:
        """Return independent basis probabilities, shape `(2**n,)`.

        Dtype is `float32` / `float64` for `f32` / `f64`; this is a host array.
        """
        return self._native.probabilities()

    def norm(self) -> float:
        """Return total probability mass `sum(abs(a)**2)`, the squared L2 norm."""
        return float(self._native.norm())

    def _host_device_transfer_seconds(self) -> float:
        """Return backend readback time for internal benchmark instrumentation."""
        return float(self._native.host_device_transfer_seconds())

    def _kernel_dispatch_count(self) -> int | None:
        """Return backend dispatch count for internal benchmark instrumentation."""
        getter = getattr(self._native, "kernel_dispatch_count", None)
        if getter is None:
            return None
        value = getter()
        return None if value is None else int(value)
