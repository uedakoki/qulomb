"""Private Python-side normalization for the simulator/native boundary."""

from __future__ import annotations

import sys
from operator import index
from typing import NoReturn, SupportsIndex, cast

import numpy as np

from ._protocols import InitialStateKind, InitialStateSpec, Precision
from .errors import (
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
    category_for_code,
)


class _SimulatorInputNormalizer:
    """Normalize Python protocol values into typed native simulator payloads.

    This owner deliberately performs only boundary normalization.  The core
    execution plan remains responsible for circuit-width-derived cardinality,
    basis range, finite values, normalization, and capability/resource
    precedence.
    """

    __slots__ = ("_precision",)

    def __init__(self, precision: Precision | str) -> None:
        self._precision = Precision(precision)

    @staticmethod
    def normalize_integer(
        value: object,
        *,
        name: str,
        minimum: int = 0,
        maximum: int = sys.maxsize,
    ) -> int:
        """Normalize one integer protocol value without accepting ``bool``."""
        if isinstance(value, bool):
            raise InvalidCircuitError(f"{name} must be an integer", error_code="invalid_input")
        try:
            normalized = index(cast(SupportsIndex, value))
        except Exception:  # noqa: BLE001 - hostile ``__index__`` implementations.
            raise InvalidCircuitError(
                f"{name} must be an integer", error_code="invalid_input"
            ) from None
        if normalized < minimum or normalized > maximum:
            raise InvalidCircuitError(f"{name} out of range", error_code="invalid_input")
        return normalized

    def normalize_initial_state(self, initial_state: object) -> InitialStateSpec:
        """Normalize initial-state representation before the native call.

        Only Python/NumPy protocol details are handled here.  The native core
        validates statevector cardinality, basis range, finiteness, norm, and
        backend capability after receiving this typed payload.
        """
        if initial_state is None:
            return InitialStateSpec(InitialStateKind.ZERO)
        if isinstance(initial_state, bool):
            raise InvalidCircuitError(
                "initial_state basis index must be an integer",
                error_code="invalid_input",
            )
        if isinstance(initial_state, np.ndarray):
            return self._normalize_statevector(initial_state)

        try:
            basis_index = index(cast(SupportsIndex, initial_state))
        except TypeError:
            raise UnsupportedCapabilityError(
                "unsupported initial_state type",
                error_code="unsupported_capability",
            ) from None
        except Exception:  # noqa: BLE001 - hostile ``__index__`` implementations.
            raise InvalidCircuitError(
                "initial_state basis index must be an integer",
                error_code="invalid_input",
            ) from None

        # The Python boundary can only enforce the range representable by the
        # native integer protocol.  The circuit-width-derived basis range is
        # checked by the core execution plan.
        normalized_basis_index = self.normalize_integer(
            basis_index,
            name="initial_state basis index",
            maximum=sys.maxsize,
        )
        return InitialStateSpec(
            InitialStateKind.BASIS,
            basis_index=normalized_basis_index,
        )

    def _normalize_statevector(self, array: np.ndarray) -> InitialStateSpec:
        """Make a readonly payload, borrowing mismatches for native validation."""
        try:
            ndim = array.ndim
        except Exception:  # noqa: BLE001 - hostile ndarray metadata.
            raise InvalidCircuitError(
                "initial_state shape must be (2**n,)",
                error_code="invalid_input",
            ) from None
        if type(ndim) is not int or ndim != 1:
            raise InvalidCircuitError(
                "initial_state shape must be (2**n,)",
                error_code="invalid_input",
            )

        expected_dtype = (
            np.dtype(np.complex64) if self._precision is Precision.F32 else np.dtype(np.complex128)
        )
        try:
            dtype = np.dtype(array.dtype)
            dtype_matches = bool(dtype == expected_dtype)
        except Exception:  # noqa: BLE001 - hostile ndarray metadata.
            raise InvalidCircuitError(
                "initial_state dtype metadata is invalid",
                error_code="invalid_input",
            ) from None
        if dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise UnsupportedCapabilityError(
                "initial_state dtype must match precision",
                error_code="unsupported_capability",
            )

        try:
            # Borrow mismatches with their strides: native validation rejects
            # invalid values and precision before allocating. Matched inputs
            # keep their existing C-contiguous normalization. The final view
            # owns readonly metadata without changing caller writeability.
            statevector = np.asarray(array, order="C" if dtype_matches else None)
            if type(statevector) is not np.ndarray:
                raise ValueError("normalized initial_state is not a NumPy array")
            if statevector.ndim != 1 or statevector.dtype != dtype:
                raise ValueError("normalized initial_state metadata is invalid")
            if dtype_matches and not statevector.flags.c_contiguous:
                raise ValueError("initial_state array must be C-contiguous")
            statevector = statevector.view()
            statevector.flags.writeable = False
        except MemoryError as exc:
            _raise_resource_allocation_error(exc)
        except Exception:  # noqa: BLE001 - hostile ndarray conversion metadata.
            raise InvalidCircuitError(
                "initial_state array must be C-contiguous",
                error_code="invalid_input",
            ) from None

        # Preserve the input dtype so native validation can reject shape,
        # finite values, and norm before checking the requested precision.
        kind = (
            InitialStateKind.F32_STATEVECTOR
            if dtype == np.dtype(np.complex64)
            else InitialStateKind.F64_STATEVECTOR
        )
        return InitialStateSpec(kind, statevector=statevector)


def _raise_resource_allocation_error(exc: MemoryError) -> NoReturn:
    """Translate host-side normalization allocation failure."""
    raise ExecutionError(
        "resource allocation failed",
        error_code="resource_allocation_failed",
        category=category_for_code("resource_allocation_failed"),
    ) from exc
