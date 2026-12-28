"""Private prepared-state lifecycle, reduction, and accounting bridge."""

from __future__ import annotations

from contextlib import suppress

from ._error_translation import raise_public_native_error as _raise_public_native_error
from ._native import NativePreparedState
from .errors import InvalidCircuitError


class _PreparedState:
    """Private reusable backend state; never part of the public API."""

    __slots__ = ("_metal_n_qubits", "_native")

    def __init__(self, native: NativePreparedState, *, metal_n_qubits: int | None = None) -> None:
        self._native = native
        self._metal_n_qubits = metal_n_qubits

    def _validate_metal_z_terms(
        self, z_qubit_terms: tuple[tuple[int, ...], ...], *, minimum_terms: int
    ) -> None:
        if self._metal_n_qubits is not None and (
            type(self._metal_n_qubits) is not int
            or self._metal_n_qubits <= 0
            or len(z_qubit_terms) < minimum_terms
            or not _prepared_z_terms_are_valid(self._metal_n_qubits, z_qubit_terms)
        ):
            raise InvalidCircuitError(
                "Metal prepared reduction requires a nonempty batch of unique integer qubit terms",
                error_code="invalid_input",
            )

    def _inner_product(self, bra: _PreparedState) -> complex:
        try:
            values, *_ = self._native.inner_product(bra._native)
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        real, imag = values
        return complex(real, imag)

    def _single_term_z_expectation(
        self, z_qubits: tuple[int, ...]
    ) -> tuple[float, float, int, int, int]:
        self._validate_metal_z_terms((z_qubits,), minimum_terms=1)
        try:
            values, transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes = (
                self._native.single_term_z_expectation(list(z_qubits))
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        if len(values) != 1:
            raise InvalidCircuitError(
                "prepared single-term reduction returned an invalid payload",
                error_code="invalid_input",
            )
        return values[0], transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes

    def _multi_term_z_expectations(
        self, z_qubit_terms: tuple[tuple[int, ...], ...]
    ) -> tuple[tuple[float, ...], float, int, int, int]:
        self._validate_metal_z_terms(z_qubit_terms, minimum_terms=2)
        try:
            native_terms = [list(term) for term in z_qubit_terms]
            values, transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes = (
                self._native.multi_term_z_expectations(native_terms)
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        if len(values) != len(z_qubit_terms):
            raise InvalidCircuitError(
                "prepared multi-term reduction returned an invalid payload",
                error_code="invalid_input",
            )
        return tuple(values), transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes

    def _general_pauli_expectations(
        self, terms: tuple[tuple[tuple[str, int], ...], ...]
    ) -> tuple[tuple[float, ...], float, int, int, int]:
        try:
            values, transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes = (
                self._native.general_pauli_expectations([list(term) for term in terms])
            )
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        if len(values) != len(terms):
            raise InvalidCircuitError(
                "prepared general-Pauli reduction returned an invalid payload",
                error_code="invalid_input",
            )
        return tuple(values), transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes

    def _marginal_probabilities(
        self, subset: tuple[int, ...]
    ) -> tuple[tuple[float, ...], float, int, int, int]:
        try:
            values, transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes = (
                self._native.marginal_probabilities(list(subset))
            )
        except (RuntimeError, MemoryError) as exc:
            _raise_public_native_error(exc)
        except ValueError as exc:
            # Only PyO3 argument conversion uses the unstructured index error.
            # A native discriminator, even an unknown one, goes through the translator.
            try:
                code = getattr(exc, "error_code", None)
            except Exception:  # noqa: BLE001 - an unreadable native error is not an index error
                _raise_public_native_error(exc)
            if code is not None:
                _raise_public_native_error(exc)
            raise InvalidCircuitError(
                "marginal probability subset must contain integer qubit indices",
                error_code="invalid_input",
            ) from exc
        except OverflowError as exc:
            raise InvalidCircuitError(
                "marginal probability subset qubit index is out of range",
                error_code="invalid_input",
            ) from exc
        return tuple(values), transfer_seconds, transfer_bytes, dispatch_count, temporary_bytes

    def _accounting(self) -> dict[str, int | float]:
        try:
            (
                required_bytes,
                persistent_bytes,
                temporary_bytes,
                estimated_peak_bytes,
                estimated_readback_bytes,
                actual_readback_bytes,
                transfer_seconds,
            ) = self._native.accounting()
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)
        return {
            "required_bytes": required_bytes,
            "persistent_bytes": persistent_bytes,
            "temporary_bytes": temporary_bytes,
            "estimated_peak_bytes": estimated_peak_bytes,
            "estimated_readback_bytes": estimated_readback_bytes,
            "actual_readback_bytes": actual_readback_bytes,
            "host_device_transfer_seconds": transfer_seconds,
        }

    def _run_no_readback(self) -> None:
        try:
            self._native.run_no_readback()
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def close(self) -> None:
        """Close this private handle; repeated calls are successful."""
        try:
            self._native.close()
        except (RuntimeError, MemoryError, ValueError) as exc:
            _raise_public_native_error(exc)

    def dispose(self) -> None:
        """Compatibility alias for :meth:`close`."""
        self.close()

    def __enter__(self) -> _PreparedState:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: object,
    ) -> None:
        if exc_type is None:
            self.close()
            return
        # Cleanup must not replace the exception raised by the body.
        with suppress(BaseException):
            self.close()

    def __del__(self) -> None:
        # Finalizers are a best-effort fallback for private owners.
        with suppress(BaseException):
            self.close()


def _prepared_z_terms_are_valid(n_qubits: int, z_qubit_terms: tuple[tuple[int, ...], ...]) -> bool:
    """Validate the prepared Metal all-Z shape without broadening the public API."""
    if not z_qubit_terms:
        return False
    for term in z_qubit_terms:
        if any(type(qubit) is not int or qubit < 0 or qubit >= n_qubits for qubit in term):
            return False
        if len(set(term)) != len(term):
            return False
    return True
