"""Error types for the QURI Parts adapter layer."""

from numbers import Integral
from struct import calcsize

from qulomb import (
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
)

_PORTABLE_USIZE_MAX = (1 << (calcsize("P") * 8)) - 1
_UINT64_MAX = (1 << 64) - 1


def _safe_value_summary(
    value: object,
    *,
    fallback: str = "<unrepresentable value>",
    use_object_repr: bool = False,
) -> str:
    """Return a stable diagnostic summary for a hostile foreign value.

    Adapter boundaries must not invoke a second user-defined formatting hook
    after ``repr`` fails.  The operator boundary historically used the
    object's builtin representation as a final fallback, so that behavior is
    opt-in rather than silently changing the existing conversion messages.
    """
    try:
        return str.__str__(repr(value))
    except Exception:  # noqa: BLE001 - foreign payloads may reject repr entirely
        if use_object_repr:
            try:
                return object.__repr__(value)
            except Exception:  # noqa: BLE001 - preserve a deterministic fallback
                pass
        return fallback


def _safe_index_summary(index: int) -> str:
    """Return an index summary without leaking Python's huge-int limit error."""
    try:
        return str(index)
    except ValueError:
        sign = "negative" if index < 0 else "non-negative"
        return f"<{sign} integer; bit length={index.bit_length()}>"


class BackendContractError(ExecutionError):
    """Raised when a backend violates an adapter-facing execution contract."""


class CircuitConversionError(InvalidCircuitError):
    """Base class for QURI circuit conversion failures."""


class UnsupportedGateError(CircuitConversionError):
    """Raised when a QURI circuit contains an unsupported gate."""

    _default_error_code = "unsupported_capability"


class OperatorConversionError(InvalidCircuitError):
    """Base class for QURI operator conversion failures."""


class SamplerInputError(InvalidCircuitError):
    """Raised when a QURI sampler input violates the public contract."""


class UnsupportedOperatorError(OperatorConversionError):
    """Raised when an operator input cannot be converted."""

    _default_error_code = "unsupported_capability"


class UnsupportedStateError(UnsupportedCapabilityError, TypeError):
    """Raised when an estimator state is outside the MVP contract."""


def _invalid_sampler_shots(
    shots: object,
    *,
    reason: str = "non-negative integer",
) -> SamplerInputError:
    """Build the shared public error for an invalid sampler shot count."""
    return SamplerInputError(
        f"invalid sampler shots {_safe_value_summary(shots)}: expected {reason}"
    )


def _validate_sampler_shots(shots: object) -> int:
    """Normalize a public sampler shot count at the adapter boundary."""
    try:
        is_supported_shots = not isinstance(shots, bool) and isinstance(shots, Integral)
    except Exception:  # noqa: BLE001 - hostile external values must not leak raw instance errors
        raise _invalid_sampler_shots(shots) from None
    if not is_supported_shots:
        raise _invalid_sampler_shots(shots)
    try:
        normalized_shots = int(shots)
    except Exception:  # noqa: BLE001 - hostile virtual integrals must not leak raw conversion errors
        raise _invalid_sampler_shots(shots) from None
    if normalized_shots < 0:
        raise _invalid_sampler_shots(normalized_shots)
    if normalized_shots > _PORTABLE_USIZE_MAX:
        raise _invalid_sampler_shots(
            normalized_shots,
            reason=f"non-negative integer up to {_PORTABLE_USIZE_MAX}",
        )
    return normalized_shots


def _invalid_sampler_seed(seed: object) -> SamplerInputError:
    """Build the shared public error for an invalid shot-runner seed."""
    return SamplerInputError(
        f"invalid sampler seed {_safe_value_summary(seed)}: expected None or a uint64 integer"
    )


def _validate_sampler_seed(seed: object) -> int | None:
    """Normalize a shot-runner seed before circuit or backend execution."""
    if seed is None:
        return None
    try:
        is_supported_seed = not isinstance(seed, bool) and isinstance(seed, Integral)
    except Exception:  # noqa: BLE001 - hostile external values must not leak raw instance errors
        raise _invalid_sampler_seed(seed) from None
    if not is_supported_seed:
        raise _invalid_sampler_seed(seed)
    try:
        normalized_seed = int(seed)
    except Exception:  # noqa: BLE001 - hostile virtual integrals must normalize at the boundary
        raise _invalid_sampler_seed(seed) from None
    if normalized_seed < 0 or normalized_seed > _UINT64_MAX:
        raise _invalid_sampler_seed(normalized_seed)
    return normalized_seed
