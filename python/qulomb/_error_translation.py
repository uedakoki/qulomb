"""Private translation of native bridge errors to public Qulomb errors."""

from __future__ import annotations

from typing import NoReturn

from .errors import (
    CORE_ERROR_CODES,
    MAX_RESOURCE_BYTES,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    UnsupportedCapabilityError,
    category_for_code,
)


def _safe_exception_message(exc: BaseException) -> str:
    try:
        return str(exc)
    except Exception:  # noqa: BLE001 - foreign exceptions may reject stringification
        return "<unavailable error message>"


def native_error_code(exc: BaseException) -> str | None:
    """Read the allowlisted native error discriminator."""
    try:
        value = getattr(exc, "error_code", None)
    except Exception:  # noqa: BLE001 - foreign exceptions may reject attribute access
        return None
    return value if isinstance(value, str) and value in CORE_ERROR_CODES else None


def _native_capability_code(exc: BaseException) -> str | None:
    try:
        value = getattr(exc, "capability_code", None)
    except Exception:  # noqa: BLE001 - foreign exceptions may reject attribute access
        return None
    return value if isinstance(value, str) else None


def _native_resource_bytes(exc: BaseException, name: str) -> int | None:
    """Read only portable u64 resource metadata from a native exception."""
    try:
        value = getattr(exc, name, None)
    except Exception:  # noqa: BLE001 - foreign exceptions may reject attribute access
        return None
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= MAX_RESOURCE_BYTES:
        return value
    return None


def raise_public_native_error(exc: BaseException) -> NoReturn:
    """Translate native exceptions without leaking backend implementation details."""
    message = _safe_exception_message(exc)
    code = native_error_code(exc)
    if code is None:
        # Native exceptions without the structured discriminator are contract
        # violations. Never infer taxonomy by parsing human-readable text.
        code = (
            "resource_allocation_failed"
            if isinstance(exc, MemoryError)
            else "backend_execution_failed"
        )

    # Do not expose allocator/backend source text.  PyO3 already sanitizes its
    # messages, and this guard also covers fake/legacy native implementations.
    if code == "backend_execution_failed":
        message = "backend execution failed"
    elif code == "resource_limit_exceeded":
        message = "resource limit exceeded"
    elif code == "resource_allocation_failed":
        message = "resource allocation failed"
    elif code == "unsupported_capability" and not message.startswith(
        ("unsupported device: ", "unsupported precision: ", "unsupported capability: ")
    ):
        message = "unsupported capability"
    elif code == "device_unavailable" and not message.startswith("device unavailable:"):
        message = "device unavailable"

    if code == "device_unavailable":
        raise DeviceUnavailableError(
            message,
            error_code=code,
            category=category_for_code(code),
        ) from exc
    if code == "unsupported_capability":
        raise UnsupportedCapabilityError(
            message,
            capability_code=_native_capability_code(exc),
            error_code=code,
            category=category_for_code(code),
        ) from exc
    if code == "invalid_input":
        raise InvalidCircuitError(
            message,
            error_code=code,
            category=category_for_code(code),
        ) from exc
    requested_bytes = _native_resource_bytes(exc, "requested_bytes")
    limit_bytes = _native_resource_bytes(exc, "limit_bytes")
    raise ExecutionError(
        message,
        error_code=code,
        category=category_for_code(code),
        requested_bytes=requested_bytes,
        limit_bytes=limit_bytes,
    ) from exc
