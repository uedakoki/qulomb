"""Public exception types for Qulomb's Python API."""

from typing import Any, SupportsIndex, cast

# These identifiers mirror ``CoreErrorCode`` at the PyO3 boundary.  Keep the
# values as plain strings: callers may persist or route them without importing
# the native extension.
CORE_ERROR_CODES = frozenset(
    {
        "invalid_input",
        "unsupported_capability",
        "resource_limit_exceeded",
        "resource_allocation_failed",
        "device_unavailable",
        "backend_execution_failed",
    }
)

MAX_RESOURCE_BYTES = (1 << 64) - 1

_ERROR_CATEGORIES = {
    "invalid_input": "invalid",
    "unsupported_capability": "unsupported",
    "resource_limit_exceeded": "resource",
    "resource_allocation_failed": "resource",
    "device_unavailable": "device",
    "backend_execution_failed": "runtime",
}


def category_for_code(error_code: str) -> str:
    """Return the stable broad category for a core error code."""
    return _ERROR_CATEGORIES.get(error_code, "runtime")


class _CanonicalErrorMetadata:
    """Implement the shared, allowlisted exception pickle boundary."""

    def __reduce_ex__(self, protocol: SupportsIndex) -> tuple[Any, ...]:
        """Reduce to constructor arguments and allowlisted primitive state."""
        del protocol
        error = cast(BaseException, self)
        return (
            type(self),
            _safe_exception_args(error),
            _pickle_state(error),
        )


class _PublicErrorMetadata(_CanonicalErrorMetadata):
    """Attach structured metadata while retaining built-in exception bases."""

    _default_error_code = "backend_execution_failed"

    def __init__(
        self,
        *args: object,
        error_code: str | None = None,
        category: str | None = None,
        requested_bytes: object | None = None,
        limit_bytes: object | None = None,
        capability_code: object | None = None,
    ) -> None:
        try:
            normalized_message = "" if not args else str(args[0])
        except Exception:  # noqa: BLE001 - hostile foreign errors must not leak
            normalized_message = "<unavailable error message>"
        if len(args) > 1:
            try:
                normalized_message = str(args)
            except Exception:  # noqa: BLE001 - hostile foreign errors must not leak
                normalized_message = "<unavailable error message>"
        normalized_code = error_code or self._default_error_code
        if normalized_code not in CORE_ERROR_CODES:
            normalized_code = self._default_error_code
        self.message = normalized_message
        self.error_code = normalized_code
        expected_category = category_for_code(normalized_code)
        self.category = (
            category
            if type(category) is str and category == expected_category
            else expected_category
        )
        # Resource metadata is deliberately validated at the public boundary.
        # Do not preserve arbitrary foreign attributes (including bools or
        # values outside the portable u64 contract) in a machine-facing error.
        self.requested_bytes = _resource_bytes_or_none(requested_bytes)
        self.limit_bytes = _resource_bytes_or_none(limit_bytes)
        self.capability_code = _capability_code_or_none(capability_code)
        # ``self`` is a mixin over both ValueError and RuntimeError; cast to
        # the common built-in base so the original argument tuple is retained.
        BaseException.__init__(cast(BaseException, self), *args)


class InvalidCircuitError(_PublicErrorMetadata, ValueError):
    """Raised when a circuit violates the public API contract."""

    _default_error_code = "invalid_input"


class UnsupportedCapabilityError(_PublicErrorMetadata, ValueError):
    """Raised when an input requests a capability outside the public contract."""

    _default_error_code = "unsupported_capability"


class DeviceUnavailableError(_PublicErrorMetadata, RuntimeError):
    """Raised when a requested execution device is unavailable."""

    _default_error_code = "device_unavailable"


class UnsupportedDeviceError(UnsupportedCapabilityError):
    """Raised when a requested execution device is not supported."""


class ExecutionError(_PublicErrorMetadata, RuntimeError):
    """Raised when backend execution fails after validation succeeds."""

    _default_error_code = "backend_execution_failed"


def _resource_bytes_or_none(value: object | None) -> int | None:
    """Return a portable non-negative u64 resource value, otherwise ``None``."""
    if type(value) is int and 0 <= value <= MAX_RESOURCE_BYTES:
        return value
    return None


def _capability_code_or_none(value: object | None) -> str | None:
    """Return a portable capability identifier or ``None``."""
    return value if type(value) is str else None


def _is_pickle_primitive(value: object) -> bool:
    """Return whether *value* is an exact, non-container primitive type."""
    return type(value) in {type(None), bool, int, float, str, bytes}


def _safe_exception_args(error: BaseException) -> tuple[object, ...]:
    """Read constructor args without invoking user-defined attribute hooks."""
    try:
        args = cast(tuple[object, ...], error.args)
    except Exception:  # noqa: BLE001 - malformed foreign state is not serialized
        return ()
    if type(args) is not tuple or not all(_is_pickle_primitive(arg) for arg in args):
        # Constructor semantics for ordinary primitive arguments are preserved.
        # Unsupported foreign objects are intentionally omitted from the schema.
        try:
            message = vars(error).get("message")
        except Exception:  # noqa: BLE001 - malformed foreign state is not serialized
            return ()
        return (message,) if type(message) is str and message else ()
    return args


def _pickle_state(error: BaseException) -> dict[str, object]:
    """Return normalized public metadata without serializing foreign objects."""
    attributes = vars(error)
    args = _safe_exception_args(error)
    message = attributes.get("message")
    if type(message) is not str:
        message = "" if not args else str(args[0]) if len(args) == 1 else str(args)
    error_code = attributes.get("error_code")
    if type(error_code) is not str or error_code not in CORE_ERROR_CODES:
        error_code = cast(Any, type(error))._default_error_code
    return {
        "message": message,
        "error_code": error_code,
        "category": category_for_code(error_code),
        "requested_bytes": _resource_bytes_or_none(attributes.get("requested_bytes")),
        "limit_bytes": _resource_bytes_or_none(attributes.get("limit_bytes")),
        "capability_code": _capability_code_or_none(attributes.get("capability_code")),
    }
