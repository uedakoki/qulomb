"""Operator conversion helpers for QURI Parts interoperability."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from struct import calcsize
from typing import Any, Protocol, cast

import numpy as np
from quri_parts.core.operator import SinglePauli

from .errors import (
    OperatorConversionError,
    UnsupportedOperatorError,
)
from .errors import (
    _safe_index_summary as _shared_safe_index_summary,
)
from .errors import (
    _safe_value_summary as _shared_safe_value_summary,
)


class PauliLike(Protocol):
    """Minimal Pauli payload consumed during conversion."""

    name: str


type PauliLabelLike = tuple[tuple[int, PauliLike], ...]

_SUPPORTED_PAULI_NAMES = frozenset({"I", "X", "Y", "Z"})
_X, _Y, _Z = SinglePauli.X, SinglePauli.Y, SinglePauli.Z
_X_NAME, _Y_NAME, _Z_NAME = _X.name, _Y.name, _Z.name
_USIZE_MAX = (1 << (calcsize("P") * 8)) - 1


@dataclass(frozen=True)
class PauliOperator:
    """Normalized sparse Pauli operator used by the adapter layer."""

    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...]


def _safe_value_summary(value: object) -> str:
    """Preserve the operator boundary's final builtin-repr fallback."""
    return _shared_safe_value_summary(
        value,
        fallback="unrepresentable value",
        use_object_repr=True,
    )


def _safe_index_summary(index: int) -> str:
    return _shared_safe_index_summary(index)


def _normalize_pauli_index(index: object) -> int:
    if type(index) is int and 0 <= index <= _USIZE_MAX:
        return index

    summary = _safe_value_summary(index)

    try:
        is_integral = isinstance(index, Integral)
        is_bool = isinstance(index, bool)
    except Exception:  # noqa: BLE001 - hostile payloads must not leak raw instance errors.
        raise OperatorConversionError(
            f"invalid Pauli index {summary}: expected integer; integer check failed"
        ) from None

    if not is_integral or is_bool:
        raise OperatorConversionError(f"invalid Pauli index {summary}: expected integer")

    try:
        normalized_index = int(index)
    except Exception:  # noqa: BLE001 - hostile payloads must not leak raw conversion errors.
        raise OperatorConversionError(
            f"invalid Pauli index {summary}: expected non-negative integer; "
            "integer normalization failed"
        ) from None

    if normalized_index < 0:
        raise OperatorConversionError(
            "invalid Pauli index "
            f"{_safe_index_summary(normalized_index)}: expected non-negative integer"
        )
    if normalized_index > _USIZE_MAX:
        raise OperatorConversionError(
            "invalid Pauli index "
            f"{_safe_index_summary(normalized_index)}: expected an integer in the portable "
            f"usize range [0, {_USIZE_MAX}]"
        )

    return normalized_index


def _normalize_pauli_name(pauli: PauliLike) -> str:
    # SinglePauli is an IntEnum, so equal values need not be canonical members.
    if pauli is _X:
        return _X_NAME
    if pauli is _Y:
        return _Y_NAME
    if pauli is _Z:
        return _Z_NAME

    try:
        name = pauli.name
    except Exception:  # noqa: BLE001 - hostile payloads must not leak raw attribute errors.
        raise OperatorConversionError("invalid Pauli label payload") from None

    if type(name) is str and name in _SUPPORTED_PAULI_NAMES:
        return name

    try:
        is_name_str = isinstance(name, str)
    except Exception:  # noqa: BLE001 - hostile payloads must not leak raw instance errors.
        summary = _safe_value_summary(name)
        raise UnsupportedOperatorError(f"unsupported Pauli operator: {summary}") from None

    normalized_name = str.__str__(name) if is_name_str else _safe_value_summary(name)

    if normalized_name not in _SUPPORTED_PAULI_NAMES:
        raise UnsupportedOperatorError(f"unsupported Pauli operator: {normalized_name}")

    return normalized_name


def _normalize_coefficient(coeff: object) -> complex:
    # Capture the original representation before user-defined conversion hooks run.
    kind = type(coeff)
    is_scalar = kind is np.float64 or kind is np.complex128 or kind is float or kind is complex
    summary = None if is_scalar else _safe_value_summary(coeff)
    try:
        normalized = complex(cast(Any, coeff))
    except Exception:  # noqa: BLE001 - hostile coefficient conversion must not leak raw errors.
        if summary is None:
            summary = _safe_value_summary(coeff)
        raise OperatorConversionError(
            f"invalid operator coefficient {summary}: expected complex-compatible value"
        ) from None
    if not isfinite(normalized.real) or not isfinite(normalized.imag):
        if summary is None:
            summary = _safe_value_summary(coeff)
        raise OperatorConversionError(
            f"invalid operator coefficient {summary}: expected finite complex-compatible value"
        )
    return normalized


def _convert_label(label: PauliLabelLike) -> tuple[tuple[str, int], ...]:
    converted: list[tuple[str, int]] = []
    seen_indices: set[int] = set()
    try:
        for index, pauli in label:
            normalized_index = _normalize_pauli_index(index)
            if normalized_index in seen_indices:
                raise OperatorConversionError(
                    f"duplicate Pauli index {_safe_index_summary(normalized_index)} in Pauli label"
                ) from None
            seen_indices.add(normalized_index)
            name = _normalize_pauli_name(pauli)
            converted.append((name, normalized_index))
        converted.sort(key=lambda item: item[1])
    except OperatorConversionError:
        raise
    except UnsupportedOperatorError:
        raise
    except (AttributeError, TypeError, ValueError) as exc:
        raise OperatorConversionError("invalid Pauli label payload") from exc
    return tuple(converted)


def _format_term_context(term: tuple[tuple[str, int], ...]) -> str:
    """Format a normalized Pauli term for a state-range diagnostic."""
    if not term:
        return "I"
    pieces = [f"{pauli}{_safe_index_summary(qubit)}" for pauli, qubit in term if pauli != "I"]
    return " ".join(pieces) if pieces else "I"


def _validate_term_indices_within_state(
    terms: tuple[tuple[tuple[tuple[str, int], ...], complex], ...],
    *,
    qubit_count: int,
) -> None:
    """Validate every normalized Pauli index before backend execution."""
    for term, _ in terms:
        for _, qubit in term:
            if qubit >= qubit_count:
                raise OperatorConversionError(
                    "Pauli index "
                    f"{_safe_index_summary(qubit)} "
                    f"is outside the valid range [0, {qubit_count}) "
                    f"for a {qubit_count}-qubit state (term: {_format_term_context(term)})"
                )


def convert_operator(operator: object) -> PauliOperator:
    """Convert a QURI `PauliLabel` / `Operator` into an immutable `PauliOperator`.

    Malformed indices or nonfinite coefficients raise `OperatorConversionError`;
    unsupported operator forms raise `UnsupportedOperatorError`. No backend
    resource is created. See the
    [operator contract](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#quri-parts).
    """
    if isinstance(operator, Mapping):
        typed_operator = cast(Mapping[PauliLabelLike, complex], operator)
        try:
            return PauliOperator(
                tuple(
                    (_convert_label(tuple(label)), _normalize_coefficient(coeff))
                    for label, coeff in typed_operator.items()
                )
            )
        except OperatorConversionError:
            raise
        except UnsupportedOperatorError:
            raise
        except (TypeError, ValueError) as exc:
            raise OperatorConversionError("invalid operator payload") from exc
    if isinstance(operator, Iterable) and not isinstance(operator, (str, bytes)):
        typed_label = cast(PauliLabelLike, tuple(operator))
        return PauliOperator(((_convert_label(typed_label), 1.0 + 0.0j),))
    raise UnsupportedOperatorError(f"unsupported operator input: {type(operator)!r}")
