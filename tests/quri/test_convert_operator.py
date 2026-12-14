from dataclasses import FrozenInstanceError, dataclass
from numbers import Integral

import numpy as np
import pytest
from qulomb_quri import OperatorConversionError, UnsupportedOperatorError, convert_operator
from quri_parts.core.operator import Operator, pauli_label


def test_convert_single_pauli_label() -> None:
    converted = convert_operator(pauli_label("Z0 X1"))
    assert converted.terms == (((("Z", 0), ("X", 1)), 1.0 + 0.0j),)


def test_converted_operator_is_immutable() -> None:
    converted = convert_operator(pauli_label("Z0"))

    with pytest.raises(FrozenInstanceError):
        converted.terms = ()


def test_convert_operator_sum() -> None:
    operator = Operator()
    operator.add_term(pauli_label("Z0"), 0.5)
    operator.add_term(pauli_label("X1"), -0.25)

    converted = convert_operator(operator)
    assert len(converted.terms) == 2


def test_normalizes_mapping_operator_coefficient_conversion_error() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    class ExplodingCoefficient:
        def __complex__(self) -> complex:
            raise RuntimeError("complex boom")

        def __repr__(self) -> str:
            return "<exploding-coefficient>"

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator({((0, FakePauli("Z")),): ExplodingCoefficient()})

    assert (
        str(excinfo.value) == "invalid operator coefficient <exploding-coefficient>: "
        "expected complex-compatible value"
    )
    assert excinfo.value.__cause__ is None


def test_normalizes_mapping_operator_coefficient_hostile_summary() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    class HostileSummary(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format boom")

    class HostileCoefficient:
        def __complex__(self) -> complex:
            raise RuntimeError("complex boom")

        def __repr__(self) -> str:
            return HostileSummary("<hostile-coefficient>")

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator({((0, FakePauli("Z")),): HostileCoefficient()})

    assert (
        str(excinfo.value) == "invalid operator coefficient <hostile-coefficient>: "
        "expected complex-compatible value"
    )
    assert excinfo.value.__cause__ is None


@pytest.mark.parametrize(
    "coefficient",
    [float("nan"), float("inf"), float("-inf"), complex(float("nan"), 1.0)],
)
def test_rejects_non_finite_operator_coefficients_before_execution(
    coefficient: complex,
) -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError, match="finite complex-compatible"):
        convert_operator({((0, FakePauli("Z")),): coefficient})


def test_reject_non_pauli_operator_input() -> None:
    with pytest.raises(UnsupportedOperatorError, match="unsupported operator input"):
        convert_operator(object())


@pytest.mark.parametrize("operator", ["Z0", [("bad",)]])
def test_reject_malformed_iterable_operator_input(operator: object) -> None:
    with pytest.raises(OperatorConversionError):
        convert_operator(operator)


def test_reject_unsupported_pauli_name() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(UnsupportedOperatorError, match="unsupported Pauli operator: A"):
        convert_operator(((0, FakePauli("A")),))


def test_reject_unsupported_pauli_name_inside_operator_mapping() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(UnsupportedOperatorError, match="unsupported Pauli operator: A"):
        convert_operator({((0, FakePauli("A")),): 1.0})


def test_normalizes_pauli_name_access_error_to_operator_conversion_error() -> None:
    class ExplodingNamePauli:
        @property
        def name(self) -> str:
            raise RuntimeError("name boom")

    with pytest.raises(OperatorConversionError, match="invalid Pauli label payload") as excinfo:
        convert_operator(((0, ExplodingNamePauli()),))

    assert "name boom" not in str(excinfo.value)
    assert excinfo.value.__cause__ is None


def test_rejects_hostile_pauli_name_with_safe_summary() -> None:
    class HostileName(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(UnsupportedOperatorError) as excinfo:
        convert_operator(((0, FakePauli(HostileName("A"))),))

    assert str(excinfo.value) == "unsupported Pauli operator: A"
    assert excinfo.value.__cause__ is None


def test_rejects_non_string_pauli_name_with_safe_summary() -> None:
    class HostileName:
        def __repr__(self) -> str:
            raise RuntimeError("repr boom")

        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: object

    with pytest.raises(UnsupportedOperatorError, match="unsupported Pauli operator") as excinfo:
        convert_operator(((0, FakePauli(HostileName())),))

    message = str(excinfo.value)
    assert "HostileName" in message
    assert "boom" not in message
    assert excinfo.value.__cause__ is None


def test_rejects_duplicate_pauli_index_in_label() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError, match="duplicate Pauli index") as excinfo:
        convert_operator(((0, FakePauli("X")), (0, FakePauli("Z"))))

    assert excinfo.value.__cause__ is None


def test_reject_negative_pauli_index() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((-1, FakePauli("Z")),))

    message = str(excinfo.value)
    assert "-1" in message
    assert "non-negative" in message


def test_reject_huge_negative_pauli_index_with_safe_summary() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    huge_negative_index = -(10**5000)

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((huge_negative_index, FakePauli("Z")),))

    message = str(excinfo.value)
    assert "invalid Pauli index" in message
    assert "negative" in message
    assert "bit length" in message
    assert "non-negative" in message


@pytest.mark.parametrize("index", [False, True])
def test_reject_bool_pauli_index(index: bool) -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((index, FakePauli("Z")),))

    message = str(excinfo.value)
    assert repr(index) in message
    assert "expected integer" in message


def test_normalizes_index_before_sorting() -> None:
    @Integral.register
    class ExplodingComparisonIntegral:
        def __init__(self, value: int) -> None:
            self.value = value

        def __int__(self) -> int:
            return self.value

        def __lt__(self, other: object) -> bool:
            raise RuntimeError("sort boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    converted = convert_operator(
        (
            (ExplodingComparisonIntegral(1), FakePauli("X")),
            (ExplodingComparisonIntegral(0), FakePauli("Z")),
        )
    )

    assert converted.terms == (((("Z", 0), ("X", 1)), 1.0 + 0.0j),)


def test_normalizes_int_conversion_error_to_operator_conversion_error() -> None:
    @Integral.register
    class ExplodingIntIntegral:
        def __int__(self) -> int:
            raise RuntimeError("int boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError, match="invalid Pauli index") as excinfo:
        convert_operator(((ExplodingIntIntegral(), FakePauli("Z")),))

    assert excinfo.value.__cause__ is None


def test_accepts_and_normalizes_numpy_integer_indices() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    converted = convert_operator(
        (
            (np.int64(1), FakePauli("X")),
            (np.int64(0), FakePauli("Z")),
        )
    )

    assert converted.terms == (((("Z", 0), ("X", 1)), 1.0 + 0.0j),)


def test_portable_usize_upper_boundary_for_pauli_index() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    first_non_portable_index = 1 << (np.dtype(np.uintp).itemsize * 8)

    last_portable_index = first_non_portable_index - 1
    converted = convert_operator(((last_portable_index, FakePauli("Z")),))
    assert converted.terms == (((("Z", last_portable_index),), 1.0 + 0.0j),)

    with pytest.raises(OperatorConversionError, match="portable usize range"):
        convert_operator(((first_non_portable_index, FakePauli("Z")),))


def test_normalizes_repr_error_in_invalid_index_message() -> None:
    class ExplodingReprIndex:
        def __repr__(self) -> str:
            raise RuntimeError("repr boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError, match="invalid Pauli index") as excinfo:
        convert_operator(((ExplodingReprIndex(), FakePauli("Z")),))

    message = str(excinfo.value)
    assert "repr boom" not in message
    assert "ExplodingReprIndex" in message


def test_normalizes_hostile_repr_result_format_in_invalid_index_message() -> None:
    class HostileSummary(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format boom")

    class HostileReprIndex:
        def __repr__(self) -> str:
            return HostileSummary("hostile-index")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((HostileReprIndex(), FakePauli("Z")),))

    assert str(excinfo.value) == "invalid Pauli index hostile-index: expected integer"


def test_normalizes_key_error_from_repr_to_operator_conversion_error() -> None:
    class KeyErrorReprIndex:
        def __repr__(self) -> str:
            raise KeyError("repr key boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((KeyErrorReprIndex(), FakePauli("Z")),))

    message = str(excinfo.value)
    assert "KeyErrorReprIndex" in message
    assert "expected integer" in message


def test_normalizes_key_error_from_int_to_operator_conversion_error() -> None:
    @Integral.register
    class KeyErrorIntIntegral:
        def __repr__(self) -> str:
            return "<key-error-int-index>"

        def __int__(self) -> int:
            raise KeyError("int key boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError) as excinfo:
        convert_operator(((KeyErrorIntIntegral(), FakePauli("Z")),))

    message = str(excinfo.value)
    assert "<key-error-int-index>" in message
    assert "non-negative integer" in message
    assert excinfo.value.__cause__ is None


def test_normalizes_integer_check_error_to_operator_conversion_error() -> None:
    class ExplodingIntegerCheckIndex:
        @property
        def __class__(self) -> type[object]:
            raise RuntimeError("class boom")

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    with pytest.raises(OperatorConversionError, match="invalid Pauli index") as excinfo:
        convert_operator(((ExplodingIntegerCheckIndex(), FakePauli("Z")),))

    assert excinfo.value.__cause__ is None
