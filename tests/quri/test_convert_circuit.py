import os
import re
from types import SimpleNamespace

import numpy as np
import pytest
import qulomb_quri.convert as quri_convert
from qulomb import CircuitBuilder, Simulator
from qulomb_quri import (
    CircuitConversionError,
    UnsupportedGateError,
    convert_circuit,
    convert_gate,
    convert_parametric_circuit,
)
from qulomb_quri._generated_gate_compatibility import (
    DIRECT_CONCRETE_QURI_NAMES,
    EXPLICITLY_UNSUPPORTED_QURI_NAMES,
    QURI_GATE_SPECS,
    CompatibilityClass,
)
from quri_parts.circuit import QuantumCircuit, QuantumGate, gate_names

_INVALID_QURI_PARAM_OBJECT = object()
_CUDA_HOST = pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the actual CUDA host-evidence gate",
)


class _ExplodingReprValue:
    def __repr__(self) -> str:
        raise TypeError("boom")


class _ExplodingFormatStr(str):
    def __format__(self, format_spec: str) -> str:
        raise RuntimeError("boom")


class _ExplodingStrAndFormatStr(_ExplodingFormatStr):
    def __str__(self) -> str:
        return self


class _ExplodingReprFormatValue:
    def __repr__(self) -> str:
        return _ExplodingFormatStr("<exploding-format>")


class _ExplodingReprStrAndFormatValue:
    def __repr__(self) -> str:
        return _ExplodingStrAndFormatStr("<exploding-str-and-format>")


class _RuntimeErrorFloatReal(float):
    def __float__(self) -> float:
        raise RuntimeError("boom")

    def __repr__(self) -> str:
        return "<runtime-error-real>"


class _HostileUnitaryMatrix:
    def __init__(self, error: Exception) -> None:
        self._error = error

    def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
        del dtype, copy
        raise self._error


class _ExplodingTypeNameMeta(type):
    def __getattribute__(cls, name: str):
        if name == "__name__":
            raise RuntimeError("boom")
        return super().__getattribute__(name)


class _ExplodingReprAndTypeNameValue(metaclass=_ExplodingTypeNameMeta):
    def __repr__(self) -> str:
        raise TypeError("boom")


class _ExplodingParamsIterable:
    def __iter__(self):
        raise RuntimeError("boom")


class _ExplodingClassPropertyValue:
    @property
    def __class__(self):
        raise TypeError("boom")

    def __repr__(self) -> str:
        return "<class-property-error>"


_EXPLODING_REPR_QURI_PARAM = _ExplodingReprValue()
_EXPLODING_REPR_FORMAT_QURI_PARAM = _ExplodingReprFormatValue()
_EXPLODING_REPR_STR_AND_FORMAT_QURI_PARAM = _ExplodingReprStrAndFormatValue()
_RUNTIME_ERROR_FLOAT_QURI_PARAM = _RuntimeErrorFloatReal(0.25)
_EXPLODING_REPR_AND_TYPE_NAME_QURI_PARAM = _ExplodingReprAndTypeNameValue()
_EXPLODING_CLASS_PROPERTY_QURI_PARAM = _ExplodingClassPropertyValue()


def _single_qubit_gate_circuit(add_gate_name: str, *args: float) -> QuantumCircuit:
    circuit = QuantumCircuit(1)
    circuit.add_RY_gate(0, 0.37)
    getattr(circuit, add_gate_name)(0, *args)
    return circuit


def _two_qubit_gate_circuit(add_gate_name: str) -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.add_RY_gate(0, 0.41)
    circuit.add_RX_gate(1, -0.29)
    getattr(circuit, add_gate_name)(0, 1)
    return circuit


def _toffoli_gate_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(3)
    circuit.add_RY_gate(0, 0.41)
    circuit.add_RX_gate(1, -0.29)
    circuit.add_H_gate(2)
    circuit.add_TOFFOLI_gate(0, 1, 2)
    return circuit


def _unitary_matrix_gate_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.add_RY_gate(0, 0.41)
    circuit.add_RX_gate(1, -0.29)
    circuit.add_UnitaryMatrix_gate(
        (1, 0),
        np.array(
            [
                [0, 1, 0, 0],
                [1, 0, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=np.complex128,
        ),
    )
    return circuit


def _duck_quri_circuit(*gates: object, qubit_count: int = 1) -> object:
    return type("DuckQuriCircuit", (), {"qubit_count": qubit_count, "gates": gates})()


def _capture_convert_circuit_exception(quri_circuit: object) -> Exception:
    try:
        convert_circuit(quri_circuit)
    except Exception as exc:  # noqa: BLE001 - test helper must observe raw leaks verbatim
        return exc
    raise AssertionError("convert_circuit unexpectedly succeeded")


_QURI_GATE_SEMANTIC_PARITY_CASES = {
    "X": _single_qubit_gate_circuit("add_X_gate"),
    "Y": _single_qubit_gate_circuit("add_Y_gate"),
    "Z": _single_qubit_gate_circuit("add_Z_gate"),
    "H": _single_qubit_gate_circuit("add_H_gate"),
    "S": _single_qubit_gate_circuit("add_S_gate"),
    "Sdag": _single_qubit_gate_circuit("add_Sdag_gate"),
    "T": _single_qubit_gate_circuit("add_T_gate"),
    "Tdag": _single_qubit_gate_circuit("add_Tdag_gate"),
    "RX": _single_qubit_gate_circuit("add_RX_gate", 0.31),
    "RY": _single_qubit_gate_circuit("add_RY_gate", -0.27),
    "RZ": _single_qubit_gate_circuit("add_RZ_gate", 0.43),
    "SqrtX": _single_qubit_gate_circuit("add_SqrtX_gate"),
    "SqrtY": _single_qubit_gate_circuit("add_SqrtY_gate"),
    "U1": _single_qubit_gate_circuit("add_U1_gate", 0.23),
    "U2": _single_qubit_gate_circuit("add_U2_gate", 0.19, -0.37),
    "U3": _single_qubit_gate_circuit("add_U3_gate", 0.29, -0.31, 0.47),
    "CNOT": _two_qubit_gate_circuit("add_CNOT_gate"),
    "CZ": _two_qubit_gate_circuit("add_CZ_gate"),
    "SWAP": _two_qubit_gate_circuit("add_SWAP_gate"),
    "TOFFOLI": _toffoli_gate_circuit(),
    "UnitaryMatrix": _unitary_matrix_gate_circuit(),
}


def test_convert_supported_quri_circuit() -> None:
    source = QuantumCircuit(2)
    source.add_H_gate(0)
    source.add_CNOT_gate(0, 1)

    converted = convert_circuit(source)
    state = Simulator(device="cpu").run(converted).to_numpy()

    assert state.shape == (4,)
    assert abs(state[0]) > 0.7
    assert abs(state[3]) > 0.7


def test_quri_catalog_is_the_converter_dispatch_metadata() -> None:
    direct_specs = {
        name: spec
        for name, spec in QURI_GATE_SPECS.items()
        if spec.classification is CompatibilityClass.DIRECT_CONCRETE
    }

    assert direct_specs.keys() == DIRECT_CONCRETE_QURI_NAMES
    assert len(direct_specs) == 43
    # The released circuit package predates the SDK's Permutation factory.
    sdk_only = set() if hasattr(gate_names, "Permutation") else {"Permutation"}
    assert QURI_GATE_SPECS.keys() - sdk_only == gate_names.GATE_NAMES
    assert all(spec.builder_method is not None for spec in direct_specs.values())
    assert EXPLICITLY_UNSUPPORTED_QURI_NAMES == {"Measurement"}  # noqa: SIM300


def test_quri_semantic_parity_cases_are_generated_direct_routes() -> None:
    assert _QURI_GATE_SEMANTIC_PARITY_CASES.keys() <= DIRECT_CONCRETE_QURI_NAMES


@pytest.mark.parametrize(
    ("name", "source"),
    _QURI_GATE_SEMANTIC_PARITY_CASES.items(),
    ids=_QURI_GATE_SEMANTIC_PARITY_CASES,
)
def test_convert_each_supported_quri_gate_matches_quri_qulacs_statevector(
    name: str, source: QuantumCircuit
) -> None:
    from quri_parts.core.state import quantum_state
    from quri_parts.qulacs.simulator import evaluate_state_to_vector

    assert QURI_GATE_SPECS[name].classification is CompatibilityClass.DIRECT_CONCRETE
    actual = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()
    expected = evaluate_state_to_vector(quantum_state(source.qubit_count, circuit=source)).vector

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_convert_extended_supported_quri_circuit() -> None:
    source = QuantumCircuit(2)
    source.add_Y_gate(0)
    source.add_Z_gate(0)
    source.add_S_gate(0)
    source.add_Sdag_gate(0)
    source.add_T_gate(0)
    source.add_Tdag_gate(0)
    source.add_RX_gate(0, 0.31)
    source.add_RY_gate(0, -0.27)
    source.add_CZ_gate(0, 1)
    source.add_SWAP_gate(0, 1)

    converted = convert_circuit(source)
    state = Simulator(device="cpu").run(converted).to_numpy()

    assert state.shape == (4,)


def test_convert_sqrtxdag_quri_gate() -> None:
    source = QuantumCircuit(1)
    source.add_SqrtXdag_gate(0)
    converted = convert_circuit(source)
    state = Simulator(device="cpu").run(converted).to_numpy()
    np.testing.assert_allclose(
        state,
        np.array([0.5 - 0.5j, 0.5 + 0.5j], dtype=np.complex64),
        atol=1e-5,
    )


def test_quri_x_gate_keeps_little_endian_semantics() -> None:
    source = QuantumCircuit(2)
    source.add_X_gate(0)

    state = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()

    assert state[1] == 1.0 + 0.0j


def test_convert_minimal_duck_typed_gate_without_unused_payload_fields() -> None:
    gate = type("MinimalGate", (), {"name": "X", "target_indices": (0,)})()
    source = type("MinimalCircuit", (), {"qubit_count": 1, "gates": (gate,)})()

    state = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()

    np.testing.assert_allclose(state, np.array([0, 1], dtype=np.complex64))


@pytest.mark.parametrize(
    ("precision", "dtype", "atol"),
    [
        ("f32", np.complex64, 1e-5),
        ("f64", np.complex128, 1e-12),
    ],
)
def test_scalar_angle_pipeline_preserves_snapshot_and_complex_amplitudes(
    precision: str, dtype: type, atol: float
) -> None:
    from quri_parts.circuit import gates

    builder = CircuitBuilder(2)
    source = QuantumCircuit(2)
    for name, target, angles in [
        ("RX", 1, (np.pi / 2,)),
        ("RY", 0, (np.pi / 2,)),
        ("RX", 1, (np.pi / 2,)),
        ("U1", 0, (np.pi / 2,)),
        ("U2", 1, (0.0, 0.0)),
        ("RZ", 0, (np.pi,)),
        ("U3", 1, (np.pi, 0.0, np.pi)),
    ]:
        getattr(builder, name.lower())(target, *angles)
        source.add_gate(getattr(gates, name)(target, *angles))

    base = builder.build()
    from_quri = convert_circuit(source)
    source.add_gate(gates.X(0))
    phased = builder.global_phase(np.pi / 2).build()
    # The repeated RX on q1 gives -i X and commutes with RY on q0.
    # The q1 result is -i[1,-1]/sqrt(2), and q0 gives [i,-1]/sqrt(2).
    expected = np.array([1, 1j, -1, -1j], dtype=dtype) / 2
    backing = np.zeros(8, dtype=dtype)
    backing[2] = 1
    initial = backing[::2]
    initial.flags.writeable = False
    simulator = Simulator("cpu", precision)
    for run in (simulator.run, simulator._run_unfused):
        for circuit, amplitude in [
            (base, expected),
            (from_quri, expected),
            (phased, 1j * expected),
        ]:
            state = run(circuit, initial)
            own, view = state.to_numpy(), state.to_numpy_view()
            np.testing.assert_allclose(own, amplitude, atol=atol, rtol=0)
            own.fill(0)
            del state
            assert view.dtype == dtype and not view.flags.writeable
            np.testing.assert_allclose(view, amplitude, atol=atol, rtol=0)
    np.testing.assert_array_equal(initial, [0, 1, 0, 0])


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("RX", (0.1,)),
        ("RY", (0.1,)),
        ("RZ", (0.1,)),
        ("U1", (0.1,)),
        ("U2", (0.1, 0.2)),
        ("U3", (0.1, 0.2, 0.3)),
    ],
)
def test_convert_angle_gate_rejects_unexpected_controls(
    name: str, params: tuple[float, ...]
) -> None:
    source = QuantumCircuit(2)
    source.add_gate(QuantumGate(name, (1,), (0,), params=params))

    with pytest.raises(CircuitConversionError, match="expected 0 controls") as raised:
        convert_circuit(source)
    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize(
    "gate",
    [
        type(
            "MalformedGate",
            (),
            {"name": "X", "target_indices": (), "control_indices": (), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "RZ", "target_indices": (0,), "control_indices": (), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "CNOT", "target_indices": (0,), "control_indices": (), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "RX", "target_indices": (0,), "control_indices": (), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "CZ", "target_indices": (0,), "control_indices": (), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "SWAP", "target_indices": (0,), "control_indices": (), "params": ()},
        )(),
    ],
)
def test_reject_malformed_supported_quri_gate(gate) -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 1, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match="invalid QURI gate payload"):
        convert_circuit(source)


def test_reject_quri_gate_payload_that_breaks_circuit_validation() -> None:
    source = type(
        "MalformedCircuit",
        (),
        {
            "qubit_count": 1,
            "gates": (
                type(
                    "MalformedGate",
                    (),
                    {"name": "X", "target_indices": (3,), "control_indices": (), "params": ()},
                )(),
            ),
        },
    )()

    with pytest.raises(CircuitConversionError, match="invalid QURI gate payload") as raised:
        convert_circuit(source)

    assert type(raised.value) is CircuitConversionError
    assert raised.value.__cause__ is not None


def test_reject_unsupported_quri_gate_preserves_structured_error() -> None:
    gate = type("UnsupportedGate", (), {"name": "UnknownGate"})()
    source = type("UnsupportedCircuit", (), {"qubit_count": 1, "gates": (gate,)})()

    with pytest.raises(UnsupportedGateError, match="UnknownGate") as raised:
        convert_circuit(source)

    assert type(raised.value) is UnsupportedGateError
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"
    assert raised.value.__cause__ is None


@pytest.mark.parametrize(
    ("gate_name", "params"),
    [
        ("RX", (np.float32(0.25),)),
        ("U2", (np.int64(1), np.float32(-0.5))),
        ("U3", (np.float64(0.1), 2, np.float32(-0.3))),
    ],
)
def test_normalize_concrete_quri_scalar_parameters_to_python_float_before_builder(
    monkeypatch: pytest.MonkeyPatch,
    gate_name: str,
    params: tuple[object, ...],
) -> None:
    captured: list[tuple[float, ...]] = []

    def spy_builder(builder: CircuitBuilder, target: int, *parameters: float) -> CircuitBuilder:
        del target
        captured.append(parameters)
        return builder

    builder_method = QURI_GATE_SPECS[gate_name].builder_method
    assert builder_method is not None
    monkeypatch.setattr(CircuitBuilder, builder_method, spy_builder)

    gate = type(
        "DuckGate",
        (),
        {
            "name": gate_name,
            "target_indices": (0,),
            "control_indices": (),
            "params": params,
        },
    )()

    convert_circuit(_duck_quri_circuit(gate))

    assert captured[0] == pytest.approx(tuple(float(value) for value in params))
    assert all(type(value) is float for value in captured[0])


def test_normalize_concrete_quri_qubit_indices_to_python_int_before_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def spy_cnot(builder: CircuitBuilder, control: int, target: int) -> CircuitBuilder:
        captured.append(((control,), (target,)))
        return builder

    monkeypatch.setattr(CircuitBuilder, "cnot", spy_cnot)

    gate = type(
        "DuckGate",
        (),
        {
            "name": "CNOT",
            "target_indices": (np.int64(1),),
            "control_indices": (np.int64(0),),
            "params": (),
        },
    )()

    convert_circuit(_duck_quri_circuit(gate, qubit_count=2))

    assert captured == [((0,), (1,))]
    assert all(type(value) is int for values in captured[0] for value in values)


@pytest.mark.parametrize(
    ("gate_attributes", "field", "element_index", "invalid_value"),
    [
        (
            {"name": "X", "target_indices": (True,), "control_indices": (), "params": ()},
            "target",
            0,
            True,
        ),
        (
            {"name": "X", "target_indices": (-1,), "control_indices": (), "params": ()},
            "target",
            0,
            -1,
        ),
        (
            {"name": "X", "target_indices": (0.0,), "control_indices": (), "params": ()},
            "target",
            0,
            0.0,
        ),
        (
            {"name": "CNOT", "target_indices": (1,), "control_indices": (True,), "params": ()},
            "control",
            0,
            True,
        ),
        (
            {
                "name": "X",
                "target_indices": (1 << (np.dtype(np.uintp).itemsize * 8),),
                "control_indices": (),
                "params": (),
            },
            "target",
            0,
            1 << (np.dtype(np.uintp).itemsize * 8),
        ),
    ],
)
def test_reject_invalid_concrete_quri_qubit_indices_with_gate_context(
    gate_attributes: dict[str, object],
    field: str,
    element_index: int,
    invalid_value: object,
) -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "H", "target_indices": (0,)})(),
        type("DuckGate", (), gate_attributes)(),
        qubit_count=2,
    )

    with pytest.raises(
        CircuitConversionError,
        match=(
            "^"
            + re.escape(
                f"invalid QURI gate payload for {gate_attributes['name']} "
                f"at circuit gate index 1: {field} index {element_index} "
                f"must be a non-negative integer, got {invalid_value!r}"
            )
            + "$"
        ),
    ) as excinfo:
        convert_circuit(source)

    assert excinfo.value.__cause__ is None


def test_qubit_index_conversion_reports_first_invalid_subclass_after_usize_bounds() -> None:
    class InvalidIndex(int):
        def __int__(self) -> int:
            raise RuntimeError("int boom")

    maximum = (1 << (np.dtype(np.uintp).itemsize * 8)) - 1
    gate = SimpleNamespace(
        name="Pauli", target_indices=(0, maximum, InvalidIndex(1), True), control_indices=()
    )

    with pytest.raises(
        CircuitConversionError, match="target index 2 must be a non-negative integer"
    ):
        convert_circuit(_duck_quri_circuit(gate))


def test_reject_invalid_concrete_quri_qubit_index_when_int_conversion_raises() -> None:
    from numbers import Integral

    @Integral.register
    class RuntimeErrorIntIntegral:
        def __int__(self) -> int:
            raise RuntimeError("int boom")

        def __repr__(self) -> str:
            return "<runtime-error-index>"

    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "H", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "X",
                "target_indices": (RuntimeErrorIntIntegral(),),
                "control_indices": (),
                "params": (),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for X at circuit gate index 1: "
        "target index 0 must be a non-negative integer, got <runtime-error-index>"
    )
    assert exc.__cause__ is None


@pytest.mark.parametrize(
    ("gate_name", "params", "parameter_index", "invalid_value"),
    [
        ("RX", (True,), 0, True),
        ("RY", ("bad",), 0, "bad"),
        ("RZ", (complex(0.1, 0.2),), 0, complex(0.1, 0.2)),
        ("U1", (_INVALID_QURI_PARAM_OBJECT,), 0, _INVALID_QURI_PARAM_OBJECT),
        ("U2", (float("nan"), 0.2), 0, float("nan")),
        ("U2", (0.1, float("inf")), 1, float("inf")),
        ("U3", (0.1, 0.2, float("-inf")), 2, float("-inf")),
    ],
)
def test_reject_invalid_concrete_quri_scalar_parameter_with_gate_context(
    gate_name: str,
    params: tuple[object, ...],
    parameter_index: int,
    invalid_value: object,
) -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": gate_name,
                "target_indices": (0,),
                "control_indices": (),
                "params": params,
            },
        )(),
    )

    with pytest.raises(
        CircuitConversionError,
        match=(
            "^"
            + re.escape(
                f"invalid QURI gate payload for {gate_name} at circuit gate index 1: "
                f"parameter index {parameter_index} must be a finite real number, "
                f"got {invalid_value!r}"
            )
            + "$"
        ),
    ):
        convert_circuit(source)


def test_reject_invalid_concrete_quri_scalar_parameter_when_repr_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_EXPLODING_REPR_QURI_PARAM,),
            },
        )(),
    )

    with pytest.raises(
        CircuitConversionError,
        match=(
            "^"
            + re.escape(
                "invalid QURI gate payload for RX at circuit gate index 1: "
                "parameter index 0 must be a finite real number, "
                "got <unrepresentable value>"
            )
            + "$"
        ),
    ):
        convert_circuit(source)


def test_reject_invalid_concrete_quri_scalar_parameter_when_repr_format_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_EXPLODING_REPR_FORMAT_QURI_PARAM,),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "parameter index 0 must be a finite real number, got <exploding-format>"
    )


def test_reject_invalid_concrete_quri_scalar_parameter_when_repr_str_format_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_EXPLODING_REPR_STR_AND_FORMAT_QURI_PARAM,),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "parameter index 0 must be a finite real number, got <exploding-str-and-format>"
    )


def test_reject_invalid_concrete_quri_scalar_parameter_when_float_conversion_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_RUNTIME_ERROR_FLOAT_QURI_PARAM,),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "parameter index 0 must be a finite real number, got <runtime-error-real>"
    )


def test_reject_invalid_concrete_quri_scalar_parameter_when_type_name_access_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_EXPLODING_REPR_AND_TYPE_NAME_QURI_PARAM,),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "parameter index 0 must be a finite real number, got <unrepresentable value>"
    )


def test_reject_invalid_concrete_quri_scalar_parameter_when_class_property_raises() -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type(
            "DuckGate",
            (),
            {
                "name": "RX",
                "target_indices": (0,),
                "control_indices": (),
                "params": (_EXPLODING_CLASS_PROPERTY_QURI_PARAM,),
            },
        )(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "parameter index 0 must be a finite real number, got <class-property-error>"
    )


@pytest.mark.parametrize(
    "gate_attributes",
    [
        {
            "name": "RX",
            "target_indices": (0,),
            "control_indices": (),
        },
        {
            "name": "RX",
            "target_indices": (0,),
            "control_indices": (),
            "params": 0.25,
        },
        {
            "name": "RX",
            "target_indices": (0,),
            "control_indices": (),
            "params": _ExplodingParamsIterable(),
        },
    ],
)
def test_reject_unreadable_concrete_quri_parameters_with_gate_context(
    gate_attributes: dict[str, object],
) -> None:
    source = _duck_quri_circuit(
        type("DuckGate", (), {"name": "X", "target_indices": (0,)})(),
        type("DuckGate", (), gate_attributes)(),
    )

    exc = _capture_convert_circuit_exception(source)

    assert type(exc) is CircuitConversionError
    assert (
        str(exc) == "invalid QURI gate payload for RX at circuit gate index 1: "
        "unable to read params"
    )


def test_missing_classical_width_defaults_to_zero() -> None:
    source = SimpleNamespace(qubit_count=2, gates=())
    assert convert_circuit(source).n_clbits == 0


def test_reject_invalid_quri_circuit_width_as_conversion_error() -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 0, "gates": ()})()

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        convert_circuit(source)


def test_convert_bound_parametric_quri_circuit() -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_ParametricRY_gate(0, theta)
    bound = source.bind_parameters([np.pi])

    state = Simulator(device="cpu").run(convert_circuit(bound)).to_numpy()

    np.testing.assert_allclose(state, np.array([0, 1], dtype=np.complex64), atol=1e-5)


@pytest.mark.parametrize(
    ("add_gate_name", "parameter_value"),
    [
        ("add_ParametricRX_gate", 0.31),
        ("add_ParametricRY_gate", -0.27),
        ("add_ParametricRZ_gate", 0.43),
    ],
)
def test_convert_direct_parametric_rotation_matches_bound_and_quri_reference(
    add_gate_name: str, parameter_value: float
) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit
    from quri_parts.core.state import quantum_state
    from quri_parts.qulacs.simulator import evaluate_state_to_vector

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_H_gate(0)
    getattr(source, add_gate_name)(0, theta)
    bound = source.bind_parameters([parameter_value])

    actual = (
        Simulator(device="cpu")
        .run(convert_parametric_circuit(source, [parameter_value]))
        .to_numpy()
    )
    expected_bound = Simulator(device="cpu").run(convert_circuit(bound)).to_numpy()
    expected_quri = evaluate_state_to_vector(quantum_state(1, circuit=bound)).vector

    np.testing.assert_allclose(actual, expected_bound, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(actual, expected_quri, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(("precision", "atol"), [("f32", 1e-6), ("f64", 1e-12)])
def test_convert_shared_ry_parameters(precision: str, atol: float) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(2)
    theta = source.add_parameter("theta")
    phi = source.add_parameter("phi")
    source.add_ParametricRY_gate(0, {theta: 1.0, phi: -2.0})
    source.add_ParametricRY_gate(1, {theta: 1.0, phi: 2.0})

    circuit = convert_parametric_circuit(source, (np.pi / 2, np.pi / 4))
    state = Simulator(device="cpu", precision=precision).run(circuit).to_numpy()
    # Angles (0, π) give |10⟩ with positive amplitude.
    np.testing.assert_allclose(state, [0, 0, 1, 0], atol=atol, rtol=0)


@pytest.mark.parametrize(
    ("device", "precision", "atol"),
    [
        pytest.param("cpu", "f32", 1e-6, id="cpu-f32"),
        pytest.param("cpu", "f64", 1e-12, id="cpu-f64"),
        pytest.param("metal", "f32", 1e-6, id="metal-f32", marks=pytest.mark.requires_metal),
        pytest.param(
            "cuda",
            "f32",
            1e-6,
            id="cuda-f32",
            marks=_CUDA_HOST,
        ),
    ],
)
def test_affine_parametric_rebinding_preserves_amplitudes(
    device: str, precision: str, atol: float
) -> None:
    from quri_parts.circuit import CONST, LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(3)
    # Equal display names must not collapse these distinct parameter identities.
    theta, phi, chi = source.add_parameters("angle", "angle", "chi")
    source.add_ParametricRY_gate(0, {theta: 1.0, phi: 1.0, CONST: np.pi / 2})
    source.add_ParametricPauliRotation_gate((2, 0), (1, 3), {theta: 1.0, phi: -1.0})
    source.add_ParametricRX_gate(1, chi)
    source.add_ParametricRZ_gate(0, phi)

    a = (np.pi / 4, -np.pi / 4, np.pi)
    b = (np.pi / 4, 3 * np.pi / 4, 0.0)

    def expected(values: tuple[float, float, float]) -> np.ndarray:
        theta, phi, chi = values
        u, v, w = (theta + phi + np.pi / 2) / 2, (theta - phi) / 2, chi / 2
        result = []
        # Independent ordered Pauli action for q2/q0, then RZ on q0.
        for z in (0, 1):
            for y in (0, 1):
                for x in (0, 1):
                    pauli = [np.cos(v), -1j * (-1) ** x * np.sin(v)][z]
                    result.append(
                        [np.cos(u), np.sin(u)][x]
                        * [np.cos(w), -1j * np.sin(w)][y]
                        * pauli
                        * np.exp(-0.5j * (-1) ** x * phi)
                    )
        return np.asarray(result)

    sim = Simulator(device=device, precision=precision)
    first = convert_parametric_circuit(source, a)
    second = convert_parametric_circuit(source, b)
    np.testing.assert_allclose(sim.run(first).to_numpy(), expected(a), atol=atol, rtol=0)
    third = convert_parametric_circuit(source, a)
    source.add_X_gate(2)  # Retained snapshots must not read the mutable source.
    for circuit, values in ((first, a), (second, b), (third, a)):
        for run in (sim.run, sim._run_unfused):
            np.testing.assert_allclose(run(circuit).to_numpy(), expected(values), atol=atol, rtol=0)


def test_plain_parametric_circuit_uses_native_gate_order() -> None:
    from quri_parts.circuit import ParametricQuantumCircuit

    source = ParametricQuantumCircuit(1)
    source.add_ParametricRX_gate(0)
    source.add_ParametricRZ_gate(0)
    converted = convert_parametric_circuit(source, (np.pi, np.pi / 2))
    state = Simulator(device="cpu", precision="f64").run(converted).to_numpy()
    np.testing.assert_allclose(state, [0, -1j * np.exp(1j * np.pi / 4)], atol=1e-12, rtol=0)


def test_affine_finite_binding_values_can_produce_nonfinite_gate_angle() -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(1)
    parameter = source.add_parameter("p")
    source.add_ParametricRX_gate(0, {parameter: 2.0})
    # The positional float is finite; rejection comes from its concrete RX.
    with pytest.raises(
        CircuitConversionError, match="RX at circuit gate index 0: parameter index 0"
    ):
        convert_parametric_circuit(source, (np.finfo(np.float64).max,))


@pytest.mark.parametrize(("precision", "atol"), [("f32", 1e-6), ("f64", 1e-12)])
@pytest.mark.parametrize(
    ("angles", "index", "amplitude"), [((np.pi, 0), 5, 1), ((0, np.pi), 2, -1j)]
)
def test_convert_independent_pauli_parameters(
    precision: str, atol: float, angles: tuple[float, float], index: int, amplitude: complex
) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(3)
    first = source.add_parameter("first")
    second = source.add_parameter("second")
    source.add_ParametricPauliRotation_gate((2, 0), (1, 2), first)
    source.add_ParametricPauliRotation_gate((1,), (1,), second)

    circuit = convert_parametric_circuit(source, angles)
    state = Simulator(device="cpu", precision=precision).run(circuit).to_numpy()
    expected = np.zeros(8, dtype=complex)
    expected[index] = amplitude
    np.testing.assert_allclose(state, expected, atol=atol, rtol=0)


@pytest.mark.parametrize(
    "family",
    ["RX", "RY", "RZ", "PauliRotation"],
)
def test_convert_all_four_parametric_families_matches_bound_concrete_order(
    family: str,
) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(3)
    first = source.add_parameter("first")
    second = source.add_parameter("second")
    source.add_H_gate(1)
    if family == "PauliRotation":
        source.add_ParametricPauliRotation_gate((2, 0), (1, 2), first)
        source.add_ParametricPauliRotation_gate((1,), (3,), second)
    else:
        add_gate = getattr(source, f"add_Parametric{family}_gate")
        add_gate(2, first)
        add_gate(0, second)
    values = (0.41, -0.23)
    bound = source.bind_parameters(values)

    actual = Simulator(device="cpu").run(convert_parametric_circuit(source, values)).to_numpy()
    expected = Simulator(device="cpu").run(convert_circuit(bound)).to_numpy()

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("family", "expected_gates", "swapped_expected_gates"),
    [
        (
            "RX",
            [("h", (1,)), ("rx", (2, 0.41)), ("rx", (0, -0.23))],
            [("h", (1,)), ("rx", (2, -0.23)), ("rx", (0, 0.41))],
        ),
        (
            "RY",
            [("h", (1,)), ("ry", (2, 0.41)), ("ry", (0, -0.23))],
            [("h", (1,)), ("ry", (2, -0.23)), ("ry", (0, 0.41))],
        ),
        (
            "RZ",
            [("h", (1,)), ("rz", (2, 0.41)), ("rz", (0, -0.23))],
            [("h", (1,)), ("rz", (2, -0.23)), ("rz", (0, 0.41))],
        ),
        (
            "PauliRotation",
            [
                ("h", (1,)),
                ("pauli_rotation", ((2, 0), ("X", "Y"), 0.41)),
                ("pauli_rotation", ((1,), ("Z",), -0.23)),
            ],
            [
                ("h", (1,)),
                ("pauli_rotation", ((2, 0), ("X", "Y"), -0.23)),
                ("pauli_rotation", ((1,), ("Z",), 0.41)),
            ],
        ),
    ],
)
def test_convert_parametric_families_preserve_concrete_structure_and_order(
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    expected_gates: list[tuple[str, tuple[object, ...]]],
    swapped_expected_gates: list[tuple[str, tuple[object, ...]]],
) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    class RecordingBuilder:
        def __init__(self, n_qubits: int, n_clbits: int) -> None:
            self.n_clbits = n_clbits
            self.n_qubits = n_qubits
            self.gates: list[tuple[str, tuple[object, ...]]] = []

        def _record(self, name: str, *args: object):
            self.gates.append((name, args))
            return self

        def build(self):
            return self

        def h(self, target: int):
            return self._record("h", target)

        def rx(self, target: int, angle: float):
            return self._record("rx", target, angle)

        def ry(self, target: int, angle: float):
            return self._record("ry", target, angle)

        def rz(self, target: int, angle: float):
            return self._record("rz", target, angle)

        def pauli_rotation(self, targets: tuple[int, ...], paulis: tuple[str, ...], angle: float):
            return self._record("pauli_rotation", tuple(targets), tuple(paulis), angle)

    source = LinearMappedParametricQuantumCircuit(3)
    first = source.add_parameter("first")
    second = source.add_parameter("second")
    source.add_H_gate(1)
    if family == "PauliRotation":
        source.add_ParametricPauliRotation_gate((2, 0), (1, 2), first)
        source.add_ParametricPauliRotation_gate((1,), (3,), second)
    else:
        add_gate = getattr(source, f"add_Parametric{family}_gate")
        add_gate(2, first)
        add_gate(0, second)
    values = (0.41, -0.23)
    bound = source.bind_parameters(values)

    with monkeypatch.context() as patch:
        patch.setattr(quri_convert, "CircuitBuilder", RecordingBuilder)
        actual = convert_parametric_circuit(source, values)
        expected = convert_circuit(bound)
        swapped = convert_parametric_circuit(source, (values[1], values[0]))

    assert actual.n_qubits == expected.n_qubits == 3
    assert actual.n_clbits == expected.n_clbits == swapped.n_clbits == 0
    assert len(actual.gates) == len(expected.gates) == 3
    assert actual.gates == expected.gates == expected_gates
    assert swapped.n_qubits == 3
    assert len(swapped.gates) == 3
    assert swapped.gates == swapped_expected_gates


def test_parametric_binding_and_concrete_conversion_are_each_called_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = QuantumCircuit(1)
    bound.add_RX_gate(0, 0.2)
    gate = type("ParametricRXGate", (), {"name": "ParametricRX"})()
    binding_calls: list[tuple[float, ...]] = []
    conversion_calls: list[object] = []
    original_convert = quri_convert.convert_circuit

    def bind(self: object, values: tuple[float, ...]) -> object:
        del self
        binding_calls.append(values)
        return bound

    def spy_convert(circuit: object):
        conversion_calls.append(circuit)
        return original_convert(circuit)

    source = type(
        "TrackingParametricCircuit",
        (),
        {"gates": (gate,), "parameter_count": 1, "bind_parameters": bind},
    )()
    monkeypatch.setattr(quri_convert, "convert_circuit", spy_convert)
    convert_parametric_circuit(source, [0.2])

    assert binding_calls == [(0.2,)]
    assert len(conversion_calls) == 1


def test_parametric_allowlist_is_exactly_the_generated_four_names() -> None:
    from qulomb_quri._generated_gate_compatibility import BIND_TO_CONCRETE_QURI_NAMES

    assert (
        frozenset({"ParametricRX", "ParametricRY", "ParametricRZ", "ParametricPauliRotation"})
        == BIND_TO_CONCRETE_QURI_NAMES
    )


def test_reject_unsupported_direct_parametric_gate_before_binding() -> None:
    calls: list[tuple[object, ...]] = []
    gate = type("UnsupportedParametricGate", (), {"name": "ParametricU1"})()
    source = type(
        "UnsupportedParametricCircuit",
        (),
        {
            "gates": (gate,),
            "parameter_count": 0,
            "bind_parameters": lambda self, values: calls.append(tuple(values)),
        },
    )()

    with pytest.raises(UnsupportedGateError, match="ParametricU1"):
        convert_parametric_circuit(source, [])
    assert calls == []


@pytest.mark.parametrize(
    "parameter_values",
    [
        [],
        [0.1, 0.2],
        ["bad"],
        [float("nan")],
        [float("inf")],
        [True],
        [0.1 + 0.2j],
        {"theta": 0.1},
        b"x",
    ],
)
def test_reject_invalid_direct_parametric_binding_values(parameter_values) -> None:
    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_ParametricRX_gate(0, theta)

    with pytest.raises(CircuitConversionError):
        convert_parametric_circuit(source, parameter_values)


def test_reject_invalid_direct_parametric_binding_when_float_conversion_raises() -> None:
    from numbers import Real

    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    class HostileVirtualReal:
        def __float__(self) -> float:
            raise RuntimeError("boom")

    Real.register(HostileVirtualReal)

    source = LinearMappedParametricQuantumCircuit(1)
    theta = source.add_parameter("theta")
    source.add_ParametricRX_gate(0, theta)

    with pytest.raises(
        CircuitConversionError,
        match=r"^invalid QURI parametric binding values: expected finite real number at index 0$",
    ):
        convert_parametric_circuit(source, [HostileVirtualReal()])


@pytest.mark.parametrize(
    "values", [{"theta": 0.2}, (float("nan"),), (float("inf"),), (float("-inf"),)]
)
def test_rejected_parametric_values_do_not_invoke_binding(
    monkeypatch: pytest.MonkeyPatch, values: object
) -> None:
    calls: list[tuple[float, ...]] = []
    gate = type("ParametricRXGate", (), {"name": "ParametricRX"})()

    def bind(self: object, values: tuple[float, ...]) -> object:
        del self
        calls.append(values)
        raise AssertionError("binding must not be reached")

    source = type(
        "TrackingParametricCircuit",
        (),
        {"gates": (gate,), "parameter_count": 1, "bind_parameters": bind},
    )()

    conversion_calls: list[object] = []
    monkeypatch.setattr(quri_convert, "convert_circuit", conversion_calls.append)
    with pytest.raises(CircuitConversionError):
        convert_parametric_circuit(source, values)
    assert calls == []
    assert conversion_calls == []


@pytest.mark.parametrize("binding_error", [RuntimeError("boom"), KeyError("theta")])
def test_parametric_binding_exceptions_are_normalized(binding_error: Exception) -> None:
    gate = type("ParametricRXGate", (), {"name": "ParametricRX"})()

    def bind(self: object, values: tuple[float, ...]) -> object:
        del self
        del values
        raise binding_error

    source = type(
        "FailingParametricCircuit",
        (),
        {"gates": (gate,), "parameter_count": 1, "bind_parameters": bind},
    )()

    with pytest.raises(CircuitConversionError, match=r"^parametric binding failed$") as excinfo:
        convert_parametric_circuit(source, [0.2])
    assert isinstance(excinfo.value.__cause__, type(binding_error))


@pytest.mark.parametrize(
    "binding_error",
    [CircuitConversionError("preserve me"), UnsupportedGateError("preserve unsupported")],
)
def test_parametric_binding_adapter_errors_are_preserved(
    binding_error: CircuitConversionError,
) -> None:
    gate = type("ParametricRXGate", (), {"name": "ParametricRX"})()

    def bind(self: object, values: tuple[float, ...]) -> object:
        del self, values
        raise binding_error

    source = type(
        "PreservingParametricCircuit",
        (),
        {"gates": (gate,), "parameter_count": 1, "bind_parameters": bind},
    )()

    with pytest.raises(type(binding_error)) as excinfo:
        convert_parametric_circuit(source, [0.2])
    assert excinfo.value is binding_error


def test_convert_v2_quri_gate_set() -> None:
    from quri_parts.core.state import quantum_state
    from quri_parts.qulacs.simulator import evaluate_state_to_vector

    source = QuantumCircuit(3)
    source.add_SqrtX_gate(0)
    source.add_SqrtY_gate(1)
    source.add_U1_gate(0, 0.7)
    source.add_U2_gate(1, 0.2, 0.3)
    source.add_U3_gate(2, 0.4, 0.5, 0.6)
    source.add_TOFFOLI_gate(0, 1, 2)
    source.add_UnitaryMatrix_gate((1, 0), np.eye(4, dtype=np.complex64))

    actual = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()
    expected = evaluate_state_to_vector(quantum_state(3, circuit=source)).vector

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_convert_quri_unitary_matrix_preserves_target_order() -> None:
    source = QuantumCircuit(2)
    source.add_X_gate(0)
    source.add_UnitaryMatrix_gate(
        (1, 0),
        np.array(
            [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, 1],
                [0, 0, 1, 0],
            ],
            dtype=np.complex64,
        ),
    )

    state = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()

    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex64))


def test_quri_unitary_does_not_drop_declared_controls() -> None:
    source = QuantumCircuit(5)
    source.add_UnitaryMatrix_gate((4, 1, 3, 0), _complex_rotation_unitary(4))
    valid = source.gates[0]
    state = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()
    expected = np.zeros(32, dtype=np.complex64)
    expected[[0, 16]] = np.float32(1 / np.sqrt(2)) * np.array([1, 1j], dtype=np.complex64)
    np.testing.assert_array_equal(state, expected)

    # QURI's factory does not accept a control for UnitaryMatrix, but the
    # public structural conversion must not silently discard one either.
    gate = type(
        "DeclaredControlUnitary",
        (),
        {
            "name": valid.name,
            "target_indices": valid.target_indices,
            "control_indices": (2,),
            "unitary_matrix": valid.unitary_matrix,
        },
    )()
    with pytest.raises(CircuitConversionError, match="UnitaryMatrix: expected 0 controls"):
        convert_circuit(_duck_quri_circuit(gate, qubit_count=5))


def test_convert_quri_arbitrary_arity_unitary_matrix() -> None:
    # A non-trivial 3-target matrix exercises the arbitrary-arity route and
    # deliberately uses a non-canonical target ordering.
    matrix = np.roll(np.eye(8, dtype=np.complex64), 1, axis=1)
    gate = type(
        "ThreeTargetUnitaryGate",
        (),
        {
            "name": "UnitaryMatrix",
            "target_indices": (2, 0, 1),
            "control_indices": (),
            "params": (),
            "unitary_matrix": matrix,
        },
    )()
    source = _duck_quri_circuit(gate, qubit_count=3)

    converted = convert_circuit(source)
    state = Simulator(device="cpu").run(converted).to_numpy()

    assert state.shape == (8,)
    np.testing.assert_allclose(state, np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.complex64))


def test_convert_quri_four_target_unitary_preserves_order_and_parity() -> None:
    phase = np.complex64(np.cos(0.37) + 1j * np.sin(0.37))
    matrix = np.roll(np.eye(16, dtype=np.complex64), -5, axis=1) * phase
    source = QuantumCircuit(5)
    source.add_X_gate(2)
    source.add_UnitaryMatrix_gate((3, 1, 4, 0), matrix)

    state = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()

    expected = np.zeros(32, dtype=np.complex64)
    # The local row 5 sets target qubits 3 and 4; qubit 2 is the spectator X.
    expected[28] = phase
    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def _complex_rotation_unitary(arity: int) -> np.ndarray:
    dimension = 1 << arity
    amplitude = np.float32(1 / np.sqrt(2))
    matrix = np.zeros((dimension, dimension), dtype=np.complex64)
    for local in range(0, dimension, 2):
        matrix[local, local] = amplitude
        matrix[local, local + 1] = 1j * amplitude
        matrix[local + 1, local] = 1j * amplitude
        matrix[local + 1, local + 1] = amplitude
    return matrix


def _nonzero_initial_state(qubit_count: int) -> np.ndarray:
    amplitudes = np.arange(1, (1 << qubit_count) + 1, dtype=np.float32)
    state = amplitudes + 1j * amplitudes[::-1]
    state /= np.linalg.norm(state)
    return np.asarray(state, dtype=np.complex64, order="C")


@pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the CUDA host-evidence gate",
)
def test_convert_quri_arbitrary_arity_unitary_cuda_parity() -> None:
    from quri_parts.core.state import QuantumStateVector
    from quri_parts.qulacs.simulator import evaluate_state_to_vector

    cases = ((5, (4, 1, 3)), (6, (5, 1, 4, 0)))
    observed: list[str] = []
    for qubit_count, targets in cases:
        source = QuantumCircuit(qubit_count)
        source.add_RY_gate(0, 0.17)
        source.add_RX_gate(2, -0.23)
        matrix = _complex_rotation_unitary(len(targets))
        source.add_UnitaryMatrix_gate(targets, matrix)
        source.add_CNOT_gate(targets[0], 0)
        initial_state = _nonzero_initial_state(qubit_count)

        converted = convert_circuit(source)
        expected_cpu = (
            Simulator(device="cpu", precision="f32")
            .run(converted, initial_state=initial_state)
            .to_numpy()
        )
        actual_cuda = (
            Simulator(device="cuda", precision="f32")
            .run(converted, initial_state=initial_state)
            .to_numpy()
        )
        expected_quri = evaluate_state_to_vector(
            QuantumStateVector(
                qubit_count,
                vector=initial_state.astype(np.complex128),
                circuit=source,
            )
        ).vector

        np.testing.assert_allclose(actual_cuda, expected_cpu, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(actual_cuda, expected_quri, atol=1e-5, rtol=1e-5)
        observed.append(f"{len(targets)}q={actual_cuda.size}")

    print(f"CUDA-UNITARY-ARBITRARY-001 observed: quri-convert-circuit {', '.join(observed)}")


@pytest.mark.parametrize(
    "source",
    [
        object(),
        SimpleNamespace(qubit_count=1, cbit_count=-1, gates=()),
        type("MalformedCircuit", (), {"qubit_count": 1, "gates": 1})(),
        type(
            "MalformedCircuit",
            (),
            {"qubit_count": 1, "gates": (type("Gate", (), {"name": 1})(),)},
        )(),
    ],
)
def test_convert_malformed_foreign_circuit_normalizes_to_conversion_error(source: object) -> None:
    with pytest.raises(CircuitConversionError):
        convert_circuit(source)


def test_convert_gate_name_property_errors_normalize_to_conversion_error() -> None:
    class HostileGate:
        @property
        def name(self) -> str:
            raise RuntimeError("boom")

    with pytest.raises(CircuitConversionError, match="missing name"):
        convert_circuit(_duck_quri_circuit(HostileGate()))


def test_convert_quri_complex128_unitary_preserves_f64_execution() -> None:
    angle = np.pi / 7
    source = QuantumCircuit(1)
    source.add_X_gate(0)
    source.add_UnitaryMatrix_gate(
        (0,),
        np.array([[1, 0], [0, np.cos(angle) + 1j * np.sin(angle)]], dtype=np.complex128),
    )

    state = Simulator(device="cpu", precision="f64").run(convert_circuit(source)).to_numpy()

    assert state.dtype == np.complex128
    np.testing.assert_allclose(
        state,
        np.array([0, np.cos(angle) + 1j * np.sin(angle)], dtype=np.complex128),
        atol=1e-14,
        rtol=1e-14,
    )


@pytest.mark.parametrize(
    "error",
    [RuntimeError("boom"), OverflowError("boom"), KeyError("boom")],
)
def test_convert_quri_unitary_matrix_normalizes_hostile_array_errors(
    error: Exception,
) -> None:
    gate = type(
        "HostileUnitaryGate",
        (),
        {
            "name": "UnitaryMatrix",
            "target_indices": (0,),
            "unitary_matrix": _HostileUnitaryMatrix(error),
        },
    )()
    source = type("HostileUnitaryCircuit", (), {"qubit_count": 1, "gates": (gate,)})()

    with pytest.raises(
        CircuitConversionError,
        match="unitary_matrix values must be numeric",
    ) as raised:
        convert_circuit(source)

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize(
    "gate",
    [
        type(
            "MalformedGate",
            (),
            {"name": "TOFFOLI", "target_indices": (2,), "control_indices": (0,), "params": ()},
        )(),
        type(
            "MalformedGate",
            (),
            {"name": "U3", "target_indices": (0,), "control_indices": (), "params": (0.1, 0.2)},
        )(),
        type(
            "MalformedGate",
            (),
            {
                "name": "UnitaryMatrix",
                "target_indices": (0,),
                "control_indices": (),
                "params": (),
            },
        )(),
    ],
)
def test_reject_malformed_v2_quri_gate(gate) -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 3, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match="invalid QURI gate payload"):
        convert_circuit(source)


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        (
            type(
                "MalformedGate",
                (),
                {"name": "U2", "target_indices": (0,), "control_indices": (), "params": (0.1,)},
            )(),
            "invalid QURI gate payload for U2: expected 2 parameters",
        ),
        (
            type(
                "MalformedGate",
                (),
                {
                    "name": "TOFFOLI",
                    "target_indices": (2,),
                    "control_indices": (0,),
                    "params": (),
                },
            )(),
            "invalid QURI gate payload for TOFFOLI: expected 2 controls",
        ),
    ],
)
def test_preserves_quri_payload_error_messages(gate, message: str) -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 3, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match=f"^{re.escape(message)}$"):
        convert_circuit(source)


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        (
            type(
                "MalformedGate",
                (),
                {"name": "CNOT", "target_indices": (), "control_indices": ()},
            )(),
            "invalid QURI gate payload for CNOT: expected one control",
        ),
        (
            type(
                "MalformedGate",
                (),
                {"name": "CZ", "target_indices": (), "control_indices": ()},
            )(),
            "invalid QURI gate payload for CZ: expected one control",
        ),
        (
            type(
                "MalformedGate",
                (),
                {"name": "TOFFOLI", "target_indices": (), "control_indices": ()},
            )(),
            "invalid QURI gate payload for TOFFOLI: expected 2 controls",
        ),
        (
            type(
                "MalformedGate",
                (),
                {"name": "U2", "target_indices": (), "params": ()},
            )(),
            "invalid QURI gate payload for U2: expected 2 parameters",
        ),
        (
            type(
                "MalformedGate",
                (),
                {"name": "U3", "target_indices": (), "params": ()},
            )(),
            "invalid QURI gate payload for U3: expected 3 parameters",
        ),
        (
            type("MalformedGate", (), {"name": "RX", "target_indices": ()})(),
            "invalid QURI gate payload for RX: expected one target",
        ),
        (
            type(
                "MalformedGate",
                (),
                {"name": "UnitaryMatrix", "target_indices": ()},
            )(),
            "invalid QURI gate payload for UnitaryMatrix: missing unitary_matrix",
        ),
    ],
)
def test_preserves_quri_compound_payload_validation_order(gate, message: str) -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 3, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match=f"^{re.escape(message)}$"):
        convert_circuit(source)


@pytest.mark.parametrize(
    ("gate", "missing_attribute"),
    [
        (type("MalformedGate", (), {"name": "X"})(), "target_indices"),
        (
            type("MalformedGate", (), {"name": "CNOT", "target_indices": (1,)})(),
            "control_indices",
        ),
    ],
)
def test_preserves_attribute_error_for_missing_direct_quri_payload_attributes(
    gate, missing_attribute: str
) -> None:
    source = type("MalformedCircuit", (), {"qubit_count": 2, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match=missing_attribute):
        convert_circuit(source)


def test_preserves_conversion_error_for_missing_unitary_matrix_attribute() -> None:
    gate = type("MalformedGate", (), {"name": "UnitaryMatrix", "target_indices": (0,)})()
    source = type("MalformedCircuit", (), {"qubit_count": 1, "gates": (gate,)})()

    with pytest.raises(CircuitConversionError, match=r"missing unitary_matrix"):
        convert_circuit(source)


def _multi_controlled_oracle(
    initial: np.ndarray,
    controls: tuple[int, ...],
    target: int,
    matrix: np.ndarray,
) -> np.ndarray:
    expected = initial.copy()
    control_mask = sum(1 << control for control in controls)
    for base in range(initial.size):
        if (base & control_mask) != control_mask or (base >> target) & 1:
            continue
        flipped = base | (1 << target)
        expected[base], expected[flipped] = matrix @ initial[[base, flipped]]
    return expected


def _multi_controlled_quri_circuit(
    name: str,
    *,
    params: tuple[float, ...] = (),
    qubit_count: int = 3,
) -> QuantumCircuit:
    controls = (2, 0)
    target = 1
    source = QuantumCircuit(qubit_count)
    preparation_angles = ((0.37, -0.23), (-0.51, 0.29), (0.73, -0.41))
    for qubit, (ry_angle, rx_angle) in enumerate(preparation_angles[:qubit_count]):
        source.add_RY_gate(qubit, ry_angle)
        source.add_RX_gate(qubit, rx_angle)
    source.add_gate(
        QuantumGate(
            name=name,
            target_indices=(target,),
            control_indices=controls,
            params=params,
        )
    )
    return source


@pytest.mark.parametrize(
    "source",
    [
        _single_qubit_gate_circuit("add_RX_gate", -0.42),
        _multi_controlled_quri_circuit("MCRY", params=(0.37,)),
        _unitary_matrix_gate_circuit(),
    ],
    ids=["rotation", "multi-controlled", "matrix"],
)
def test_convert_gate_appends_in_order_like_convert_circuit(source: QuantumCircuit) -> None:
    builder = CircuitBuilder(source.qubit_count, n_clbits=1).x(0)
    for gate in source.gates:
        assert convert_gate(gate, builder) is builder
    actual = builder.h(0).build()
    assert actual.n_clbits == 1

    reference = QuantumCircuit(source.qubit_count)
    reference.add_X_gate(0)
    reference.extend(source)
    reference.add_H_gate(0)
    simulator = Simulator(device="cpu")
    np.testing.assert_allclose(
        simulator.run(actual).to_numpy(),
        simulator.run(convert_circuit(reference)).to_numpy(),
        atol=1e-6,
    )


@pytest.mark.parametrize(
    ("gate", "error"),
    [
        (SimpleNamespace(name="ParametricRX"), UnsupportedGateError),
        (SimpleNamespace(name="Measurement"), UnsupportedGateError),
        (SimpleNamespace(name="Unknown"), UnsupportedGateError),
        (SimpleNamespace(name="X", target_indices=(-1,)), CircuitConversionError),
        (QuantumGate("Identity", (2,)), CircuitConversionError),
        (QuantumGate("CNOT", (0,), (2,)), CircuitConversionError),
        (
            SimpleNamespace(
                name="Permutation",
                target_indices=(0,),
                control_indices=(1,),
                control_values=(0,),
                permutation=SimpleNamespace(table=(1, 0), diagonal=(1, 0)),
            ),
            CircuitConversionError,
        ),
    ],
)
def test_convert_gate_rejects_like_convert_circuit_without_appending(gate, error) -> None:
    builder = CircuitBuilder(2, n_clbits=1).x(0)
    reference = _capture_convert_circuit_exception(_duck_quri_circuit(gate, qubit_count=2))
    with pytest.raises(error) as raised:
        convert_gate(gate, builder)
    assert type(raised.value) is type(reference) is error
    state = Simulator(device="cpu").run(builder.x(1).build()).to_numpy()
    np.testing.assert_array_equal(state, [0, 0, 0, 1])


def _apply_single_qubit_oracle(initial: np.ndarray, target: int, matrix: np.ndarray) -> np.ndarray:
    expected = initial.copy()
    for base in range(initial.size):
        if (base >> target) & 1:
            continue
        flipped = base | (1 << target)
        expected[base], expected[flipped] = matrix @ initial[[base, flipped]]
    return expected


def _multi_controlled_initial_state() -> np.ndarray:
    state = np.zeros(8, dtype=np.complex128)
    state[0] = 1
    preparation_angles = ((0.37, -0.23), (-0.51, 0.29), (0.73, -0.41))
    for target, (ry_angle, rx_angle) in enumerate(preparation_angles):
        ry_half = ry_angle / 2
        rx_half = rx_angle / 2
        ry = np.array(
            [[np.cos(ry_half), -np.sin(ry_half)], [np.sin(ry_half), np.cos(ry_half)]],
            dtype=np.complex128,
        )
        rx = np.array(
            [
                [np.cos(rx_half), -1j * np.sin(rx_half)],
                [-1j * np.sin(rx_half), np.cos(rx_half)],
            ],
            dtype=np.complex128,
        )
        state = _apply_single_qubit_oracle(state, target, ry)
        state = _apply_single_qubit_oracle(state, target, rx)
    return state


_MC_SQRT_X = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]], dtype=np.complex128)
_MC_SQRT_X_DAG = np.conjugate(_MC_SQRT_X)
_MC_SQRT_Y = np.array([[0.5 + 0.5j, -0.5 - 0.5j], [0.5 + 0.5j, 0.5 + 0.5j]], dtype=np.complex128)
_MC_SQRT_Y_DAG = np.conjugate(_MC_SQRT_Y.T)


@pytest.mark.parametrize(
    ("name", "params", "matrix"),
    [
        ("MCX", (), np.array([[0, 1], [1, 0]], dtype=np.complex128)),
        ("MCY", (), np.array([[0, -1j], [1j, 0]], dtype=np.complex128)),
        ("MCZ", (), np.diag([1, -1]).astype(np.complex128)),
        (
            "MCH",
            (),
            np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2),
        ),
        ("MCS", (), np.diag([1, 1j]).astype(np.complex128)),
        ("MCSdag", (), np.diag([1, -1j]).astype(np.complex128)),
        ("MCT", (), np.diag([1, np.exp(1j * np.pi / 4)]).astype(np.complex128)),
        ("MCTdag", (), np.diag([1, np.exp(-1j * np.pi / 4)]).astype(np.complex128)),
        ("MCSqrtX", (), _MC_SQRT_X),
        ("MCSqrtXdag", (), _MC_SQRT_X_DAG),
        ("MCSqrtY", (), _MC_SQRT_Y),
        ("MCSqrtYdag", (), _MC_SQRT_Y_DAG),
        (
            "MCRX",
            (0.37,),
            np.array(
                [
                    [np.cos(0.37 / 2), -1j * np.sin(0.37 / 2)],
                    [-1j * np.sin(0.37 / 2), np.cos(0.37 / 2)],
                ],
                dtype=np.complex128,
            ),
        ),
        (
            "MCRY",
            (0.37,),
            np.array(
                [[np.cos(0.37 / 2), -np.sin(0.37 / 2)], [np.sin(0.37 / 2), np.cos(0.37 / 2)]],
                dtype=np.complex128,
            ),
        ),
        (
            "MCRZ",
            (0.37,),
            np.diag([np.exp(-1j * 0.37 / 2), np.exp(1j * 0.37 / 2)]).astype(np.complex128),
        ),
        (
            "MCU1",
            (0.37,),
            np.diag([1, np.exp(1j * 0.37)]).astype(np.complex128),
        ),
    ],
)
def test_convert_multi_controlled_families_match_independent_oracle(
    name: str, params: tuple[float, ...], matrix: np.ndarray
) -> None:
    source = _multi_controlled_quri_circuit(name, params=params)
    actual = Simulator(device="cpu").run(convert_circuit(source)).to_numpy()
    initial = _multi_controlled_initial_state()
    expected = _multi_controlled_oracle(initial, (2, 0), 1, matrix)

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_convert_identity_validates_payload_before_noop() -> None:
    valid = QuantumCircuit(1)
    valid.add_H_gate(0)
    valid.add_gate(QuantumGate(name="Identity", target_indices=(0,)))
    malformed = _duck_quri_circuit(type("MalformedIdentity", (), {"name": "Identity"})())

    expected = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
    np.testing.assert_allclose(
        Simulator(device="cpu").run(convert_circuit(valid)).to_numpy(), expected
    )
    with pytest.raises(CircuitConversionError, match="missing target_indices"):
        convert_circuit(malformed)


@pytest.mark.parametrize(
    "attributes",
    [
        {"target_indices": (), "control_indices": (), "params": ()},
        {"target_indices": (0, 1), "control_indices": (), "params": ()},
        {"target_indices": (0,), "control_indices": (1,), "params": ()},
        {"target_indices": (0,), "control_indices": (), "params": (0.1,)},
        {"target_indices": (1,), "control_indices": (), "params": ()},
    ],
)
def test_convert_identity_rejects_malformed_catalog_payload(attributes: dict[str, object]) -> None:
    gate = type("MalformedIdentity", (), {"name": "Identity", **attributes})()
    with pytest.raises(CircuitConversionError):
        convert_circuit(_duck_quri_circuit(gate))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA_HOST)])
def test_convert_pauli_and_rotation_use_quri_ids_order_and_sign(device: str) -> None:
    pauli = QuantumCircuit(3)
    pauli.add_X_gate(1)
    pauli.add_gate(QuantumGate(name="Pauli", target_indices=(2, 0, 1), pauli_ids=(2, 1, 3)))
    simulator = Simulator(device=device, precision="f32")
    expected_pauli = np.zeros(8, dtype=np.complex64)
    expected_pauli[7] = -1j
    for run in (simulator.run, simulator._run_unfused):
        np.testing.assert_array_equal(run(convert_circuit(pauli)).to_numpy(), expected_pauli)

    rotation = QuantumCircuit(3)
    rotation.add_gate(
        QuantumGate(
            name="PauliRotation",
            target_indices=(2, 0),
            pauli_ids=(1, 2),
            params=(np.pi,),
        )
    )
    rotation_state = simulator.run(convert_circuit(rotation)).to_numpy()
    expected_rotation = np.zeros(8, dtype=np.complex64)
    expected_rotation[5] = 1
    np.testing.assert_allclose(rotation_state, expected_rotation, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA_HOST)])
@pytest.mark.parametrize(
    ("basis", "pauli_ids", "sign", "expected_xx"),
    [(0, (1, 2), 1, 1), (0, (1, 2), -1, -1), (1, (1, 2), 1, -1), (1, (2, 1), 1, 1)],
)
def test_pauli_rotation_relative_phase(
    device: str, basis: int, pauli_ids: tuple[int, int], sign: int, expected_xx: int
) -> None:
    circuit = QuantumCircuit(3)
    if basis == 1:
        circuit.add_X_gate(0)
    circuit.add_PauliRotation_gate((2, 0), pauli_ids, sign * np.pi / 2)
    state = Simulator(device=device, precision="f32").run(convert_circuit(circuit)).to_numpy()
    expected = np.zeros(8, dtype=np.complex64)
    expected[[basis, basis ^ 0b101]] = np.array([1, expected_xx]) / np.sqrt(2)
    np.testing.assert_allclose(state, expected, atol=1e-6, rtol=0)

    # Z misses the relative sign; X₀X₂ swaps the two occupied states.
    probabilities = np.zeros(8)
    probabilities[[basis, basis ^ 0b101]] = 0.5
    np.testing.assert_allclose(np.abs(state) ** 2, probabilities, atol=1e-6)
    xx = np.vdot(state, state[np.arange(8) ^ 0b101])
    np.testing.assert_allclose(xx, expected_xx, atol=1e-6)


@pytest.mark.parametrize(("name", "params"), [("Pauli", ()), ("PauliRotation", (np.pi,))])
def test_convert_pauli_family_rejects_declared_controls(
    name: str, params: tuple[float, ...]
) -> None:
    payload = {"name": name, "target_indices": (0,), "pauli_ids": (1,), "params": params}
    for controls in ({}, {"control_indices": ()}):
        gate = type("UncontrolledPauli", (), {**payload, **controls})()
        convert_circuit(_duck_quri_circuit(gate, qubit_count=2))

    gate = type("ControlledPauli", (), {**payload, "control_indices": (1,)})()
    with pytest.raises(CircuitConversionError, match=f"{name}: expected 0 controls"):
        convert_circuit(_duck_quri_circuit(gate, qubit_count=2))


@pytest.mark.parametrize(
    ("device", "precision", "dtype", "tolerance"),
    [
        ("cpu", "f32", np.complex64, 1e-6),
        ("cpu", "f64", np.complex128, 1e-13),
        pytest.param("metal", "f32", np.complex64, 1e-6, marks=pytest.mark.requires_metal),
        pytest.param("cuda", "f32", np.complex64, 1e-6, marks=_CUDA_HOST),
    ],
)
def test_quri_pauli_rotation_mixed_pair_and_diagonal_phase(
    device: str, precision: str, dtype: type[np.complex64] | type[np.complex128], tolerance: float
) -> None:
    simulator = Simulator(device=device, precision=precision)
    initial = np.zeros(8, dtype=dtype)
    initial[[3, 6]] = (0.6j, 0.8)
    angle = np.pi / 3
    c, s = np.sqrt(3) / 2, 0.5

    mixed = QuantumCircuit(3)
    mixed.add_PauliRotation_gate((2, 0, 1), (1, 2, 3), angle)
    expected = np.zeros_like(initial)
    # With q1=1, P=X₂Y₀Z₁ maps |3> to +i|6> and |6> to -i|3>.
    expected[[3, 6]] = (-0.8 * s + 0.6j * c, 0.8 * c + 0.6j * s)
    circuit = convert_circuit(mixed)
    for run in (simulator.run, simulator._run_unfused):
        np.testing.assert_allclose(
            run(circuit, initial).to_numpy(), expected, atol=tolerance, rtol=0
        )

    diagonal = QuantumCircuit(3)
    diagonal.add_PauliRotation_gate((2, 1), (3, 3), angle)
    circuit = convert_circuit(diagonal)
    # Z₂Z₁ has eigenvalues -1 on |3> and +1 on |6>, with no flip pair.
    expected[[3, 6]] = initial[[3, 6]] * np.exp(np.array([1j, -1j]) * angle / 2)
    for result in (simulator.run(circuit, initial), simulator._run_unfused(circuit, initial)):
        np.testing.assert_allclose(result.to_numpy(), expected, atol=tolerance, rtol=0)


@pytest.mark.parametrize(
    ("name", "params", "amplitude"), [("Pauli", (), 1j), ("PauliRotation", (np.pi,), 1)]
)
def test_convert_pauli_accepts_mixed_integral_ids(
    name: str, params: tuple[float, ...], amplitude: complex
) -> None:
    gate = SimpleNamespace(
        name=name, target_indices=(2, 0, 1), pauli_ids=(np.int64(2), 3, np.uint8(1)), params=params
    )
    circuit = convert_circuit(_duck_quri_circuit(gate, qubit_count=3))
    expected = np.zeros(8, dtype=np.complex128)
    expected[6] = amplitude
    np.testing.assert_allclose(
        Simulator(device="cpu", precision="f64").run(circuit).to_numpy(), expected, atol=1e-13
    )


class _ExplodingPauliId(int):
    def __hash__(self) -> int:
        raise RuntimeError("hash failed")


@pytest.mark.parametrize(("name", "params"), [("Pauli", ()), ("PauliRotation", (np.pi,))])
@pytest.mark.parametrize("invalid_id", [0, 4, True, [], 1.0, np.bool_(True), _ExplodingPauliId(1)])
def test_convert_pauli_rejects_invalid_quri_ids_in_mixed_sequence(
    name: str, params: tuple[float, ...], invalid_id: object
) -> None:
    gate = SimpleNamespace(
        name=name, target_indices=(2, 0, 1), pauli_ids=(1, invalid_id, 3), params=params
    )

    with pytest.raises(CircuitConversionError, match="Pauli targets and pauli_ids"):
        convert_circuit(_duck_quri_circuit(gate, qubit_count=3))


@pytest.mark.parametrize("invalid_id", [0, 4, True, []])
def test_convert_pauli_rejects_invalid_quri_ids(invalid_id: object) -> None:
    gate = type(
        "MalformedPauli",
        (),
        {"name": "Pauli", "target_indices": (0,), "pauli_ids": (invalid_id,)},
    )()

    with pytest.raises(CircuitConversionError, match="Pauli targets and pauli_ids"):
        convert_circuit(_duck_quri_circuit(gate))


def test_compiled_snapshot_survives_edits_and_reuses_conversion(monkeypatch):
    from qulomb_quri import compile_circuit, create_vector_estimator, create_vector_sampler
    from quri_parts.core.operator import pauli_label
    from quri_parts.core.state import GeneralCircuitQuantumState

    circuit = QuantumCircuit(2)
    circuit.add_X_gate(1)
    sample = create_vector_sampler(device="cpu", seed=12)
    expected = sample(circuit, 9)
    estimator = create_vector_estimator(device="cpu")
    observable = pauli_label("Z1")
    expected_estimate = estimator(observable, GeneralCircuitQuantumState(2, circuit))

    compiled = compile_circuit(circuit)
    snapshot = convert_circuit(compiled)
    circuit.add_X_gate(0)
    assert sample(circuit, 9) == {3: 9}
    with pytest.raises(AttributeError):
        compiled.add_X_gate(0)

    def reject_conversion(*args, **kwargs):
        pytest.fail("compiled circuit was converted again")

    monkeypatch.setattr(quri_convert, "_convert_circuit", reject_conversion)
    with estimator:
        for _ in range(2):
            assert convert_circuit(compiled) is snapshot
            assert sample(compiled, 9) == expected == {2: 9}
            state = GeneralCircuitQuantumState(2, compiled)
            assert estimator(observable, state) == expected_estimate
            assert expected_estimate.value == -1


def test_compile_rejects_shot_only_gate():
    from qulomb_quri import compile_circuit

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(UnsupportedGateError, match="Measurement"):
        compile_circuit(circuit)


def test_compiled_copy_and_unbound_mutation():
    import copy
    import pickle

    from qulomb_quri import compile_circuit, create_vector_sampler

    source = QuantumCircuit(1)
    source.add_X_gate(0)
    compiled = compile_circuit(source)
    sample = create_vector_sampler(device="cpu")
    for clone in (copy.deepcopy(compiled), pickle.loads(pickle.dumps(compiled))):
        assert sample(clone, 3) == {1: 3}
    QuantumCircuit.add_X_gate(compiled, 0)
    with pytest.raises(CircuitConversionError, match="modified"):
        sample(compiled, 3)
    with pytest.raises(CircuitConversionError, match="modified"):
        compiled.freeze()


def test_compiled_estimator_cache_rejects_unbound_mutation():
    from qulomb_quri import compile_circuit, create_vector_estimator
    from quri_parts.core.operator import pauli_label
    from quri_parts.core.state import GeneralCircuitQuantumState

    compiled = compile_circuit(QuantumCircuit(1))
    state = GeneralCircuitQuantumState(1, compiled)
    z = pauli_label("Z0")
    with create_vector_estimator(device="cpu") as estimate:
        assert estimate(z, state).value == 1
        QuantumCircuit.add_X_gate(compiled, 0)
        with pytest.raises(CircuitConversionError, match="modified"):
            estimate(z, state)
