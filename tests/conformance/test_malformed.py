"""Bounded malformed-input checks for Python, QURI, and compact-count seams."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from qulomb import (
    CircuitBuilder,
    Device,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb_quri import CircuitConversionError, UnsupportedGateError, convert_circuit


class _ExplodingIndex:
    def __index__(self) -> int:
        raise RuntimeError("index conversion failed")


class _ExplodingParams:
    def __iter__(self):
        raise RuntimeError("parameter iteration failed")


class _ExplodingName:
    @property
    def name(self) -> str:
        raise RuntimeError("name access failed")


class _ForeignGate:
    def __init__(
        self,
        name: object,
        *,
        targets: object = (0,),
        controls: object = (),
        params: object = (),
    ) -> None:
        self.name = name
        self.target_indices = targets
        self.control_indices = controls
        self.params = params


class _ForeignCircuit:
    def __init__(self, gates: object, *, qubit_count: object = 1) -> None:
        self.qubit_count = qubit_count
        self.gates = gates


def _assert_structured_error(exc: BaseException) -> None:
    assert isinstance(
        exc,
        (
            InvalidCircuitError,
            UnsupportedCapabilityError,
            CircuitConversionError,
            UnsupportedGateError,
        ),
    )
    assert getattr(exc, "error_code", None) in {"invalid_input", "unsupported_capability"}
    assert getattr(exc, "category", None) in {"invalid", "unsupported"}


@pytest.mark.parametrize(
    "sample",
    [
        Simulator._sample_counts,
        Simulator._sample_compact_counts,
        Simulator._sample_compact_counts_details,
    ],
)
def test_sampling_arrays_survive_simulator_and_do_not_alias(sample) -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    simulator = Simulator(device=Device.CPU, precision="f32")
    first = sample(simulator, circuit, 256, 0x410)[0]
    second = sample(simulator, circuit, 256, 0x410)[0]
    del simulator

    np.testing.assert_array_equal(first, second)
    assert first.dtype == np.dtype(np.uint32)
    assert int(first.sum()) == 256
    assert set(np.flatnonzero(first)) <= {0, 3}
    first.fill(0)
    assert int(second.sum()) == 256


@pytest.mark.parametrize(
    "value",
    [True, False, -1, sys.maxsize + 1, 1 << 1000, 1.5, "256", _ExplodingIndex()],
    ids=[
        "bool-true",
        "bool-false",
        "negative",
        "sysmax-overflow",
        "wide-int",
        "float",
        "string",
        "bad-index",
    ],
)
def test_pyo3_shot_request_fixed_malformed_values_are_structured(value: object) -> None:
    circuit = CircuitBuilder(1).build()
    with pytest.raises(InvalidCircuitError) as raised:
        Simulator(device=Device.CPU).run_shots(circuit, value, seed=0)
    _assert_structured_error(raised.value)


def _request_mutation(seed: int) -> object:
    kind = seed % 5
    if kind == 0:
        return -(seed + 1)
    if kind == 1:
        return sys.maxsize + seed + 1
    if kind == 2:
        return 1 << (80 + seed)
    if kind == 3:
        return float(seed) + 0.5
    return _ExplodingIndex()


@pytest.mark.parametrize("seed", range(64), ids=lambda seed: f"mutation{seed:02d}")
def test_pyo3_shot_request_seeded_mutations_never_reach_execution(seed: int) -> None:
    circuit = CircuitBuilder(1).build()
    with pytest.raises(InvalidCircuitError) as raised:
        Simulator(device=Device.CPU).run_shots(circuit, _request_mutation(seed), seed=0)
    _assert_structured_error(raised.value)


@pytest.mark.parametrize(
    "initial_state",
    [
        np.zeros(3, dtype=np.complex64),
        np.zeros(4, dtype=np.float32),
        np.array([np.nan, 0, 0, 0], dtype=np.complex64),
        np.array([np.inf, 0, 0, 0], dtype=np.complex64),
        np.array([1, 0, 0, 0], dtype=np.complex64) * np.float32(1.1),
    ],
    ids=["shape", "dtype", "nan", "inf", "unnormalized"],
)
def test_initial_state_fixed_malformed_values_are_rejected(initial_state: object) -> None:
    with pytest.raises((InvalidCircuitError, ValueError)) as raised:
        Simulator(device=Device.CPU).run(CircuitBuilder(2).build(), initial_state=initial_state)
    _assert_structured_error(raised.value)


def _initial_state_mutation(seed: int) -> object:
    kind = seed % 5
    if kind == 0:
        return np.zeros(3, dtype=np.complex64)
    if kind == 1:
        return np.zeros(4, dtype=np.float32)
    if kind == 2:
        values = np.zeros(4, dtype=np.complex64)
        values[seed % 4] = np.nan
        return values
    if kind == 3:
        values = np.zeros(4, dtype=np.complex64)
        values[seed % 4] = np.inf
        return values
    values = np.zeros(4, dtype=np.complex64)
    values[0] = 1.0 + np.float32(seed + 1) / 100
    return values


@pytest.mark.parametrize("seed", range(64), ids=lambda seed: f"mutation{seed:02d}")
def test_initial_state_seeded_mutations_are_rejected_without_large_buffers(seed: int) -> None:
    with pytest.raises((InvalidCircuitError, ValueError)) as raised:
        Simulator(device=Device.CPU).run(
            CircuitBuilder(2).build(), initial_state=_initial_state_mutation(seed)
        )
    _assert_structured_error(raised.value)


def test_unitary_fixed_malformed_shapes_values_and_target_order_are_structured() -> None:
    identity = np.eye(2, dtype=np.complex64)
    cases = (
        ((0,), np.eye(3, dtype=np.complex64)),
        ((0,), np.array([[1, 1], [0, 1]], dtype=np.complex64)),
        ((0,), np.array([[np.nan, 0], [0, 1]], dtype=np.complex64)),
        ((0, 0), np.eye(4, dtype=np.complex64)),
        ((), identity),
    )
    for targets, matrix in cases:
        with pytest.raises(InvalidCircuitError) as raised:
            CircuitBuilder(2).unitary_matrix(targets, matrix).build()
        _assert_structured_error(raised.value)


def _unitary_mutation(seed: int) -> tuple[object, object]:
    kind = seed % 6
    if kind == 0:
        return (0,), np.eye(3, dtype=np.complex64)
    if kind == 1:
        return (0,), np.array([[1, 1], [0, 1]], dtype=np.complex64)
    if kind == 2:
        return (0,), np.array([[np.nan, 0], [0, 1]], dtype=np.complex64)
    if kind == 3:
        return (0, 0), np.eye(4, dtype=np.complex64)
    if kind == 4:
        return (), np.eye(2, dtype=np.complex64)
    return (0,), np.array([[1, 1], [0, 1]], dtype=np.complex64)


@pytest.mark.parametrize("seed", range(64), ids=lambda seed: f"mutation{seed:02d}")
def test_unitary_seeded_mutations_are_rejected_before_execution(seed: int) -> None:
    targets, matrix = _unitary_mutation(seed)
    with pytest.raises(InvalidCircuitError) as raised:
        CircuitBuilder(2).unitary_matrix(targets, matrix).build()
    _assert_structured_error(raised.value)


def test_quri_unknown_gate_precedes_foreign_binding_and_conversion() -> None:
    gate = _ForeignGate("ParametricU1")
    source = type(
        "ForeignParametricCircuit",
        (),
        {
            "gates": (gate,),
            "parameter_count": 1,
            "bind_parameters": lambda self, values: (_ for _ in ()).throw(
                AssertionError("unsupported name must be rejected before binding")
            ),
        },
    )()
    from qulomb_quri import convert_parametric_circuit

    with pytest.raises(UnsupportedGateError) as raised:
        convert_parametric_circuit(source, [float("nan")])
    _assert_structured_error(raised.value)


def test_quri_binding_and_foreign_numeric_failures_are_structured() -> None:
    gate = _ForeignGate("RX", params=(float("nan"),))
    binding_source = type(
        "BindingFailureCircuit",
        (),
        {
            "gates": (type("ParametricRX", (), {"name": "ParametricRX"})(),),
            "parameter_count": 1,
            "bind_parameters": lambda self, values: (_ for _ in ()).throw(
                RuntimeError("binding failed")
            ),
        },
    )()
    from qulomb_quri import convert_parametric_circuit

    with pytest.raises(CircuitConversionError) as raised:
        convert_parametric_circuit(binding_source, [0.2])
    _assert_structured_error(raised.value)
    for malformed in (
        _ExplodingName(),
        _ForeignGate("RX", targets=_ExplodingIndex()),
        _ForeignGate("RX", params=_ExplodingParams()),
        gate,
    ):
        source = _ForeignCircuit((malformed,))
        with pytest.raises((CircuitConversionError, UnsupportedGateError)) as raised:
            convert_circuit(source)
        _assert_structured_error(raised.value)


def _quri_mutation(seed: int) -> object:
    kind = seed % 8
    if kind == 0:
        return _ForeignCircuit((_ForeignGate("unknown"),))
    if kind == 1:
        return _ForeignCircuit((_ForeignGate("RX", targets=_ExplodingIndex()),))
    if kind == 2:
        return _ForeignCircuit((_ForeignGate("RX", params=_ExplodingParams()),))
    if kind == 3:
        return _ForeignCircuit((_ExplodingName(),))
    if kind == 4:
        return _ForeignCircuit((_ForeignGate("RX", params=(True,)),))
    if kind == 5:
        return _ForeignCircuit((_ForeignGate("RX", params=(float("nan"),)),))
    if kind == 6:
        return _ForeignCircuit((_ForeignGate("RX", targets=(seed + 1,)),))
    return _ForeignCircuit((_ForeignGate("RX", targets=(0,), params=(1, 2)),))


@pytest.mark.parametrize("seed", range(64), ids=lambda seed: f"mutation{seed:02d}")
def test_quri_foreign_seeded_mutations_have_structured_failures(seed: int) -> None:
    with pytest.raises((CircuitConversionError, UnsupportedGateError)) as raised:
        convert_circuit(_quri_mutation(seed))
    _assert_structured_error(raised.value)


@pytest.mark.skipif(os.environ.get("QULOMB_STRESS") != "1", reason="QULOMB_STRESS=1 required")
def test_opt_in_stress_malformed_mutations_are_bounded_and_structured() -> None:
    simulator = Simulator(device=Device.CPU)
    circuit = CircuitBuilder(2).build()
    for seed in range(1024):
        with pytest.raises(InvalidCircuitError) as raised:
            simulator.run_shots(circuit, _request_mutation(seed), seed=0)
        _assert_structured_error(raised.value)

        with pytest.raises((InvalidCircuitError, ValueError)) as raised:
            simulator.run(circuit, initial_state=_initial_state_mutation(seed))
        _assert_structured_error(raised.value)

        targets, matrix = _unitary_mutation(seed)
        with pytest.raises(InvalidCircuitError) as raised:
            CircuitBuilder(2).unitary_matrix(targets, matrix).build()
        _assert_structured_error(raised.value)

        with pytest.raises((CircuitConversionError, UnsupportedGateError)) as raised:
            convert_circuit(_quri_mutation(seed))
        _assert_structured_error(raised.value)
