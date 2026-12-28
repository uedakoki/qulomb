"""Check Qulomb placement and public CPU results for ordered resolver responses."""

from collections.abc import Sequence
from unittest.mock import Mock, call

import numpy as np
import pytest
from qulomb import UnsupportedCapabilityError
from qulomb_quri import (
    create_density_matrix_estimator,
    create_density_matrix_ideal_state_sampler,
    create_stochastic_vector_state_sampler,
)
from qulomb_quri._density_noise import _scheduled_noise
from qulomb_quri.errors import CircuitConversionError
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import (
    BitFlipNoise,
    DepthIntervalNoise,
    GateIntervalNoise,
    GateNoiseInstruction,
    MeasurementNoise,
    NoiseModel,
    PauliNoise,
    PhaseFlipNoise,
    ResetNoise,
)
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import QuantumStateVector

WIDTH = 5
GATES = (
    ("Identity", (3,)),
    ("X", (0,)),
    ("CNOT", (3, 0)),
    ("X", (1,)),
    ("CNOT", (0, 1)),
    ("Identity", (3,)),
    ("TOFFOLI", (1, 3, 0)),
    ("CNOT", (1, 3)),
)

type Pair = tuple[tuple[int, ...], str]
type Event = tuple[int, tuple[int, ...], str]


def _circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(WIDTH)
    for name, wires in GATES:
        getattr(circuit, f"add_{name}_gate")(*wires)
    return circuit


def _model(swapped: bool) -> NoiseModel:
    flip = BitFlipNoise(1.0)
    phase = PhaseFlipNoise(1.0)
    y = PauliNoise([[2]], [1.0])
    depth = DepthIntervalNoise([flip, phase], 2)
    gate = GateIntervalNoise([y, phase], 2)
    readout = MeasurementNoise([ResetNoise(0.0, 1.0)], (2, 0, 2))
    return NoiseModel(
        [
            BitFlipNoise(1.0, (1, 3), ("CNOT",)),
            ResetNoise(1.0, 0.0, (1,), ("CNOT",)),
            *((gate, readout, depth) if swapped else (depth, gate, readout)),
            DepthIntervalNoise([phase, y], 3),
            GateIntervalNoise([flip], 3),
            MeasurementNoise([flip]),
        ]
    )


def _decode(pairs: Sequence[tuple[Sequence[int], GateNoiseInstruction]]) -> tuple[Pair, ...]:
    lookup = {
        ("BitFlipNoise", (1.0,)): "flip",
        ("PhaseFlipNoise", (1.0,)): "phase",
        ("PauliNoise", ()): "y",
        ("ResetNoise", (1.0, 0.0)): "clear",
        ("ResetNoise", (0.0, 1.0)): "set",
    }
    return tuple((tuple(qs), lookup[(noise.name, tuple(noise.params))]) for qs, noise in pairs)


def _resolved(
    circuit: QuantumCircuit, model: NoiseModel
) -> tuple[tuple[str, tuple[Pair, ...]], ...]:
    resolver = model.noises_for_circuit()
    actual = []
    for gate in circuit.gates:
        wires = (*gate.control_indices, *gate.target_indices)
        actual.extend(
            (
                ("depth", _decode(resolver.noises_for_depth(wires, circuit))),
                ("direct", _decode(model.noises_for_gate(gate))),
                ("interval", _decode(resolver.noises_for_gate(gate, circuit))),
            )
        )
    actual.append(("depth", _decode(resolver.noises_for_depth(tuple(range(WIDTH)), circuit))))
    return tuple(actual)


def _flatten(trace: tuple[tuple[str, tuple[Pair, ...]], ...]) -> tuple[Event, ...]:
    count = 0
    flat = []
    for i, (phase, pairs) in enumerate(trace):
        if phase == "direct" and GATES[i // 3][0] != "Identity":
            count += 1
        flat.extend((count, wires, op) for wires, op in pairs)
    return tuple(flat)


def _keys(trace: tuple[tuple[str, tuple[Pair, ...]], ...]) -> tuple[int, ...]:
    keys = []
    for initial in range(2**WIDTH):
        value = initial
        for i, (phase, pairs) in enumerate(trace):
            if phase == "direct":
                name, (*controls, target) = GATES[i // 3]
                if name != "Identity" and all(value & (1 << q) for q in controls):
                    value ^= 1 << target
            for (q,), op in pairs:
                mask = 1 << q
                value = {
                    "flip": value ^ mask,
                    "y": value ^ mask,
                    "phase": value,
                    "clear": value & ~mask,
                    "set": value | mask,
                }[op]
        keys.append(value)
    return tuple(keys)


@pytest.mark.parametrize("swapped", [False, True])
def test_public_noise_follows_resolved_trace(swapped: bool) -> None:
    circuit = _circuit()
    original_gates = tuple(circuit.gates)
    model = _model(swapped)
    trace = _resolved(circuit, model)
    actual = _scheduled_noise(model, circuit, qubit_count=WIDTH)
    assert tuple((b, *_decode([(q, n)])[0]) for b, q, n in actual) == _flatten(trace)
    keys = _keys(trace)
    for precision in ("f32", "f64"):
        ideal = create_density_matrix_ideal_state_sampler(model, device="cpu", precision=precision)
        sample = create_stochastic_vector_state_sampler(
            model, device="cpu", precision=precision, seed=812
        )
        estimate = create_density_matrix_estimator(model, device="cpu", precision=precision)
        for initial, expected in enumerate(keys):
            v = np.zeros(2**WIDTH, dtype=np.complex128)
            v[initial] = 1
            state = QuantumStateVector(WIDTH, vector=v, circuit=circuit)
            # Each channel maps a basis state deterministically. Two shots exercise accumulation.
            assert ideal(state, 2) == sample(state, 2) == {expected: 2}
            result = estimate(pauli_label("Z0"), state)
            assert result.value == 1 - 2 * (expected & 1)
            assert result.error == 0
            assert v[initial] == 1 and np.flatnonzero(v).tolist() == [initial]
            np.testing.assert_array_equal(state.vector, v)
            assert tuple(state.circuit.gates) == original_gates
    assert tuple(circuit.gates) == original_gates


def test_first_unsupported_noise() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    # Public opaque GateNoiseInstruction is an accepted upstream object;
    # Qulomb does not support these channel names. Ordering selects the error.
    for names in (("UnknownFirst", "UnknownLast"), ("UnknownLast", "UnknownFirst")):
        model = NoiseModel([GateNoiseInstruction(n, 1, (), (0,), ("X",)) for n in names])
        first, second = (noise.name for _, noise in model.noises_for_gate(circuit.gates[0]))
        density = create_density_matrix_ideal_state_sampler(model, device="cpu", precision="f64")
        trajectory = create_stochastic_vector_state_sampler(
            model, device="cpu", precision="f64", seed=812
        )
        v = np.array([1, 0], dtype=np.complex128)
        state = QuantumStateVector(1, vector=v, circuit=circuit)
        for sample in (density, trajectory):
            with pytest.raises(UnsupportedCapabilityError, match=first) as result:
                sample(state, 8)
            assert result.value.error_code == "unsupported_capability"
            assert second not in str(result.value)
        np.testing.assert_array_equal(state.vector, v)


def test_ordered_noise_requests() -> None:
    circuit = QuantumCircuit(3)
    circuit.add_Identity_gate(1)
    circuit.add_CNOT_gate(2, 0)
    identity, cnot = circuit.gates
    model = Mock(spec=NoiseModel)
    resolver = model.noises_for_circuit.return_value
    flip = BitFlipNoise(1.0)
    joint = PauliNoise([[1, 0]], [1.0], (0, 2), ("CNOT",))
    phase = PhaseFlipNoise(1.0)
    resolver.noises_for_depth.side_effect = [
        [((1,), flip)],
        [((2,), phase)],
        [((0,), flip)],
    ]
    model.noises_for_gate.side_effect = [[], [((2, 0), joint)]]
    resolver.noises_for_gate.side_effect = [[((1,), phase)], [((2,), flip)]]

    assert _scheduled_noise(model, circuit, qubit_count=3) == [
        (0, (1,), flip),
        (0, (1,), phase),
        (0, (2,), phase),
        (1, (0, 2), joint),
        (1, (2,), flip),
        (1, (0,), flip),
    ]
    assert model.mock_calls == [
        call.noises_for_circuit(),
        call.noises_for_circuit().noises_for_depth((1,), circuit),
        call.noises_for_gate(identity),
        call.noises_for_circuit().noises_for_gate(identity, circuit),
        call.noises_for_circuit().noises_for_depth((2, 0), circuit),
        call.noises_for_gate(cnot),
        call.noises_for_circuit().noises_for_gate(cnot, circuit),
        call.noises_for_circuit().noises_for_depth((0, 1, 2), circuit),
    ]


@pytest.mark.parametrize("terminal", [False, True])
def test_noise_request_error(terminal: bool) -> None:
    circuit = QuantumCircuit(1)
    if not terminal:
        circuit.add_X_gate(0)
    model = Mock(spec=NoiseModel)
    query = model.noises_for_circuit.return_value.noises_for_depth
    error = ValueError("resolver unavailable")
    query.side_effect = error
    stage = "terminal " if terminal else ""
    with pytest.raises(
        CircuitConversionError, match=f"QURI NoiseModel {stage}placement failed"
    ) as result:
        _scheduled_noise(model, circuit, qubit_count=1)
    assert result.value.__cause__ is error
    query.assert_called_once_with((0,), circuit)
    model.noises_for_gate.assert_not_called()


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_public_joint_pauli_uses_explicit_axes(precision: str) -> None:
    circuit = QuantumCircuit(3)
    circuit.add_CNOT_gate(2, 0)
    circuit.add_SWAP_gate(0, 1)
    # X acts on the first configured axis q0 (not the first CNOT wire q2).
    # SWAP then moves the excitation to q1.
    model = NoiseModel([PauliNoise([[1, 0]], [1.0], (0, 2), ("CNOT",))])
    state = QuantumStateVector(3, vector=np.eye(1, 8, dtype=np.complex128)[0], circuit=circuit)
    density = create_density_matrix_ideal_state_sampler(model, device="cpu", precision=precision)
    trajectory = create_stochastic_vector_state_sampler(
        model, device="cpu", precision=precision, seed=812
    )
    assert density(state, 8) == trajectory(state, 8) == {2: 8}
