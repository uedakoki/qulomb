"""Reusable QURI parametric circuits and one-shot execution."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

from qulomb import Circuit, InvalidCircuitError, Simulator, StateVector
from quri_parts.circuit import (
    GateSequence,
    ImmutableParametricQuantumCircuit,
    ImmutableQuantumCircuit,
    MutableParametricQuantumCircuitProtocol,
    Parameter,
    ParametricQuantumCircuitProtocol,
    ParametricQuantumGate,
    QuantumCircuit,
    QuantumGate,
)
from quri_parts.circuit.parameter_mapping import ParameterMapping

from ._types import CircuitLike, ParametricCircuitLike
from .convert import (
    _CompiledCircuit,
    _validate_parametric_gate_names,
    _validated_parametric_binding_values,
    convert_circuit,
    convert_parametric_circuit,
)
from .errors import CircuitConversionError


@dataclass(frozen=True, slots=True)
class _CompiledParametricCircuit:
    """QURI mapping and native operation plan, independent of any parameter point."""

    _source: ParametricQuantumCircuitProtocol
    _map: Callable[[Sequence[float]], Sequence[float]]
    _bind: Callable[[Sequence[float]], Circuit]

    @property
    def parameter_count(self) -> int:
        return self._source.parameter_count

    @property
    def qubit_count(self) -> int:
        return self._source.qubit_count

    @property
    def gates(self) -> Sequence[QuantumGate | ParametricQuantumGate]:
        return self._source.gates

    @property
    def cbit_count(self) -> int:
        return self._source.cbit_count

    @property
    def depth(self) -> int:
        return self._source.depth

    @property
    def param_mapping(self) -> ParameterMapping:
        return self._source.param_mapping

    @property
    def has_trivial_parameter_mapping(self) -> bool:
        return self._source.has_trivial_parameter_mapping

    def get_mutable_copy(self) -> MutableParametricQuantumCircuitProtocol:
        return self._source.get_mutable_copy()

    def primitive_circuit(self) -> ImmutableParametricQuantumCircuit:
        return self._source.primitive_circuit()

    def __add__(
        self, gates: GateSequence | ParametricQuantumCircuitProtocol
    ) -> ParametricQuantumCircuitProtocol:
        return self._source + gates

    def __radd__(
        self, gates: GateSequence | ParametricQuantumCircuitProtocol
    ) -> ParametricQuantumCircuitProtocol:
        return self._source.__radd__(gates)

    def bind_parameters_by_dict(
        self, params_dict: dict[Parameter, float]
    ) -> ImmutableQuantumCircuit:
        return self.bind_parameters([params_dict[p] for p in self.param_mapping.in_params])

    def freeze(self) -> _CompiledParametricCircuit:
        return self

    def bind(self, values: Sequence[float]) -> Circuit:
        """Bind a fresh Qulomb circuit without materializing QURI gates."""
        point = _validated_parametric_binding_values(values, expected_count=self.parameter_count)
        return self._bind_point(point)

    def _bind_point(self, point: tuple[float, ...]) -> Circuit:
        try:
            return self._bind(self._map(point))
        except (InvalidCircuitError, ValueError, OverflowError) as exc:
            raise CircuitConversionError("invalid QURI mapped rotation angle") from exc

    def bind_parameters(self, params: Sequence[float]) -> ImmutableQuantumCircuit:
        """Bind a QURI circuit that reuses the corresponding Qulomb snapshot."""
        point = _validated_parametric_binding_values(params, expected_count=self.parameter_count)
        snapshot = self._bind_point(point)
        return _CompiledCircuit(self._source.bind_parameters(point), snapshot)


def compile_parametric_circuit(
    circuit: ParametricQuantumCircuitProtocol,
) -> _CompiledParametricCircuit:
    """Compile a QURI circuit with independent or linearly mapped rotations.

    Call `bind(values)` for a new Qulomb circuit or `bind_parameters(values)`
    for a QURI circuit suitable for vector sampling and estimation. Both
    take finite real values in registration order. Neither retains the point.
    """
    source = circuit.freeze()
    gates = source.gates
    names = _validate_parametric_gate_names(gates, reject_explicitly_unsupported=True)
    operations: list[Circuit | tuple[str, list[int], list[str]]] = []
    start = 0

    def append_static(start: int, stop: int) -> None:
        if stop > start:
            run = QuantumCircuit(
                source.qubit_count,
                source.cbit_count,
                cast(Sequence[QuantumGate], gates[start:stop]),
            )
            operations.append(convert_circuit(cast(CircuitLike, run)))

    for index, (gate, name) in enumerate(zip(gates, names, strict=True)):
        if not name.startswith("Parametric"):
            continue
        append_static(start, index)
        start = index + 1
        targets = list(gate.target_indices)
        ids = gate.pauli_ids
        if name == "ParametricPauliRotation":
            valid = len(targets) == len(ids) > 0 and all(i in (1, 2, 3) for i in ids)
        else:
            valid = len(targets) == 1 and not ids
        if gate.control_indices or not valid:
            raise CircuitConversionError(f"invalid QURI parametric gate payload for {name}")
        operations.append((name.removeprefix("Parametric"), targets, ["XYZ"[i - 1] for i in ids]))
    append_static(start, len(gates))
    try:
        bind = Circuit._compile_rotations(source.qubit_count, operations)
    except InvalidCircuitError as exc:
        raise CircuitConversionError("invalid QURI parametric circuit") from exc
    return _CompiledParametricCircuit(source, source.param_mapping.seq_mapper, bind)


def run_parametric(
    quri_circuit: ParametricCircuitLike,
    parameter_values: Sequence[float],
    *,
    device: str = "cpu",
    precision: str = "f32",
) -> StateVector:
    """Bind, convert, and execute one parameter vector through public APIs."""
    circuit = convert_parametric_circuit(quri_circuit, parameter_values)
    return Simulator(device=device, precision=precision).run(circuit)
