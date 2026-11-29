"""Shared primitive-gate Qulacs oracle for tests and repository benchmarks."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from qulomb._gate_metadata import GATE_SPECS, GateKind, GatePayload

PRIMITIVE_GATE_KINDS = frozenset(
    {
        GateKind.X,
        GateKind.H,
        GateKind.RX,
        GateKind.RY,
        GateKind.RZ,
        GateKind.CNOT,
        GateKind.CZ,
    }
)


@dataclass(frozen=True)
class GateSpec:
    kind: GateKind
    target: int
    control: int | None = None
    angle_radians: float | None = None

    def __post_init__(self) -> None:
        try:
            kind = GateKind(self.kind)
        except ValueError as exc:
            raise ValueError(f"unsupported benchmark gate kind: {self.kind}") from exc
        object.__setattr__(self, "kind", kind)
        if kind not in PRIMITIVE_GATE_KINDS:
            raise ValueError(f"unsupported benchmark gate kind: {kind}")
        metadata = GATE_SPECS[kind]
        control_count = metadata.control_arity.minimum
        if control_count == 1 and self.control is None:
            raise ValueError(f"{kind.value} requires control")
        if control_count == 0 and self.control is not None:
            raise ValueError(f"{kind.value} does not accept control")
        parameter_count = metadata.parameter_shape.scalar_count
        if parameter_count == 1 and self.angle_radians is None:
            raise ValueError(f"{kind.value} requires angle_radians")
        if parameter_count == 0 and self.angle_radians is not None:
            raise ValueError(f"{kind.value} does not accept angle_radians")

    @classmethod
    def from_mapping(cls, gate: Mapping[str, Any]) -> GateSpec:
        try:
            return cls(
                kind=GateKind(str(gate["gate"])),
                target=int(gate["target"]),
                control=int(gate["control"]) if "control" in gate else None,
                angle_radians=float(gate["angle_radians"]) if "angle_radians" in gate else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid gate specification: {exc}") from exc

    def to_mapping(self) -> dict[str, Any]:
        gate: dict[str, Any] = {"gate": self.kind.value, "target": self.target}
        if self.control is not None:
            gate["control"] = self.control
        if self.angle_radians is not None:
            gate["angle_radians"] = self.angle_radians
        return gate

    def to_payload(self) -> GatePayload:
        return GatePayload(
            kind=self.kind,
            targets=(self.target,),
            controls=() if self.control is None else (self.control,),
            parameters=() if self.angle_radians is None else (self.angle_radians,),
        )


def _qulacs_rotation(method: str) -> Callable[[Any, GateSpec], None]:
    def apply(circuit: Any, gate: GateSpec) -> None:
        # Qulacs' rotation convention is opposite to Qulomb's reference convention.
        getattr(circuit, method)(gate.target, -cast(float, gate.angle_radians))

    return apply


QULACS_GATE_DISPATCH: Mapping[GateKind, Callable[[Any, GateSpec], None]] = {
    GateKind.X: lambda circuit, gate: circuit.add_X_gate(gate.target),
    GateKind.H: lambda circuit, gate: circuit.add_H_gate(gate.target),
    GateKind.RX: _qulacs_rotation("add_RX_gate"),
    GateKind.RY: _qulacs_rotation("add_RY_gate"),
    GateKind.RZ: _qulacs_rotation("add_RZ_gate"),
    GateKind.CNOT: lambda circuit, gate: circuit.add_CNOT_gate(
        cast(int, gate.control), gate.target
    ),
    GateKind.CZ: lambda circuit, gate: circuit.add_CZ_gate(cast(int, gate.control), gate.target),
}


def apply_qulacs_gate(circuit: Any, gate: GateSpec | Mapping[str, Any]) -> None:
    spec = gate if isinstance(gate, GateSpec) else GateSpec.from_mapping(gate)
    adapter = QULACS_GATE_DISPATCH.get(spec.kind)
    if adapter is None:
        raise ValueError(f"unsupported baseline v2 gate: {spec.kind}")
    adapter(circuit, spec)


def build_qulacs_circuit(n_qubits: int, gates: Sequence[GateSpec | Mapping[str, Any]]) -> Any:
    from qulacs import QuantumCircuit as QulacsCircuit

    circuit = QulacsCircuit(n_qubits)
    for gate in gates:
        apply_qulacs_gate(circuit, gate)
    return circuit
