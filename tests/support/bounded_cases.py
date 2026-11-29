"""Small deterministic circuit cases shared by the bounded conformance tests."""

from __future__ import annotations

from dataclasses import dataclass
from math import pi
from typing import Any

import numpy as np
from qulomb import CircuitBuilder

from .qulomb_reference import Circuit as ReferenceCircuit

SEEDS = tuple(range(64))
STRESS_SEEDS = tuple(range(1000))
ANGLE_BOUNDARIES = (0.0, pi / 2, -pi / 2, pi, -pi, 2 * pi, -2 * pi)

# ``i`` is represented as an empty operation because the public Qulomb builder
# intentionally has no identity method.  Keeping it in the generated palette
# still checks that identity positions do not disturb the circuit order.
PALETTE = (
    "i",
    "x",
    "y",
    "z",
    "h",
    "s",
    "sdag",
    "t",
    "tdag",
    "rx",
    "ry",
    "rz",
    "sqrtx",
    "sqrtxdag",
    "sqrty",
    "sqrtydag",
    "global_phase",
    "pauli",
    "pauli_rotation",
    "u1",
    "u2",
    "u3",
    "cnot",
    "cz",
    "swap",
    "toffoli",
    "multi_controlled",
    "unitary_matrix",
)

GPU_PALETTE = tuple(
    kind
    for kind in PALETTE
    if kind not in {"global_phase", "multi_controlled", "pauli", "pauli_rotation"}
)


@dataclass(frozen=True)
class GateCase:
    """Backend-independent gate payload generated from one fixed seed."""

    kind: str
    target: int = 0
    control: int | None = None
    controls: tuple[int, ...] = ()
    targets: tuple[int, ...] = ()
    paulis: tuple[str, ...] = ()
    params: tuple[float, ...] = ()
    angle: float | None = None
    matrix: np.ndarray | None = None


@dataclass(frozen=True)
class CircuitCase:
    """One bounded circuit, including an independently generated initial state."""

    seed: int
    n_qubits: int
    gates: tuple[GateCase, ...]
    initial_kind: str
    initial_seed: int

    @property
    def case_id(self) -> str:
        """Return a stable pytest/replay identifier."""
        return f"seed{self.seed:02d}"

    def initial_state(self, precision: str) -> object:
        """Return a fresh zero, basis, or normalized complex initial state."""
        if self.initial_kind == "zero":
            return None
        if self.initial_kind == "basis":
            return (self.seed * 3 + 1) % (1 << self.n_qubits)

        dtype = np.complex64 if precision == "f32" else np.complex128
        dimension = 1 << self.n_qubits
        rng = np.random.default_rng(self.initial_seed)
        values = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        values = values / np.linalg.norm(values)
        state = np.asarray(values, dtype=dtype)
        if self.initial_kind == "vector_noncontiguous":
            padded = np.empty(dimension * 2, dtype=dtype)
            padded[::2] = state
            padded[1::2] = 0
            return padded[::2]
        return state


def _required_qubits(kind: str) -> int:
    if kind in {"toffoli", "multi_controlled"}:
        return 3
    if kind in {"cnot", "cz", "swap"}:
        return 2
    return 1


def _angle(rng: np.random.Generator, seed: int, offset: int) -> float:
    if seed != 0 and offset < len(ANGLE_BOUNDARIES):
        return ANGLE_BOUNDARIES[(seed + offset) % len(ANGLE_BOUNDARIES)]
    return float(rng.uniform(-2 * pi, 2 * pi))


def _distinct(rng: np.random.Generator, n_qubits: int, count: int) -> tuple[int, ...]:
    return tuple(int(value) for value in rng.choice(n_qubits, size=count, replace=False))


def _unitary(rng: np.random.Generator, arity: int) -> np.ndarray:
    dimension = 1 << arity
    source = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    matrix, triangular = np.linalg.qr(source)
    diagonal = np.diag(triangular)
    phases = np.divide(
        diagonal,
        np.abs(diagonal),
        out=np.ones_like(diagonal),
        where=np.abs(diagonal) > 0,
    )
    # Q is unitary; normalizing its QR diagonal makes the result stable and
    # intentionally leaves non-real entries for phase-sensitive comparisons.
    return np.asarray(matrix * phases, dtype=np.complex128)


def _gate(
    kind: str,
    *,
    n_qubits: int,
    rng: np.random.Generator,
    seed: int,
    offset: int,
    precision: str,
    max_unitary_arity: int = 3,
) -> GateCase:
    target = int(rng.integers(n_qubits))
    if kind in {
        "i",
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdag",
        "t",
        "tdag",
        "sqrtx",
        "sqrtxdag",
        "sqrty",
        "sqrtydag",
    }:
        return GateCase(kind, target=target)
    if kind in {"rx", "ry", "rz", "global_phase"}:
        return GateCase(kind, target=target, angle=_angle(rng, seed, offset))
    if kind in {"u1", "u2", "u3"}:
        count = {"u1": 1, "u2": 2, "u3": 3}[kind]
        params = tuple(_angle(rng, seed, offset + index) for index in range(count))
        return GateCase(kind, target=target, params=params)
    if kind in {"cnot", "cz", "swap"}:
        first, second = _distinct(rng, n_qubits, 2)
        return GateCase(kind, target=first, control=second)
    if kind == "toffoli":
        control1, control2, target = _distinct(rng, n_qubits, 3)
        return GateCase(kind, target=target, controls=(control1, control2))
    if kind == "multi_controlled":
        count = min(2 + (seed + offset) % 2, n_qubits - 1)
        selected = _distinct(rng, n_qubits, count + 1)
        matrix = _unitary(rng, 1)
        return GateCase(
            kind,
            target=selected[-1],
            controls=selected[:-1],
            matrix=matrix.astype(np.complex64 if precision == "f32" else np.complex128),
        )
    if kind in {"pauli", "pauli_rotation"}:
        count = 1 + int(rng.integers(min(3, n_qubits)))
        targets = _distinct(rng, n_qubits, count)
        paulis = tuple(str(value) for value in rng.choice(("X", "Y", "Z"), size=count))
        return GateCase(
            kind,
            target=targets[0],
            targets=targets,
            paulis=paulis,
            angle=_angle(rng, seed, offset) if kind == "pauli_rotation" else None,
        )
    if kind == "unitary_matrix":
        arity = 1 + int(rng.integers(min(max_unitary_arity, n_qubits)))
        targets = _distinct(rng, n_qubits, arity)
        matrix = _unitary(rng, arity)
        if precision == "f32":
            matrix = matrix.astype(np.complex64)
        return GateCase(kind, target=targets[0], targets=targets, matrix=matrix)
    raise AssertionError(f"unknown generated gate: {kind}")


def make_case(seed: int, *, gpu: bool = False, precision: str = "f32") -> CircuitCase:
    """Generate one bounded case without using any production execution result."""
    if seed not in SEEDS:
        raise ValueError(f"seed must be in 0..63, got {seed}")
    palette = GPU_PALETTE if gpu else PALETTE
    rng = np.random.default_rng(0x410000 + seed)
    forced_kind = None if seed == 0 and not gpu else palette[(seed - 1) % len(palette)]
    minimum = _required_qubits(forced_kind) if forced_kind is not None else 1
    n_qubits = max(1 + (seed % 5), minimum)
    gate_count = 0 if seed == 0 and not gpu else 1 + ((seed * 17 + 3) % 24)
    gates: list[GateCase] = []
    for offset in range(gate_count):
        candidates = [kind for kind in palette if _required_qubits(kind) <= n_qubits]
        kind = (
            forced_kind if offset == 0 and forced_kind is not None else str(rng.choice(candidates))
        )
        gates.append(
            _gate(
                kind,
                n_qubits=n_qubits,
                rng=rng,
                seed=seed,
                offset=offset,
                precision=precision,
                max_unitary_arity=2 if gpu else 3,
            )
        )
    initial_kind = ("zero", "basis", "vector", "vector_noncontiguous")[seed % 4]
    return CircuitCase(seed, n_qubits, tuple(gates), initial_kind, 0x410100 + seed)


def make_stress_case(seed: int, *, precision: str = "f32") -> CircuitCase:
    """Generate one opt-in stress case with the issue's exact 8q/64-gate bound."""
    if seed not in STRESS_SEEDS:
        raise ValueError(f"stress seed must be in 0..999, got {seed}")
    rng = np.random.default_rng(0x41000000 + seed)
    gates = tuple(
        _gate(
            PALETTE[(seed + offset) % len(PALETTE)],
            n_qubits=8,
            rng=rng,
            seed=seed,
            offset=offset,
            precision=precision,
        )
        for offset in range(64)
    )
    initial_kind = ("zero", "basis", "vector", "vector_noncontiguous")[seed % 4]
    return CircuitCase(seed, 8, gates, initial_kind, 0x41010000 + seed)


def _append_gate(builder: Any, gate: GateCase) -> Any:
    """Append one payload to either the public or reference builder."""
    kind = gate.kind
    if kind == "i":
        return builder
    if kind in {
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdag",
        "t",
        "tdag",
        "sqrtx",
        "sqrtxdag",
        "sqrty",
        "sqrtydag",
    }:
        return getattr(builder, kind)(gate.target)
    if kind in {"rx", "ry", "rz"}:
        return getattr(builder, kind)(gate.target, gate.angle)
    if kind == "global_phase":
        return builder.global_phase(gate.angle)
    if kind in {"u1", "u2", "u3"}:
        return getattr(builder, kind)(gate.target, *gate.params)
    if kind in {"cnot", "cz"}:
        return getattr(builder, kind)(gate.control, gate.target)
    if kind == "swap":
        return builder.swap(gate.target, gate.control)
    if kind == "toffoli":
        return builder.toffoli(*gate.controls, gate.target)
    if kind == "multi_controlled":
        method = getattr(builder, "_multi_controlled", None)
        if method is None:
            method = builder.multi_controlled
        return method(gate.controls, gate.target, gate.matrix)
    if kind in {"pauli", "pauli_rotation"}:
        method = getattr(builder, kind)
        args = (gate.targets, gate.paulis)
        return method(*args) if kind == "pauli" else method(*args, gate.angle)
    if kind == "unitary_matrix":
        return builder.unitary_matrix(gate.targets, gate.matrix)
    raise AssertionError(f"unknown generated gate: {kind}")


def build_qulomb(case: CircuitCase):
    """Build an immutable public Qulomb circuit from independent gate payloads."""
    builder = CircuitBuilder(case.n_qubits)
    for gate in case.gates:
        _append_gate(builder, gate)
    return builder.build()


def build_reference(case: CircuitCase) -> ReferenceCircuit:
    """Build the independent NumPy-reference circuit from the same payloads."""
    circuit = ReferenceCircuit(case.n_qubits)
    for gate in case.gates:
        circuit = _append_gate(circuit, gate)
    return circuit


def describe_case(case: CircuitCase) -> str:
    """Return replay-oriented diagnostics, including generated matrices."""
    gates = []
    for index, gate in enumerate(case.gates):
        item = {
            "index": index,
            "kind": gate.kind,
            "target": gate.target,
            "control": gate.control,
            "controls": gate.controls,
            "targets": gate.targets,
            "paulis": gate.paulis,
            "params": gate.params,
            "angle": gate.angle,
        }
        if gate.matrix is not None:
            item["matrix"] = np.array2string(gate.matrix, precision=7, threshold=256)
        gates.append(item)
    return f"case={case.case_id} n_qubits={case.n_qubits} initial={case.initial_kind} gates={gates}"


def require_coverage(cases: tuple[CircuitCase, ...]) -> None:
    """Assert required palette, angle, initial-state, and arity coverage."""
    kinds = {gate.kind for case in cases for gate in case.gates}
    missing = set(PALETTE) - kinds
    if missing:
        raise AssertionError(f"deterministic palette coverage missing: {sorted(missing)}")
    angles = {gate.angle for case in cases for gate in case.gates if gate.angle is not None}
    for angle in ANGLE_BOUNDARIES:
        if not any(np.isclose(angle, candidate) for candidate in angles):
            raise AssertionError(f"deterministic angle coverage missing: {angle}")
    initial_kinds = {case.initial_kind for case in cases}
    if initial_kinds != {"zero", "basis", "vector", "vector_noncontiguous"}:
        raise AssertionError(f"deterministic initial-state coverage incomplete: {initial_kinds}")
    unitary_arities = {
        len(gate.targets) for case in cases for gate in case.gates if gate.kind == "unitary_matrix"
    }
    if unitary_arities != {1, 2, 3}:
        raise AssertionError(f"unitary arity coverage incomplete: {unitary_arities}")
    if not any(
        gate.kind in {"cnot", "cz", "swap"} and gate.target != gate.control
        for case in cases
        for gate in case.gates
    ):
        raise AssertionError("asymmetric target/control coverage missing")
