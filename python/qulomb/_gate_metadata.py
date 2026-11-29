"""Internal typed gate metadata and builder dispatch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType


class GateKind(StrEnum):
    """Gate kinds supported by the Python circuit builder."""

    X = "x"
    Y = "y"
    Z = "z"
    H = "h"
    S = "s"
    SDAG = "sdag"
    T = "t"
    TDAG = "tdag"
    RX = "rx"
    RY = "ry"
    RZ = "rz"
    SQRTX = "sqrtx"
    SQRTY = "sqrty"
    U1 = "u1"
    U2 = "u2"
    U3 = "u3"
    CNOT = "cnot"
    CZ = "cz"
    SWAP = "swap"
    TOFFOLI = "toffoli"
    UNITARY_MATRIX = "unitary_matrix"


class ParameterShape(StrEnum):
    """Parameter payload shapes accepted by gate builders."""

    NONE = "none"
    ANGLE = "angle"
    U2 = "u2"
    U3 = "u3"
    MATRIX = "matrix"

    @property
    def scalar_count(self) -> int:
        """Return the required number of scalar parameters."""
        return {
            ParameterShape.NONE: 0,
            ParameterShape.ANGLE: 1,
            ParameterShape.U2: 2,
            ParameterShape.U3: 3,
            ParameterShape.MATRIX: 0,
        }[self]


@dataclass(frozen=True)
class QubitArity:
    """Allowed inclusive qubit-count range for one payload field."""

    minimum: int
    maximum: int

    @classmethod
    def exact(cls, count: int) -> QubitArity:
        """Create an exact arity."""
        return cls(count, count)

    def accepts(self, count: int) -> bool:
        """Return whether `count` is allowed."""
        return self.minimum <= count <= self.maximum

    def describe(self, field: str) -> str:
        """Describe the expected field count for an error message."""
        if self.minimum == self.maximum:
            number = {0: "no", 1: "one", 2: "two", 3: "three"}.get(self.minimum, str(self.minimum))
            suffix = field if self.minimum == 1 else f"{field}s"
            return f"expected {number} {suffix}"
        return f"expected between {self.minimum} and {self.maximum} {field}s"


@dataclass(frozen=True)
class GateSpec:
    """Canonical metadata for one Python builder gate."""

    kind: GateKind
    builder_method: str
    target_arity: QubitArity
    control_arity: QubitArity
    parameter_shape: ParameterShape


@dataclass(frozen=True)
class GatePayload:
    """Typed gate invocation payload consumed by `dispatch_gate`."""

    kind: GateKind
    targets: tuple[int, ...]
    controls: tuple[int, ...] = ()
    parameters: tuple[float, ...] = ()
    matrix: object | None = None


class GatePayloadError(ValueError):
    """Raised when a typed gate payload does not match its metadata."""


def _spec(
    kind: GateKind,
    *,
    targets: int | tuple[int, int] = 1,
    controls: int = 0,
    parameters: ParameterShape = ParameterShape.NONE,
) -> GateSpec:
    target_arity = QubitArity.exact(targets) if isinstance(targets, int) else QubitArity(*targets)
    return GateSpec(
        kind=kind,
        builder_method=kind.value,
        target_arity=target_arity,
        control_arity=QubitArity.exact(controls),
        parameter_shape=parameters,
    )


GATE_SPECS: Mapping[GateKind, GateSpec] = MappingProxyType(
    {
        spec.kind: spec
        for spec in (
            _spec(GateKind.X),
            _spec(GateKind.Y),
            _spec(GateKind.Z),
            _spec(GateKind.H),
            _spec(GateKind.S),
            _spec(GateKind.SDAG),
            _spec(GateKind.T),
            _spec(GateKind.TDAG),
            _spec(GateKind.RX, parameters=ParameterShape.ANGLE),
            _spec(GateKind.RY, parameters=ParameterShape.ANGLE),
            _spec(GateKind.RZ, parameters=ParameterShape.ANGLE),
            _spec(GateKind.SQRTX),
            _spec(GateKind.SQRTY),
            _spec(GateKind.U1, parameters=ParameterShape.ANGLE),
            _spec(GateKind.U2, parameters=ParameterShape.U2),
            _spec(GateKind.U3, parameters=ParameterShape.U3),
            _spec(GateKind.CNOT, controls=1),
            _spec(GateKind.CZ, controls=1),
            _spec(GateKind.SWAP, targets=2),
            _spec(GateKind.TOFFOLI, controls=2),
            _spec(
                GateKind.UNITARY_MATRIX,
                targets=(1, 2),
                parameters=ParameterShape.MATRIX,
            ),
        )
    }
)


@dataclass(frozen=True)
class BackendGateSet:
    """Complete supported/unsupported classification for one backend."""

    name: str
    supported: frozenset[GateKind]
    unsupported: Mapping[GateKind, str]

    def __post_init__(self) -> None:
        """Validate and freeze the backend classification."""
        supported = frozenset(self.supported)
        unsupported = MappingProxyType(dict(self.unsupported))
        object.__setattr__(self, "supported", supported)
        object.__setattr__(self, "unsupported", unsupported)
        unknown = [kind for kind in (*supported, *unsupported) if not isinstance(kind, GateKind)]
        if unknown:
            raise ValueError(f"{self.name} gate set contains unknown gate kinds: {unknown}")
        overlap = supported & unsupported.keys()
        if overlap:
            raise ValueError(f"{self.name} gate set classifies gates twice: {sorted(overlap)}")
        classified = supported | unsupported.keys()
        expected = set(GateKind)
        if classified != expected:
            missing = expected - classified
            raise ValueError(
                f"{self.name} gate set must classify every gate kind: {sorted(missing)}"
            )
        invalid_reasons = [
            kind
            for kind, reason in unsupported.items()
            if not isinstance(reason, str) or not reason.strip()
        ]
        if invalid_reasons:
            raise ValueError(
                f"{self.name} gate set requires non-empty string reasons for unsupported gates: "
                f"{sorted(invalid_reasons)}"
            )

    def supports(self, kind: GateKind) -> bool:
        """Return whether this backend supports `kind`."""
        return kind in self.supported

    def unsupported_reason(self, kind: GateKind) -> str | None:
        """Return this backend's reason for not supporting `kind`."""
        return self.unsupported.get(kind)


def dispatch_gate[BuilderT](builder: BuilderT, payload: GatePayload) -> BuilderT:
    """Validate and append one typed gate payload to `builder`."""
    spec = GATE_SPECS[payload.kind]
    if not spec.target_arity.accepts(len(payload.targets)):
        raise GatePayloadError(spec.target_arity.describe("target"))
    if not spec.control_arity.accepts(len(payload.controls)):
        raise GatePayloadError(spec.control_arity.describe("control"))
    parameter_count = spec.parameter_shape.scalar_count
    if len(payload.parameters) != parameter_count:
        raise GatePayloadError(QubitArity.exact(parameter_count).describe("parameter"))
    if spec.parameter_shape is ParameterShape.MATRIX:
        if payload.matrix is None:
            raise GatePayloadError("missing unitary_matrix")
        args: tuple[object, ...] = (payload.targets, payload.matrix)
    else:
        if payload.matrix is not None:
            raise GatePayloadError("unexpected matrix")
        args = (*payload.controls, *payload.targets, *payload.parameters)
    method = getattr(builder, spec.builder_method)
    return method(*args)
