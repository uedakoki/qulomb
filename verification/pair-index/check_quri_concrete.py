"""Check the locked catalog, actual conversion/build seams and bounded public observations."""

from __future__ import annotations

import ast
import hashlib
import runpy
import sys
from collections.abc import Callable, Iterator
from importlib.metadata import distribution
from pathlib import Path
from struct import calcsize
from types import ModuleType, SimpleNamespace
from typing import Never
from unittest.mock import patch

import extract_parametric_binding as binding
import numpy as np
import qulomb
import qulomb_quri
import qulomb_quri.convert as adapter
import quri_parts.circuit as quri

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONVERT = "python/qulomb_quri/convert.py"
BUILDER = "python/qulomb/circuit.py"
PY_NATIVE = "crates/qulomb-python/src/"
CORE_CIRCUIT = "crates/qulomb-core/src/circuit.rs"

# QURI's named factories and the specialized shape rules from quri_adapter.md.
ANGLES = {
    "RX": ("angle",),
    "RY": ("angle",),
    "RZ": ("angle",),
    "U1": ("lambda",),
    "U2": ("phi", "lambda"),
    "U3": ("theta", "phi", "lambda"),
}
BOUND = {"ParametricRX", "ParametricRY", "ParametricRZ", "ParametricPauliRotation"}
CORE_METHODS = "pauli pauli_rotation unitary_matrix unitary_matrix_f64 multi_controlled"
SPECIAL_METHODS = {
    "Pauli": "pauli",
    "PauliRotation": "pauli_rotation",
    "Permutation": "_multi_controlled",
    "UnitaryMatrix": "unitary_matrix",
}
CATALOG_SHA = "7db9b56b996b44929880375633eab4ea13de3af0f129e1435be98fd219458f19"


Arity = int | tuple[int, int | None]
Shape = str | tuple[str, ...] | None
Row = tuple[str, str, str | None, Arity, Arity, Shape]
Indices = tuple[int, ...]
Scalars = tuple[float, ...]
Call = tuple[str, tuple[object, ...]]


def _expected_shape(name: str, names: ModuleType) -> tuple[Arity, Arity, Shape]:
    bare = name.removeprefix("Parametric").removeprefix("MC")
    scalars = ANGLES.get(bare, ())
    parameters = scalars if "lambda" in scalars else next(iter(scalars), None)
    controls, targets = 0, 1
    if name in names.MC_GATE_NAMES:
        controls = (1, None)
    elif name in {"CNOT", "CZ"}:
        controls = 1
    elif name == "TOFFOLI":
        controls = 2
    elif name == "SWAP":
        targets = 2
    elif name == "Permutation":
        return (0, None), (1, None), "permutation_table"
    elif bare in SPECIAL_METHODS or name == "Measurement":
        targets = (1, None)
        parameters = {
            "Pauli": ("paulis",),
            "PauliRotation": ("paulis", "angle"),
            "UnitaryMatrix": "matrix",
        }.get(bare)
    return controls, targets, parameters


def _catalog() -> dict[str, Row]:
    # Reuse locked native extension and Python module provenance checks, not affine proofs.
    binding._quri_files()
    names = quri.gate_names
    path = distribution("quri-parts-circuit").locate_file("quri_parts/circuit/gate_names.py")
    if Path(names.__file__).resolve() != path.resolve() or _sha(path.read_bytes()) != CATALOG_SHA:
        raise ValueError("different upstream QURI gate catalog")
    actual = adapter.QURI_GATE_SPECS
    direct = names.GATE_NAMES - BOUND - {"Measurement"}
    if set(actual) != names.GATE_NAMES or (len(direct), len(BOUND)) != (43, 4):
        raise ValueError("incomplete concrete/bound/measurement partition")
    rows = {}
    for name in sorted(names.GATE_NAMES):
        spec = actual[name]
        classification = (
            "DIRECT_CONCRETE"
            if name in direct
            else "BIND_TO_CONCRETE"
            if name in BOUND
            else "EXPLICITLY_UNSUPPORTED"
        )
        method = SPECIAL_METHODS.get(name, name.lower()) if name in direct else None
        expected = (name, classification, method, *_expected_shape(name, names))
        got = (
            spec.quri_name,
            spec.classification.name,
            spec.builder_method,
            spec.control_arity,
            spec.target_arity,
            spec.parameter_shape,
        )
        if got != expected:
            raise ValueError(f"catalog payload mismatch for {name}: {got!r} != {expected!r}")
        rows[name] = expected
    return rows


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_bindings(rows: dict[str, Row]) -> Iterator[str]:
    methods = {
        "_multi_controlled" if name in quri.gate_names.MC_GATE_NAMES else row[2]
        for name, row in rows.items()
        if row[2] is not None and name != "Identity"
    }
    native_methods = {method.lstrip("_") for method in methods} | {"unitary_matrix_f64"}
    selectors = {
        CONVERT: (
            "_matrix_for_multi_controlled _arity_bounds _quri_parameter_count "
            "_validate_quri_qubit_arity _validate_quri_parameter_count "
            "_normalize_quri_qubit_indices _require_attr"
        ),
        BUILDER: (
            "CircuitBuilder:__init__ CircuitBuilder:n_qubits CircuitBuilder:_normalize_qubit "
            "_normalize_integer "
            "CircuitBuilder:_normalize_targets _translate_invalid_circuit_error "
            "_validate_finite_real _normalize_paulis _matrix_precision _circuit_snapshot "
            + " ".join(sorted(methods))
        ),
        PY_NATIVE + "circuit.rs": (
            "NativeCircuitBuilder:new push split_unitary_buffer "
            + " ".join("NativeCircuitBuilder:" + method for method in sorted(native_methods))
        ),
        PY_NATIVE + "lib.rs": "_native",
        CORE_CIRCUIT: (
            "CircuitBuilder:new_with_clbits Circuit:new_with_clbits "
            "validate_gate validate_qubit validate_scalar_gate validate_parameter "
            "validate_pauli_targets try_snapshot_vec"
        ),
        "crates/qulomb-core/src/gate.rs": CORE_METHODS + " validate_multi_controlled_matrix",
    }
    for path, terms in selectors.items():
        source = (ROOT / path).read_text()
        old_terms = set(binding.SEAMS.get(path, "").split())
        for name in terms.split():
            if name in old_terms:
                continue
            if path == BUILDER and name in methods:
                name = "CircuitBuilder:" + name
            if path == CORE_CIRCUIT and ":" in name:
                owner, fn = name.split(":")
                scope = source.split(f"impl {owner} {{", 1)[1].split("\nimpl ", 1)[0]
                result = binding.extract(scope, fn)
            else:
                result = binding._named(source, path, name)
            if path == PY_NATIVE + "circuit.rs" and name == "NativeCircuitBuilder:new":
                # Include the pyo3 signature immediately preceding the function.
                owner = source.split("impl NativeCircuitBuilder {", 1)[1]
                result = owner.split(result, 1)[0] + result
            yield f"{_sha(result.encode())}  {path}:{name}\n"


def _from(path: str, module: str, name: str) -> None:
    binding._from_import_unshadowed(ast.parse((ROOT / path).read_text()), module, name)


def _check_width() -> None:
    tree = ast.parse((ROOT / BUILDER).read_text())
    imports = [
        stmt
        for stmt in ast.walk(tree)
        if isinstance(stmt, (ast.Import, ast.ImportFrom))
        and any((alias.asname or alias.name) == "sys" for alias in stmt.names)
    ]
    (width,) = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and stmt.targets[0].id == "_MAX_QUBIT_COUNT"
    ]
    writes = [
        expr.id
        for expr in ast.walk(tree)
        if isinstance(expr, ast.Name)
        and isinstance(expr.ctx, (ast.Store, ast.Del))
        and expr.id in {"sys", "_MAX_QUBIT_COUNT"}
    ]
    expected = ast.parse("import sys\n_MAX_QUBIT_COUNT = sys.maxsize.bit_length()").body
    if (
        not all(node in tree.body for node in imports)
        or writes != ["_MAX_QUBIT_COUNT"]
        or not binding.same_statements([*imports, width], expected)
    ):
        raise ValueError("changed lexical register width binding")


def _source_check(rows: dict[str, Row]) -> None:
    _from(CONVERT, "qulomb", "CircuitBuilder")
    _from(CONVERT, "qulomb", "InvalidCircuitError")
    for name in ("QURI_GATE_SPECS", "CompatibilityClass"):
        _from(CONVERT, "._generated_gate_compatibility", name)
    for name in ("CircuitConversionError", "UnsupportedGateError"):
        _from(CONVERT, ".errors", name)
    _from(CONVERT, "math", "isfinite")
    _from(CONVERT, "numbers", "Integral")
    _from(CONVERT, "numbers", "Real")
    _from("python/qulomb_quri/__init__.py", ".convert", "convert_circuit")
    _from("python/qulomb/__init__.py", ".circuit", "CircuitBuilder")
    _from(BUILDER, "._native", "NativeCircuitBuilder")
    _check_width()
    # The shared ordinary error path checks the real Rust/PyO3 and Python translators.
    errors = runpy.run_path(str(HERE.parent / "overlap-handoff/check.py"))
    errors["_check_error_custody"](ROOT)
    errors["_require_binding"](
        ROOT,
        "qulomb/circuit.py",
        "_error_translation",
        "raise_public_native_error",
        "_raise_public_native_error",
    )
    if binding.source_bindings() != (HERE / "parametric-binding.sha256").read_text():
        raise ValueError("changed shared QURI conversion / immutable build seam")
    if "".join(_source_bindings(rows)) != (HERE / "quri-concrete.sha256").read_text():
        raise ValueError("changed concrete catalog or PyO3 builder seam")
    # Reuse the existing fingerprint of the loop, while checking the symbolic
    # projection of its enumerate and final immutable build explicitly.
    loop = binding._only_fn(ast.parse((ROOT / CONVERT).read_text()), "_convert_circuit")
    walk, snapshot = loop.body[-2:]
    skeleton = "for circuit_gate_index, gate in enumerate(gates):\n    pass\nreturn builder.build()"
    if not isinstance(walk, ast.For):
        raise ValueError("expected ordered concrete traversal")
    binding._check(
        [
            ast.For(
                target=walk.target,
                iter=walk.iter,
                body=[ast.Pass()],
                orelse=walk.orelse,
                type_comment=None,
            ),
            snapshot,
        ],
        skeleton,
    )


def _cases(rows: dict[str, Row]) -> Iterator[tuple[str, object, Indices, Indices, Scalars]]:
    # Values distinguish index/argument roles; groups come from QURI names, not the adapter.
    angles = (0.125, -0.25, 0.375)
    matrix = [[0j, 1j], [1 + 0j, 0j]]
    for name, (_, _, method, _, _, _) in rows.items():
        bare = name.removeprefix("Parametric").removeprefix("MC")
        values = angles[: len(ANGLES.get(bare, ()))]
        if name in quri.gate_names.MC_GATE_NAMES:
            yield name, quri.QuantumGate(name, (1,), (2, 0), params=values), (2, 0), (1,), values
            continue
        if name == "Permutation":
            gate = quri.Permutation((1,), quri.PermutationTable((1, 0)), (2, 0), (0, 1))
            yield name, gate, (2, 0), (1,), ()
            continue
        controls, targets = {
            "CNOT": ((2,), (0,)),
            "CZ": ((2,), (0,)),
            "TOFFOLI": ((2, 0), (1,)),
            "SWAP": ((), (2, 0)),
        }.get(name, ((), (2,)))
        args = (*controls, *targets, *values)
        if bare in {"Pauli", "PauliRotation"}:
            targets = (2, 0)
            values = angles[:1] if name == "PauliRotation" else ()
            args = (targets, (2, 1), *values)
        elif name == "UnitaryMatrix":
            args = (targets, matrix)
        elif name == "Measurement":
            args = (targets, (0,))
        elif method is None:  # unbound scalar factory omits its value
            values = ()
            args = targets
        yield name, getattr(quri, name)(*args), controls, targets, values


class RecordingBuilder:
    """Expose the adapter's calls, not a stand-in for the actual native success/error checks."""

    def __init__(self, qubit_count: int, cbit_count: int) -> None:
        if (qubit_count, cbit_count) != (3, 2):
            raise ValueError("unexpected concrete witness width")
        self.n_qubits = qubit_count
        self.payloads: list[Call] = []

    def __getattr__(self, method: str) -> Callable[..., RecordingBuilder]:
        def append(*args: object) -> RecordingBuilder:
            self.payloads.append((method, args))
            return self

        return append

    def build(self) -> list[Call]:
        """Return recorded calls; native build is exercised separately."""
        return self.payloads


def _observe_catalog(rows: dict[str, Row]) -> None:
    gates = []
    expected = []
    for name, gate, controls, targets, values in _cases(rows):
        if (gate.name, gate.control_indices, gate.target_indices) != (name, controls, targets):
            raise ValueError(f"upstream index roles changed for {name}")
        if rows[name][2] is None:
            with np.testing.assert_raises(qulomb_quri.UnsupportedGateError):
                qulomb_quri.convert_circuit(SimpleNamespace(qubit_count=3, gates=(gate,)))
            continue
        if gate.params != values:
            raise ValueError(f"upstream scalar order changed for {name}")
        gates.append(gate)
        if name == "Identity":
            continue
        method = rows[name][2]
        if name in quri.gate_names.MC_GATE_NAMES:
            # The existing independent matrix tests check all 16 values, not just these roles.
            expected.append(("_multi_controlled", (controls, targets[0])))
        elif name == "Permutation":
            expected.extend([("x", (2,)), ("_multi_controlled", ((2, 0), 1)), ("x", (2,))])
        elif name == "UnitaryMatrix":
            expected.append((method, (targets, tuple(tuple(row) for row in gate.unitary_matrix))))
        elif name in {"Pauli", "PauliRotation"}:
            if gate.pauli_ids != (2, 1):
                raise ValueError("upstream ordered Pauli payload changed")
            expected.append((method, (targets, ("Y", "X"), *values)))
        else:
            expected.append((method, (*controls, *targets, *values)))
    source = quri.QuantumCircuit(3, 2)
    for gate in gates:
        source.add_gate(gate)
    with patch.object(adapter, "CircuitBuilder", RecordingBuilder):
        calls = qulomb_quri.convert_circuit(source)
        builder = RecordingBuilder(3, 2)
        for gate in gates:
            if qulomb_quri.convert_gate(gate, builder) is not builder:
                raise ValueError("single gate replaced the caller's builder")
        if builder.build() != calls:
            raise ValueError("single-gate and circuit payloads differ")
    observed = []
    for method, args in calls:
        if method == "_multi_controlled":
            if np.shape(args[2]) != (2, 2):
                raise ValueError("invalid multi-controlled matrix handoff")
            args = args[:2]
        elif method == "unitary_matrix":
            args = (args[0], tuple(tuple(row) for row in args[1]))
        observed.append((method, args))
    if observed != expected:
        raise ValueError("live ordered concrete builder payloads differ")
    actual = qulomb_quri.convert_circuit(source)
    if type(actual) is not qulomb.Circuit or (actual.n_qubits, actual.n_clbits) != (3, 2):
        raise ValueError("missing immutable native circuit")
    single = qulomb.CircuitBuilder(3, 2)
    for gate in gates:
        qulomb_quri.convert_gate(gate, single)
    if single.build()._gate_records() != actual._gate_records():
        raise ValueError("native gate records differ between single and bulk conversion")


def _observe_width() -> None:
    # The native Circuit holds metadata and one X; no simulator or state is constructed.
    width = 8 * calcsize("P") - 1
    gate = quri.X(width - 1)
    actual = qulomb_quri.convert_circuit(SimpleNamespace(qubit_count=width, gates=(gate,)))
    if actual.n_qubits != width:
        raise ValueError("lost representable register width")
    with np.testing.assert_raises(qulomb_quri.CircuitConversionError) as err:
        qulomb_quri.convert_circuit(SimpleNamespace(qubit_count=width + 1, gates=(gate,)))
    if not isinstance(err.exception.__cause__, qulomb.InvalidCircuitError):
        raise ValueError("unrepresentable register width lost invalid-circuit error")


def _observe_order_and_failure() -> None:
    source = quri.QuantumCircuit(3)
    source.add_X_gate(2)
    source.add_Identity_gate(1)
    source.add_CNOT_gate(2, 0)
    snapshot = qulomb_quri.convert_circuit(source)
    source.add_X_gate(1)
    for precision in ("f32", "f64"):
        actual = qulomb.Simulator(device="cpu", precision=precision).run(snapshot).to_numpy()
        np.testing.assert_array_equal(actual, np.eye(8, dtype=complex)[5])

    invalid = quri.QuantumGate("CNOT", (0,), (0,))
    unsupported = quri.Measurement((1,), (0,))

    class NotReached:
        @property
        def name(self) -> Never:
            raise AssertionError("gate after first failure was inspected")

    for first, second, failure, message in (
        (invalid, unsupported, qulomb_quri.CircuitConversionError, "CNOT"),
        (unsupported, invalid, qulomb_quri.UnsupportedGateError, "Measurement"),
    ):
        circuit = SimpleNamespace(qubit_count=3, gates=(quri.X(2), first, NotReached(), second))
        with (
            patch.object(
                qulomb.CircuitBuilder, "build", side_effect=AssertionError("partial build")
            ),
            np.testing.assert_raises(failure) as err,
        ):
            qulomb_quri.convert_circuit(circuit)
        if type(err.exception) is not failure or message not in str(err.exception):
            raise ValueError("first typed conversion failure changed")
        if first is invalid and not isinstance(err.exception.__cause__, qulomb.InvalidCircuitError):
            raise ValueError("native invalid-circuit error no longer wrapped")

    # Inject only the native allocator failure. The real Python builder/translator
    # and adapter must propagate its typed metadata, not reclassify it as invalid.
    cause = MemoryError("private allocator detail")
    cause.error_code = "resource_allocation_failed"
    cause.requested_bytes = 128

    def refuse(target: int) -> Never:
        if target != 2:
            raise AssertionError("resource witness did not reach the first gate")
        raise cause

    circuit = SimpleNamespace(qubit_count=3, gates=(quri.X(2), NotReached(), unsupported))
    with (
        patch("qulomb.circuit.NativeCircuitBuilder", return_value=SimpleNamespace(x=refuse)),
        patch.object(qulomb.CircuitBuilder, "build", side_effect=AssertionError("partial build")),
        np.testing.assert_raises(qulomb.ExecutionError) as err,
    ):
        qulomb_quri.convert_circuit(circuit)
    failure = err.exception
    if (
        type(failure) is not qulomb.ExecutionError
        or (failure.error_code, failure.category) != ("resource_allocation_failed", "resource")
        or (failure.requested_bytes, failure.limit_bytes) != (128, None)
        or str(failure) != "resource allocation failed"
        or failure.__cause__ is not cause
    ):
        raise ValueError("concrete first resource failure lost its original typed metadata")


def main() -> None:
    """Verify actual sources and emit the checked abstract loop."""
    if Path(adapter.__file__).resolve() != (ROOT / CONVERT).resolve():
        raise ValueError("verification needs the exact checkout's QURI adapter on PYTHONPATH")
    rows = _catalog()
    if sys.argv[1:] == ["--print-bindings"]:
        print("".join(_source_bindings(rows)), end="")
        return
    _source_check(rows)
    _observe_catalog(rows)
    _observe_width()
    _observe_order_and_failure()
    print(
        """
namespace ConcreteCircuit
def sourceLoop (translate : Prod Nat G → Except E (Option P)) (gates : List G) :
    Except E (List P) := do
  let translated ← (gates.zipIdx.map Prod.swap).mapM translate
  return translated.filterMap id

def sourceFinish (translate : Prod Nat G → Except E (Option P))
    (snapshot : List P → Except E C) (gates : List G) : Except E C :=
  sourceLoop translate gates >>= snapshot
end ConcreteCircuit
"""
    )


if __name__ == "__main__":
    main()
