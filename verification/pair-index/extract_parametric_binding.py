"""Lower the checked QURI binding seams, not arbitrary Python or a native wheel."""

import ast
import hashlib
import runpy
import sys
from base64 import urlsafe_b64encode
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

from extract_shot_boundary import same_statements
from lower_gpu_density import extract
from quri_pauli import pauli_ids

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CONVERT = "python/qulomb_quri/convert.py"
NATIVE_QURI = {
    "circuit_parametric.rs": "691912edf5ac1dbe1755c3bdf9e3c7f013c6795c52765160555c91c01fbc4a67",
    "parameter.rs": "4eea56802556c199ce08b9b9ca51a41575b896e91b762ced7777ce88891e7a79",
}
CATALOG = "python/qulomb_quri/_generated_gate_compatibility.py"
SIMULATOR = "python/qulomb/simulator.py"
CORE = "crates/qulomb-core/src/"
NATIVE = "crates/qulomb-python/src/"
QURI_FILES = {
    "circuit_linear_mapped": "5b61b167a4b1eb00e2bc65a36463e5913afddb26549b56f65d9e4ec4cf387ebe",
    "parameter_mapping": "bb815a7f284c4bd1e939f35c4eeb2ef11082ab5a63f06fbad745d5229f0082c2",
    "circuit_parametric": "ec2a971274f7e15635f4690a6799ac9c54f2fbac315ff2ece37a64b58aa00ef2",
}
SEAMS = {
    CONVERT: (
        "_validate_parametric_gate_names _validate_parametric_parameter_count "
        "_validated_parametric_binding_values _convert_circuit convert_circuit compile_circuit "
        "_CompiledCircuit:__new__ _CompiledCircuit:freeze _CompiledCircuit:qulomb_circuit "
        "_gate_name _append_concrete_gate convert_gate _controlled_matrix "
        "_append_permutation _apply_to_pair "
        "_convert_direct_gate _convert_simple_gate _normalize_quri_scalar_parameters "
        "_is_quri_supported_scalar_value _read_quri_parameters "
        "_read_and_validate_targets _read_and_validate_controls _read_and_validate_parameters"
    ),
    "python/qulomb_quri/parametric.py": (
        "compile_parametric_circuit _CompiledParametricCircuit:bind "
        "_CompiledParametricCircuit:_bind_point _CompiledParametricCircuit:bind_parameters"
    ),
    "python/qulomb/circuit.py": "rx ry rz pauli_rotation _append build Circuit:_compile_rotations",
    CORE + "parametric.rs": "bind validate_values",
    CORE + "circuit.rs": "rx ry rz pauli_rotation push build try_snapshot_parts",
    NATIVE
    + "circuit.rs": "NativeCircuitBuilder:rx NativeCircuitBuilder:ry NativeCircuitBuilder:rz "
    "NativeCircuitBuilder:pauli_rotation build NativeParametricCircuit:bind py_bind",
    SIMULATOR: "Simulator:__init__ run _run_unfused _run_with_gate_fusion",
    NATIVE + "simulator.rs": "NativeSimulator:new run run_unfused",
    NATIVE + "simulator/request.rs": "parse_device",
    NATIVE + "simulator/core.rs": "run_statevector",
    CORE + "simulator/dispatch.rs": "run_cuda_f32",
    CORE + "simulator/runtime/cuda/execution.rs": "validate_f32_gates preflight_gate",
}


def _only_fn(source: ast.AST, name: str) -> ast.FunctionDef:
    (node,) = (fn for fn in ast.walk(source) if isinstance(fn, ast.FunctionDef) and fn.name == name)
    return node


def _class(source: ast.AST, name: str) -> ast.ClassDef:
    (node,) = (c for c in ast.walk(source) if isinstance(c, ast.ClassDef) and c.name == name)
    return node


def _named(source: str, path: str, name: str) -> str:
    if path.endswith(".py"):
        tree: ast.AST = ast.parse(source)
        if ":" in name:
            owner, name = name.split(":")
            tree = _class(tree, owner)
        return ast.dump(_only_fn(tree, name))
    if ":" in name:
        owner, name = name.split(":")
        source = source.split(f"impl {owner} {{", 1)[1].split(f"impl {owner} {{", 1)[0]
    return extract(source, name)


def source_bindings(simulator: str | None = None) -> str:
    """Return the audited actual downstream source manifest."""
    sources = {p: (ROOT / p).read_text() for p in SEAMS}
    pauli_ids(sources[CONVERT])
    if simulator is not None:
        sources[SIMULATOR] = simulator
    return "".join(
        f"{hashlib.sha256(_named(sources[path], path, name).encode()).hexdigest()}  {path}:{name}\n"
        for path, names in SEAMS.items()
        for name in names.split()
    )


def _quri_files() -> dict[str, str]:
    circuit, rust = (distribution(f"quri-parts-{p}") for p in ("circuit", "rust"))
    if circuit.version != "0.30.0" or rust.version != "0.30.0":
        raise ValueError("use the locked QURI Parts circuit/rust 0.30.0")
    environment = Path(sys.prefix).resolve()
    if any(
        not pkg.locate_file("").resolve().is_relative_to(environment) for pkg in (circuit, rust)
    ):
        raise ValueError("QURI distribution outside the active Python environment")
    result = {}
    for name, expected in QURI_FILES.items():
        path = circuit.locate_file(f"quri_parts/circuit/{name}.py").resolve()
        module = import_module(f"quri_parts.circuit.{name}")
        if module.__file__ is None or Path(module.__file__).resolve() != path:
            raise ValueError(f"different QURI module loaded: {name}")
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f"changed upstream QURI source: {name}")
        result[name] = body.decode()
    binary = import_module("quri_parts.rust.quri_parts_rust")
    if binary.__file__ is None:
        raise ValueError("no loaded QURI native module")
    path = Path(binary.__file__).resolve()
    (member,) = (item for item in (rust.files or ()) if rust.locate_file(item).resolve() == path)
    if member.hash is None or member.hash.mode != "sha256":
        raise ValueError("no QURI native wheel RECORD hash")

    actual = urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode()
    if actual.rstrip("=") != member.hash.value:
        raise ValueError("QURI loaded native wheel differs from installed RECORD")
    return result


def _statements(function: ast.FunctionDef) -> list[ast.stmt]:
    return function.body[1:] if ast.get_docstring(function) else function.body


def _check(body: list[ast.stmt], shape: str) -> None:
    if not same_statements(body, ast.parse(shape).body):
        raise ValueError("unsupported actual parameter dataflow/control")


def _quri_dataflow(mapped: str, mapping: str) -> tuple[str, int]:
    bind = _only_fn(
        _class(ast.parse(mapped), "ImmutableLinearMappedParametricQuantumCircuit"),
        "bind_parameters",
    )
    body = _statements(bind)
    actual = ast.unparse(body[0])
    mode = "values"
    if "tuple(reversed(params))" in actual:
        actual = actual.replace("tuple(reversed(params))", "params")
        mode = "values.reverse"
    _check(
        [ast.parse(actual).body[0], *body[1:]],
        """
raw_param_vars = self._param_mapping.mapper(dict(zip(self._param_mapping.in_params, params)))
return ImmutableBoundParametricQuantumCircuit(self._circuit, raw_param_vars)
""",
    )
    mapper = _only_fn(_class(ast.parse(mapping), "LinearParameterMapping"), "mapper")
    _check(
        [*mapper.body[:2], *mapper.body[3:]],
        """
out_params = self._out_params
mapping = self._mapping
return m
""",
    )
    nested = _only_fn(mapper, "m")
    entry = nested.body[0]
    if not isinstance(entry, ast.Assign) or not isinstance(entry.value, ast.Dict):
        raise ValueError("expected a QURI constant lane")
    constant = ast.literal_eval(entry.value.values[-1])
    if constant not in (0.0, 1.0) or type(constant) is not float:
        raise ValueError("unsupported QURI constant lane")
    entry.value.values[-1] = ast.Constant(1.0)
    _check(
        nested.body,
        """
in_param_vals = {**param_vals, CONST: 1.0}
out_param_vals = {}
for out_param in out_params:
    fn = mapping[out_param]
    if isinstance(fn, Parameter):
        v = in_param_vals[fn]
    else:
        v = sum(c * in_param_vals[p] for p, c in fn.items())
    out_param_vals[out_param] = v
return out_param_vals
""",
    )
    # The compiled API orders the same mapper's result by primitive slots.
    sequence = _only_fn(_class(ast.parse(mapping), "ParameterMappingBase"), "seq_mapper")
    _check(
        sequence.body,
        """
in_params = self.in_params
out_params = self.out_params
mapper = self.mapper
def m(param_vals: Sequence[float]) -> Sequence[float]:
    if len(param_vals) != len(in_params):
        raise ValueError(
            f"Passed value count ({len(param_vals)}) does not match parameter "
            f"count ({len(in_params)})."
        )
    d = mapper(dict(zip(in_params, param_vals)))
    return tuple(d[p] for p in out_params)
return m
""",
    )
    return mode, int(constant)


def _native_route(upstream: Path) -> None:
    files = {}
    for name, expected in NATIVE_QURI.items():
        raw = (upstream / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"changed reviewed upstream Rust source: {name}")
        files[name] = raw.decode()
    rust = files["circuit_parametric.rs"]
    materialize = extract(rust, "bind_parameters_internal")
    if (
        materialize.count("params.pop_front()?") != 4
        or "QuantumGate::Permutation(g) => QuantumGate::Permutation(g.clone())," not in materialize
        or ".collect::<Option<_>>()" not in materialize
        or "if params.len() == 0" not in materialize
        or ".gates\n            .0\n            .iter()" not in materialize
        or "gates: BasicBlock(gates)" not in materialize
        or "is_immutable: true" not in materialize
    ):
        raise ValueError("unexpected upstream Rust materialization")
    native_plains = (
        "bind_parameters",
        "bind_parameters_by_dict",
        "get__params",
    )
    for name in native_plains:
        extract(rust, name)
    if "bind_parameters_by_dict(&circuit, map)" not in rust:
        raise ValueError("missing native dictionary to ordered positional handoff")
    if "id: random ^ count" not in files["parameter.rs"]:
        raise ValueError("missing upstream parameter identity")


def _from_import_unshadowed(module: ast.Module, package: str, name: str) -> None:
    imports = [
        (
            "." * stmt.level + (stmt.module or "") if isinstance(stmt, ast.ImportFrom) else "",
            item.name,
            item.asname,
        )
        for stmt in ast.walk(module)
        if isinstance(stmt, (ast.Import, ast.ImportFrom))
        for item in stmt.names
        if (item.asname or item.name.split(".")[0]) == name
    ]
    if imports != [(package, name, None)] or any(
        (
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, (ast.Store, ast.Del))
        )
        or (
            isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
            and node.name == name
        )
        for node in ast.walk(module)
    ):
        raise ValueError(f"changed lexical import: {package}.{name}")


def _local_route(source: str) -> None:
    module = ast.parse(source)
    _from_import_unshadowed(module, "math", "isfinite")
    (allowlist,) = (
        stmt
        for stmt in module.body
        if isinstance(stmt, ast.Assign)
        and ast.unparse(stmt.targets[0]) == "_BIND_TO_CONCRETE_PARAMETRIC_NAMES"
    )
    _check(
        [allowlist],
        "_BIND_TO_CONCRETE_PARAMETRIC_NAMES = "
        "frozenset(name.upper() for name in BIND_TO_CONCRETE_QURI_NAMES)",
    )
    _check(
        _statements(_only_fn(module, "compile_circuit")),
        """
if isinstance(circuit, _CompiledCircuit):
    return circuit.freeze()
frozen = circuit.freeze()
return _CompiledCircuit(frozen, convert_circuit(cast(CircuitLike, frozen)))
""",
    )
    _check(
        _statements(_only_fn(_class(module, "_CompiledCircuit"), "qulomb_circuit")),
        """
self.freeze()
return self._snapshot
""",
    )
    function = _only_fn(module, "convert_parametric_circuit")
    _check(
        _statements(function),
        """
from .parametric import _CompiledParametricCircuit
if isinstance(quri_circuit, _CompiledParametricCircuit):
    return quri_circuit.bind(parameter_values)
try:
    gates = tuple(quri_circuit.gates)
except Exception:
    raise CircuitConversionError(
        "invalid QURI parametric circuit payload: unable to read gates"
    ) from None
_validate_parametric_gate_names(gates, suppress_attribute_error_cause=False)
try:
    parameter_count = quri_circuit.parameter_count
except Exception as exc:
    raise CircuitConversionError(
        "invalid QURI parametric circuit payload: missing parameter_count"
    ) from exc
normalized_parameter_count = _validate_parametric_parameter_count(parameter_count)
binding_values = _validated_parametric_binding_values(
    parameter_values, expected_count=normalized_parameter_count
)
try:
    bound_circuit = quri_circuit.bind_parameters(binding_values)
except CircuitConversionError:
    raise
except Exception as exc:
    raise CircuitConversionError("parametric binding failed") from exc
return convert_circuit(bound_circuit)
""",
    )


def _compiled_route(source: str) -> None:
    """Reject cached points or a second parameter reordering before native binding."""
    module = ast.parse(source)
    compiled = _class(module, "_CompiledParametricCircuit")
    builder = ast.parse((ROOT / "python/qulomb/circuit.py").read_text())
    rotations = _only_fn(_class(builder, "Circuit"), "_compile_rotations")
    (body,) = [node.body for node in rotations.body if isinstance(node, ast.Try)]
    _check(
        body[1:],
        """
rotations = {"RX": builder.rx, "RY": builder.ry, "RZ": builder.rz}
slot = 0
for op in operations:
    if isinstance(op, Circuit):
        builder.append_circuit(op._native)
        continue
    axis, targets, paulis = op
    if axis == "PauliRotation":
        builder.pauli_rotation(targets, paulis, slot)
    else:
        rotations[axis](targets[0], slot)
    slot += 1
plan = builder.snapshot()
""",
    )
    _check(
        _statements(_only_fn(compiled, "bind")),
        """
point = _validated_parametric_binding_values(values, expected_count=self.parameter_count)
return self._bind_point(point)
""",
    )
    _check(
        _statements(_only_fn(compiled, "_bind_point")),
        """
try:
    return self._bind(self._map(point))
except (InvalidCircuitError, ValueError, OverflowError) as exc:
    raise CircuitConversionError("invalid QURI mapped rotation angle") from exc
""",
    )
    _check(
        _statements(_only_fn(compiled, "bind_parameters")),
        """
point = _validated_parametric_binding_values(params, expected_count=self.parameter_count)
snapshot = self._bind_point(point)
return _CompiledCircuit(self._source.bind_parameters(point), snapshot)
""",
    )


def _public_export() -> None:
    source = ast.parse((ROOT / "python/qulomb_quri/__init__.py").read_text())
    (public,) = (
        statement
        for statement in source.body
        if isinstance(statement, ast.ImportFrom)
        and any(name.name == "convert_parametric_circuit" for name in statement.names)
    )
    _check(
        [public],
        "from .convert import circuit_from_qulomb, compile_circuit, convert_circuit, "
        "convert_gate, convert_parametric_circuit",
    )
    if any(
        isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Store)
        and node.id == "convert_parametric_circuit"
        for node in ast.walk(source)
    ):
        raise ValueError("public binding helper was reassigned")


def _gate_catalog() -> None:
    catalog = runpy.run_path(str(ROOT / CATALOG))
    expected = {"ParametricRX", "ParametricRY", "ParametricRZ", "ParametricPauliRotation"}
    if expected != catalog["BIND_TO_CONCRETE_QURI_NAMES"]:
        raise ValueError("different parametric gate families")
    for name in expected:
        bare = name.removeprefix("Parametric")
        param, concrete = (catalog["QURI_GATE_SPECS"][n] for n in (name, bare))
        multi = bare == "PauliRotation"
        target = (1, None) if multi else 1
        shape = ("paulis", "angle") if multi else "angle"
        method = "pauli_rotation" if multi else bare.lower()
        if (
            param.classification.name != "BIND_TO_CONCRETE"
            or concrete.classification.name != "DIRECT_CONCRETE"
            or concrete.builder_method != method
            or any(
                g.control_arity != 0 or g.target_arity != target or g.parameter_shape != shape
                for g in (param, concrete)
            )
        ):
            raise ValueError(f"changed native gate catalog: {name}")


def lower(mode: str, constant: int) -> str:
    """Render the checked admitted operation subset as Lean source."""
    return f"""
namespace ParametricBinding

def sourcePairs (slots : List Nat) (values : List Rat) := List.zip slots {mode}
def sourceConstant : Rat := {constant}
def sourceTerm (values : Nat → Rat) (p : Prod (Option Nat) Rat) : Rat :=
  p.2 * p.1.elim sourceConstant values
def sourceAffine (values : Nat → Rat) (terms : List (Prod (Option Nat) Rat)) : Rat :=
  (terms.map (sourceTerm values)).sum

def sourceValues (convert : A → Except E B) (values : List A) (len : Nat)
    (wrongLength : E) : Except E (List B) :=
  if values.length ≠ len then .error wrongLength else values.mapM convert

def sourceNative (hole : G → Bool) (keep : G → P) (fill : G → Rat → P) :
    List G → List Rat → Option (List P)
  | [], [] => some []
  | [], _ :: _ => none
  | g :: rest, values =>
    if hole g then
      match values with
      | [] => none
      | v :: vs => (sourceNative hole keep fill rest vs).map (fill g v :: ·)
    else (sourceNative hole keep fill rest values).map (keep g :: ·)

def sourceBoundary (gates : Except E Unit) (count : Except E Nat)
    (values : Nat → Except E V) (bind : V → Except E C)
    (convert : C → Except E R) : Except E R := do
  let () ← gates
  let n ← count
  let v ← values n
  let c ← bind v
  convert c

end ParametricBinding
"""


if __name__ == "__main__":
    files = _quri_files()
    simulator = (ROOT / SIMULATOR).read_text()
    args = sys.argv[2:]
    if args == ["device"]:
        simulator = simulator.replace(
            "NativeSimulator(self._device.value, self._precision.value)",
            'NativeSimulator("cpu" if self._device is Device.METAL else self._device.value, '
            "self._precision.value)",
            1,
        )
    _from_import_unshadowed(ast.parse(simulator), "._native", "NativeSimulator")
    if source_bindings(simulator) != (HERE / "parametric-binding.sha256").read_text():
        raise ValueError("changed a live public binding or native execution seam")
    _public_export()
    _gate_catalog()
    local = (ROOT / CONVERT).read_text()
    mapped, mapping = (files[name] for name in ("circuit_linear_mapped", "parameter_mapping"))
    _native_route(Path(sys.argv[1]))
    if args == ["positions"]:
        mapped = mapped.replace(
            "self._param_mapping.in_params, params",
            "self._param_mapping.in_params, tuple(reversed(params))",
            1,
        )
    elif args == ["constant"]:
        mapping = mapping.replace("CONST: 1.0", "CONST: 0.0", 1)
    elif args == ["forward"]:
        local = local.replace(
            "quri_circuit.bind_parameters(binding_values)",
            "quri_circuit.bind_parameters(binding_values[::-1])",
            1,
        )
    elif args == ["nonfinite"]:
        local = (
            local.replace("from math import isfinite", "from math import isinf", 1)
            + "\n\ndef isfinite(value):\n    return not isinf(value)\n"
        )
    elif args:
        raise ValueError("unknown mutation")
    _local_route(local)
    _compiled_route((ROOT / "python/qulomb_quri/parametric.py").read_text())
    print(lower(*_quri_dataflow(mapped, mapping)))
