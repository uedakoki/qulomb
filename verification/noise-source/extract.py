"""Generate the boundary expression from the adapter's successful placement path."""

import ast
import sys
from pathlib import Path


def _check(condition: bool) -> None:
    if not condition:
        raise SystemExit("Unsupported noise placement control flow")


def _same(node: ast.AST, source: str) -> bool:
    return ast.dump(node) == ast.dump(ast.parse(source).body[0])


def _event(node: ast.stmt) -> str:
    for field, call in [
        ("depth", "circuit_noises.noises_for_depth(gate_qubits, quri_circuit)"),
        ("gateNoise", "noise_model.noises_for_gate(gate)"),
        ("intervals", "circuit_noises.noises_for_gate(gate, quri_circuit)"),
    ]:
        if _same(
            node,
            f"_append_noise_pairs(applications, native_boundary, {call}, qubit_count=qubit_count)",
        ):
            return field
    raise SystemExit("Unsupported noise placement call")


def _check_bindings(tree: ast.Module, functions: set[str]) -> None:
    """Reject static shadowing of the functions and names used by the checked path."""
    imports = {
        "cast": "typing",
        "CircuitConversionError": ".errors",
        "UnsupportedCapabilityError": "qulomb",
        "Integral": "numbers",
        "GateNoiseInstruction": "quri_parts.circuit.noise",
    }
    builtins = {
        "Exception",
        "TypeError",
        "any",
        "bool",
        "int",
        "isinstance",
        "len",
        "range",
        "set",
        "tuple",
    }
    protected = functions | imports.keys() | builtins
    remaining = imports.copy()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                _check(alias.name != "*")
                name = alias.asname or alias.name.split(".", 1)[0]
                if name in protected:
                    _check(
                        isinstance(node, ast.ImportFrom)
                        and name == alias.name
                        and name in remaining
                        and "." * node.level + (node.module or "") == remaining.pop(name)
                    )
        else:
            # Reject module-level control flow, bare calls and attribute stores.
            # Declarations and named initializers use normal Python semantics.
            _check(
                isinstance(node, (ast.FunctionDef, ast.TypeAlias))
                or (isinstance(node, ast.ClassDef) and node.name not in protected)
                or (
                    isinstance(node, ast.Assign)
                    and all(isinstance(t, ast.Name) for t in node.targets)
                )
                or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
            )
    _check(not remaining)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            _check(node.id not in protected)
        if isinstance(node, ast.Global):
            _check(protected.isdisjoint(node.names))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in protected:
            _check(node.name in functions)


def _function(tree: ast.Module, name: str) -> ast.FunctionDef:
    definitions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    _check(len(definitions) == 1 and not definitions[0].decorator_list)
    return definitions[0]


def _check_pair_helpers(tree: ast.Module) -> None:
    # Iterate the resolver's pairs and each target tuple as given on normal return.
    _check(
        _same(
            _function(tree, "_noise_pairs"),
            """
def _noise_pairs(value: object) -> tuple[tuple[tuple[int, ...], GateNoiseInstruction], ...]:
    try:
        pairs = tuple(cast(Sequence[tuple[Sequence[int], GateNoiseInstruction]], value))
        normalized = tuple((tuple(targets), noise) for targets, noise in pairs)
        if any(not isinstance(noise, GateNoiseInstruction) for _, noise in normalized):
            raise TypeError
        return normalized
    except Exception as exc:
        raise CircuitConversionError("invalid QURI NoiseModel resolver result") from exc
""",
        )
    )
    _check(
        _same(
            _function(tree, "_target_indices"),
            """
def _target_indices(targets: Sequence[object]) -> tuple[int, ...]:
    try:
        if any(isinstance(target, bool) or not isinstance(target, Integral) for target in targets):
            raise TypeError
        indices = tuple(int(cast(Integral, target)) for target in targets)
    except Exception as exc:
        raise CircuitConversionError("invalid QURI noise target indices") from exc
    return indices
""",
        )
    )


tree = ast.parse(Path(sys.argv[1]).read_text(encoding="utf-8"))
_check_bindings(
    tree,
    {"_scheduled_noise", "_append_noise_pairs", "_noise_pairs", "_target_indices", "_qubit_count"},
)
_check_pair_helpers(tree)
fn = _function(tree, "_scheduled_noise")
prefix, init, zero, loop, tail, ret = fn.body
_check(isinstance(loop, ast.For) and not loop.orelse)
(block,) = loop.body
for tr, message in (
    (prefix, "invalid QURI NoiseModel or circuit payload"),
    (block, "QURI NoiseModel placement failed"),
    (tail, "QURI NoiseModel terminal placement failed"),
):
    _check(isinstance(tr, ast.Try))
    passthrough = (
        ""
        if tr is prefix
        else "except (CircuitConversionError, UnsupportedCapabilityError): raise\n"
    )
    _check(
        _same(
            ast.Try(
                body=[ast.Pass()], handlers=tr.handlers, orelse=tr.orelse, finalbody=tr.finalbody
            ),
            f"try: pass\n{passthrough}except Exception as exc:\n"
            f"    raise CircuitConversionError({message!r}) from exc",
        )
    )

# Account for every statement. The external resolver supplies the ordered events.
guard, qubits, depth, name, advance, after1, after2 = block.body
loop.body = [guard, qubits, name]
fn.body = [*prefix.body, init, zero, loop, *tail.body, ret]
_check(
    _same(
        fn,
        """
def _scheduled_noise(
    noise_model: NoiseModel, quri_circuit: ImmutableQuantumCircuit, *, qubit_count: int
) -> list[_ScheduledNoise]:
    circuit_noises = noise_model.noises_for_circuit()
    gates = tuple(quri_circuit.gates)
    applications: list[_ScheduledNoise] = []
    native_boundary = 0
    for gate in gates:
        if gate.name == "Permutation":
            raise UnsupportedGateError("Permutation has no single native noise boundary")
        gate_qubits = tuple(gate.control_indices) + tuple(gate.target_indices)
        gate_name = gate.name
    _append_noise_pairs(applications, native_boundary,
        circuit_noises.noises_for_depth(tuple(range(qubit_count)), quri_circuit),
        qubit_count=qubit_count)
    return applications
""",
    )
)
_check(isinstance(advance, ast.If) and not advance.orelse and len(advance.body) == 1)
_check(_same(advance.body[0], "native_boundary += 1"))
predicate = {
    "gate_name != 'Identity'": "s.retained.isSome",
    "gate_name == 'Identity'": "!s.retained.isSome",
}[ast.unparse(advance.test)]
# An explicit order can override the resolver only for a joint Pauli action.
append = _function(tree, "_append_noise_pairs")
(target_loop,) = append.body
_check(isinstance(target_loop, ast.For))
_, _, target_if, _, _ = target_loop.body
_check(isinstance(target_if, ast.If) and isinstance(target_if.test, ast.BoolOp))
_, comparison, _ = target_if.test.values
_check(isinstance(comparison, ast.Compare) and len(comparison.comparators) == 1)
threshold = comparison.comparators[0]
_check(
    isinstance(threshold, ast.Constant) and type(threshold.value) is int and threshold.value >= 0
)
cutoff = threshold.value
threshold.value = 1
_check(
    _same(
        append,
        """
def _append_noise_pairs(
    applications: list[_ScheduledNoise], boundary: int, pairs: object, *, qubit_count: int
) -> None:
    for targets, noise in _noise_pairs(pairs):
        channel_targets = _target_indices(targets)
        arity = _qubit_count(noise)
        if noise.name == "PauliNoise" and arity > 1 and noise.qubit_indices:
            try:
                channel_targets = _target_indices(noise.qubit_indices)
            except Exception as exc:
                raise CircuitConversionError("invalid QURI Pauli target indices") from exc
        if (
            not channel_targets or len(channel_targets) != arity
            or len(set(channel_targets)) != len(channel_targets)
            or any(target < 0 or target >= qubit_count for target in channel_targets)
        ):
            raise CircuitConversionError("QURI noise targets do not match channel arity")
        applications.append((boundary, channel_targets, noise))
""",
    )
)
plan = f"""def pauliTargets (arity : Nat) (resolved configured : List Nat) : List Nat :=
  if arity > {cutoff} ∧ configured ≠ [] then configured else resolved

def plan (k : Nat) (tail : List N) : List (GateStep G N) → List (Prod Nat N)
  | [] => tail.map (Prod.mk k)
  | s :: ss =>
    let k' := if {predicate} then k + 1 else k
    s.{_event(depth)}.map (Prod.mk k) ++ s.{_event(after1)}.map (Prod.mk k') ++
      s.{_event(after2)}.map (Prod.mk k') ++ plan k' tail ss"""
template = Path(__file__).with_name("Schedule.lean").read_text(encoding="utf-8")
_check(template.count("-- GENERATED_PLAN") == 1)
print(template.replace("-- GENERATED_PLAN", plan))
