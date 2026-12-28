"""Lower the ordered successful path of the actual QURI mixture materializer."""

import ast
import tomllib
from hashlib import sha1, sha256
from importlib.metadata import version
from inspect import getsourcefile
from pathlib import Path

from quri_parts.circuit.noise import noise_instruction

_ROOT = Path(__file__).resolve().parents[2]
_BLOB = "1b647aa27a1abefbd67c057fb36a538226383b46"
_ADAPTER = "_density_noise"
_BASIC = ("BitFlipNoise", "PhaseFlipNoise", "BitPhaseFlipNoise", "DepolarizingNoise")
_POSITIONAL = {
    "_pauli_payload": ("sourcePauli", "pauli_lists"),
    "_probabilistic_payload": ("sourceMatrix", "operator_matrices"),
}
# Canonical AST digests of only the uninterpreted normal-return operations
# along the covered routes. Zip operands and basic branch terms are lowered.
_SEMANTIC = {
    "_probability_values": "f456dbab1b63f905f70fab31554d2a2490c150a9cc0475968cc44d2d12255dc3",
    "_parameter_values": "f073a7829a1851c2b2e1814ac4c625c97fc74f7441261730563b709e344ce537",
    "_noise_pairs": "81945436767b07540ceffa63f6bfd2625bd59747fe8f93cd4ccce74fc211529a",
    "_target_indices": "13140271819fd951f294dd3604a95b2191ea4b619d94bd741cb86c12bea905b9",
    # The coefficients and Pauli indices of the basic branches are projected below.
    "_kraus_operators": "9d6cb118c9d2a9340eeaa1ab148d908557a9dc72a820d00ed8e3eb5e94718180",
    "_qubit_count": "4f08e9d44306f0fc6b40c7ccf72613c9f4ff2c22ae65fc8cf3a4bd58a88a1409",
    "_pauli_payload": "833201f69f5249ce54dcf6a47c5547afaec214581c238978255b43d87e3138cc",
    "_probabilistic_payload": ("ad63780b0bd38cfb75219dcf47c542759cc0960512a89a3e3e3b119c3d4d9116"),
}
_HANDOFFS = {
    "noise_admission_source.sha256": {
        _ADAPTER: "_matrix_payload_count _channel_shape _validate_kraus_noise",
    },
    "trajectory_terminal_source.sha256": {
        _ADAPTER: "_scheduled_noise _append_noise_pairs _plan_noise_model _materialize_noise_plan",
        "sampler": "_stochastic_trajectory_counts create_stochastic_vector_sampler "
        "create_stochastic_vector_state_sampler",
    },
    "density_observable_source.sha256": {
        "density": "_density_request create_density_matrix_estimator",
    },
    "density_sampler_source.sha256": {
        "density": "_density_sampler create_density_matrix_sampler "
        "create_density_matrix_ideal_sampler create_density_matrix_state_sampler "
        "create_density_matrix_ideal_state_sampler",
    },
}


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


class _Success(ast.NodeTransformer):
    def visit_Try(self, node: ast.Try) -> ast.AST | list[ast.AST]:
        if (
            not node.orelse
            and not node.finalbody
            and all(
                len(handler.body) == 1 and isinstance(handler.body[0], ast.Raise)
                for handler in node.handlers
            )
        ):
            return [self.visit(stmt) for stmt in node.body]
        return self.generic_visit(node)


def _one_function(module: ast.Module, name: str) -> ast.FunctionDef:
    matches = [f for f in module.body if isinstance(f, ast.FunctionDef) and f.name == name]
    _require(len(matches) == 1 and not matches[0].decorator_list, f"changed definition: {name}")
    return matches[0]


def _fingerprint(node: ast.AST) -> str:
    return sha256(ast.dump(node).encode()).hexdigest()


def _source_zip(fn: ast.FunctionDef) -> str:
    lean_name, matrix_name = _POSITIONAL[fn.name]
    calls = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "zip"
    ]
    _require(len(calls) == 1, f"{fn.name}: expected exactly one positional zip")
    call = calls[0]
    _require(
        len(call.args) == 2
        and ast.unparse(call.args[0]) == matrix_name
        and len(call.keywords) == 1
        and ast.unparse(call.keywords[0]) == "strict=True",
        f"{fn.name}: changed matrices or strict slot count",
    )
    weights = ast.unparse(call.args[1])
    views = {"probabilities": "ps", "probabilities[::-1]": "ps.reverse"}
    _require(weights in views, f"{fn.name}: unsupported source probability binding {weights}")
    call.args[1] = ast.Name(id="probabilities", ctx=ast.Load())
    return f"def {lean_name} {{A : Type}} (ps : List Rat) (ms : List A) := {views[weights]}.zip ms"


def _pauli_masks(fn: ast.FunctionDef) -> list[str]:
    # Extract the actual membership/equality tests that build the masks.
    # The rest of the guarded loop proves which column/phase each mask feeds.
    loop = next(
        n
        for n in ast.walk(fn)
        if isinstance(n, ast.For) and ast.unparse(n.target) == "(qubit, raw_id)"
    )
    _, flip, y = loop.body
    _require(isinstance(flip, ast.If) and isinstance(y, ast.If), "changed Pauli masks")
    (z,) = y.orelse
    _require(isinstance(z, ast.If), "changed Pauli phase masks")
    declarations = []
    for name, node, canonical in (
        ("sourceFlip", flip, "pauli_id in (1, 2)"),
        ("sourceY", y, "pauli_id == 2"),
        ("sourceZ", z, "pauli_id == 3"),
    ):
        test = node.test
        _require(
            isinstance(test, ast.Compare) and ast.unparse(test.left) == "pauli_id",
            f"changed {name} subject",
        )
        match test:
            case ast.Compare(ops=[ast.In()], comparators=[ast.Tuple(elts=elts)]):
                ids = elts
            case ast.Compare(ops=[ast.Eq()], comparators=[item]):
                ids = [item]
            case _:
                raise ValueError(f"unsupported {name} predicate")
        _require(
            all(
                isinstance(n, ast.Constant) and type(n.value) is int and n.value in range(4)
                for n in ids
            ),
            f"changed {name} IDs",
        )
        choices = " || ".join(f"k == {ast.unparse(n)}" for n in ids) or "false"
        declarations.append(f"def {name} (k : Nat) : Bool := {choices}")
        node.test = ast.parse(canonical, mode="eval").body
    return declarations


def _completion(fn: ast.FunctionDef, *, quri: bool) -> str:
    if quri:
        inner = next(
            n
            for n in fn.body
            if isinstance(n, ast.FunctionDef) and n.name == "_get_prob_and_matrix"
        )
        branch = next(n for n in inner.body if isinstance(n, ast.If))
        _require(
            ast.unparse(branch.test) == "sum_prob < 1.0"
            and [ast.unparse(n) for n in branch.body]
            == ["dl.append(np.identity(2 ** qubit_count).tolist())", "pl.append(1.0 - sum_prob)"],
            "changed QURI matrix/weight completion",
        )
        suffix = "Matrix"
    else:
        branch = next(n for n in fn.body if isinstance(n, ast.If))
        _require(
            ast.unparse(branch.test) == "residual > 0.0",
            "changed Pauli residual predicate",
        )
        suffix = "Pauli"
    return f"""def source{suffix}Complete (a : List (Term S)) : List (Term S) :=
  if mass a < 1 then a ++ [(1 - mass a, id)] else a"""


def _depolarizing(fn: ast.FunctionDef) -> str:
    terms = [ast.unparse(n) for n in fn.body if isinstance(n, ast.Assign)]
    _require(
        terms
        == [
            "term_counts = 4 ** qubit_count",
            "prob_identity = 1.0 - error_prob",
            "prob_pauli = error_prob / (term_counts - 1)",
            "prob_list = [prob_identity] + (term_counts - 1) * [prob_pauli]",
            "pauli_list = tuple(it.product([0, 1, 2, 3], repeat=qubit_count))",
        ],
        "changed QURI depolarizing enumeration or weight sources",
    )
    return """def sourceWords : Nat → List (List Nat)
  | 0 => [[]]
  | k + 1 => [0, 1, 2, 3].flatMap fun p => (sourceWords k).map (p :: ·)
def sourceDepolWeights (k : Nat) (error : Rat) : List Rat :=
  (1 - error) :: List.replicate (4 ^ k - 1) (error / ((4 ^ k - 1 : Nat) : Rat))"""


def _basic_admission(fn: ast.FunctionDef) -> str:
    # The full borrowed validator remains tied to the existing source manifest.
    # Surface only the two basic-family decisions for decoded finite values.
    branch = next(
        stmt
        for stmt in fn.body
        if isinstance(stmt, ast.If)
        and isinstance(stmt.test, ast.Compare)
        and isinstance(stmt.test.comparators[0], ast.Set)
        and {ast.unparse(e) for e in stmt.test.comparators[0].elts} == {repr(n) for n in _BASIC}
    )
    arity, unpack, probability, *_ = branch.body
    _require(
        isinstance(arity, ast.If)
        and ast.unparse(arity.test) == "arity != 1"
        and ast.unparse(unpack) == "probability, = _parameter_values(noise, 1)"
        and isinstance(probability, ast.If)
        and ast.unparse(probability.test) == "not 0.0 <= probability <= 1.0",
        "changed basic Pauli admission",
    )
    return """def sourceBasicAdmission (arity : Nat) (p : Rat) : Option Nat :=
  if arity != 1 then some 0 else if 0 ≤ p ∧ p ≤ 1 then none else some 1"""


def _basic_weight(node: ast.expr) -> str:
    # Only the arithmetic used by these four branches. Interpret its real
    # expression exactly; IEEE evaluation and the sqrt/array primitives are separate.
    match node:
        case ast.Name(id="probability"):
            return "p"
        case ast.Constant(value=value) if type(value) is float and value in (1.0, 3.0):
            return str(int(value))
        case ast.BinOp(left=left, op=ast.Pow(), right=ast.Constant(value=n)) if (
            type(n) is int and n == 2
        ):
            return f"({_basic_weight(left)} ^ 2)"
        case ast.BinOp(left=left, op=ast.Sub() | ast.Mult() | ast.Div() as op, right=right):
            token = {ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}[type(op)]
            return f"({_basic_weight(left)} {token} {_basic_weight(right)})"
        case _:
            raise ValueError("unsupported basic Pauli weight expression")


def _basic_terms(fn: ast.FunctionDef) -> str:
    # The retained surrounding AST binds the four clauses, their allocation,
    # repeating copy/scale loop and returned array; only the term values vary.
    assignments = sorted(
        (
            n
            for n in ast.walk(fn)
            if isinstance(n, ast.Assign) and [ast.unparse(t) for t in n.targets] == ["terms"]
        ),
        key=lambda n: n.lineno,
    )
    _require(len(assignments) == 4, "expected four basic noise branches")
    lines = ["def sourceBasic : Nat → Rat → List (Prod Rat Nat)"]
    for kind, assignment in enumerate(assignments):
        _require(isinstance(assignment.value, ast.Tuple), "expected ordered basic Pauli terms")
        slots = []
        for slot in assignment.value.elts:
            match slot:
                case ast.Tuple(
                    elts=[
                        weight,
                        ast.Subscript(value=ast.Name(id="_PAULI"), slice=ast.Constant(value=i)),
                    ]
                ) if type(i) is int and i in range(4):
                    slots.append(f"({_basic_weight(weight)}, {i})")
                case _:
                    raise ValueError("unsupported basic Pauli matrix binding")
        lines.append(f"  | {kind}, p => [{', '.join(slots)}]")
        assignment.value = ast.Tuple(elts=[], ctx=ast.Load())
    return "\n".join([*lines, "  | _, _ => []"])


def _require_bindings(tree: ast.Module, module: str, definitions: set[str]) -> None:
    checked = {n: _one_function(tree, n) for n in definitions}
    imports = {"np": "import numpy as np"}
    if module == _ADAPTER:
        math = "from math import fsum, isfinite, isnan, sqrt"
        imports.update(dict.fromkeys(("fsum", "isfinite", "isnan", "sqrt"), math))
    else:
        shared = "from ._density_noise import _materialize_noise_plan, _plan_noise_model"
        imports.update(dict.fromkeys(("_materialize_noise_plan", "_plan_noise_model"), shared))
        qulomb = "from qulomb import Circuit, "
        if module == "density":
            qulomb += "ExecutionError, "
        imports["Simulator"] = qulomb + "Precision, Simulator, UnsupportedCapabilityError"
    guarded = checked.keys() | imports.keys() | {"zip", "sum", "enumerate", "range", "len", "id"}
    pauli_binding = None
    if module == _ADAPTER:
        guarded |= {"_PAULI"}
        for statement in tree.body:
            if (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and ast.unparse(statement.targets[0]) == "_PAULI"
            ):
                _require(
                    pauli_binding is None
                    and _fingerprint(statement)
                    == "0218ac3a61df4c494c6aa165659e3132f7fd5e9651429576af3df360ffde49c4",
                    "changed I/X/Y/Z table",
                )
                pauli_binding = statement.targets[0]
        _require(pauli_binding is not None, "missing I/X/Y/Z table")
    for node in ast.walk(tree):
        match node:
            case ast.Import() | ast.ImportFrom():
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".")[0]
                    _require(bound != "*", f"{module}: wildcard import")
                    if bound in guarded:
                        _require(
                            node in tree.body and ast.unparse(node) == imports.pop(bound, ""),
                            f"{module}: changed or repeated import of {bound}",
                        )
            case (
                ast.FunctionDef(name=name)
                | ast.AsyncFunctionDef(name=name)
                | ast.ClassDef(name=name)
            ):
                _require(
                    name not in guarded or node is checked.get(name),
                    f"{module}: shadowed source binding {name}",
                )
            case ast.Name(id="_PAULI", ctx=ast.Store()) if node is pauli_binding:
                pass
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()) | ast.arg(arg=name):
                _require(name not in guarded, f"{module}: shadowed source binding {name}")
            case (
                ast.ExceptHandler(name=name)
                | ast.MatchAs(name=name)
                | ast.MatchStar(name=name)
                | ast.MatchMapping(rest=name)
            ):
                _require(name not in guarded, f"{module}: shadowed source binding {name}")
            case ast.Global(names=names) | ast.Nonlocal(names=names):
                _require(guarded.isdisjoint(names), f"{module}: re-scoped source binding")
    _require(not imports, f"{module}: missing source imports {sorted(imports)}")


def _lower() -> None:
    lock = tomllib.loads((_ROOT / "verification/quri-proof/uv.lock").read_text(encoding="utf-8"))
    for name in ("quri-parts-circuit", "quri-parts-core", "quri-parts-rust"):
        pinned = [p["version"] for p in lock["package"] if p["name"] == name]
        _require(pinned == ["0.30.0"] and version(name) == pinned[0], f"expected locked {name}")

    sourcefile = getsourcefile(noise_instruction)
    if sourcefile is None:
        raise ValueError("locked QURI constructor source unavailable")
    blob = Path(sourcefile).read_bytes()
    _require(
        sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest() == _BLOB,
        "QURI noise constructor blob differs from locked 0.30.0",
    )
    quri = ast.parse(blob)
    for name in _BASIC:
        constructor = _one_function(quri, name)
        returned = constructor.body[-1]
        _require(
            isinstance(returned, ast.Return)
            and ast.unparse(returned.value)
            == f"GateNoiseInstruction(name={name!r}, qubit_count=1, params=(error_prob,), "
            "qubit_indices=tuple(qubit_indices), target_gates=tuple(target_gates))",
            f"changed locked basic noise constructor {name}",
        )
    # Dependency basis: QURI returns paired untouched input lists for Pauli,
    # constructs all words with itertools.product for GeneralDepolarizing,
    # and completes both lists together for ProbabilisticNoise.
    projections = [
        _completion(_one_function(quri, "ProbabilisticNoise"), quri=True),
        _depolarizing(_one_function(quri, "GeneralDepolarizingNoise")),
    ]
    for module in (_ADAPTER, "density", "sampler"):
        path = f"python/qulomb_quri/{module}.py"
        tree = ast.parse((_ROOT / path).read_text(encoding="utf-8"))
        guards = {}
        for manifest, group in _HANDOFFS.items():
            if module not in group:
                continue
            expected = dict(
                line.split()
                for line in Path(__file__)
                .with_name(manifest)
                .read_text(encoding="utf-8")
                .splitlines()
            )
            guards.update((n, expected[f"{path}:{n}"]) for n in group[module].split())
        for name, expected in guards.items():
            _require(
                _fingerprint(_one_function(tree, name)) == expected,
                f"changed shared source handoff {module}.{name}",
            )
        if module == _ADAPTER:
            projections.append(_basic_admission(_one_function(tree, "_channel_shape")))
        definitions = guards.keys() | (_SEMANTIC.keys() if module == _ADAPTER else set())
        _require_bindings(tree, module, definitions)
        for name, expected in _SEMANTIC.items() if module == _ADAPTER else ():
            fn = _one_function(tree, name)
            if isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[0].value, ast.Constant):
                del fn.body[0]
            # The basic helpers' guards include their exception behavior; only
            # the originally admitted success-only helpers strip rethrows.
            if name not in {"_parameter_values", "_noise_pairs", "_target_indices"}:
                fn = _Success().visit(fn)
            if name == "_kraus_operators":
                projections.append(_basic_terms(fn))
            if name in _POSITIONAL:
                projections.append(_source_zip(fn))
            if name == "_pauli_payload":
                projections.extend(_pauli_masks(fn))
                projections.append(_completion(fn, quri=False))
            _require(_fingerprint(fn) == expected, f"changed {module}.{name} source operations")

    print("namespace MixedUnitary")
    print(*projections, sep="\n")
    print("end MixedUnitary")


if __name__ == "__main__":
    _lower()
