"""Lower the pinned QURI concurrent estimator's pairing, not arbitrary Python."""

from __future__ import annotations

import ast
import hashlib
import sys
from importlib import import_module
from importlib.metadata import distribution
from pathlib import Path

from extract_shot_boundary import same_statements

# Files examined in QURI Parts 0.30.0. Besides the lowered function, pin its
# module bindings and the host stages reported as assumptions in QURI-EH-001.
ESTIMATOR = "core/estimator/__init__.py"
FILES = {
    ESTIMATOR: "d9ebe77b008f25c5181657141addcb5040c14ea1b256192258ddcb55b3d24cfc",
    "core/estimator/gradient.py": (
        "b4d4f68152d1eebf4e4e072cf74bf13537b4c1e02c9d8e57ba9410ff70f213d2"
    ),
    "core/estimator/hessian.py": "0f4a3fdb9696ede73abb1f9d8a117d1ec2c3b20eab095dc894c485cd7dc08439",
    "core/state/state_parametric.py": (
        "f8b5a2ebf074c4a9f1b668b37e4f1fa507e2d616e8b94a6dae21607c200d32e5"
    ),
    "circuit/parameter_shift.py": (
        "cc62a0b0ab34f71d17f67410f56fa415d47db4aae1b9762d9e125bbaccdb150c"
    ),
    "circuit/parameter_mapping.py": (
        "bb815a7f284c4bd1e939f35c4eeb2ef11082ab5a63f06fbad745d5229f0082c2"
    ),
}
REJECT = {
    "num_ops == 0": ("m = 0", "noOperator"),
    "num_states == 0": ("n = 0", "noState"),
    "num_ops > 1 and num_states > 1 and (num_ops != num_states)": (
        "1 < m ∧ 1 < n ∧ m ≠ n",
        "incompatible",
    ),
}


def admitted_sources(*names: str) -> dict[str, bytes]:
    """Check the files actually resolved by the locked QURI runtime."""
    core = distribution("quri-parts-core")
    circuit = distribution("quri-parts-circuit")
    expected = "0.30.0"
    if any(d.version != expected for d in (core, circuit, distribution("quri-parts-rust"))):
        raise SystemExit(f"verify QURI estimator helpers with locked QURI Parts {expected}")
    files = {}
    for name in names:
        package = core if name.startswith("core/") else circuit
        expected_path = Path(str(package.locate_file(f"quri_parts/{name}"))).resolve()
        module_name = name.removesuffix(".py").removesuffix("/__init__").replace("/", ".")
        module = import_module(f"quri_parts.{module_name}")
        if module.__file__ is None or Path(module.__file__).resolve() != expected_path:
            raise SystemExit(f"QURI runtime resolved a different module: {name}")
        body = expected_path.read_bytes()
        if hashlib.sha256(body).hexdigest() != FILES[name]:
            raise SystemExit(f"QURI audited source changed: {name}")
        files[name] = body
    return files


def _check(body: list[ast.stmt], expected: str) -> None:
    if not same_statements(body, ast.parse(expected).body):
        raise SystemExit("unsupported QURI estimator control/binding")


def _implementation(module: ast.Module, name: str) -> ast.FunctionDef:
    (fn,) = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == name and not node.decorator_list
    ]
    if ast.get_docstring(fn) is None:
        raise SystemExit(f"expected QURI source declaration: {name}")
    return fn


def lower(source: bytes) -> str:
    """Translate recognized admission, eager binding, and paired evaluation."""
    module = ast.parse(source)
    outer = _implementation(module, "create_concurrent_estimator_from_estimator")
    general = _implementation(module, "create_general_estimator_from_estimator")
    parametric = _implementation(
        module, "create_concurrent_parametric_estimator_from_concurrent_estimator"
    )
    _check(
        general.body[1:],
        """
concurrent_estimator = create_concurrent_estimator_from_estimator(estimator)
parametric_estimator: ParametricQuantumEstimator[_ParametricStateT] = (
    create_parametric_estimator_from_concurrent_estimator(concurrent_estimator)
)
concurrent_parametric_estimator: ConcurrentParametricQuantumEstimator[_ParametricStateT] = (
    create_concurrent_parametric_estimator_from_concurrent_estimator(concurrent_estimator)
)
general_estimator = GeneralQuantumEstimator(
    estimator, concurrent_estimator, parametric_estimator, concurrent_parametric_estimator
)
return general_estimator
""",
    )
    _check(
        parametric.body[1:],
        """
def concurrent_parametric_estimator(
    operator: Estimatable, state: _ParametricStateT, seq_of_params: Sequence[Sequence[float]]
) -> Iterable[Estimate[complex]]:
    bound_states = cast(
        Sequence[_StateT], [state.bind_parameters(param) for param in seq_of_params]
    )
    return concurrent_estimator([operator], bound_states)
return concurrent_parametric_estimator
""",
    )
    match outer.body:
        case [ast.Expr(value=ast.Constant(value=str())), ast.FunctionDef() as run, result]:
            _check([result], "return concurrent_estimator")
        case _:
            raise SystemExit("unsupported concurrent factory")
    if (
        run.decorator_list
        or run.name != "concurrent_estimator"
        or ast.unparse(outer.args) != "estimator: QuantumEstimator[_StateT]"
        or ast.unparse(run.args) != "operators: Sequence[Estimatable], states: Sequence[_StateT]"
    ):
        raise SystemExit("unsupported QURI estimator closure")
    nops, nstates, *branches, states, operators, loop = run.body
    _check([nops, nstates], "num_ops = len(operators)\nnum_states = len(states)")
    _check(
        [states, operators, loop],
        """
if num_states == 1:
    states = [next(iter(states))] * num_ops
if num_ops == 1:
    operators = [next(iter(operators))] * num_states
return [estimator(op, state) for op, state in zip(operators, states)]
""",
    )
    guards = []
    for node in branches:
        match node:
            case ast.If(
                test=test, body=[ast.Raise(exc=ast.Call(func=ast.Name(id="ValueError")))], orelse=[]
            ):
                condition = REJECT.get(ast.unparse(test))
                if condition is not None:
                    guards.append(condition)
                    continue
        raise SystemExit("unsupported QURI estimator preflight")
    if set(guards) != set(REJECT.values()) or len(guards) != len(REJECT):
        raise SystemExit("QURI estimator must check all three admission branches")

    errors = "\n".join(
        f"  {'else ' if i else ''}if {condition} then .error .{error}"
        for i, (condition, error) in enumerate(guards)
    )
    return f"""namespace EstimatorHelpers

inductive Rejection where
  | noOperator | noState | incompatible
  deriving DecidableEq

def firstRepeated (xs : List A) (n : Nat) : List A :=
  match xs with
  | [] => []
  | x :: _ => List.replicate n x

def sourcePairs (os : List A) (ss : List B) : Except Rejection (List (Prod A B)) :=
  let m := os.length
  let n := ss.length
{errors}
  else
    let states := if n = 1 then firstRepeated ss m else ss
    let operators := if m = 1 then firstRepeated os n else os
    .ok (operators.zipWith Prod.mk states)

-- One operator is passed to the lowerer above. Binding and leaf calls
-- are abstract effects; its empty-state rejection is the known noState.
def afterBinding (noState : E) (bind : P → Except E S) (estimate : S → Except E R)
    (ps : List P) : Except E (List R) := do
  let states ← ps.mapM bind
  if states.isEmpty then .error noState else states.mapM estimate

end EstimatorHelpers"""


def _central(source: bytes) -> str:
    """Project the numerical factory, ordered requests and public value reads."""
    module = ast.parse(source)
    factory = _implementation(module, "create_numerical_gradient_estimator")
    _check(
        factory.body[1:],
        """
def estimator(
    operator: Estimatable, state: _ParametricStateT, params: Sequence[float]
) -> Estimates[complex]:
    return numerical_gradient_estimates(operator, state, params, parametric_estimator, delta)
return estimator
""",
    )
    central = _implementation(module, "numerical_gradient_estimates")
    loop = central.body[-2]
    if not isinstance(loop, ast.For) or not isinstance(loop.body[0], ast.Assign):
        raise ValueError("missing numerical gradient loop")
    difference = loop.body[0].value
    if not isinstance(difference, ast.BinOp) or not isinstance(difference.right, ast.Attribute):
        raise ValueError("missing negative endpoint")
    read = difference.right.value
    if not isinstance(read, ast.Subscript):
        raise ValueError("missing estimate index")
    match read.slice:
        case ast.BinOp(
            ast.BinOp(ast.Constant(2), ast.Mult(), axis_expr), ast.Add(), ast.Constant(1)
        ):
            match axis_expr:
                case ast.Name("i"):
                    axis = "i"
                case ast.BinOp(ast.Name("i"), ast.Mod(), ast.Constant(int() as m)) if m > 0:
                    axis = f"⟨i.val % {m}, Nat.lt_of_le_of_lt (Nat.mod_le _ _) i.isLt⟩"
                case _:
                    raise ValueError("unsupported numerical axis")
        case _:
            raise ValueError("unsupported negative endpoint index")
    _check(
        central.body[1:],
        f"""
v = []
for i in range(len(params)):
    a = list(params)
    a[i] = params[i] + (delta * 0.5)
    v.append(a)
    a = list(params)
    a[i] = params[i] - (delta * 0.5)
    v.append(a)
estimates = list(estimator(op, state, v))
grad = []
err_diag = []
for i in range(len(params)):
    d = estimates[2 * i].value - estimates[{ast.unparse(read.slice)}].value
    grad.append(d / delta)
    var = (estimates[2 * i].error ** 2) + (estimates[2 * i + 1].error ** 2)
    err_diag.append(np.sqrt(var) / delta)
return _Estimates(grad, np.diag(err_diag).tolist())
""",
    )
    return f"""namespace CentralGradient
def minusAxis {{n : Nat}} (i : Fin n) : Fin n := {axis}
end CentralGradient"""


def _batch() -> str:
    # No import of unverified gradient code. Full runtime pins follow the typed check.
    core = distribution("quri-parts-core")
    if core.version != "0.30.0":
        raise SystemExit("expected QURI Parts core 0.30.0")
    factory = Path(str(core.locate_file(f"quri_parts/{ESTIMATOR}"))).read_bytes()
    if hashlib.sha256(factory).hexdigest() != FILES[ESTIMATOR]:
        raise SystemExit("QURI estimator factory changed")
    example = Path(__file__).resolve().parents[2] / "examples/quri_estimator_helpers.py"
    main = _implementation(ast.parse(example.read_bytes()), "main")
    (owner,) = [node for node in main.body if isinstance(node, ast.With)]
    _check(
        [owner.body[0]],
        "general_estimator = create_general_estimator_from_estimator(cast(Any, estimator))",
    )
    _check(
        [
            node
            for node in owner.body
            if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) in {"parametric_estimator", "numerical_gradient"}
        ],
        """
parametric_estimator = general_estimator.concurrent_parametric_estimator
numerical_gradient = create_numerical_gradient_estimator(
    parametric_estimator, delta=numerical_delta
)(z_operator, parametric_state, params)
""",
    )
    gradient = Path(str(core.locate_file("quri_parts/core/estimator/gradient.py"))).read_bytes()
    return lower(factory) + "\n" + _central(gradient)


if __name__ == "__main__":
    print(
        _batch()
        if sys.argv[1:] == ["--central-batch"]
        else lower(admitted_sources(ESTIMATOR)[ESTIMATOR])
    )
