"""Translate the two audited overlap callables, without importing user code."""

import ast
import sys
from pathlib import Path

from extract_shot_boundary import same_statements


def _body(module: ast.Module, name: str, args: str) -> list[ast.stmt]:
    (fn,) = [
        n
        for n in module.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]
    if (
        not isinstance(fn, ast.FunctionDef)
        or fn.decorator_list
        or not ast.get_docstring(fn)
        or fn.type_params
        or ast.unparse(fn.args) != args
    ):
        raise SystemExit(f"Unsupported overlap declaration: {name}")
    return fn.body[1:]


def _check(body: list[ast.stmt], pattern: str) -> None:
    if not same_statements(body, ast.parse(pattern).body):
        raise SystemExit("Unsupported overlap control or expression")


def _bindings(module: ast.Module, *, estimator: bool) -> None:
    """Require direct module imports and reject static shadowing of the audited calls."""
    expected = "import numpy as np"
    if estimator:
        expected += "\nfrom .state import _convert_state, _evaluate"
    imports: list[ast.stmt] = []
    names = {"np", "_evaluate", "evaluate_state_to_vector"}
    if estimator:
        local_functions = {"_require_estimator_state", "_require_overlap_pair", "_overlap_squared"}
        names |= local_functions
    else:
        local_functions = {"_evaluate", "evaluate_state_to_vector"}
    for node in ast.walk(module):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if any((a.asname or a.name.split(".")[0]) in names | {"*"} for a in node.names):
                if node not in module.body:
                    raise SystemExit("Unsupported overlap conditional import")
                imports.append(node)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in names and not (
                isinstance(node, ast.FunctionDef)
                and node.name in local_functions
                and node in module.body
            ):
                raise SystemExit("Unsupported overlap shadowing")
        elif (
            isinstance(node, (ast.Name, ast.Attribute))
            and isinstance(node.ctx, (ast.Store, ast.Del))
            and ast.unparse(node) in names | {"np.vdot", "np.dot", "np.asarray", "np.complex128"}
        ):
            raise SystemExit("Unsupported overlap rebinding")
    _check(imports, expected)


def extract(path: Path) -> str:
    """Recognize the complete preflight and the successful ket/bra evaluation loops."""
    module = ast.parse(path.read_text(encoding="utf-8"))
    state = ast.parse(path.with_name("state.py").read_text(encoding="utf-8"))
    _bindings(module, estimator=True)
    _bindings(state, estimator=False)
    _check(
        _body(
            state,
            "evaluate_state_to_vector",
            "state: CircuitQuantumState | QuantumStateVector, "
            "*, device: str, precision: Precision | str='f32'",
        ),
        "return _evaluate(state, device=device, precision=precision, reusable=True)",
    )
    _check(
        _body(
            state,
            "_evaluate",
            "state: CircuitQuantumState | QuantumStateVector, "
            "*, device: str, precision: Precision | str, reusable: bool=False",
        ),
        """
converted_circuit, initial_state = _convert_state(state, precision)
simulator = Simulator(device=device, precision=precision)
native_state = simulator.run(converted_circuit, initial_state=initial_state)
values = native_state._to_reusable_numpy(state.qubit_count) if reusable else native_state.to_numpy()
amplitudes = np.asarray(values, dtype=np.complex128)
return QuantumStateVector(state.qubit_count, vector=amplitudes)
""",
    )
    _check(
        _body(module, "_require_estimator_state", "state: object"),
        """
if isinstance(state, (CircuitQuantumState, QuantumStateVector)):
    return state
raise UnsupportedStateError(
    "only CircuitQuantumState and QuantumStateVector are supported in the MVP"
)
""",
    )
    _check(
        _body(module, "_require_overlap_pair", "ket: object, bra: object"),
        """
ket_state = _require_estimator_state(ket)
bra_state = _require_estimator_state(bra)
if ket_state.qubit_count != bra_state.qubit_count:
    raise ValueError("ket and bra qubit counts must match "
                     f"({ket_state.qubit_count} != {bra_state.qubit_count})")
return ket_state, bra_state
""",
    )
    args = "*, device: str, precision: Precision | str='f32'"
    single = _body(module, "create_vector_overlap_estimator", args)
    weighted = _body(module, "create_vector_overlap_weighted_sum_estimator", args)
    # Keep the two expressions tied to the same evaluation and inner product.
    score = _body(
        module,
        "_overlap_squared",
        "ket: _EstimatorState, bra: _EstimatorState, *, device: str, precision: Precision | str",
    )
    (dot,) = [
        n.func.attr
        for n in ast.walk(score[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "np"
    ]
    operation = {"vdot": "inner", "dot": "phaseMul"}.get(dot)
    if operation is None:
        raise SystemExit("Unsupported overlap contraction")
    _check(
        score,
        f"""
if device == "cpu":
    ket_vector = _evaluate(ket, device=device, precision=precision).vector
    bra_vector = _evaluate(bra, device=device, precision=precision).vector
    return float(abs(np.{dot}(bra_vector, ket_vector)) ** 2)

ket_circuit, ket_initial = _convert_state(ket, precision)
simulator = Simulator(device=device, precision=precision)
with simulator._prepare_state(ket_circuit, ket_initial) as prepared_ket:
    bra_circuit, bra_initial = _convert_state(bra, precision)
    with simulator._prepare_overlap_bra(prepared_ket, bra_circuit, bra_initial) as prepared_bra:
        return abs(prepared_ket._inner_product(prepared_bra)) ** 2
""",
    )
    _check(
        single,
        """
def estimate(ket: _EstimatorState, bra: _EstimatorState) -> Estimate[float]:
    ket_state, bra_state = _require_overlap_pair(ket, bra)
    value = _overlap_squared(ket_state, bra_state, device=device, precision=precision)
    return cast(Estimate[float], ExactEstimate(value=value))
return estimate
""",
    )
    _check(
        weighted,
        """
def estimate(kets: Sequence[_EstimatorState], bras: Sequence[_EstimatorState],
             weights: Sequence[complex]) -> Estimate[complex]:
    if len(kets) != len(bras) or len(kets) != len(weights):
        raise ValueError("kets, bras, and weights must have the same length")
    for ket, bra in zip(kets, bras, strict=True):
        _require_overlap_pair(ket, bra)
    total = 0j
    for ket, bra, weight in zip(kets, bras, weights, strict=True):
        overlap_squared = _overlap_squared(ket, bra, device=device, precision=precision)
        total += weight * overlap_squared
    return cast(Estimate[complex], ExactEstimate(value=total))
return estimate
""",
    )
    return f"""namespace Overlap
open ScalarAngle

abbrev C := Prod Rat Rat
abbrev Pair := List (Prod C C) -- (bra, ket) amplitudes in matching basis order

def add (x y : C) : C := (x.1+y.1, x.2+y.2)
def pyVdot (a : Pair) : C := a.foldl (fun acc p => add acc ({operation} p.1 p.2)) (0,0)
def pyValue (a : Pair) : Rat := normSquared (pyVdot a)
def pySum (rows : List (Prod Pair C)) (initial : C) : C :=
  rows.foldl (fun acc row => add acc (scale (pyValue row.1) row.2)) initial

def pyAccept (ks bs : List (Option Nat)) (weights : Nat) : Bool :=
  ks.length == bs.length && ks.length == weights &&
    (ks.zip bs).all (fun p => p.1.isSome && p.2.isSome && p.1 == p.2)
-- Abstract each call occurrence separately, even for a reused input state.
abbrev Job (E : Type) := Prod (Except E (List C)) (Prod (Except E (List C)) C)
def pyLoop {{E : Type}} : List (Job E) → C → Except E C
  | [], z => .ok z
  | (ket, bra, w) :: rest, z =>
    match ket with
    | .error e => .error e
    | .ok k =>
      match bra with
      | .error e => .error e
      | .ok b => pyLoop rest (add z (scale (pyValue (b.zip k)) w))
end Overlap"""


if __name__ == "__main__":
    print(extract(Path(sys.argv[1])))
