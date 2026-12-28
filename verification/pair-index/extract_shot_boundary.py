"""Translate only the audited Python scalar checks and key calculation for native shots."""

import ast
import sys
from pathlib import Path


def find_method(path: Path, class_name: str, method_name: str) -> ast.FunctionDef:
    """Find the method in the intended class, without executing project code."""
    parsed = ast.parse(path.read_text(encoding="utf-8"))
    (cls,) = [
        node for node in parsed.body if isinstance(node, ast.ClassDef) and node.name == class_name
    ]
    if cls.decorator_list or cls.bases or cls.keywords:
        raise SystemExit(f"Unsupported class declaration for {class_name}")
    (method,) = [
        node
        for node in cls.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == method_name
    ]
    if not isinstance(method, ast.FunctionDef) or not ast.get_docstring(method, clean=False):
        raise SystemExit(f"Unsupported leading statement in {method_name}")
    return method


def key_algorithm(method: ast.FunctionDef) -> str:
    """Extract the one supported Python loop. Unrecognized syntax terminates."""
    handler = ast.parse("""
try:
    pass
except MemoryError as exc:
    _raise_resource_allocation_error(exc)
""").body[0]
    block = method.body[-1]
    if not isinstance(block, ast.Try) or block.orelse or block.finalbody:
        raise SystemExit("Unsupported Python counts boundary")
    if list(map(ast.dump, block.handlers)) != list(map(ast.dump, handler.handlers)):
        raise SystemExit("Unsupported Python counts exception mapping")
    candidate = block.body
    expected = ast.parse("""
counts: dict[int, int] = {}
for limbs, count in rows:
    key = 0
    for limb_index, limb in enumerate(limbs):
        key |= int(limb) << (0 * limb_index)
    counts[key] = int(count)
return counts
    """).body
    try:
        source_width = candidate[1].body[1].body[0].value.right.left
    except (AttributeError, IndexError):
        raise SystemExit("Unsupported Python counts loop shape") from None
    if (
        not isinstance(source_width, ast.Constant)
        or type(source_width.value) is not int
        or not source_width.value >= 0
    ):
        raise SystemExit("Unsupported key shift expression")
    expected[1].body[1].body[0].value.right.left = source_width
    if not same_statements(candidate, expected):
        raise SystemExit("Unsupported Python counts loop")
    return f"""def sourceKey (i acc : Nat) : List Nat → Nat
  | [] => acc
  | limb :: rest => sourceKey (i + 1) (acc ||| (limb <<< ({source_width.value} * i))) rest
"""


def same_statements(actual: list[ast.stmt], expected: list[ast.stmt]) -> bool:
    """Compare parsed statements, ignoring formatting and source locations."""
    return list(map(ast.dump, actual)) == list(map(ast.dump, expected))


def scalar_algorithm(path: Path, runner: ast.FunctionDef) -> str:
    """Extract only the scalar values passed to the native call."""
    normalizer = find_method(
        path.with_name("_simulator_input.py"), "_SimulatorInputNormalizer", "normalize_integer"
    )
    (expected_normalizer,) = ast.parse("""
@staticmethod
def normalize_integer(
    value: object, *, name: str, minimum: int = 0, maximum: int = sys.maxsize
) -> int:
    try:
        normalized = None if isinstance(value, bool) else index(cast(SupportsIndex, value))
    except Exception:
        normalized = None
    if normalized is None:
        raise InvalidCircuitError(
            f"{name} must be an integer", error_code="invalid_input"
        ) from None
    if normalized < minimum or normalized > maximum:
        raise InvalidCircuitError(f"{name} out of range", error_code="invalid_input")
    return normalized
""").body
    if (
        ast.dump(normalizer.args) != ast.dump(expected_normalizer.args)
        or list(map(ast.dump, normalizer.decorator_list))
        != list(map(ast.dump, expected_normalizer.decorator_list))
        or not same_statements(normalizer.body[1:], expected_normalizer.body)
    ):
        raise SystemExit("Unsupported Python shot integer normalization")

    (expected,) = ast.parse("""
def run_shots(self, circuit: Circuit, shots: int, *, seed: int | None = None) -> dict[int, int]:
    native_circuit = _native_circuit(circuit)
    normalized_shots = _SimulatorInputNormalizer.normalize_integer(
        shots, name="shots", maximum=sys.maxsize
    )
    normalized_seed = (
        None
        if seed is None
        else _SimulatorInputNormalizer.normalize_integer(seed, name="seed", maximum=(1 << 0) - 1)
    )
    try:
        rows = self._native.run_shots(native_circuit, normalized_shots, normalized_seed)
    except InvalidCircuitError:
        raise
    except (RuntimeError, MemoryError, ValueError) as exc:
        _raise_public_native_error(exc)
""").body
    if (
        runner.decorator_list
        or ast.dump(runner.args) != ast.dump(expected.args)
        or len(runner.body) != len(expected.body) + 2  # Docstring and counts try.
    ):
        raise SystemExit("Unsupported Python shots declaration or body")
    try:
        width = runner.body[3].value.orelse.keywords[1].value.left.right
    except (AttributeError, IndexError):
        raise SystemExit("Unsupported Python shot input or native call") from None
    if not isinstance(width, ast.Constant) or type(width.value) is not int:
        raise SystemExit("Unsupported Python shot seed width")
    if not 0 <= width.value <= 128:
        raise SystemExit("Python shot seed width outside extraction bounds")
    expected.body[2].value.orelse.keywords[1].value.left.right = width
    if not same_statements(runner.body[1:-1], expected.body):
        raise SystemExit("Unsupported Python shot input or native call")
    return f"""namespace ShotInput
inductive Failure where
  | notInteger
  | outOfRange
  deriving DecidableEq
def normalize (value : Option Int) (minimum maximum : Int) : Except Failure Int :=
  match value with
  | none => .error .notInteger
  | some n => if Or (n < minimum) (n > maximum) then .error .outOfRange else .ok n
def handoff (ssizeMax : Int) (shots : Option Int) (seed : Option (Option Int)) :
    Except Failure (Prod Int (Option Int)) :=
  match normalize shots 0 ssizeMax with
  | .error e => .error e
  | .ok s =>
    match seed with
    | none => .ok (s, none)
    | some value =>
      match normalize value 0 {(1 << width.value) - 1} with
      | .error e => .error e
      | .ok n => .ok (s, some n)
end ShotInput
"""


if __name__ == "__main__":
    source = Path(sys.argv[1])
    run_shots = find_method(source, "Simulator", "run_shots")
    scalar = scalar_algorithm(source, run_shots)
    key = key_algorithm(run_shots)
    print(key)
    print(scalar)
