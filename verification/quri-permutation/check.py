"""Check emitted cycles against the local table and the generic Lean result."""

import ast
import hashlib
import itertools
import subprocess
import sys
from pathlib import Path
from types import CodeType

HERE = Path(__file__).resolve().parent
PAIR = HERE.parent / "pair-index"
SOURCE = PAIR.parents[1] / "python/qulomb_quri/convert.py"


def wire_source(fn: ast.FunctionDef) -> str:
    """Lower the three masked shifts on the CNOT and negative-control path."""
    masks = [
        node.right.value
        for stmt in fn.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.BinOp)
        and isinstance(node.op, ast.BitAnd)
        and isinstance(node.left, ast.BinOp)
        and isinstance(node.left.op, ast.RShift)
        and isinstance(node.right, ast.Constant)
        and type(node.right.value) is int
    ]
    flip, choose, zero = masks
    return f"""
namespace QuriBasis
def sourcePrepare {{n : Nat}} (undo : Bool) (l r : Fin (2^n)) (k : Fin n)
    (x : Fin n → Bool) (i : Fin n) :=
  let difference := l.val ^^^ r.val
  let flip := difference >>> i.val &&& {flip} != 0
  let common := if l.val >>> k.val &&& {choose} != 0 then r.val else l.val
  let zero := common >>> i.val &&& {zero} == 0
  let cnot := fun b : Bool => if i < k && flip then b ^^ x k else b
  let neg := fun b : Bool => if i ≠ k ∧ zero then !b else b
  if undo then cnot (neg (x i)) else neg (cnot (x i))
end QuriBasis
"""


def mask_counterexample(source: str) -> str:
    """Exercise lowering independently of the full-function digest."""
    mutant = source.replace("difference >> i & 1", "difference >> i & 2")
    (pair,) = [
        fn
        for fn in ast.parse(mutant).body
        if isinstance(fn, ast.FunctionDef) and fn.name == "_apply_to_pair"
    ]
    return (
        wire_source(pair).replace("sourcePrepare", "badPrepare")
        + """
example : badPrepare (n := 2) false 0 2 1 (wires 2) 0 ≠
          sourcePrepare (n := 2) false 0 2 1 (wires 2) 0 := by decide
"""
    )


def certificates(source: str) -> str:
    """Run the actual cycle loop on each two-bit table with a recording pair action."""
    tree = ast.parse(source)
    manifest = (PAIR / "parametric-binding.sha256").read_text().splitlines()

    def checked(name: str) -> ast.FunctionDef:
        (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        digest = hashlib.sha256(ast.dump(fn).encode()).hexdigest()
        if f"{digest}  python/qulomb_quri/convert.py:{name}" not in manifest:
            raise ValueError(f"changed permutation source: {name}")
        return fn

    lower = wire_source(checked("_apply_to_pair"))
    fn = checked("_append_permutation")
    start = next(i for i, n in enumerate(fn.body) if ast.unparse(n).startswith("visited ="))
    loop = fn.body[start + 1]
    if not isinstance(loop, ast.For) or ast.unparse(loop.target) != "(start, destination)":
        raise ValueError("unexpected cycle traversal")
    # Record singleton cycles too, after skipping previously visited destinations.
    loop.body.insert(-1, ast.parse("cycles.append((start, []))").body[0])
    code = compile(ast.Module(fn.body[start : start + 2], []), str(SOURCE), "exec")
    return lower + "\n".join(_example(code, table) for table in itertools.permutations(range(4)))


def _example(code: CodeType, table: tuple[int, ...]) -> str:
    cycles: list[tuple[int, list[int]]] = []

    def emit(
        builder: object,
        targets: object,
        controls: object,
        left: int,
        right: int,
        matrix: list[list[int]],
    ) -> None:
        anchor, tail = cycles[-1]
        if left != anchor or matrix != [[0, 1], [1, 0]] or right in tail:
            raise ValueError("invalid swap")
        tail.append(right)

    exec(
        code,
        dict(
            table=table,
            cycles=cycles,
            _apply_to_pair=emit,
            builder=None,
            targets=None,
            controls=None,
        ),
    )
    return f"""
example : scan (fun i : Fin 4 => ({list(table)} : List (Fin 4))[i.val]!) 4
    (List.finRange 4) = {cycles} := by
  decide
"""


def main() -> None:
    """Replay the general proof and finite source projections."""
    reductions = subprocess.check_output(
        [sys.executable, "-B", "extract_reductions.py", "../.."], cwd=PAIR, text=True
    )
    files = [
        "../pauli-egress/PauliReduction.lean",
        "WeightedReduction.lean",
        "Measurement.lean",
        "../device-admission/SequentialShots.lean",
        "PreparedAccounting.lean",
        "Marginal.lean",
        "QuriBasis.lean",
        "../quri-permutation/Cycles.lean",
    ]
    model = (PAIR / "ScalarAngle.lean").read_text() + reductions + "\n"
    model += "\n".join((PAIR / file).read_text() for file in files)
    source = SOURCE.read_text()
    checks = certificates(source)
    checks += (HERE / "Wires.lean").read_text() + mask_counterexample(source)
    for old, new in (
        ("[[even, 0], [0, odd]]", "[[odd, 0], [0, even]]"),
        ("strict=True) if not value", "strict=True) if value"),
        ("len(set(table)) != len(table)", "False"),
        ("max(table) >= len(table)", "False"),
        ("difference.bit_length() - 1", "0"),
        ("difference >> i & 1", "difference >> i & 2"),
        ("right if left >> pivot", "left if left >> pivot"),
        ("not common >> i", "common >> i"),
        ("targets[pivot]", "targets[-1 - pivot]"),
        ("destination = table[destination]", "destination = table[start]"),
    ):
        try:
            certificates(source.replace(old, new))
        except ValueError as exc:
            if not str(exc).startswith("changed permutation source:"):
                raise
        else:
            raise ValueError(f"undetected mutation: {old}")
    subprocess.run(
        ["lean", "-DwarningAsError=true", "--stdin", "Cycles.lean"],
        input=model
        + "\nopen QuriBasis\n#check from_table\n#check pair_swap\n#check negative_controls\n"
        + checks,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    main()
