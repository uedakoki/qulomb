"""Derive the phase operands from QURI conversion and the Rust matrix getters."""

import ast
import cmath
import math
import runpy
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "noise-source"))
sys.path.insert(0, str(HERE.parent / "gpu-unitary-source"))
sys.path.insert(0, str(HERE.parent / "quri-reverse"))


def phase_ops(source: str) -> tuple[float, list[ast.stmt], list[ast.stmt]]:
    """Match both active branches before executing their arithmetic in isolation."""
    from check import function, require, reverse

    reverse(source)
    pair = function(source, "_apply_to_pair")
    require(
        [node for node in pair.body if isinstance(node, ast.Expr)],
        "_controlled_matrix(builder, controls + others, target, matrix)",
    )
    (import_exp,) = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.ImportFrom) and node.module == "cmath"
    ]
    require([import_exp], "from cmath import exp")
    export = function(source, "circuit_from_qulomb")
    (diagonal,) = [
        n.body
        for n in ast.walk(export)
        if isinstance(n, ast.If) and ast.unparse(n.test) == "name == 'GlobalPhase'"
    ]
    perm = function(source, "_append_permutation")
    (branch,) = [
        node
        for node in perm.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "diagonal is not None"
    ]
    require(
        branch.body,
        """
try:
    phases = [complex(value) for value in cast(Iterable[complex], diagonal)]
except Exception as exc:
    raise _QuriPayloadError("invalid phase diagonal") from exc
if len(phases) != len(table) or not all(abs(abs(z) - 1) <= 1e-6 for z in phases):
    raise _QuriPayloadError("expected one unit phase per output")
phases = [z / abs(z) for z in phases]
""",
    )
    (tol,) = [
        n.value
        for n in ast.walk(branch)
        if isinstance(n, ast.Constant) and isinstance(n.value, float)
    ]
    return tol, branch.body[1:], diagonal


def stored(rust: str, narrow: bool) -> str:
    """Decode the complete F64 payload arm for a two-by-two unitary."""
    import admission

    suffix = "" if narrow else "_f64"
    name = "ValidatedUnitary.one_qubit_matrix" + suffix
    body = admission.squash(admission._named(rust, admission.GATE, name))
    matrix = "SingleQubitMatrix" if narrow else "SingleQubitMatrixF64"
    arm = f"ValidatedUnitaryMatrix::F64{{re,im}}=>Some({matrix}{{"
    _, fields = body.split(arm)
    expected = "".join(
        f"{p}:<&[f64]asTryInto<[f64;4]>>::try_into({p}.as_slice()).ok()?.map(|value|valueasf32),"
        if narrow
        else f"{p}:{p}.as_slice().try_into().ok()?,"
        for p in ("re", "im")
    )
    if fields != expected + "}),}}":
        raise ValueError(f"changed coefficient conversion in {name}")
    return "cast x" if narrow else "x"


def check_store(value: float, ref: Fraction, budget: Fraction) -> None:
    """Compare both represented coefficients to an independent rational reference."""
    (narrow,) = struct.unpack("f", struct.pack("f", value))
    if abs(Fraction(value) - ref) > budget or abs(Fraction(narrow) - ref) > budget + Fraction(
        1, 2**24
    ):
        raise ValueError(f"phase exceeds its coefficient budget: {value}, {ref}")


def observations(tol: float, normalize: list[ast.stmt], diagonal: list[ast.stmt]) -> None:
    """Probe the actual admission edge, then both diagonal entries against a series."""
    program = compile(ast.Module(normalize, []), "permutation", "exec")
    for value in (
        0j,
        1j,
        (0.6 - 0.8j) * (1 + tol / 2),
        1 - tol,
        1 + tol,
        math.nextafter(1 + tol, 2),
        math.nan,
    ):
        z = complex(value)
        m = abs(z)
        accepted = math.isfinite(m) and abs(Fraction(m) - 1) <= Fraction(tol)
        env = dict(phases=[z, z], table=[0, 1], _QuriPayloadError=ValueError)
        try:
            exec(program, env)
        except ValueError:
            if accepted:
                raise
        else:
            if not accepted:
                raise ValueError(f"bad phase admission or normalization for {z}")
            for q in env["phases"]:
                for x, rounded in ((z.real, q.real), (z.imag, q.imag)):
                    check_store(rounded, Fraction(x) / Fraction(m), Fraction(1, 2**53))
    program = compile(ast.Module(diagonal, []), "global_phase", "exec")
    for angle in (0, 0.1, -0.5, math.pi / 2, -math.pi):
        env = dict(params=[angle], exp=cmath.exp, UnitaryMatrix=lambda _, matrix: matrix)
        exec(program, env)
        x = Fraction(angle)
        for i in (0, 1):
            ref = sum((-1) ** (k // 2) * x**k / math.factorial(k) for k in range(i, 42, 2))
            for row in (0, 1):
                z = env["gate"][row][row]
                check_store((z.real, z.imag)[i], ref, Fraction(1, 2**52))


def controlled() -> str:
    """Join the shared, CUDA, Metal and fused diagonal projections."""
    folder = HERE.parent / "gpu-controlled-source"
    project = runpy.run_path(str(folder / "lower.py"))["checked_model"]
    diagonal = runpy.run_path(str(HERE.parent / "gpu-diagonal-source/lower.py"))["lower"]
    definitions, receipt = project(ROOT)
    if receipt != (folder / "host.sha256").read_text():
        raise ValueError("controlled coefficient transport changed")
    return "\n".join(
        (
            (HERE.parent / "gpu-permutation-source/Permutation.lean")
            .read_text()
            .removeprefix("import Std"),
            "namespace NativeControlled",
            *definitions,
            "end NativeControlled",
            (folder / "Controlled.lean")
            .read_text()
            .removeprefix("import Permutation\nimport NativeControlled"),
            diagonal(ROOT).removeprefix("import Std"),
            (HERE / "ControlledPhase.lean").read_text(),
        )
    )


def reject_changed_planes() -> None:
    """Exercise the actual host launchers and the fused coefficient encoder."""
    base = ROOT / "crates/qulomb-core/src"
    original = Path.read_text
    for path, old, new in (
        (
            "simulator/cpu/kernels.rs",
            "let i = matrix.im.map(F::coefficient);",
            "let i = matrix.re.map(F::coefficient);",
        ),
        (
            "simulator/cpu/kernels.rs",
            "fn coefficient(value: f64) -> Self {\n        value\n",
            "fn coefficient(value: f64) -> Self {\n        value as f32 as f64\n",
        ),
        (
            "simulator/runtime/cuda/kernels.rs",
            "im: matrix.im.map(|value| value as f32)",
            "im: matrix.re.map(|value| value as f32)",
        ),
        ("simulator/metal/dispatch.rs", "matrix.im[3] as f32,", "matrix.im[0] as f32,"),
        ("kernels/diagonal.rs", "mask(controls)?,", "mask(&[])?,"),
    ):
        file = base / path
        source = file.read_text()
        before, after = source.rsplit(old, 1)
        changed = before + new + after

        def read(p: Path, changed: str = changed, file: Path = file) -> str:
            return changed if p == file else original(p)

        with patch.object(Path, "read_text", read):
            try:
                controlled()
            except ValueError:
                continue
            raise ValueError(f"accepted changed phase transport in {path}")


def main() -> None:
    """Check the extracted definitions, axiom lists and source mutations."""
    import admission

    source = (ROOT / "python/qulomb_quri/convert.py").read_text()
    rust = (ROOT / admission.GATE).read_text()
    tol, normalize, diagonal = phase_ops(source)
    observations(tol, normalize, diagonal)
    num, den = tol.as_integer_ratio()
    header = f"""import Std
namespace QuriPhase
def sourceTolerance : Rat := {num} / {den}
def sourceQuotient (x m : Rat) := x / m
def sourceStore (narrow : Bool) (cast : Rat → Rat) (x : Rat) :=
  if narrow then {stored(rust, True)} else {stored(rust, False)}
def sourceDiagonal (f : Rat → Rat) (a : Rat) : Prod Rat (Prod Rat (Prod Rat Rat)) :=
  (f a, 0, 0, f a)
end QuriPhase
"""
    proof = (HERE / "Phase.lean").read_text()
    run = subprocess.run(
        ["lean", "--stdin"], input=header + proof + controlled(), text=True, stdout=subprocess.PIPE
    )
    print(run.stdout, end="")
    run.check_returncode()
    for name in (
        "accepted",
        "original",
        "permutation",
        "global_phase",
        "phase_row",
        "controlled_phase",
        "fused_slot",
    ):
        if (
            f"'QuriPhase.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]"
            not in run.stdout.splitlines()
        ):
            raise ValueError(f"missing or unreviewed axioms: {name}")
    reject_changed_planes()
    mutant = header.replace(":= x / m", ":= x * m")
    bad = subprocess.run(
        ["lean", "--stdin"], input=mutant + proof, text=True, stdout=subprocess.PIPE
    )
    if (
        bad.returncode == 0
        or "'QuriPhase.permutation' depends on axioms: [propext, sorryAx" not in bad.stdout
    ):
        raise ValueError(f"unexpected normalization control: {bad.stdout}")
    for old, new in (
        ("controls + others, target, matrix", "controls, target, matrix"),
        ("<= 1e-6", "<= 1e-5"),
        ("z / abs(z)", "z * abs(z)"),
        ("exp(1j * params[0])", "exp(-1j * params[0])"),
        ("[0, scalar]", "[0, 1]"),
    ):
        if source.count(old) != 1:
            raise ValueError(f"ambiguous mutation: {old}")
        try:
            phase_ops(source.replace(old, new))
        except ValueError:
            continue
        raise ValueError(f"accepted mutation: {new}")
    try:
        stored(rust.replace("value as f32", "value as f64"), True)
    except ValueError:
        print("Phase projection rejected eleven source mutations and one Lean mutation")
    else:
        raise ValueError("accepted changed coefficient precision")


if __name__ == "__main__":
    main()
