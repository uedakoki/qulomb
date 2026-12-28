"""Lower the CPU host's four complex cells before invoking rounded arithmetic."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract

HERE = Path(__file__).resolve().parent
ASSEMBLY = "crates/qulomb-core/src/simulator/fusion/assembly.rs"


def project(source: str) -> str:
    """Emit the indices and arithmetic stages of the reviewed Rust loop."""
    # Match the whole small loop, not just an operator count or a familiar substring.
    code = re.sub(r"\s+", "", extract(source, "multiply_single_qubit_matrices"))
    index = r"(row|col|mid)\*(\d+)\+(row|col|mid)"
    left = r"lhs\.(re|im)\[lhs_index\]"
    right = r"rhs\.(re|im)\[rhs_index\]"
    term = rf"{left}\*{right}([+-]){left}\*{right}"
    m = re.fullmatch(
        r"fnmultiply_single_qubit_matrices\(lhs:SingleQubitMatrix,"
        r"rhs:SingleQubitMatrix,\)->SingleQubitMatrix\{"
        r"letmutre=\[0\.0;4\];letmutim=\[0\.0;4\];"
        rf"forrowin0\.\.2\{{forcolin0\.\.2\{{letout={index};"
        rf"formidin0\.\.2\{{letlhs_index={index};letrhs_index={index};"
        rf"re\[out\]\+={term};im\[out\]\+={term};"
        r"\}\}\}SingleQubitMatrix\{re,im\}\}",
        code,
    )
    if m is None:
        raise ValueError("unsupported complete CPU f32 assembly loop")
    out, lhs, rhs, formulas = m.groups()[:3], m.groups()[3:6], m.groups()[6:9], m.groups()[9:]
    if "mid" in (out[0], out[2]):
        raise ValueError("output index depends on the eliminated dimension")
    rows = ["namespace NativeFusionAssembly"]

    def expr(parts: tuple[str, ...]) -> str:
        a, n, b = parts
        return f"{a} * {n} + {b}"

    def index_args(parts: tuple[str, ...]) -> str:
        return " ".join(arg if arg in parts else "_" + arg for arg in ("row", "col", "mid"))

    rows.extend(
        (
            f"def outputIndex (row col : Nat) : Nat := {expr(out)}",
            f"def lhsIndex ({index_args(lhs)} : Nat) : Nat := {expr(lhs)}",
            f"def rhsIndex ({index_args(rhs)} : Nat) : Nat := {expr(rhs)}",
            "def entryStep (r : Rat → Option Rat) (lhsRe lhsIm rhsRe rhsIm : Nat → Rat)",
            "    (row col mid : Nat) (imaginary : Bool) (acc : Rat) : Option Rat := do",
            "  let l := lhsIndex row col mid",
            "  let h := rhsIndex row col mid",
        )
    )
    for imaginary, (l0, r0, op, l1, r1) in enumerate((formulas[:5], formulas[5:])):
        rows.append(f"  {'else' if imaginary else 'if !imaginary then'}")
        rows.append(f"    let a ← r (lhs{l0.title()} l * rhs{r0.title()} h)")
        rows.append(f"    let b ← r (lhs{l1.title()} l * rhs{r1.title()} h)")
        rows.append(f"    let t ← r (a {op} b)")
        rows.append("    r (acc + t)")
    rows.extend(
        (
            "def entry (r : Rat → Option Rat) (lhsRe lhsIm rhsRe rhsIm : Nat → Rat)",
            "    (row col : Nat) (imaginary : Bool) : Option Rat := do",
            "  let s ← entryStep r lhsRe lhsIm rhsRe rhsIm row col 0 imaginary 0",
            "  entryStep r lhsRe lhsIm rhsRe rhsIm row col 1 imaginary s",
            "end NativeFusionAssembly",
        )
    )
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for line in (HERE / "fusion-assembly-source.sha256").read_text().splitlines():
        expected, file = line.split()
        if sha256((root / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"changed CPU fusion source custody: {file}")
    print("import Mathlib.Data.Rat.Defs")
    print(project((root / ASSEMBLY).read_text()), end="")
