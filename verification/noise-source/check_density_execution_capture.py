"""Identify compiler-emitted density cells and lower their floating-point dataflow."""

import re
import sys
from pathlib import Path

from lower_density_capture import lower
from lower_density_observable import _bind, _digest, _msl_identity
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
NAMES = ("basis", "outer", "conjugate")
FILES = [
    f"density-{name}-U{width}.{ext}"
    for name in NAMES
    for width in (32, 64)
    for ext in ("msl", "ptx")
]
ARITHMETIC = """
structure Arithmetic where
  neg : Rat → Rat
  mul : Rat → Rat → Rat
  rn : Rat → Rat → Rat
  fma : Rat → Rat → Rat → Rat

def exact : Arithmetic := ⟨(-·), (·*·), (·*·), fun a b c => a*b+c⟩
"""


def _identity(name: str, program: str) -> str:
    return _digest(_msl_identity(program) if name.endswith(".msl") else program)


def _values(name: str, program: str) -> list[str]:
    outer, msl, wide = "outer" in name, name.endswith(".msl"), "U64" in name
    if msl:
        registers = ("v29", "v34", "v39", "v44") if outer else ("v14",)
        outputs = ("v51", "v58") if outer else ("v13",)
        stores = re.findall(r"^\*(v\d+) = (v\d+);$", program, re.MULTILINE)
        expressions = (
            r"float const v(?:46|93|53|94|95) = .*;" if outer else r"float const v15 = .*;"
        )
    else:
        registers = (
            (("%r10", "%r11", "%r12", "%r13") if wide else ("%r17", "%r18", "%r19", "%r20"))
            if outer
            else (("%r7",) if wide else ("%r12",))
        )
        outputs = (("%rd28", "%rd29") if wide else ("%rd12", "%rd13")) if outer else ("%rd1",)
        stores = re.findall(r"st.global.b32\s+\[(%rd\d+)\], (%r\d+);", program)
        expressions = r"(neg|mul(?:\.rn)?|fma\.rn)\.f32\s+.*;"
    if tuple(address for address, _ in stores) != outputs:
        raise ValueError(f"unexpected live store layout: {name}")
    values = dict(zip(registers, ("a", "b", "c", "d") if outer else ("a",), strict=True))
    lines = program.splitlines()
    steps = [i for i, line in enumerate(lines, 1) if re.fullmatch(expressions, line.strip())]
    lower(lines, steps, values, fp=True)
    return [values[stored] for _, stored in stores]


def _model(name: str, program: str) -> str:
    ident = name.replace("density-", "").replace("-", "_").replace(".", "_")
    value = _values(name, program)
    expr = f"({', '.join(value)})"
    if "outer" in name:
        return f"""
def {ident} ({_bind("f", expr)} : Arithmetic) ({_bind("a b c d", expr)} : Rat) := {expr}
theorem {ident}_exact (a b c d : Rat) :
    {ident} exact a b c d = cmul (a,b) (cstar (c,d)) := by
  unfold {ident} exact cmul cstar
  simp only [Prod.mk.injEq]
  constructor <;> ring
"""
    return f"""
def {ident} ({_bind("f", expr)} : Arithmetic) ({_bind("a", expr)} : Rat) := {expr}
theorem {ident}_exact (a : Rat) :
    {ident} exact a = (cstar (0,a)).2 := by
  rfl
"""


def _check(directory: Path, out: Path) -> None:
    sources = {name: directory.joinpath(name).read_bytes().decode("ascii") for name in FILES}
    expected = dict(
        line.split()
        for line in HERE.joinpath("density_execution_emitted.sha256").read_text().splitlines()
    )
    if expected.keys() != sources.keys():
        raise ValueError("unexpected compiler leaf inventory")
    for name, program in sources.items():
        if _identity(name, program) != expected[name]:
            raise ValueError(f"unreviewed density initialization/conjugation capture: {name}")
    prefix = "import GpuDensityExecution\nopen GpuDensityExecution\n" + ARITHMETIC
    positive = "".join(_model(name, src) for name, src in sources.items() if "basis" not in name)
    out.joinpath("DensityExecutionCapture.lean").write_text(prefix + positive)

    # Mutate actual expression/store operands after checking custody so the
    # algebraic check, not an expected SHA difference, rejects these cases.
    mutants = (
        ("density-outer-U32.msl", "fma(v34, v39, v94);", "fma(v34, v39, v53);"),
        ("density-outer-U64.ptx", "[%rd29], %r18;", "[%rd29], %r15;"),
        ("density-conjugate-U64.msl", "*v13 = v15;", "*v13 = v14;"),
    )
    negative = "".join(
        _model(name, replace_once(sources[name], old, new)) for name, old, new in mutants
    )
    out.joinpath("WrongDensityExecutionCapture.lean").write_text(prefix + negative)
    # This variant changes a bound rather than arithmetic. Identity retains it.
    for name, old, new in (
        ("density-basis-U64.msl", "v76 >= v13;", "v76 > v13;"),
        ("density-outer-U32.ptx", "%rd1, %rd5;", "%rd2, %rd5;"),
    ):
        if _identity(name, replace_once(sources[name], old, new)) == expected[name]:
            raise ValueError(f"capture guard missed changed addressing: {name}")
    print(
        "12 captured leaves checked; 2 guard/address mutants rejected; 3 live value mutants lowered"
    )


if __name__ == "__main__":
    _check(Path(sys.argv[1]), Path(sys.argv[2]))
