"""Bind actual compiler output and lower the terminal tree arithmetic before rounding."""

import sys
from pathlib import Path

from lower_density_observable import _bind, _digest, _msl_expression, _msl_identity, _ptx_expression
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
FILES = [
    f"trajectory-{role}-U{width}.{ext}"
    for role in ("leaves", "level", "pick")
    for width in (32, 64)
    for ext in ("msl", "ptx")
]


def _identity(name: str, program: str) -> str:
    return _digest(_msl_identity(program) if name.endswith(".msl") else program)


def _values(name: str, program: str) -> str:
    leaves, wide = "-leaves-" in name, "U64" in name
    if name.endswith(".msl"):
        if leaves:
            return _msl_expression(
                program,
                r"float const v(?:29|69) = .*;",
                r"^\*v35 = (v\d+);$",
                {"v22": "a", "v27": "b"},
            )
        return _msl_expression(
            program,
            r"float const v28 = .*;",
            r"^\*v32 = (v\d+);$",
            {"v18": "a", "v27": "b"},
        )
    if leaves:
        lhs, rhs = ("%r7", "%r8") if wide else ("%r12", "%r13")
        return _ptx_expression(program, r"(mul(?:\.rn)?|fma\.rn)\.f32\s+.*;", {lhs: "a", rhs: "b"})
    lhs, rhs = ("%r7", "%r8") if wide else ("%r15", "%r16")
    return _ptx_expression(program, r"add\.f32\s+.*;", {lhs: "a", rhs: "b"})


def _arithmetic(name: str, program: str) -> str:
    expr = _values(name, program)
    label = name.removeprefix("trajectory-").replace("-", "_").replace(".", "_")
    expected = "a*a+b*b" if "-leaves-" in name else "a+b"
    return f"""
def {label} (f : Arithmetic) ({_bind("a b", expr)} : Rat) := {expr}
theorem {label}_exact (a b : Rat) : {label} exact a b = {expected} := by
  rfl
"""


def _check(inputs: Path, output: Path) -> None:
    programs = {name: inputs.joinpath(name).read_bytes().decode("ascii") for name in FILES}
    expected = dict(
        line.split()
        for line in HERE.joinpath("trajectory_terminal_emitted.sha256").read_text().splitlines()
    )
    if expected.keys() != programs.keys():
        raise ValueError("trajectory compiler capture inventory changed")
    for name, program in programs.items():
        if _identity(name, program) != expected[name]:
            raise ValueError(f"unreviewed trajectory emission: {name}")

    prefix = """import TrajectoryTerminal
structure Arithmetic where
  mul : Rat → Rat → Rat
  rn : Rat → Rat → Rat
  fma : Rat → Rat → Rat → Rat
  add : Rat → Rat → Rat
def exact : Arithmetic := ⟨(·*·), (·*·), (fun a b c => a*b+c), (·+·)⟩
"""
    models = "".join(_arithmetic(n, src) for n, src in programs.items() if "-pick-" not in n)
    output.joinpath("TrajectoryTerminalCapture.lean").write_text(prefix + models)
    mutations = (
        ("trajectory-leaves-U64.msl", "v69 = fma(v22, v22, v29);", "v69 = fma(v22, v22, v22);"),
        ("trajectory-level-U32.ptx", "%r17, %r15, %r16;", "%r17, %r15, %r15;"),
    )
    models = "".join(
        _arithmetic(name, replace_once(programs[name], old, new)) for name, old, new in mutations
    )
    output.joinpath("WrongTrajectoryTerminalCapture.lean").write_text(prefix + models)
    for name, old, new in (
        ("trajectory-pick-U32.msl", "v72 = v71 < v57;", "v72 = v71 <= v57;"),
        ("trajectory-pick-U64.ptx", "%r14, %r15, %r3;", "%r14, %r15, %r13;"),
    ):
        if _identity(name, replace_once(programs[name], old, new)) == expected[name]:
            raise ValueError(f"actual pick change escaped emitted identity: {name}")
    print(
        "PASS 12 actual emissions, 2 selector custody mutants rejected; "
        "lowered 2 arithmetic mutants"
    )


if __name__ == "__main__":
    _check(Path(sys.argv[1]), Path(sys.argv[2]))
