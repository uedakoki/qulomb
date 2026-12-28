"""Lower selected arithmetic slices of the four captured programs.

Line numbers are safe only for these pinned bytes. Control, loads and the register
roles at slice boundaries are reviewed explicitly, not inferred by a general parser.
"""

import sys
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path

from negative_gpu_density import replace_once

DIGESTS = {
    "kraus.msl": "3f14a6dc5f2b3128b53d47d3ac490a0bb3f29f557bd613691cdad4719b3d1151",
    "diag.msl": "f24208d3b07030a07f0bd0af371b94c8fea944390fdc70871e9a144a137797fc",
    "kraus.ptx": "85cbd1021d9102bdd577622fce19ebd50fa1a36b95ed85f9b03ad68853cb5708",
    "diag.ptx": "9bf8382c175905f23bf010da4b2b939f02e0572205cc7a2213c60da26d560219",
}


def read(path: Path, expected: str) -> str:
    """Authenticate the whole input before using positional slices."""
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise ValueError(f"not the reviewed density source: {path.name}")
    return raw.decode("ascii")


def metal(line: str) -> tuple[str, str, list[str]]:
    """Decode a Metal arithmetic or local assignment."""
    dst, rhs = line.removesuffix(";").split(" = ")
    reg = dst.split()[-1]
    if rhs.startswith("fma("):
        return reg, "fma", rhs[4:-1].split(", ")
    if rhs.startswith("-"):
        return reg, "neg", [rhs[1:]]
    if rhs.startswith("*") or reg.startswith("*"):
        return reg, "move", [rhs]
    left, op, right = rhs.split()
    return reg, {"+": "add", "*": "mul"}[op], [left, right]


def cuda(line: str) -> tuple[str, str, list[str]]:
    """Decode one PTX instruction from the selected slices."""
    opcode, args = line.strip().removesuffix(";").split(maxsplit=1)
    dst, *operands = args.split(", ")
    return (
        dst,
        {
            "neg.f32": "neg",
            "mul.f32": "mul",
            "mul.rn.f32": "rn",
            "fma.rn.f32": "fma",
            "add.f32": "add",
            "mad.lo.s32": "mad",
            "mul.lo.s32": "mul",
            "add.s32": "add",
        }[opcode],
        operands,
    )


def lower(lines: list[str], selected: list[int], slots: dict[str, str], *, fp: bool) -> None:
    """Only authenticated register names enter slot lookups, never the Lean text."""
    for number in selected:
        line = lines[number - 1]
        dst, op, args = cuda(line) if line.startswith("\t") else metal(line)
        values = [slots[a] for a in args]
        if op == "move":
            slots[dst] = values[0]
        elif fp:
            slots[dst] = f"(f.{op} {' '.join(values)})"
        else:
            x, y, *rest = values
            symbol = "+" if op == "add" else "*"
            tail = f" + {rest[0]}" if op == "mad" else ""
            slots[dst] = f"(word ({x} {symbol} {y}{tail}))"


def emit(programs: dict[str, str], kind: str) -> None:
    """Translate a complete inner update and final logical indices."""
    msl = kind == "msl"
    k = programs[f"kraus.{kind}"].splitlines()
    d = programs[f"diag.{kind}"].splitlines()
    # K operands: left, input rho, right, followed by the two accumulators.
    inputs = (
        "v136 v141 v201 v207 v191 v196 *v271 *v272"
        if msl
        else "%r14 %r15 %r175 %r176 %r173 %r174 %r198 %r199"
    ).split()
    values = dict(
        zip(inputs, ["l.1", "l.2", "s.1", "s.2", "r.1", "r.2", "a.1", "a.2"], strict=True)
    )
    lower(k, list(range(198, 214) if msl else range(265, 277)), values, fp=True)
    print(f"""def {kind}Step {{F : Type}} (f : Arithmetic F) (a l s r : Prod F F) : Prod F F :=
  ({values[inputs[-2]]},
   {values[inputs[-1]]})""")
    # Live-ins at target traversal boundaries are packed row/column (p,q)
    # and replaced row/column (x,y). Their control and bit loops are a premise.
    names = (
        "v255 v257 v89 v127 v182 v130 v185 v142 v180"
        if msl
        else "%r2 %r4 %r193 %r189 %r190 %r194 %r200 %r197 %r203"
    ).split()
    addr = dict(zip(names, ["len", "dim", "op", "p", "q", "i", "j", "x", "y"], strict=True))
    selected = (
        [90, 99, 137, 138, 140, 146, 184, 186, 187, 189]
        if msl
        else [128, 129, 141, 157, 158, 159, 243, 249, 253, 254]
    )
    lower(k, selected, addr, fp=False)
    a, b, c = ("v131 v181 v186" if msl else "%r122 %r171 %r172").split()
    print(f"""def {kind}Offsets (len dim op p q i j x y : Nat) : Prod Nat (Prod Nat Nat) :=
  ({addr[a]}, {addr[b]}, {addr[c]})""")
    diag = {"v54": "i", "v28": "len"} if msl else {"%r10": "i", "%r11": "len"}
    lower(d, [47, 48] if msl else [39], diag, fp=False)
    print(f"def {kind}Diag (len i : Nat) := {diag['v15' if msl else '%r12']}")


def generate(programs: dict[str, str]) -> None:
    """Emit generic primitives so the exact interpretation is explicit."""
    print("""import Std
namespace CapturedDensity
structure Arithmetic (F : Type) where
  neg : F → F
  mul : F → F → F
  rn : F → F → F
  fma : F → F → F → F
  add : F → F → F
def word (x : Nat) := x % 2^32""")
    for kind in ("msl", "ptx"):
        emit(programs, kind)
    print("end CapturedDensity")


if __name__ == "__main__":
    directory, out = map(Path, sys.argv[1:])
    files = {name: read(directory / name, digest) for name, digest in DIGESTS.items()}

    with (out / "CapturedDensity.lean").open("x") as f, redirect_stdout(f):
        generate(files)
    # Modify only in memory, *after* authenticating the originals. Each mutant
    # must still lower and typecheck and then fail its own equality in Lean.
    files["kraus.msl"] = replace_once(files["kraus.msl"], "v312 * v196;", "v312 * v191;")
    files["kraus.ptx"] = replace_once(files["kraus.ptx"], "%r184, %r174;", "%r184, %r173;")
    files["diag.msl"] = replace_once(files["diag.msl"], "v14 + v54;", "v14 + v28;")
    files["diag.ptx"] = replace_once(files["diag.ptx"], "%r10, %r11, %r10;", "%r10, %r11, %r11;")
    files["kraus.msl"] = replace_once(files["kraus.msl"], "v142 * v255;", "v142 + v255;")
    files["kraus.ptx"] = replace_once(files["kraus.ptx"], "mul.lo.s32 \t%r16,", "add.s32 \t%r16,")
    with (out / "wrong-capture" / "CapturedDensity.lean").open("x") as f, redirect_stdout(f):
        generate(files)
