"""Read the two straight-line complex-product leaves in pinned Charon LLBC."""

import re
import sys
from pathlib import Path


def _lower(llbc: str, precision: str) -> tuple[str, str]:
    # Same pinned textual LLBC boundary as lower_compensated.py; no Rust
    # source matching, function calls, casts, or unknown instructions.
    group = f"({precision}, {precision})"
    name = f"complex_mul_{precision}"
    head = (
        f"// Full name: qulomb_core::simulator::cpu::kernels::{name}\n"
        f"fn {name}(lhs: {group}, rhs: {group}) -> {group}\n{{\n"
    )
    (body,) = re.findall(rf"^{re.escape(head)}(.*?)^\}}$", llbc, re.M | re.S)
    bindings = {"lhs.0": "a.1", "lhs.1": "a.2", "rhs.0": "b.1", "rhs.1": "b.2"}
    terminals = {"lhs", "rhs"}
    local = r"_[1-9]\d*"
    declaration = rf"let (?:mut )?\w+: (?:{re.escape(group)}|{precision}); // .+"
    lines = body.strip().splitlines()
    pair = None
    for raw in lines:
        line = raw.strip()
        if not line or re.fullmatch(declaration, line):
            continue
        if m := re.fullmatch(r"storage_(live|dead)\((\w+)\)", line):
            if m[1] == "dead" and m[2] != "_0":
                bindings.pop(m[2], None)
                if m[2] in terminals:
                    del bindings[f"{m[2]}.0"], bindings[f"{m[2]}.1"]
            continue
        if m := re.fullmatch(rf"({local}) = copy ((?:lhs|rhs)\.[01])", line):
            bindings[m[1]] = bindings[m[2]]
        elif m := re.fullmatch(rf"({local}) = move ({local}) wrap\.([+*-]) move ({local})", line):
            op = {"+": "add", "-": "sub", "*": "mul"}[m[3]]
            bindings[m[1]] = f"({op} {bindings[m[2]]} {bindings[m[4]]})"
        elif m := re.fullmatch(rf"_0 = \(move ({local}), move ({local})\)", line):
            if pair is not None:
                raise ValueError(f"reassigned {name} result")
            pair = bindings[m[1]], bindings[m[2]]
        elif line == "return" and raw == lines[-1] and pair is not None:
            return pair
        else:
            raise ValueError(f"unsupported {name} instruction: {line}")
    raise ValueError(f"missing return: {name}")


llbc = Path(sys.argv[1]).read_text(encoding="utf-8")
products = {precision: _lower(llbc, precision) for precision in ("f32", "f64")}
print("namespace NoiseProduct")
for precision, (real, imag) in products.items():
    print(f"def {precision} {{R : Type}} (add sub mul : R → R → R) (a b : Prod R R) : Prod R R :=")
    print(f"  ({real}, {imag})")
print("end NoiseProduct")
