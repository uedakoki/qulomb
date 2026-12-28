"""Interpret selected expressions only from the four authenticated U32 MSL files.

The variable ids are scoped to the reviewed receipts. The runner verifies
whole sources, including outer control flow and all ids, before lowering.
"""

import re
import sys
from pathlib import Path


def _operands(shader: str, pattern: str) -> tuple[str, ...]:
    matches = list(re.finditer(pattern, shader))
    if len(matches) != 1:
        raise ValueError(f"ambiguous or missing MSL pattern {pattern}")
    return matches[0].groups()


def _race(shader: str) -> str:
    # Metadata u32[0], flattened invocation id, active state cursor.
    names = {"v204": "seed", "v52": "shot", "v53": "basis"}
    (body,) = _operands(shader, r"v53 = uint32_t\(v34\);([^{}]+)uint32_t const v126 =")
    lines = ["def generatedRaw (seed shot basis : BitVec 32) : BitVec 32 :="]
    ops = {"^": "^^^", ">>": ">>>", "*": "*"}
    for stmt in map(str.strip, body.split(";")):
        if stmt in {"", "uint32_t v216_store", "thread uint32_t * v216 = &v216_store"}:
            continue
        if store := re.fullmatch(r"\*v216 = (v\d+)", stmt):
            names["*v216"] = names[store[1]]
            continue
        decl = re.fullmatch(r"uint32_t const (v\d+) = (.+)", stmt)
        if not decl or decl[1] in names:
            raise ValueError(stmt)
        name, rhs = decl.groups()
        if rhs == "*v216":
            term = names[rhs]
        elif rhs.isdecimal():
            term = rhs
        else:
            a, op, b = rhs.split()
            right = names[b] + (".toNat" if op == ">>" else "")
            term = f"{names[a]} {ops[op]} {right}"
        lines.append(f"  let {name} : BitVec 32 := {term}")
        names[name] = name
    lines.append("  " + names["v125"])
    zero, replacement = _operands(
        shader,
        r"v126 = (\d+);\s*bool const v127 = v125 == v126;"
        r"\s*if\(v127\) \{\s*uint32_t const v128 = (\d+);\s*\*v216 = v128;",
    )
    (skip,) = _operands(shader, r"v17 = v244 (>=|>) v203;")
    (prefer,) = _operands(shader, r"v188 = v180 (<|<=) v187;\s*\*v221 = v188;")
    (increment,) = _operands(
        shader,
        r"v198 = (\d+);\s*uint32_t const v199 = "
        r"atomic_fetch_add_explicit\(v197, v198, memory_order_relaxed\);",
    )
    return (
        "\n".join(lines)
        + f"""

def generatedCode (seed shot basis : BitVec 32) : BitVec 32 :=
  let r := generatedRaw seed shot basis
  if r = {zero} then {replacement} else r

def generatedShot (i shots : Nat) := !decide (i {skip} shots)
def generatedPrefer (candidate best : Nat) := decide (candidate {prefer} best)
def generatedIncrement (n : Nat) := n + {increment}
"""
    )


def _compact(shader: str) -> str:
    (skip,) = _operands(shader, r"v17 = v127 (!=|==) v3;")
    (keep,) = _operands(shader, r"v39 = v37 (!=|==) v20;")
    (full,) = _operands(shader, r"v41 = v40 (>=|>) v96;")
    (stride,) = _operands(shader, r"v44 = (\d+);\s*uint32_t const v45 = v40 \* v44;")
    (second,) = _operands(shader, r"v52 = (\d+);\s*uint32_t const v53 = v45 \+ v52;")
    (index,) = _operands(shader, r"\*v51 = (v47|v37);")
    (count,) = _operands(shader, r"\*v57 = (v47|v37);")
    row = {"v47": "row.1", "v37": "row.2"}
    pred = "≠" if keep == "!=" else "="
    return f"""
def generatedCompact (i : Nat) := !decide (i {"≠" if skip == "!=" else "="} 0)
def generatedKeep (count : Nat) := decide (count {pred} 0)
def generatedFull (used capacity : Nat) := decide (used {full} capacity)
def generatedPack (row : Prod Nat Nat) := ({row[index]}, {row[count]})
def generatedOffset (used : Nat) := (used * {stride}, used * {stride} + {second})
"""


def _ideal(shader: str) -> str:
    # Leaf interpretation only: replace fma with exact rational mul-add.
    (skip,) = _operands(shader, r"v16 = v71 (>=|>) v44;")
    a, b, c, d, e, f = _operands(
        shader,
        r"v32 = (v\d+) \* (v\d+);\s*float const v149 = fma\((v\d+), (v\d+), v32\);"
        r"\s*float const v34 = (v\d+) \* (v\d+);\s*device float \* const v39 = &v9\[v71\];"
        r"\s*\*v39 = v34;",
    )
    env = {"v24": "re", "v30": "im", "v43": "shots"}
    env["v149"] = f"({env[c]} * {env[d]} + {env[a]} * {env[b]})"
    return f"""
def generatedWeight (i width : Nat) := !decide (i {skip} width)
def generatedIdeal (re im shots : Rat) : Rat := {env[e]} * {env[f]}
"""


def _lower(source: Path) -> str:
    def read(name: str, y: int, var: str) -> str:
        path = source / f"{name}_kernel-32x{y}x1-u32"
        text = path.with_suffix(".msl").read_text()
        metadata = path.with_suffix(".metadata.txt").read_text()
        if (
            f"x: 32,\n        y: {y},\n        z: 1," not in metadata
            or "address_type: U32," not in metadata
        ):
            raise ValueError("group shape or index width changed")
        if f"uint32_t const {var} = {32 * y};" not in text:
            raise ValueError("MSL flattened lane stride differs from KernelId")
        return text

    small = _race(read("sample_counts", 1, "v270"))
    large = _race(read("sample_counts", 8, "v270"))
    if small != large:
        raise ValueError("different U32 clock actions")
    compact = _compact(read("compact_sample_counts", 1, "v129"))
    ideal = _ideal(read("ideal_counts", 1, "v145"))
    return small + compact + ideal


if __name__ == "__main__":
    print(_lower(Path(sys.argv[1])))
