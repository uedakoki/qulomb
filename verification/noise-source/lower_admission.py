"""Fail closed on the exact straight-line LLBC admission predicate's operations and branches."""

import re
import sys
from pathlib import Path

HEADER = (
    "fn gram_entry_is_accepted(real: f64, imaginary: f64, diagonal: bool, tolerance: f64) -> bool"
)
BODY = """_6 = copy diagonal
if move _6 {
expected = const 1f64
} else {
expected = const 0f64
}
_8 = copy real
_7 = is_finite(move _8)
if move _7 {
_10 = copy imaginary
_9 = is_finite(move _10)
if move _9 {
_14 = copy real
_15 = copy expected
_13 = move _14 wrap.- move _15
_12 = abs(move _13)
_16 = copy tolerance
_11 = move _12 > move _16
if move _11 {
} else {
_19 = copy imaginary
_18 = abs(move _19)
_20 = copy tolerance
_17 = move _18 > move _20
if move _17 {
} else {
_0 = const true
return
}
}
} else {
}
} else {
}
_0 = const false
return"""
DECLARE = r"let (?:mut )?\w+: (?:f64|bool); // .+"
NON_EVALUATING = (
    r"(?:fake_read|storage_live|storage_dead)\(\w+\)|unwind_terminate\(in_cleanup\)"
    r"|unwind_continue|↳⚡ storage_dead\(tolerance\)"
)


def instructions(llbc: str) -> str:
    """Normalize Charon's local identifiers, but not branches or dataflow."""
    (body,) = re.findall(rf"^{re.escape(HEADER)}\n\{{\n(.*?)^\}}$", llbc, re.M | re.S)
    ids = {}
    lines = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(DECLARE, line) or re.fullmatch(NON_EVALUATING, line):
            continue
        line = line.replace("core::f64::{f64}::is_finite(", "is_finite(")
        line = re.sub(r"\b_[1-9][0-9]*\b", lambda m: str(ids.setdefault(m[0], len(ids) + 1)), line)
        lines.append(line)
    return "\n".join(lines)


Template = HEADER + "\n{\n" + "\n".join("    " + line for line in BODY.splitlines()) + "\n}\n"
if instructions(Path(sys.argv[1]).read_text()) != instructions(Template):
    raise ValueError("unsupported Gram admission semantics in current Charon LLBC")
print("""namespace NativeGram
def accepts {F : Type} (isFinite : F → Bool) (sub : F → F → F)
    (abs : F → F) (gt : F → F → Bool) (zero one real imaginary tolerance : F)
    (diagonal : Bool) : Bool :=
  if isFinite real then
    if isFinite imaginary then
      if gt (abs (sub real (if diagonal then one else zero))) tolerance then false
      else if gt (abs imaginary) tolerance then false else true
    else false
  else false
end NativeGram""")
