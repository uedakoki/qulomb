"""Admit the active GPU wide selector and project its checked word operations."""

import hashlib
import json
import re
import sys
from pathlib import Path

from lower_gpu_shot_handoff import (
    CORE,
    SHOTS,
    WIDE,
    _check_active_routes,
    _function,
    _once,
    lower,
)
from lower_mid_measurement import collapse_comparison, collapse_operand


def _collapse(root: Path) -> tuple[int, str, str]:
    path = CORE / "kernels/measurement.rs"
    source = (root / path).read_text()
    body = _function(root, path, "measurement_collapse_kernel")
    # Do not bind only the read expression: Rust permits a second local
    # "selected" after it. Both consumers must use the one decoded binding.
    if len(re.findall(r"\blet\s+(?:mut\s+)?selected\b", body)) != 1:
        raise ValueError("wide collapse: decoded selection must not be shadowed")
    decode = _once(
        r"let selected = if wide_outcome \{\n"
        r"\s*let low = u64::cast_from\(outcomes\[shot \* 2usize\]\);\n"
        r"\s*let high = u64::cast_from\(outcomes\[shot \* 2usize \+ 1usize\]\);\n"
        r"\s*usize::cast_from\(low \| \(high << (\d+)u64\)\)\n"
        r"\s*\} else \{\n\s*outcomes\[shot\] as usize\n\s*\};",
        body,
    )
    compare = collapse_comparison(body)
    norm = _once(
        r"\blet norm = probabilities\[shot \* \(1usize << target_count\) \+ selected\];", body
    )
    if not decode.end() <= compare.start() < norm.start():
        raise ValueError("wide collapse: expected decoded selection, compare, then same bin read")
    anchor = source.index(body)
    # Keep the active module, body, branch and norm operand fixed, interpreting
    # only the observed shift and comparison expression in Lean.
    first, last = compare.span()
    source = (
        source[: anchor + first]
        + "if projected AUDITED_COLLAPSE_COMPARISON selected {"
        + source[anchor + last :]
    )
    first, last = decode.span(1)
    source = source[: anchor + first] + "AUDITED_COLLAPSE_SHIFT" + source[anchor + last :]
    if hashlib.sha256(source.encode()).hexdigest() != (
        "4565ec26442e1dce6146b0b1e5a48e8b2cd034c5b0e35eb63d5c9315a1342b66"
    ):
        raise ValueError("changed active wide collapse and its decoded operand uses")
    rejects = "true" if (compare["full"] or compare["masked"]) == "!=" else "false"
    return int(decode[1]), rejects, collapse_operand(compare, "word")


def _measurement_builder(root: Path) -> str:
    # Check the complete live export, builders and gate definition. The
    # accepted projection below is limited to the audited ownership moves:
    # Python sequence normalization/forwarding, native Measurement fields,
    # core validation/Vec::push, and its order-preserving snapshot copies.
    pin = root / "verification/gate-roundoff/rotation-entry.sha256"
    expected = {
        "python/qulomb/__init__.py",
        "python/qulomb/circuit.py",
        "crates/qulomb-core/src/circuit.rs",
        "crates/qulomb-python/src/circuit.rs",
        "crates/qulomb-python/src/lib.rs",
        "crates/qulomb-core/src/gate.rs",
        "crates/qulomb-core/src/lib.rs",
    }
    for row in pin.read_text().splitlines():
        digest, path = row.split()
        if path not in expected or hashlib.sha256((root / path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unreviewed measurement builder source: {path}")
        expected.remove(path)
    if expected:
        raise ValueError(f"missing measurement builder source: {sorted(expected)}")
    return """def sourceMeasurementDescriptor (targets cbits : List Nat) :
    Prod (List Nat) (List Nat) := (targets, cbits)
def sourceAppendMeasurement (gates : List (Prod (List Nat) (List Nat)))
    (targets cbits : List Nat) :=
  gates ++ [sourceMeasurementDescriptor targets cbits]
"""


def _emit(root: Path) -> str:
    _check_active_routes(root)
    active = (root / CORE / "kernels/mod.rs").read_bytes()
    if hashlib.sha256(active).hexdigest() != (
        "f19e8cfd4cee23efd2bcc831ce240e4afc0f40af47da7237abf9591f1cfdfc64"
    ):
        raise ValueError("changed active wide selector module")
    path = CORE / "kernels/measurement_wide.rs"
    source = (root / path).read_text()
    borrow = _once(r"borrow = if left (<|<=) right \{ 1u64 \} else \{ 0u64 \};", source)
    first, last = borrow.span(1)
    masked = source[:first] + "AUDITED_BORROW_OPERATOR" + source[last:]
    # Interpret only the source operand. All calling, loop, store, leaf and
    # same-bin selection instructions remain in the existing whole-file pin.
    bit = _once(
        r"if \(\(outcome >> (q|\(target_count - 1usize - q\))\) & 1usize\) != 0usize \{", masked
    )
    start, end = bit.span(1)
    masked = masked[:start] + "q" + masked[end:]
    reverse = "false" if bit[1] == "q" else "true"
    # Admit exactly the surrounding arithmetic and active control flow;
    # the comparison is interpreted by Lean instead of sealed away.
    if hashlib.sha256(masked.encode()).hexdigest() != (
        "06515144e1de125eb1c47a1db7cba0eb3fa43491528c2af334a73dde0711bd6f"
    ):
        raise ValueError("changed wide threshold, tree descent or writer source")
    threshold = _function(root, path, "threshold")
    selector = _function(root, path, "select_write_kernel")
    sizes = {
        "digitBits": _once(r"carry = value >> (\d+)u64;", threshold)[1],
        "dropWords": _once(r"result\[i\] = product\[i \+ (\d+)usize\];", threshold)[1],
        "limbs": _once(r"const LIMBS: usize = (\d+);", source)[1],
        "tileSize": _once(r"const TILE: usize = (\d+);", source)[1],
        "columns": _once(r"while j < (\d+)usize \{", threshold)[1],
        "productLimbs": _once(r"let mut product = Array::<u32>::new\((\d+)usize\)", threshold)[1],
        "wireShift": _once(
            r"outcomes\[shot \* 2usize \+ 1usize\] = u32::cast_from\(wide >> (\d+)u64\);", selector
        )[1],
        "levelShift": _once(
            r"let child_count = outcome_count >> \((\d+)usize \* level\);", selector
        )[1],
    }
    enqueue = _function(root, WIDE, "enqueue")
    launches = [
        [name, re.findall(r"\barg\(self\.(\w+), [\w.]+\)", arguments)]
        for name, arguments in re.findall(
            r"device::(\w+)::launch_unchecked\(([\s\S]+?)^\s*\);", enqueue, re.M
        )
    ]
    if len(launches) != 4:
        raise ValueError("expected the four real WideShot launch sites")
    slots = (
        (
            "probabilities_kernel",
            "arg(self.bins, bins),",
            "rows,",
            "self.row_stride,",
            "self.state_len,",
            "self.target_count,",
            "self.outcomes,",
        ),
        ("leaf_kernel", "arg(self.bins, bins),", "rows,", "self.outcomes,"),
        ("select_write_kernel", "arg(self.bins, bins),", "self.outcomes,"),
    )
    for name, *ordered in slots:
        call = _once(rf"device::{name}::launch_unchecked\(([\s\S]+?)^\s*\);", enqueue)[1]
        lines = [line.strip() for line in call.splitlines()]
        indices = [lines.index(line) for line in ordered if lines.count(line) == 1]
        if len(indices) != len(ordered) or indices != sorted(indices):
            raise ValueError(f"inconsistent wide Born row binding: {name}")

    def descriptor(path: Path, function: str) -> str:
        caller = _function(root, path, function)
        members = _once(r"WideShot\s*\{([^}]+)\}\s*\.enqueue\(", caller)[1]
        fields = (
            "real",
            "imaginary",
            "bins",
            "targets",
            "row_stride",
            "state_len",
            "target_count",
            "outcomes",
        )
        return json.dumps(
            [_once(rf"^\s*{key}(?:: ([^,]+))?,$", members)[1] or key for key in fields]
        )

    definitions = "".join(f"def {name} : Nat := {val}\n" for name, val in sizes.items())
    index = "true" if borrow[1] == "<" else "false"
    collapse_shift, reject_unequal, compared_word = _collapse(root)
    shared = descriptor(SHOTS, "execute_batch")
    return (
        "namespace ActualWideRank\n"
        + definitions
        + _measurement_builder(root)
        + f"def metalBornHost : List String := {shared}\n"
        + f"def cudaBornHost : List String := {shared}\n"
        + f"def reverseOutcomeBits : Bool := {reverse}\n"
        + f"def strictBorrow : Bool := {index}\n"
        + f"def collapseShift : Nat := {collapse_shift}\n"
        + f"def collapseRejectUnequal : Bool := {reject_unequal}\n"
        + f"def collapseComparisonOperand (word : Nat) := {compared_word}\n"
        + "def launchBindings : List (Prod String (List String)) := ["
        + ", ".join(f"({json.dumps(name)}, {json.dumps(args)})" for name, args in launches)
        + "]\nend ActualWideRank\n"
    )


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    (out / "ActualWideRank.lean").write_text(_emit(root))
    (out / "ActualGpuShotHandoff.lean").write_text(lower(root))
