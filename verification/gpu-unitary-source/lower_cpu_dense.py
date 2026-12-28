"""Lower the actual two-precision dense CPU dot step from pinned printed LLBC."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract

LOCAL = r"(?:_\d+|matrix_index)"
REF = r"(?:copy|move) (" + LOCAL + ")"
READS = {
    "matrix.re": ("mre", 16),
    "matrix.im": ("mim", 16),
    "in_re": ("re", 4),
    "in_im": ("im", 4),
}


# The planner runs this predicate on the stored matrix before any CPU cast.
SOURCE_SEAMS = {
    (
        "gate.rs",
        "is_strict_diagonal",
    ): "8fd6b85b16cdfc7a6ca5bf8498e7c9fb7ad9ff6b3e141c8a7fd96c4a834f9a38",
    (
        "gate.rs",
        "strict_diagonal_parts",
    ): "67e253e894cff2732faed8757ff94b71f9c490e65b818df6e19cdf432c30b62c",
    (
        "gate.rs",
        "ValidatedUnitary::targets",
    ): "8d7ffbaa02d990ad9424bb270e49c2eebb78ead16b103fdb62b4383205fddc43",
    (
        "gate.rs",
        "single_qubit_matrix_f64",
    ): "928e400253be761203048356f28aea818cdf53d3ff449839199d81d67cf8a0f1",
    (
        "simulator/cpu/kernels.rs",
        "validated_qubit_mask",
    ): "c786c0a49974a2575269421fc0850c818ec1dbc29721d633292d730c0d76a0a2",
    (
        "statevector.rs",
        "qubit_mask",
    ): "aae0cdda4988620e5ebe5b2bd6b01f7257811ab44b32e99e1cf6f8134a2cc034",
}


def column(body: str, precision: str) -> dict[str, str]:
    """Symbolically execute the bounded loop body, retaining operand order."""
    (_, middle) = body.split("col = copy ", 1)
    arithmetic = middle.split("\n", 1)[1].split("storage_dead(matrix_index)", 1)[0]
    values = {"row": "row", "col": "column"}
    pairs: dict[str, str] = {}
    for raw in arithmetic.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(
            r"storage_(?:live|dead)\(\w+\)|fake_read\([\w.]+\)|↳⚡ undefined_behavior", line
        ):
            continue
        name, expr = line.split(" = ", 1)
        if (match := re.fullmatch(r"(?:copy|move) (_\d+|row|col|matrix_index)", expr)) or (
            match := re.fullmatch(r"copy \(\*(_\d+)\)", expr)
        ):
            value = values[match[1]]
        elif match := re.fullmatch(r"&([\w.]+)", expr):
            value = match[1]
        elif match := re.fullmatch(r"copy (_\d+) panic\.\* const (\d+)usize", expr):
            value = f"({values[match[1]]} * {match[2]})"
        elif match := re.fullmatch(r"copy (_\d+) panic\.\+ copy (_\d+)", expr):
            value = f"({values[match[1]]} + {values[match[2]]})"
        elif match := re.fullmatch(
            rf"impl_Index_for_array::index<'_, {precision}, usize, {precision}, (4|16)usize>"
            rf"\[impl_Index_for_slice<{precision}, usize, {precision}>"
            rf"\[impl_SliceIndex_slice_for_usize<{precision}>\]\]\(move (_\d+), copy (_\d+)\)",
            expr,
        ):
            var, size = READS[values[match[2]]]
            if size != int(match[1]):
                raise ValueError("changed array extent in the dense dot")
            value = f"{var} {values[match[3]]}"
        elif match := re.fullmatch(rf"{REF} wrap\.\* {REF}", expr):
            value = f"({values[match[1]]} * {values[match[2]]})"
        elif match := re.fullmatch(rf"{REF} wrap\.([+-]) {REF}", expr):
            right = values[match[3]]
            if match[2] == "-":
                right = f"-{right}"
            value = f"({values[match[1]]}, {right})"
        elif match := re.fullmatch(r"copy (out_re|out_im) wrap\.\+ move (_\d+)", expr):
            if name != match[1] or name in pairs:
                raise ValueError("changed dense accumulation destination")
            pairs[name] = values[match[2]]
            continue
        else:
            raise ValueError(f"unsupported live dense LLBC instruction: {line}")
        values[name] = value
    if list(pairs) != ["out_re", "out_im"]:
        raise ValueError("expected real then imaginary CPU dense accumulators")
    return pairs


def render(llbc: str) -> str:
    """Lower the two audited-precision Charon functions to Lean terms."""
    definitions = ["import Mathlib.Data.Rat.Defs", "namespace NativeCpuDense"]
    for p in ("f32", "f64"):
        (body,) = re.findall(
            r"(?ms)^// Full name: qulomb_core::simulator::cpu::kernels::"
            rf"apply_two_qubit_matrix_{p}\n"
            rf"fn apply_two_qubit_matrix_{p}[^\n]*\n\{{\n(.*?)^\}}$",
            llbc,
        )
        for role, expression in column(body, p).items():
            definitions.append(
                f"def {p}_{role} (mre mim re im : Nat → Rat) (row column : Nat) : "
                f"Prod Rat Rat := {expression}"
            )
    return "\n".join([*definitions, "end NativeCpuDense", ""])


if __name__ == "__main__":
    root = Path(sys.argv[1]) / "crates/qulomb-core/src"
    for (path, name), expected in SOURCE_SEAMS.items():
        source = (root / path).read_text()
        if name.startswith("ValidatedUnitary::"):
            source = source.split("impl ValidatedUnitary {", 1)[1].split(
                "\nfn strict_diagonal_parts", 1
            )[0]
            name = name.split("::", 1)[1]
        if sha256(extract(source, name).encode()).hexdigest() != expected:
            raise ValueError(f"changed dense route or layout binding: {path}:{name}")
    print(render(Path(sys.argv[2]).read_text()), end="")
