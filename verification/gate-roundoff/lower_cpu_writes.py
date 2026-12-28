"""Project successful CPU closure borrows and two-plane writes from pinned Charon LLBC."""

import re
import sys
from pathlib import Path

from check_cpu_slices import check_views
from lower_scalar_cpu import _barrier_stages, _dispatch

PARTS = "qulomb_core::statevector::{StateVector}::parts_mut"
KERNEL = "qulomb_core::simulator::cpu::kernels::"


def functions(text: str) -> dict[str, str]:
    """Keep normal edges, including the local operands, in each reached function."""
    result = {}
    for part in text.split("// Full name: "):
        name, _, body = part.partition("\n")
        if name == PARTS or (
            name.startswith(KERNEL) and (name.endswith("::call_mut") or body.startswith("fn "))
        ):
            lines = [
                line.strip()
                for line in body.splitlines()
                if not re.match(r"\s*(?:let |storage_|↳|unwind_|fake_read|//|$)", line)
            ]
            result[name.removeprefix(KERNEL)] = "\n".join(lines)
    return result


def captures(fs: dict[str, str], width: int, planned: bool) -> tuple[str, str]:
    """Follow the two parts_mut fields through try_gates into apply_gate."""
    run = f"run_f{width}"
    suffix = "closure" if planned else "closure#1"
    ctor = f"{run}::{{{suffix}}}"
    body = fs[run]
    parts = re.search(
        r"(_\d+) = &two-phase-mut \(\*state\)\n(_\d+) = parts_mut<'\d+>\(move \1\)", body
    )
    if not parts:
        raise ValueError("missing parts_mut")
    for field in ("re", "im"):
        if (
            f"{field} = move ({parts[2]} as variant StateVectorPartsMut::F{width}).{field}"
            not in body
        ):
            raise ValueError("wrong state field")
    if planned:
        (sequence,) = re.findall(
            r"operations = copy \(lowered_operations as variant Option::Some\)._0\n"
            r"(_\d+) = &\(\*operations\) with_metadata\(read operations.metadata\)",
            body,
        )
    else:
        ((_, _, sequence),) = re.findall(
            r"(_\d+) = &\(\*circuit\)\n"
            r"(_\d+) = qulomb_core::circuit::{Circuit}::gates<'\d+>\(move \1\)\n"
            r"(_\d+) = &\(\*\2\) with_metadata\(read \2.metadata\)",
            body,
        )
    (env,) = re.findall(
        r"(_\d+) = &uniq \(\*(re|im)\) with_metadata\(read \2.metadata\)\n"
        r"(_\d+) = &uniq \(\*(re|im)\) with_metadata\(read \4.metadata\)\n"
        r"(_\d+) = " + re.escape(KERNEL + ctor) + r" \{ _0: move \1, _1: move \3 \}\n"
        r"(_\d+) = &mut \5\n(_\d+) = &two-phase-mut \(\*\6\)\n"
        rf"_0 = try_gates<[^\n]+\(move {sequence}, move \7\)",
        body,
    )
    (call,) = [v for k, v in fs.items() if ctor + "<" in k and k.endswith("::call_mut")]
    if planned:
        if "operation = noretag move tupled_args.0" not in call:
            raise ValueError("missing callback operation")
        call = call.split("LoweredOperation::GenericBarrier => {\n")[1]
        if "barrier = &((*operation) as variant LoweredOperation::GenericBarrier)._0" not in call:
            raise ValueError("wrong barrier payload")
        gate = (
            r"(_\d+) = &\(\*barrier\)\n(_\d+) = gate<'\d+>\(move \5\)\n"
            r"(_\d+) = &\(\*\6\)\n"
        )
        operand = r"\7"
    else:
        if "gate = noretag move tupled_args.0" not in call:
            raise ValueError("wrong direct argument")
        gate = r"(_\d+) = &\(\*gate\)\n"
        operand = r"\5"
    (args,) = re.findall(
        r"(_\d+) = &two-phase-mut \(\*\(\*_1\)\.(_[01])\)"
        r" with_metadata\(read \(\*_1\)\.\2.metadata\)\n"
        r"(_\d+) = &two-phase-mut \(\*\(\*_1\)\.(_[01])\)"
        r" with_metadata\(read \(\*_1\)\.\4.metadata\)\n"
        + gate
        + rf"_\d+ = apply_gate_f{width}<[^>]+>\(move \1, move \3, move "
        + operand
        + r"\)",
        call,
    )
    fields = {"_0": env[1], "_1": env[3]}
    return fields[args[1]], fields[args[3]]


def writes(fs: dict[str, str], width: int, name: str) -> list[tuple[str, str]]:
    """Decode each read/write destination or both slice.swap operands."""
    fn = f"apply_{name}_f{width}"
    body = fs[fn]
    dispatch = (
        fs[f"apply_gate_f{width}"].split("Gate::" + name.capitalize() + " => {")[1].split("},")[0]
    )
    if not re.search(
        r"(_\d+) = &two-phase-mut \(\*re\) with_metadata\(read re.metadata\)\n"
        r"(_\d+) = &two-phase-mut \(\*im\) with_metadata\(read im.metadata\)\n"
        r"(?:_\d+ = copy \(\*\w+\)\n)+" + rf"_\d+ = {fn}<[^>]+>\(move \1, move \2,",
        dispatch,
    ):
        raise ValueError(fn)
    if name == "cz":
        stores = re.findall(
            r"(_\d+) = copy index\n"
            r"(_\d+) = &\(\*(re|im)\) with_metadata\(read \3.metadata\)\n"
            rf"(_\d+) = impl_SliceIndex_slice_for_usize::index<'_, f{width}>\(copy \1, move \2\)\n"
            rf"(_\d+) = copy \(\*\4\) wrap\.\* const -1f{width}\n"
            r"(_\d+) = &mut \(\*(re|im)\) with_metadata\(read \7.metadata\)\n"
            rf"(_\d+) = impl_SliceIndex_slice_for_usize::index_mut<'_, f{width}>"
            r"\(copy \1, move \6\)\n"
            r"\(\*\8\) = noretag move \5",
            body,
        )
        return [(row[2], row[6]) for row in stores]
    peer = "swapped" if name == "swap" else "flipped"
    swaps = re.findall(
        r"(_\d+) = &two-phase-mut \(\*(re|im)\) with_metadata\(read \2.metadata\)\n"
        rf"(_\d+) = copy index\n(_\d+) = copy {peer}\n"
        rf"_\d+ = swap<'\d+, f{width}>\(move \1, move \3, move \4\)",
        body,
    )
    return [(row[1], row[1]) for row in swaps]


def main(root: Path, raw: Path) -> None:
    """Reuse the existing checked guards, peer expressions and dispatch inventory."""
    src = (root / "crates/qulomb-core/src/simulator/cpu/kernels.rs").read_text()
    check_views((root / "crates/qulomb-core/src/statevector.rs").read_text(), src)
    _barrier_stages(src)
    fs = functions(raw.read_text())
    print("import CpuPlannedOutcome\nnamespace CpuWrites")
    print("inductive Kind where | cnot | swap | toffoli | cz")
    print("def route : CpuRaw.Precision → Bool → Kind → List (Prod Bool Bool)")
    for width in (32, 64):
        _dispatch(src, width)
        for planned in (False, True):
            pins = dict(zip(("re", "im"), captures(fs, width, planned), strict=True))
            for kind in ("cnot", "swap", "toffoli", "cz"):
                stores = writes(fs, width, kind)
                if len(stores) != 2:
                    raise ValueError((width, kind, stores))
                lanes = [(pins[r] == "im", pins[w] == "im") for r, w in stores]
                print(
                    f"  | .f{width}, {planned}, .{kind} => {lanes}".replace("True", "true").replace(
                        "False", "false"
                    )
                )
    print("end CpuWrites")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
