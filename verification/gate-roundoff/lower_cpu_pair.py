"""Recover the four scalar return lanes of the two pinned pair closures."""

import re
import sys
from pathlib import Path

from lower_cpu_writes import KERNEL, captures, functions
from lower_scalar_cpu import _pair


def rows(text: str, bits: int) -> list[int]:
    """Follow the SSA definitions, including the old pair and both captured planes."""
    name = KERNEL + f"apply_single_qubit_f{bits}::{{impl Fn<"
    (body,) = [b for b in text.split("// Full name: ") if b.startswith(name) and "low_re =" in b]
    values = {}
    for line in body.splitlines():
        lhs, sep, rhs = line.strip().partition(" = ")
        if not sep or not re.fullmatch(r"\w+", lhs):
            continue
        if rhs == "noretag move tupled_args.0":
            value = "input"
        elif m := re.fullmatch(r"&\(\*\(\*_1\)\._([01])\)", rhs):
            value = ("re", "im")[int(m[1])]
        elif m := re.fullmatch(r"const (\d)usize", rhs):
            value = m[1]
        elif m := re.fullmatch(r"&(_\d+)", rhs):
            value = values[m[1]]
        elif m := re.fullmatch(
            r"impl_Index_for_array::index<.+\(move (_\d+), (?:copy (_\d+)|const (\d)usize)\)", rhs
        ):
            value = values[m[1]] + (values[m[2]] if m[2] else m[3])
        elif m := re.fullmatch(r"copy \(\*(_\d+)\)(?:\.([01]))?", rhs):
            value = values[m[1]] + (m[2] or "")
        elif m := re.fullmatch(r"copy (\w+)", rhs):
            value = values[m[1]]
        elif m := re.fullmatch(r"move (_\d+) wrap\.([*+-]) move (_\d+)", rhs):
            value = (m[2], values[m[1]], values[m[3]])
        elif m := re.fullmatch(r"\(move (_\d+), move (_\d+)\)", rhs):
            value = (values[m[1]], values[m[2]])
        elif m := re.fullmatch(r"\[move (_\d+), move (_\d+)\]", rhs):
            value = values[m[1]] + values[m[2]]
        else:
            raise ValueError(line)
        values[lhs] = value
    expected = []
    for i in range(4):
        terms = [
            ("*", plane + str(i // 2 * 2 + j // 2), f"input{j // 2}{(j + i) % 2}")
            for j, plane in enumerate(("re", "im", "re", "im"))
        ]
        sign = "+" if i % 2 else "-"
        expected.append((sign, ("+", (sign, *terms[:2]), terms[2]), terms[3]))
    return [expected.index(expr) for expr in values["_0"]]


def check_paths(fs: dict[str, str], bits: int) -> None:
    """Bind the accessor result, stride, matrix capture and planned call arguments."""
    for planned in (False, True):
        if captures(fs, bits, planned) != ("re", "im"):
            raise ValueError("wrong closure environment")
    name = f"apply_single_qubit_f{bits}"
    getter = "single_qubit_matrix" + ("_f64" if bits == 64 else "")
    direct = fs[f"apply_gate_f{bits}"]
    kernel = fs[name]
    (call,) = [v for k, v in fs.items() if k.startswith(f"run_f{bits}::") and "DiagonalRun =>" in v]
    checks = [
        (
            call,
            "run = &((*operation) as variant LoweredOperation::DiagonalRun)._0",
            "_6 = &two-phase-mut (*(*_1)._0)",
            "_7 = &two-phase-mut (*(*_1)._1)",
            "_10 = &(*run)\n_9 = qulomb_core::simulator::fusion::planner::{DiagonalRun}::gates<",
            "(move _10)\n_8 = &(*_9) with_metadata(read _9.metadata)",
            f"_4 = apply_diagonal_run_f{bits}<",
            "(move _6, move _7, move _8)",
        ),
        (
            fs[f"apply_diagonal_run_f{bits}"],
            f"_25 = copy index\n_23 = diagonal_factor_f{bits}<",
            f"(move _24, move _25)\n_21 = complex_mul_f{bits}(move _22, move _23)",
            "old_re = copy (*_45)",
            "old_im = copy (*_47)",
            "_36 = copy index\n_48 = &mut (*re)",
            "(copy _36, move _48)",
            "(*_49) = move _30 wrap.- move _33",
            "_43 = copy index\n_50 = &mut (*im)",
            "(copy _43, move _50)",
            "(*_51) = move _37 wrap.+ move _40",
        ),
        (
            direct,
            "_5 = &(*gate)",
            f"_4 = {getter}<'",
            "(move _5)\nmatch _4 {\nOption::Some => {",
            "target_6 = copy (_4 as variant Option::Some)._0.0\n"
            "matrix_7 = copy (_4 as variant Option::Some)._0.1",
            "_9 = &two-phase-mut (*re)",
            "_10 = &two-phase-mut (*im)",
            f"_11 = copy target_6\n_12 = copy matrix_7\n_8 = {name}<",
            "(move _9, move _10, move _11, move _12)\n"
            "_13 = ()\n_0 = Result::Ok { _0: move _13 }\nreturn",
        ),
        (
            kernel,
            "_6 = copy target\nstride = validated_qubit_mask(move _6)",
            "_8 = &two-phase-mut (*re)",
            "_9 = &two-phase-mut (*im)",
            "_10 = copy stride\n_12 = &matrix.re\n_13 = &matrix.im",
            KERNEL + name + "::{closure} { _0: move _12, _1: move _13 }\n_7 = apply<",
            "](move _8, move _9, move _10, move _11)",
        ),
    ]
    if bits == 32:
        checks.append(
            (
                call,
                "target_matrix = &((*operation) as variant LoweredOperation::SingleQubitMatrix)._0",
                "_13 = &two-phase-mut (*(*_1)._0)",
                "_14 = &two-phase-mut (*(*_1)._1)",
                "_15 = copy (*target_matrix).target\n"
                "_16 = copy (*target_matrix).matrix\n_12 = apply_single_qubit_f32<",
                "(move _13, move _14, move _15, move _16)\n_4 = ()",
            )
        )
    else:
        checks.append(
            (
                call,
                "gate = &((*operation) as variant LoweredOperation::SingleQubitGate)._0",
                "_14 = &two-phase-mut (*(*_1)._0)",
                "_15 = &two-phase-mut (*(*_1)._1)",
                "_16 = &(*gate)\n_13 = apply_gate_f64<",
                "(move _14, move _15, move _16)\n"
                "_12 = impl_Try_for_Result::branch<(), CoreError>(move _13)",
            )
        )
    for body, *parts in checks:
        for part in parts:
            _, found, body = body.partition(part)
            if not found:
                raise ValueError(part)


if __name__ == "__main__":
    _pair((Path(sys.argv[1]) / "crates/qulomb-core/src/simulator/cpu/kernels.rs").read_text())
    raw = Path(sys.argv[2]).read_text()
    fs = functions(raw)
    print("import CpuWrites\nnamespace CpuWrites\ndef layout : CpuRaw.Precision → Fin 4 → Fin 4")
    for width in (32, 64):
        check_paths(fs, width)
        print(f"  | .f{width} => !{rows(raw, width)}")
    print("end CpuWrites")
