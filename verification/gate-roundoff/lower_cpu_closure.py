"""Close the normal control edges between the state borrow and the typed return."""

import re
import sys
from pathlib import Path

from lower_cpu_writes import KERNEL, PARTS, captures, functions


def events(body: str, width: int) -> list[str]:
    """Inline local copies. Preserve every branch, call, write and return in order."""
    env = {
        "state": "state",
        "self": "self",
        "circuit": "circuit",
        "lowered_operations": "ops",
        "tupled_args.0": "arg",
        "(*_1)._0": "re",
        "(*_1)._1": "im",
        "re": "re",
        "im": "im",
        "gate": "gate",
    }
    stream = []
    depth = 1
    for line in body.split("\n{\n", 1)[1].splitlines():
        if line.endswith(" {"):
            depth += 1
        if line in ("}", "},"):
            depth -= 1
            if not depth:
                return stream
        if line.startswith("conditional_drop[impl_Destruct_for_"):
            continue
        if line.startswith("match "):
            stream.append("match " + env[line[6:-2].removeprefix("(*").removesuffix(")")])
            continue
        if line.endswith(" => {") or line in ("}", "},"):
            stream.append(line)
            continue
        if line == "return":
            stream.append("return")
            continue
        if line.startswith("panic(panic_fmt<"):
            stream.append("panic")
            continue
        dest, sep, expr = line.partition(" = ")
        if not sep or not re.fullmatch(r"\w+", dest):
            raise ValueError(f"unprojected store or statement: {line}")
        expr = expr.removeprefix("noretag ")
        if m := re.fullmatch(r"(.+) with_metadata\(read (.+)\.metadata\)", expr):
            if not m[1].endswith(f"(*{m[2]})"):
                raise ValueError(line)
            expr = m[1]
        if m := re.fullmatch(r"(?:copy|move|&mut) (\w+(?:\.0)?)", expr):
            value = env[m[1]]
        elif m := re.fullmatch(
            r"(?:&(?:two-phase-mut |uniq |mut )?|copy )\(\*(.+)\)(\.\w+)?", expr
        ):
            value = env[m[1]] + (m[2] or "")
        elif m := re.fullmatch(
            r"(?:copy |move |&(?:mut )?)\((?:\(\*)?(\w+)\)? as variant ([\w:]+)\)([.\w]+)", expr
        ):
            value = env[m[1]] + "." + m[2] + m[3]
        elif m := re.fullmatch(
            r"StateVectorPartsMut::F(32|64) \{ re: move (_\d+), im: move (_\d+) \}", expr
        ):
            value = f"parts{m[1]}({env[m[2]]},{env[m[3]]})"
        elif expr == "()":
            value = "unit"
        elif m := re.fullmatch(r"(Result::\w+|CoreError::\w+) \{ _0: move (\w+) \}", expr):
            value = m[1] + "(" + env[m[2]] + ")"
        elif expr.startswith("&") and "::{promoted_const" in expr:
            value = "message"
        elif m := re.fullmatch(
            re.escape(KERNEL + f"run_f{width}::")
            + r"\{(closure(?:#1)?)\} \{ _0: move (\w+), _1: move (\w+) \}",
            expr,
        ):
            value = f"{m[1]}({env[m[2]]},{env[m[3]]})"
        elif m := re.fullmatch(r"([\w:{}]+)(?:<.+)?\((move \w+(?:, move \w+)*)\)", expr):
            name = m[1].split("::")[-1]
            args = ",".join(env[a[5:]] for a in m[2].split(", "))
            if name == "from_residual" and not expr.startswith(
                "impl_FromResidual_Result_for_Result::from_residual<(), CoreError, CoreError>"
                "[impl_From_for_T<CoreError>]("
            ):
                raise ValueError(line)
            if (
                name == "try_gates"
                and f"run_f{width}::{{{args.split(',')[1].split('(')[0]}}}" not in expr
            ):
                raise ValueError(line)
            value = f"{name}({args})"
            stream.append(value)
        else:
            raise ValueError(line)
        if dest == "_0":
            stream.append("result " + value)
        env[dest] = value
    raise ValueError("unterminated body")


def expect(actual: list[str], expected: list[str]) -> None:
    """Require a complete control trace, not an ordered subsequence."""
    for got, want in zip(actual, expected, strict=True):
        if got != want:
            raise ValueError(f"unexpected {got!r}, expected {want!r}")


def _forwarded(call: str) -> list[str]:
    return [call, "result " + call, "return"]


def _propagate(call: str) -> list[str]:
    branch = f"branch({call})"
    residual = f"from_residual({branch}.ControlFlow::Break._0)"
    return [
        call,
        branch,
        "match " + branch,
        "ControlFlow::Continue => {",
        "},",
        "ControlFlow::Break => {",
        *_forwarded(residual),
        "},",
        "}",
    ]


def runner(fs: dict[str, str], w: int) -> list[str]:
    """Recover the selected closure and both borrowed operands of try_gates."""
    for plan in (False, True):
        if captures(fs, w, plan) != ("re", "im"):
            raise ValueError("wrong owner")
    variant = f"StateVectorPartsMut::F{w}"
    field = f"parts_mut(state).{variant}"
    pair = f"({field}.re,{field}.im)"
    plan = f"try_gates(ops.Option::Some._0,closure{pair})"
    direct = f"try_gates(gates(circuit),closure#1{pair})"
    expect(
        events(fs[f"run_f{w}"], w),
        [
            "parts_mut(state)",
            "match parts_mut(state)",
            variant + " => {",
            "},",
            "_ => {",
            "to_owned(message)",
            "result Result::Err(CoreError::BackendExecutionFailed(to_owned(message)))",
            "return",
            "},",
            "}",
            "match ops",
            "Option::Some => {",
            plan,
            "result " + plan,
            "},",
            "_ => {",
            "gates(circuit)",
            direct,
            "result " + direct,
            "},",
            "}",
            "return",
        ],
    )

    def closure(suffix: str) -> list[str]:
        (v,) = [
            v
            for k, v in fs.items()
            if k.startswith(f"run_f{w}::")
            and f"::{{closure{suffix}}}<" in k
            and k.endswith("::call_mut")
        ]
        return events(v, w)

    expect(closure("#1"), _forwarded(f"apply_gate_f{w}(re,im,arg)"))
    return closure("")


def plan_routes(trace: list[str], w: int) -> dict[str, str]:
    """Decode unit calls, ? propagation and the invalid lowering arms."""
    expect(trace[:1], ["match arg"])
    expect(trace[-3:], ["}", "result Result::Ok(unit)", "return"])
    arms = {}
    while len(trace) > 4:
        labels = trace[1].removesuffix(" => {").split(" | ")
        end = trace.index("},", 2)
        if "ControlFlow::Continue => {" in trace[2:end]:
            end = trace.index("}", end) + 1
        for label in labels:
            name = label.removeprefix("LoweredOperation::")
            if name in arms or trace[end] != "},":
                raise ValueError(label)
            body = trace[2:end]
            arg = f"arg.{label}._0"
            if body == ["from_str_nonconst(message)", "panic"]:
                route = "invalid"
            elif name == "DiagonalRun":
                gates = f"gates({arg})"
                expect(body, [gates, f"apply_diagonal_run_f{w}(re,im,{gates})"])
                route = "diagonal"
            elif name == "SingleQubitMatrix":
                expect(body, [f"apply_single_qubit_f{w}(re,im,{arg}.target,{arg}.matrix)"])
                route = "packed"
            elif name in ("SingleQubitGate", "GenericBarrier"):
                if name == "GenericBarrier":
                    arg = f"gate({arg})"
                    expect(body[:1], [arg])
                    body = body[1:]
                expect(body, _propagate(f"apply_gate_f{w}(re,im,{arg})"))
                route = "gate"
            else:
                raise ValueError(label)
            arms[name] = route
        trace = trace[end:]
    expect(trace, ["},", "}", "result Result::Ok(unit)", "return"])
    if set(arms) != {
        "DiagonalRun",
        "SingleQubitMatrix",
        "SingleQubitGate",
        "GenericBarrier",
        "FusedSingleQubitRun",
    }:
        raise ValueError(arms)
    return arms


FIELDS = {
    "GlobalPhase": "phi",
    "Pauli": "targets paulis",
    "PauliRotation": "targets paulis angle",
    "MultiControlled": "controls target matrix",
    "Cnot": "control target",
    "Cz": "control target",
    "Swap": "target1 target2",
    "Toffoli": "control1 control2 target",
    "UnitaryMatrix": "_0",
}


def gates(fs: dict[str, str], w: int) -> dict[str, tuple[bool, bool]]:
    """Check both Option returns, each enum payload, common success and typed errors."""
    trace = events(fs[f"apply_gate_f{w}"], w)
    expected = []
    suffix = "" if w == 32 else "_f64"
    for kind in ("single", "two"):
        getter = f"{kind}_qubit_matrix{suffix}(gate)"
        expected.extend([getter, "match " + getter, "Option::Some => {", "},", "_ => {"])
    named = "X Y Z H S Sdag T Tdag Rx Ry Rz SqrtX SqrtXdag SqrtY SqrtYdag U1 U2 U3"
    expected.extend(
        [
            "match gate",
            "Gate::Measurement => {",
            "result Result::Err(CoreError::UnsupportedCapability(message))",
            "return",
            "},",
            " | ".join("Gate::" + g for g in named.split()) + " => {",
            "from_str_nonconst(message)",
            "panic",
            "},",
        ]
    )
    for variant, fields in FIELDS.items():
        expected.append(f"Gate::{variant} => {{")
        args = ["re", "im"]
        for field in fields.split():
            arg = f"gate.Gate::{variant}.{field}"
            if field in ("targets", "paulis", "controls"):
                arg = f"deref({arg})"
                expected.append(arg)
            args.append(arg)
        fn = re.sub(r"(?<!^)([A-Z])", r"_\1", variant).lower().removesuffix("_matrix")
        call = f"apply_{fn}_f{w}(" + ",".join(args) + ")"
        expected.extend(_forwarded(call) if fn == "unitary" else [call])
        expected.append("},")
    success = ["result Result::Ok(unit)", "return"]
    expected.extend(["}", *success])
    for kind in ("two", "single"):
        payload = f"{kind}_qubit_matrix{suffix}(gate).Option::Some._0"
        fn = "single_qubit" if kind == "single" else "two_qubit_matrix"
        expected.extend(["},", "}", f"apply_{fn}_f{w}(re,im,{payload}.0,{payload}.1)", *success])
    # Project the permutation of the two mutable arguments. Keep every
    # other operand, the callee and the forwarded Result on the checked path.
    expect([re.sub(r"^(apply_\w+\()im,re,", r"\1re,im,", s) for s in trace], expected)
    return {
        s.split("(")[0]: (trace[i + 1] == "result " + s, "(im,re," in s)
        for i, s in enumerate(trace)
        if s.startswith("apply_")
    }


def _rotation(fs: dict[str, str], w: int, suffix: str) -> None:
    name = f"apply_pauli_rotation_f{w}"
    label = "{closure" + suffix + "}"
    (callback,) = [
        v
        for k, v in fs.items()
        if k.startswith(name + "::") and label in k and k.endswith("::call_mut")
    ]
    body = fs[name]
    env = {}
    for dest, src in re.findall(
        r"(_\d+) = &(?:uniq )?\(\*(\w+)\) with_metadata\(read \2.metadata\)", body
    ):
        env[dest] = src
    env.update(re.findall(r"(_\d+) = &(cosine|sine)\n", body))
    (fields,) = re.findall(re.escape(name + "::" + label) + r" \{ ([^}]+) \}", body)
    captured = {i: env[v] for i, v in re.findall(r"(_\d+): move (_\d+)", fields)}
    operands = ["re", "im", "paulis", "targets"] if suffix else ["paulis", "targets", "re", "im"]
    expect([captured[f"_{i}"] for i in range(6)], [*operands, "cosine", "sine"])
    # Resolve the index and plane for each read and write. The zero-mask
    # callback captures planes at offsets 2/3 and ignores its second index.
    accesses = re.findall(
        r"(_\d+) = copy (source|target)\n"
        r"(_\d+) = &(mut )?\(\*\(\*_1\)\.(_\d+)\) with_metadata\(read \(\*_1\)\.\5.metadata\)\n"
        rf"(_\d+) = impl_SliceIndex_slice_for_usize::index(_mut)?<'_, f{w}>"
        r"\(copy \1, move \3\)\n([^\n]+)",
        callback,
    )
    order = ["source", "target"] if suffix else ["source"]
    seen = []
    for _, index, _, borrow, field, ptr, mut, use in accesses:
        plane = captured[field]
        seen.append((bool(mut), index, plane))
        if bool(borrow) != bool(mut):
            raise ValueError(use)
        if mut:
            op = "+" if plane == "re" else "-"
            if not re.fullmatch(rf"\(\*{ptr}\) = move _\d+ wrap\.{re.escape(op)} move _\d+", use):
                raise ValueError(use)
        elif use != f"{index if suffix else 'old'}_{plane} = copy (*{ptr})":
            raise ValueError(use)
    if seen != [(write, i, p) for write in (False, True) for i in order for p in ("re", "im")]:
        raise ValueError(f"rotation capture or index: {seen}")


def _stores(fs: dict[str, str], w: int) -> None:
    # Additional footprint guard. Operand expressions and peer addresses are
    # checked separately by the scalar, pair and dense projections.
    expected = {
        "global_phase": 2,
        "diagonal_run": 2,
        "cz": 2,
        "two_qubit_matrix": 4,
        "multi_controlled": 4,
        "unitary": 2,
    }
    for key, body in fs.items():
        name = key.split("::")[0]
        if not name.startswith("apply_") or not name.endswith(f"_f{w}"):
            continue
        kind = name[6:-4]
        count = expected.get(kind, 0)
        if "::" in key:
            count = (4 if "{closure#1}" in key else 2) if kind == "pauli_rotation" else 0
        stores = re.findall(r"^\(\*[^\n]+? = ", body, re.M)
        swaps = re.findall(r"^_\d+ = swap<", body, re.M)
        if len(stores) != count or len(swaps) != (2 if kind in ("cnot", "swap", "toffoli") else 0):
            raise ValueError(f"unaccounted store in {key}")
    for suffix in ("", "#1"):
        _rotation(fs, w, suffix)


def _parts(body: str) -> list[str]:
    trace = events(body, 0)
    expect(
        trace[:4],
        [
            "match self.storage",
            "StateVectorStorage::F32 => {",
            "},",
            "StateVectorStorage::F64 => {",
        ],
    )
    lines = ["def borrow {A : Type} (s : Prod A A) : CpuRaw.Precision → Prod A A"]
    for w in (64, 32):
        root = f"self.storage.StateVectorStorage::F{w}"
        fields = [f"deref_mut({root}.{p})" for p in ("re", "im")]
        expect(trace[4:6], fields)
        ((a, b),) = re.findall(rf"result parts{w}\((.+),(.+)\)", trace[6])
        expect(trace[7:8], ["return"])
        lines.append(f"  | .f{w} => (s.{fields.index(a) + 1},s.{fields.index(b) + 1})")
        if w == 64:
            expect(trace[8:10], ["},", "}"])
            trace = trace[6:]
        else:
            expect(trace[8:], [])
    return lines


def render(raw: str) -> str:
    """Extract the fallible kernel and planned dispatch from complete normal traces."""
    fs = functions(raw)
    lines = [
        "import CpuOperands",
        "namespace CpuWrites.Closure",
        "open CpuMixedSchedule CpuPlannedOutcome Aeneas.Std",
        *_parts(fs[PARTS]),
        "inductive Exit where | unit (swap : Bool) | forward (swap : Bool) | unsupported",
        "def finish {n : Nat} : CpuRaw.Precision → Operand n → Exit",
    ]
    selected = []
    checked = []
    for w in (32, 64):
        _stores(fs, w)
        arms = plan_routes(runner(fs, w), w)
        returns = gates(fs, w)
        variant = events(fs[f"run_f{w}"], w)[2].split("::")[1].split()[0].lower()
        checked.append(f"  | .f{w}, .{variant} => true")
        for pattern, name in [
            ("single ..", "single_qubit"),
            ("phase ..", "global_phase"),
            ("axes ..", "pauli"),
            ("rotate ..", "pauli_rotation"),
            ("control ..", "multi_controlled"),
            ("dense (.two ..) _", "two_qubit_matrix"),
            ("dense (.unitary ..) _", "unitary"),
            *((f"exactGate (.{g} ..)", g) for g in ("cnot", "cz", "swap", "toffoli")),
        ]:
            forward, swap = returns[f"apply_{name}_f{w}"]
            mode = "forward" if forward else "unit"
            lines.append(f"  | .f{w}, .{pattern} => .{mode} {str(swap).lower()}")
        lines.append(f"  | .f{w}, .measurement => .unsupported")
        for variant, tag in [
            ("SingleQubitMatrix", "singleMatrix"),
            ("SingleQubitGate", "singleGate"),
            ("DiagonalRun", "diagonal"),
            ("GenericBarrier", "barrier"),
            ("FusedSingleQubitRun", "fusedRun"),
        ]:
            leaf = {
                "invalid": "invalidLowering",
                "diagonal": "diagonal",
                "packed": "pair",
                "gate": "gate",
            }[arms[variant]]
            selected.append(f"  | .f{w}, .{tag} => .{leaf}")
    return "\n".join(
        [
            *lines,
            "def select : CpuRaw.Precision → CpuRaw.Lowered → CpuRaw.Leaf",
            *selected,
            "def accepts : CpuRaw.Precision → CpuRaw.Precision → Bool",
            *checked,
            "  | _, _ => false",
            "end CpuWrites.Closure",
        ]
    )


if __name__ == "__main__":
    print(render(Path(sys.argv[1]).read_text()))
