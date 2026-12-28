"""Recognize the actual finite CompensatedSum leaf in pinned Charon LLBC.

This is not a Rust or LLBC parser. Arithmetic is interpreted over finite dyadic
values with explicit round; NaN, infinity, unwind and machine code are excluded.
"""

import re
import sys
from hashlib import sha256
from pathlib import Path

llbc = Path(sys.argv[1]).read_text(encoding="utf-8")
name = "qulomb_core::simulator::reduction::{CompensatedSum}::"
base = r"(?:_\d+|next|value|\(\*self\)\.(?:sum|correction)|self\.(?:sum|correction))"
operand = rf"(?:copy|move) ({base})"
assignment = rf"({base}) = (.*)"


def function(name: str, signature: str) -> list[str]:
    """Read exactly one fully qualified function in the pinned LLBC printer."""
    (match,) = re.findall(
        rf"^// Full name: {re.escape(name)}\n{signature}\n\{{\n(.*?)^\}}$",
        llbc,
        re.M | re.S,
    )
    return match.splitlines()


# Compare the actual compiled producer/consumer and both embedded callbacks, not
# source regex snippets that could come from a cfg-disabled Rust definition.
def _verify_cpu_measurement() -> dict[str, str]:
    cpu = "qulomb_core::simulator::cpu::measurement::"
    groups = {
        n: n
        for n in (
            "measurement_outcome",
            "sample_measurement_f32",
            "sample_measurement_f64",
            "select_measurement_outcome",
            "advance_distribution",
            "collapse_measurement_f32",
            "collapse_measurement_f64",
            "collapse_scale_f64",
        )
    }
    for n in ("measurement_outcome", "select_measurement_outcome"):
        groups[f"{n}:callback"] = rf"{n}::\{{impl FnMut<[^\n]+\}}::call_mut"
    bodies = {}
    for key, pattern in sorted(groups.items()):
        (body,) = re.findall(
            rf"^// Full name: {re.escape(cpu)}{pattern}\n([^\n]*\n.*?)^\}}$",
            llbc,
            re.M | re.S,
        )
        bodies[key] = body
    pins = "".join(f"{sha256(body.encode()).hexdigest()}  {key}\n" for key, body in bodies.items())
    if sys.argv[2:] == ["--cpu-fingerprints"]:
        print(pins, end="")
        sys.exit(0)
    if pins != Path(__file__).with_name("cpu-measurement-pipeline.sha256").read_text():
        raise ValueError("changed actual CPU bin accumulation, ordered selection or collapse")
    return bodies


def _callback_projection(bodies: dict[str, str]) -> str:
    # Operands from the same compiled functions that passed the reviewed
    # body digest. The digest also binds control not lowered here (indexed
    # storage and standard library partition/length operations).
    select = bodies["select_measurement_outcome"]
    collapse32 = bodies["collapse_measurement_f32"]
    scale64 = bodies["collapse_scale_f64"]

    def only(body: str, pattern: str) -> str:
        (piece,) = re.findall(pattern, body, re.M)
        return piece

    invalid_bin = only(select, r"^\s*_\d+ = move _\d+ (<) const 0f64$")
    invalid_total = only(select, r"^\s*_\d+ = move _\d+ (<=) const 0f64$")
    invalid_f32 = only(collapse32, r"^\s*_\d+ = move _\d+ (<=) const 0f64$")
    invalid_f64 = only(scale64, r"^\s*_\d+ = move _\d+ (<=) const 0f64$")
    if invalid_f32 != invalid_f64:
        raise ValueError("inconsistent collapse norm guards")

    for body in (select, collapse32, scale64):
        if " = is_finite(" not in body:
            raise ValueError("missing finite arithmetic guard")

    # Follow the displayed SSA operands of the successful scale branch.
    for body in (collapse32, scale64):
        (inverse,) = re.findall(r"^\s*(\w+) = const 1f64 ub\./ move _\d+$", body, re.M)
        if not re.search(rf"^\s*\w+ = sqrt\(move {inverse}\)$", body, re.M):
            raise ValueError("changed collapse inverse/sqrt order")
    (lowest,) = re.findall(r"^\s*(\w+) = read MIN_POSITIVE wrap\.\* const 0\.25f64$", scale64, re.M)
    (border,) = re.findall(rf"^\s*(\w+) = move _\d+ <= move {lowest}$", scale64, re.M)
    (root,) = re.findall(
        rf"^\s*if move {border} \{{\n[^}}]*?^\s*(\w+) = sqrt\(move _\d+\)$",
        scale64,
        re.M | re.S,
    )
    if not re.search(rf"^\s*\w+ = recip\(move {root}\)$", scale64, re.M):
        raise ValueError("changed collapse tiny sqrt/inverse order")
    # Read the actual threshold in/out leaf, including both early-return
    # arms. Retain all executable statements; scaffolding storage is inert.
    event = bodies["advance_distribution"]
    relevant = [
        line.strip()
        for line in event.splitlines()
        if line.strip() and not line.lstrip().startswith(("let ", "fn ", "storage_", "fake_read("))
    ]
    if " ".join(relevant) != (
        "{ _4 = copy probability positive = move _4 > const 0f64 _5 = copy positive "
        "if move _5 { _7 = copy (*threshold) _8 = copy probability _6 = move _7 < move _8 "
        "if move _6 { _0 = Option::Some { _0: const true } return } else { } } else { } "
        "_9 = copy probability (*threshold) = copy (*threshold) wrap.- move _9 _10 = copy positive "
        "if move _10 { _0 = Option::Some { _0: const false } } "
        "else { _0 = Option::None {  } } return"
    ):
        raise ValueError("changed actual advance event, threshold update or control flow")
    closure = bodies["select_measurement_outcome:callback"]
    if not all(
        piece in closure
        for piece in (
            "_3 = noretag move tupled_args.0",
            "probability = copy (*_3)",
            "_6 = &mut (*(*_1)._0)",
            "_5 = &two-phase-mut (*_6)",
            "_7 = copy probability",
            "_0 = advance_distribution<'14>(move _5, move _7)",
        )
    ):
        raise ValueError("changed the closure's weight or shared threshold binding")
    return f"""
def emittedEvent (f : Binary64) (threshold weight : Word) : Prod (Option Bool) Word :=
  if f.lt (0#64) weight then
    if f.lt threshold weight then (some true, threshold)
    else (some false, f.sub threshold weight)
  else (none, f.sub threshold weight)
def binRejected (f : Binary64) (p : Word) : Bool :=
  (f.decode p).elim true (fun x => decide (x {invalid_bin} 0))
def totalRejected (f : Binary64) (p : Word) : Bool :=
  (f.decode p).elim true (fun x => decide (x {invalid_total} 0))
def normRejected (f : Binary64) (p : Word) : Bool :=
  (f.decode p).elim true (fun x => decide (x {invalid_f32} 0))
def sourceScale (f : Binary64) (wide : Bool) (norm : Word) : Word :=
  if wide && f.le norm tiny then f.div one (f.sqrt norm) else f.sqrt (f.div one norm)
"""


# The trajectory proof supplies a different LLBC with only the shared reducer.
raw_callback = sys.argv[2:] == ["--cpu-callback"]
if sys.argv[2:] in (["--check-cpu-measurement"], ["--cpu-fingerprints"], ["--cpu-callback"]):
    cpu_bodies = _verify_cpu_measurement()
elif sys.argv[2:]:
    raise ValueError("unknown compensated-accumulator check")

if (
    len(
        re.findall(
            r"^// Full name: core::f64::\{f64\}::abs\npub fn abs\(_1: f64\) -> f64\n= <opaque>$",
            llbc,
            re.M,
        )
    )
    != 1
):
    raise ValueError("unsupported abs binding")


def symbolic(lines: list[str], initial: dict[str, str], has_return: bool) -> dict[str, str]:
    """Symbolically execute a straight-line finite-arithmetic branch."""
    env = initial.copy()
    for i, raw in enumerate(lines):
        line = raw.strip()
        if not line or re.fullmatch(
            r"let (?:mut )?\w+: (?:\(\)|f64|bool|CompensatedSum|&'1 mut CompensatedSum); // .+"
            r"|storage_(?:live|dead)\(\w+\)|fake_read\(next\)",
            line,
        ):
            continue
        if line == "return" and has_return and i == len(lines) - 1:
            return env
        # Only the audited intrinsic abs can unwind here. The admitted
        # finite abs has no unwind; accept no other executable cleanup.
        if line == "↳⚡ storage_dead(value)":
            if (
                i > 0
                and re.fullmatch(rf"_\d+ = abs\({operand}\)", lines[i - 1].strip())
                and [line.strip() for line in lines[i + 1 : i + 3]]
                == ["storage_dead(self)", "unwind_continue"]
            ):
                continue
            raise ValueError(f"unknown unwind {line}")
        if (
            line in {"storage_dead(self)", "unwind_continue"}
            and raw.startswith("        ")
            and i >= (back := 1 if line == "storage_dead(self)" else 2)
            and lines[i - back].strip() == "↳⚡ storage_dead(value)"
        ):
            continue
        match = re.fullmatch(assignment, line)
        if match is None:
            raise ValueError(f"unknown instruction: {line}")
        dst, rhs = match.groups()
        if rhs == "()" and dst == "_0":
            value = "()"
        elif m := re.fullmatch(operand, rhs):
            value = env[m[1]]
        elif m := re.fullmatch(rf"{operand} (wrap\.\+|wrap\.-|>=) {operand}", rhs):
            lhs, op, other = env[m[1]], m[2], env[m[3]]
            if raw_callback:
                value = (
                    f"(f.le {other} {lhs})"
                    if op == ">="
                    else f"(f.{ {'+': 'add', '-': 'sub'}[op[-1]] } {lhs} {other})"
                )
            else:
                value = f"({lhs} ≥ {other})" if op == ">=" else f"(round ({lhs} {op[-1]} {other}))"
        elif m := re.fullmatch(rf"abs\({operand}\)", rhs):
            value = f"(mag {env[m[1]]})" if raw_callback else f"({env[m[1]]}).natAbs"
        else:
            raise ValueError(f"unknown expression: {line}")
        env[dst] = value
    if has_return:
        raise ValueError("missing return")
    return env


add = function(name + "add", r"fn add<'_0>\(self: &'_0 mut CompensatedSum, value: f64\)")
(condition,) = [
    (k, re.fullmatch(r"    if move (_\d+) \{", line)[1])
    for k, line in enumerate(add)
    if line.startswith("    if move ")
]
if_head, predicate = condition
else_head = add.index("    } else {")
if_end = add.index("    }", else_head)
main, correction, stored = (
    ("old.1", "old.2", "p") if raw_callback else ("old.main", "old.correction", "p.stored")
)
start = {"(*self).sum": main, "(*self).correction": correction, "value": stored}
setup = symbolic(add[:if_head], start, False)
results = [
    symbolic(add[if_end + 1 :], symbolic(lines, setup, False), True)
    for lines in (add[if_head + 1 : else_head], add[else_head + 1 : if_end])
]
if any(result["_0"] != "()" for result in results):
    raise ValueError("unexpected return value")
finish = symbolic(
    function(name + "finish", r"fn finish\(self: CompensatedSum\) -> f64"),
    {"self.sum": main, "self.correction": correction},
    True,
)["_0"]
if raw_callback:
    template = Path(__file__).with_name("CpuMeasurementCallback.lean").read_text()
    before, after = template.split("-- INSERT_ACTUAL_CALLBACK")
    print(before + _callback_projection(cpu_bodies))
    print("def update (f : Binary64) (old : Prod Word Word) (p : Word) : Prod Word Word :=")
else:
    print("namespace Accumulation")
    print("def sourceStep (round : Int → Int) (old : Sum) (p : Contribution) : Sum :=")
print(f"  if {setup[predicate]} then")
for i, answer in enumerate(results):
    if i:
        print("  else")
    print(f"    ⟨{answer['(*self).sum']}, {answer['(*self).correction']}⟩")
if raw_callback:
    print(f"def finish (f : Binary64) (old : Prod Word Word) : Word := {finish}")
    print(after)
else:
    print(f"def sourceFinish (round : Int → Int) (old : Sum) : Int := {finish}")
    print("end Accumulation")
