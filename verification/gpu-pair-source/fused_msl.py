"""Lower the captured U32 Metal fusion loops with typed symbolic effects."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from check_host import fused_metadata
from msl import grid_builtins
from ptx import Expr, render, require, term

U32, U64 = "uint32_t", "uint64_t"
KINDS = r"uint32_t|uint64_t|float|bool"
TYPE_PREFIX = (
    "#include <metal_stdlib> using namespace metal; "
    "typedef unsigned int uint32_t; typedef unsigned char uint8_t; "
    "typedef unsigned short uint16_t; typedef unsigned long int uint64_t; "
    "typedef signed char int8_t; typedef signed short int16_t; "
    "typedef signed int int32_t; typedef signed long int int64_t; "
    "struct info_st { uint32_t scalars_usize[2]; float scalars_f32[32]; "
    "uint32_t scalars_u32[8];uint32_t static_meta[4]; };"
)


def target(i: int) -> Expr:
    """Recognize the U32 low lane after the recorded unsigned 64-bit join."""
    return ("narrow", ("|", ("widen", f"q{i}"), ("<<", ("widen", f"hi{i}"), 32)))


def address(j: Expr, count: int, c: int) -> Expr:
    """Require the XOR address for this active lane and iteration."""
    addr = j
    for k in range(count):
        if c & (1 << k):
            addr = ("^", addr, ("<<", 1, target(k)))
    return addr


class Trace:
    """Symbolically execute the accepted typed fragments for one output row."""

    def __init__(
        self, buffers: dict[str, int], scalar: str, row: tuple[int, ...], lanes: int
    ) -> None:
        self.buffers, self.scalar, self.row = buffers, scalar, row
        self.j: Expr = ("add", ("mul", "block", lanes), "lane")
        self.targets = tuple(target(i) for i in range(len(row)))
        self.scalars = {
            "scalars_usize": (U32, ["len"]),
            "scalars_u32": (U32, [f"{s}{i}" for i in range(len(row)) for s in ("q", "hi")]),
            "scalars_f32": ("float", [f"m{i}" for i in range(8 * len(row))]),
        }
        self.cells: dict[str, tuple[str, Expr | None]] = {}
        self.reads: list[tuple[int, Expr]] = []
        self.writes: list[tuple[int, Expr, Expr]] = []
        self.iteration: int | None = None
        self.active = False

    def source(self, c: int) -> Expr:
        """Index read through each of the two original input buffers."""
        return address(self.j, len(self.row), c)

    def source_slot(self, c: int) -> int:
        """Label the symbolic amplitude by its selected column bits."""
        return sum((r ^ ((c >> k) & 1)) << (len(self.row) - 1 - k) for k, r in enumerate(self.row))

    def run(self, code: str, state: dict[str, tuple[str, Expr]]) -> Expr | None:
        """Interpret a straight-line region with only simple scoped if branches."""

        def bind(name: str, kind: str, value: Expr) -> None:
            require(name not in state and name not in self.cells, f"redeclared: {name}")
            state[name] = kind, value

        def value(name: str, kind: str) -> Expr:
            actual, result = state[name]
            require(actual == kind, f"{name}: wanted {kind}, got {actual}")
            return result

        def addr(name: str) -> tuple[int, Expr]:
            kind, result = state[name]
            require(kind == "device", f"non-device pointer: {name}")
            return result

        def expr(body: str, kind: str) -> Expr:
            if body in {"0", "1", "-0"} and kind == "float":
                return int(body)
            if body.isdecimal() and kind in (U32, U64):
                result = int(body)
                require(result < 2 ** int(kind[4:6]), "oversized integer literal")
                return result
            if body.isidentifier():
                return value(body, kind)
            if m := re.fullmatch(r"(\w+)\[(\d+)\]", body):
                require(kind == U32, "grid component must be uint32_t")
                return value(m[1], "uint3")[int(m[2])]
            if m := re.fullmatch(r"(\w+)\.(\w+)\[(\d+)\]", body):
                actual, entries = self.scalars[m[2]]
                require(m[1] == self.scalar and kind == actual, "invalid scalar source/type")
                require(int(m[3]) < len(entries), "inactive or unbound scalar slot")
                return entries[int(m[3])]
            if m := re.fullmatch(r"(uint32_t|uint64_t)\((\w+)\)", body):
                src, arg = state[m[2]]
                require(kind == m[1] and src in (U32, U64), "unexpected integral cast")
                return arg if src == kind else ("widen" if kind == U64 else "narrow", arg)
            if m := re.fullmatch(r"(\w+) (>=|==|&&|<|\+|\*|<<|>>|\||\^|&) (\w+)", body):
                a, op, b = m.groups()
                if kind == "bool":
                    if op == "&&":
                        left, right = value(a, "bool"), value(b, "bool")
                        require(
                            isinstance(left, bool) and isinstance(right, bool), "non-local boolean"
                        )
                        return left and right
                    x, y = value(a, U32), value(b, U32)
                    if isinstance(x, int) and isinstance(y, int) and op in {"==", "<"}:
                        return x == y if op == "==" else x < y
                    require(op == ">=" and (x, y) == (self.j, "len"), "wrong lane/loop guard")
                    return "outOfRange"
                x, y = value(a, kind), value(b, kind)
                if kind == "float":
                    require(op in {"+", "*"}, "unrecognised float binary operation")
                    return term("fadd" if op == "+" else "fmul", x, y)
                require(kind in (U32, U64), "unrecognised integer binary operation")
                if isinstance(x, int) and isinstance(y, int):
                    require(op not in {"<<", ">>"} or y < int(kind[4:6]), "bad integral shift")
                    fn = {
                        "+": int.__add__,
                        "*": int.__mul__,
                        ">>": int.__rshift__,
                        "<<": int.__lshift__,
                        "&": int.__and__,
                        "^": int.__xor__,
                        "|": int.__or__,
                    }
                    return fn[op](x, y) % (2 ** int(kind[4:6]))
                if op == "&" and y == 1:
                    for k, target_word in enumerate(self.targets):
                        if x == (">>", self.j, target_word):
                            return self.row[k]
                if op in {"<<", ">>"}:
                    require(
                        (kind == U64 and op == "<<" and y == 32)
                        or (
                            self.active
                            and kind == U32
                            and y in self.targets
                            and (x == 1 if op == "<<" else x == self.j)
                        ),
                        "unexpected symbolic shift",
                    )
                if op == "+" and 0 in (x, y):
                    return x or y
                if op == "*" and 0 in (x, y):
                    return 0
                return ({"*": "mul", "+": "add"}.get(op, op), x, y)
            if m := re.fullmatch(r"fma\((\w+), (\w+), (\w+)\)", body):
                require(kind == "float", "invalid fma")
                return term("fma", *(value(x, kind) for x in m.groups()))
            if body.startswith("-"):
                require(kind == "float", "invalid negation")
                return term("fneg", value(body[1:], kind))
            if body.startswith("*"):
                p = body[1:]
                if state[p][0] == "thread":
                    actual, get = self.cells[value(p, "thread")]
                    require(get is not None and actual == kind, "uninitialised or wrong local read")
                    return get
                slot, at = addr(p)
                c = self.iteration
                require(c is not None and kind == "float" and slot in (0, 1), "unexpected read")
                require(not self.writes and at == self.source(c), "wrong input address/order")
                self.reads.append((slot, at))
                return f"s{self.source_slot(c)}{'ri'[slot]}"
            raise ValueError(f"unsupported expression: {body}")

        while code:
            if m := re.match(r"if\((\w+)\) \{ ([^{}]+) \} ?", code):
                cond = value(m[1], "bool")
                require(isinstance(cond, bool), "unexpected nested predicate")
                if cond:
                    require(self.run(m[2], dict(state)) is None, "early return in loop")
                code = code[m.end() :].lstrip()
                continue
            stmt, delimiter, code = code.partition(";")
            require(delimiter, f"missing statement delimiter: {stmt}")
            code = code.lstrip()
            if stmt.startswith("return "):
                require(not code, "statements after return")
                return value(stmt[7:], "bool")
            if m := re.fullmatch(rf"({KINDS}) const (\w+) = (.+)", stmt):
                bind(m[2], m[1], expr(m[3], m[1]))
            elif m := re.fullmatch(rf"({KINDS}) (\w+)", stmt):
                require(m[2] not in state and m[2] not in self.cells, "overlapping local cell")
                self.cells[m[2]] = m[1], None
            elif m := re.fullmatch(rf"thread ({KINDS}) \* (\w+) = &(\w+)", stmt):
                require(self.cells[m[3]][0] == m[1], "wrong local cell type")
                bind(m[2], "thread", m[3])
            elif m := re.fullmatch(
                r"device float (const\*|\*) const (\w+) = &(\w+)\[(\w+)\]", stmt
            ):
                slot = self.buffers[m[3]]
                require((slot < 2) == (m[1] == "const*"), "device access contradicts buffer role")
                at = value(m[4], U32)
                c = self.iteration
                require(
                    self.active
                    and (
                        at == self.source(c) and slot < 2
                        if c is not None
                        else at == self.j and slot >= 2
                    ),
                    "wrong active device address",
                )
                bind(m[2], "device", (slot, at))
            elif m := re.fullmatch(r"\*(\w+) = (\w+)", stmt):
                if state[m[1]][0] == "thread":
                    local = value(m[1], "thread")
                    self.cells[local] = self.cells[local][0], value(m[2], self.cells[local][0])
                else:
                    slot, at = addr(m[1])
                    require(
                        self.iteration is None and slot in (2, 3), "write inside loop or to input"
                    )
                    self.writes.append((slot, at, value(m[2], "float")))
            else:
                raise ValueError(f"unsupported statement: {stmt}")
        return None


def decode(text: str, row: tuple[int, ...], lanes: int = 32) -> tuple[Trace, list[Expr]]:
    """Check all effects for one exhaustive row-bit assignment."""
    text = " ".join(re.sub(r"//[^\n]*", "", text).split())
    max_threads = {32: 64, 128: 128}[lanes]
    prefix = re.escape(TYPE_PREFIX + f" [[max_total_threads_per_threadgroup({max_threads})]] ")
    buffers = ", ".join(
        rf"device float {'const' if i < 2 else ''}\* const (\w+) \[\[buffer\({i}\)\]\]"
        for i in range(4)
    )
    kernel = re.fullmatch(
        prefix
        + r"\[\[kernel\]\] void apply_fused_single_qubit_run_kernel_[0-9a-f]+\("
        + buffers
        + r", constant info_st const\* const (\w+), (.*?)\) \{ (.+) \}",
        text,
    )
    require(kernel, "wrong kernel/buffer/grid signature")
    *ptr, metadata, arguments, body = kernel.groups()
    parameters = {*ptr, metadata}
    require(len(parameters) == 5, "aliased kernel/buffer parameters")
    env = grid_builtins(arguments, parameters)
    shape = re.fullmatch(
        r"constant uint32_t const\* const (\w+) = "
        rf"reinterpret_cast<constant uint32_t const\*>\({metadata} \+ 1\); "
        rf"constant info_st& (\w+) = \*{metadata}; bool (\w+) = true; "
        r"thread bool \* (\w+) = &\3;(.+?) if\((\w+)\) \{ bool const (\w+) = false; \*\4 = \7; \} "
        r"bool const (\w+) = \*\4; if\(\8\) \{ (.*?) while\(\[&\]\{ (.+?) \}\(\)\) "
        r"\{ (.*?) \} (device float \* const .*?) \} return; ",
        body + " ",
    )
    require(shape, "wrong output guard or conditional/loop region")
    dyn, scalar, cell, flag, prefix, cond, guard_local, enabled, init, stop, loop, stores = (
        shape.groups()
    )
    require(
        len(set((dyn, scalar, cell, flag, guard_local, enabled))) == 6
        and not set((dyn, scalar, cell, flag, guard_local, enabled)) & (parameters | set(env)),
        "rebound runtime parameter or guard",
    )
    interpreter = Trace({name: i for i, name in enumerate(ptr)}, scalar, row, lanes)
    for name in (*ptr, metadata, dyn, scalar, cell, flag, guard_local, enabled):
        env[name] = ("reserved", name)
    require(
        interpreter.run(prefix.strip(), env) is None and env[cond] == ("bool", "outOfRange"),
        "guard does not dominate active body",
    )
    interpreter.active = True
    require(interpreter.run(init, env) is None, "early return before loop")
    persistent_cells = set(interpreter.cells)
    count = 1 << len(row)
    for c in range(count):
        interpreter.iteration = c
        require(interpreter.run(stop, dict(env)) is True, f"loop ended before {c + 1} loads")
        require(interpreter.run(loop, dict(env)) is None, "unexpected loop return")
        for local in set(interpreter.cells) - persistent_cells:
            del interpreter.cells[local]
    require(interpreter.run(stop, dict(env)) is False, f"loop is not exactly {count} iterations")
    require(
        interpreter.reads
        == [(slot, interpreter.source(c)) for c in range(count) for slot in (0, 1)],
        "wrong read order/length",
    )
    interpreter.iteration = None
    require(interpreter.run(stores, env) is None, "unexpected write return")
    require(
        [(slot, at) for slot, at, _ in interpreter.writes]
        == [(2, interpreter.j), (3, interpreter.j)],
        "wrong output address order",
    )
    return interpreter, [v for _, _, v in interpreter.writes]


def emit(text: str) -> str:
    """Emit the exact complex polynomials obtained from the artifact."""
    binding = []
    for name, value in (("m", "ma"), ("m", "mb"), ("s", "s")):
        base = 8 if value == "mb" else 0
        for r in (False, True):
            for c in (False, True):
                position = 2 * int(r) + int(c)
                for kind, suffix in ((1, "r"), (2, "i")):
                    v = (
                        f"m{base + 2 * position + kind - 1}"
                        if name == "m"
                        else f"s{position}{suffix}"
                    )
                    binding.append(
                        f"  let {v} := ({value} {str(r).lower()} {str(c).lower()}).{kind}"
                    )
    arms = []
    for a in (0, 1):
        for b in (0, 1):
            _, values = decode(text, (a, b))
            r, j = map(render, values)
            arms.append(f"  | {str(bool(a)).lower()}, {str(bool(b)).lower()} => ({r}, {j})")
    return "\n".join(
        [
            "def captured (a b : Bool) (ma mb s : Bool -> Bool -> Prod Rat Rat) : Prod Rat Rat :=",
            *binding,
            "  match a,b with",
            *arms,
        ]
    )


def split_product(real: Expr, imag: Expr) -> tuple[tuple[Expr, Expr], tuple[Expr, Expr]]:
    """Match the exact-arithmetic complex product in the two captured FMA expressions."""
    match real:
        case ("fma", a, c, ("fneg", ("fmul", b, d))):
            require(imag == ("fma", a, d, ("fmul", b, c)), "inconsistent imaginary FMA")
            return (a, b), (c, d)
        case _:
            raise ValueError("unexpected real FMA")


def slot_pair(coefficients: tuple[Expr, Expr]) -> tuple[int, int]:
    """Recover both original coefficient scalar slots from traced leaves."""
    r, i = coefficients
    require(
        isinstance(r, str)
        and isinstance(i, str)
        and re.fullmatch(r"m\d+", r)
        and re.fullmatch(r"m\d+", i),
        "non-scalar coefficient leaf",
    )
    return int(r[1:]), int(i[1:])


def atlas(text: str, n: int, lanes: int) -> list[list[tuple[int, int]]]:
    """Recover stage selectors only after checking every row/combination trace."""
    table: dict[tuple[int, int, int], tuple[int, int]] = {}
    for row_word in range(1 << n):
        row = tuple((row_word >> k) & 1 for k in range(n))
        traced, result = decode(text, row, lanes)
        for c in reversed(range(1 << n)):
            tail = result
            if c:
                require(all(v[0] == "fadd" for v in result), "swapped or missing accumulation")
                result, tail = [v[1] for v in result], [v[2] for v in result]
            coeff, source = split_product(*tail)
            label = traced.source_slot(c)
            require(source == (f"s{label}r", f"s{label}i"), "wrong complex contribution source")
            for k in reversed(range(n)):
                if k:
                    coeff, slots = split_product(*coeff)
                else:
                    match coeff:
                        case (("fma", 1, r, 0), ("fma", 1, i, 0)):
                            slots = r, i
                        case _:
                            raise ValueError("wrong initial coefficient")
                r = row[k]
                key = k, r, r ^ ((c >> k) & 1)
                pair = slot_pair(slots)
                require(
                    table.setdefault(key, pair) == pair, "coefficient depends on another target"
                )
    return [[table[k, r, c] for r in range(2) for c in range(2)] for k in range(n)]


def emit_atlas(text: str, metadata: Path) -> str:
    """Emit the actual slot table and its proved association to the independent ABI."""
    n, lanes = fused_metadata(metadata)
    rows = atlas(text, n, lanes)
    return f"""
namespace FusedMetal.Wide
abbrev observedTargets : Nat := {n}
abbrev observedLanes : Nat := {lanes}
def observedSlots : List (List (Prod Nat Nat)) := {rows}
theorem observed_slot_binding : observedSlots = abiAtlas observedTargets := by decide

end FusedMetal.Wide
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("msl", type=Path)
    parser.add_argument("--metadata", type=Path)
    opt = parser.parse_args()
    try:
        text = opt.msl.read_text()
        print(emit_atlas(text, opt.metadata) if opt.metadata else emit(text))
    except (KeyError, ValueError, IndexError, TypeError, AttributeError) as error:
        parser.exit(1, f"fused MSL refused: {error}\n")
