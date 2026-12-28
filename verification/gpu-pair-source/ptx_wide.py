"""Decode the offline sm_89 U64 single-pair specialization with grid constants."""

import argparse
import re
from pathlib import Path

from ptx import Expr, emit_rows, render, require, term


def effects(text: str, lanes: int) -> list[Expr]:
    """Bind the exact guard, address/effect sequence and the four rational rows."""
    require(lanes in (32, 256), "unreviewed lane count")
    header, body = re.sub(r"//[^\n]*", "", text).split("{", 1)
    entry = re.fullmatch(
        r"\.version 9\.3 \.target sm_89 \.address_size 64 "
        r"\.visible \.entry (apply_single_qubit_kernel_[a-f0-9]+)\( "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_0, "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_1, "
        r"\.param \.align 8 \.b8 \1_param_2\[64\] \) "
        rf"\.reqntid 32, {lanes // 32}, 1",
        " ".join(header.split()),
    )
    require(entry, "unexpected NVPTX/U64 pair signature")
    name = entry[1]
    decl, program = body.strip().removesuffix("}").split("mov.u32", 1)
    regs = re.fullmatch(
        r"\.reg \.pred %p<(\d+)>; \.reg \.b32 %r<(\d+)>; \.reg \.b64 %rd<(\d+)>;",
        " ".join(decl.split()),
    )
    require(regs, "wrong register declarations")
    bounds = dict(zip(("p", "r", "rd"), map(int, regs.groups()), strict=True))
    env = {
        f"%{key}": ("u32", key)
        for key in ("tid.x", "tid.y", "ctaid.x", "ctaid.y", "ctaid.z", "nctaid.x", "nctaid.y")
    }
    fields = {
        0: ("u64", "count"),
        40: ("u64", "stride"),
        **{8 + 4 * i: ("f32", f"c{i}") for i in range(8)},
    }
    reads, writes = [], []

    def get(token: str, kind: str) -> Expr:
        if token.isdecimal() and kind in ("u32", "u64"):
            require(int(token) < 2 ** int(kind[1:]), "invalid integer literal")
            return int(token)
        actual, value = env[token]
        require(actual == kind, f"bad type for {token}: expected {kind}")
        return value

    def put(reg: str, kind: str, value: Expr) -> None:
        m = re.fullmatch(r"%(p|r|rd)(\d+)", reg)
        expected = {"u32": "r", "u64": "rd", "ptr": "rd", "f32": "r", "pred": "p"}
        require(
            m and m[1] == expected[kind] and int(m[2]) < bounds[m[1]] and reg not in env,
            f"wrong or reused register {reg}",
        )
        env[reg] = kind, value

    def address(token: str) -> Expr:
        require(token.startswith("[") and token.endswith("]"), "bad address")
        return get(token[1:-1], "ptr")

    def walk(stmts: str, active: bool) -> None:
        for line in stmts.splitlines():
            line = " ".join(line.split())
            if not line:
                continue
            require(line.endswith(";"), "missing delimiter")
            op, args = line[:-1].split(" ", 1)
            if op == "ld.param.v2.b32":
                m = re.fullmatch(rf"\{{(%r\d+), (%r\d+)\}}, \[{name}_param_2\+(8|16|24|32)\]", args)
                require(active and m, "bad vector coefficient binding")
                o = int(m[3])
                put(m[1], *fields[o])
                put(m[2], *fields[o + 4])
                continue
            dest, *xs = args.split(", ")
            if op == "ld.param.b64":
                m = re.fullmatch(rf"\[{name}_param_(0|1|2)(\+40)?\]", xs[0])
                require(m and len(xs) == 1, "invalid ABI slot")
                if m[1] != "2":
                    require(active and not m[2], "address binding outside guard")
                    put(dest, "ptr", ("real" if m[1] == "0" else "imag", 0))
                else:
                    require(active == bool(m[2]), "scalar outside intended region")
                    put(dest, *fields[40 if m[2] else 0])
            elif op in ("mov.u32", "cvt.u64.u32", "cvt.u32.u64"):
                initial, final, tag = {
                    "mov.u32": ("u32", "u32", None),
                    "cvt.u64.u32": ("u32", "u64", "widen"),
                    "cvt.u32.u64": ("u64", "u32", "narrow"),
                }[op]
                value = get(*xs, initial)
                put(dest, final, (tag, value) if tag else value)
            elif op in ("setp.ge.u64", "setp.ne.b64", "and.b64"):
                left = get(xs[0], "u64")
                if op == "and.b64":
                    require(active and xs[1] == "-4294967296", "not the high-word test")
                    put(dest, "u64", ("high_bits", left))
                else:
                    put(
                        dest,
                        "pred",
                        ("uge" if op == "setp.ge.u64" else "ne", left, get(xs[1], "u64")),
                    )
            elif op == "add.s64" and env[xs[0]][0] == "ptr":
                a, offset = get(xs[0], "ptr")
                put(dest, "ptr", (a, term("add", offset, get(xs[1], "u64"))))
            elif op in ("ld.global.b32", "st.global.b32"):
                require(active, "unguarded amplitude effect")
                if op == "ld.global.b32":
                    require(not writes, "read after first amplitude store")
                    reads.append(address(xs[0]))
                    put(dest, "f32", f"a{len(reads) - 1}")
                else:
                    writes.append((address(dest), get(xs[0], "f32")))
            elif op in ("mul.rn.f32", "mul.f32", "neg.f32", "fma.rn.f32"):
                fn, arity = {"mul": ("fmul", 2), "neg": ("fneg", 1), "fma": ("fma", 3)}[
                    op.split(".")[0]
                ]
                require(active and len(xs) == arity, "bad floating instruction")
                put(dest, "f32", term(fn, *(get(x, "f32") for x in xs)))
            else:
                typ, kind, sym = {
                    "add.s64": ("u64", "u64", "add"),
                    "mul.lo.s64": ("u64", "u64", "mul"),
                    "sub.s64": ("u64", "u64", "sub"),
                    "mad.lo.s64": ("u64", "u64", "mad"),
                    "shl.b64": ("u64", "u64", "shl"),
                    "or.b64": ("u64", "u64", "or"),
                    "shl.b32": ("u32", "u32", "shl"),
                    "or.b32": ("u32", "u32", "or"),
                    "mul.wide.u32": ("u32", "u64", "wide_mul"),
                    "max.u64": ("u64", "u64", "max"),
                    "div.u64": ("u64", "u64", "div"),
                    "div.u32": ("u32", "u32", "div"),
                }[op]
                require(len(xs) == (3 if sym == "mad" else 2), "wrong integer arity")
                a, b, *c = [get(x, typ) for x in xs]
                if sym == "shl":
                    require(isinstance(b, int) and b < int(typ[1:]), "bad shift")
                put(dest, kind, term("add", term("mul", a, b), c[0]) if c else term(sym, a, b))

    program = "mov.u32" + program
    pattern = (
        r"(.*?)@(%p\d+) bra\s+(\$\w+);(.*?)@!(%p\d+) bra\s+(\$\w+);"
        r"(.*?)bra.uni\s+(\$\w+);\s*\6:(.*?)\8:(.*?)\3:\s*ret;\s*"
    )
    m = re.fullmatch(pattern, program, re.S)
    require(m and len({m[3], m[6], m[8]}) == 3, "unexpected guard, division join or return")
    walk(m[1], False)
    block = (
        "add",
        (
            "mul",
            ("add", ("wide_mul", "nctaid.y", "ctaid.z"), ("widen", "ctaid.y")),
            ("widen", "nctaid.x"),
        ),
        ("widen", "ctaid.x"),
    )
    lane = "tid.x" if lanes == 32 else ("or", ("shl", "tid.y", 5), "tid.x")
    j = ("or", ("shl", block, lanes.bit_length() - 1), ("widen", lane))
    require(get(m[2], "pred") == ("uge", j, "count"), "wrong unsigned guard or grid")
    walk(m[4], True)
    stride = "stride"
    d = ("max", stride, 1)
    require(
        not reads and not writes and get(m[5], "pred") == ("ne", ("high_bits", ("or", j, d)), 0),
        "wrong fast division guard",
    )
    start = env.copy()
    walk(m[7], True)
    q = ("div", j, d)
    new = env.keys() - start.keys()
    require(len(new) == 1, "wrong wide division branch")
    quotient = next(iter(new))
    require(get(quotient, "u64") == q and not reads and not writes, "wrong wide quotient")
    env = start.copy()
    walk(m[9], True)
    require(
        get(quotient, "u64") == ("widen", ("div", ("narrow", j), ("narrow", d)))
        and not reads
        and not writes,
        "wrong narrow quotient",
    )
    # The fast branch only runs when both arguments have zero high limbs.
    # Drop branch-local registers, then join at the checked quotient.
    env = start
    put(quotient, "u64", q)
    walk(m[10], True)
    rem = ("sub", j, ("mul", q, d))
    i0 = ("add", ("shl", ("mul", q, stride), 1), rem)
    lo = ("shl", i0, 2)
    hi = ("add", lo, ("shl", stride, 2))
    io = [("real", lo), ("imag", lo), ("real", hi), ("imag", hi)]
    require(reads == io and [addr for addr, _ in writes] == io, "wrong byte offsets or effects")
    return [value for _, value in writes]


def decode(text: str, lanes: int) -> list[str]:
    """Render the checked stores under exact rational arithmetic."""
    return [render(value) for value in effects(text, lanes)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    parser.add_argument("lanes", type=int, choices=(32, 256))
    args = parser.parse_args()
    try:
        emit_rows(decode(args.ptx.read_text(), args.lanes))
    except (KeyError, ValueError, IndexError, AttributeError) as error:
        parser.exit(1, f"U64 PTX refused: {error}\n")
