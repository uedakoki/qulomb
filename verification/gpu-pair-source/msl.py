"""Check the captured U32 and offline U64 Metal one-pair specializations."""

import argparse
import re
from pathlib import Path

from ptx import Expr, emit_rows, render, require, term


def grid_builtins(
    arguments: str, reserved: set[str], *, wide: bool = False
) -> dict[str, tuple[str, Expr]]:
    """Bind the three typed Metal builtins by attribute, not parameter order."""
    gt = {
        "threadgroups_per_grid": ("uint3", ("blocks", 1, 1)),
        "threadgroup_position_in_grid": ("uint3", ("block", 0, 0)),
        "thread_index_in_threadgroup": ("uint32_t", "lane"),
    }
    if wide:
        gt["threadgroups_per_grid"] = ("uint3", ("groups_x", "groups_y", "groups_z"))
        gt["threadgroup_position_in_grid"] = ("uint3", ("block_x", "block_y", "block_z"))
    env = {}
    got = set()
    for builtin in arguments.split(", "):
        tag = re.fullmatch(r"(uint3|uint32_t) const (\w+) \[\[(\w+)\]\]", builtin)
        require(tag, "wrong Metal builtin declaration")
        kind, arg, attr = tag.groups()
        require(attr not in got and arg not in reserved and arg not in env, "repeated builtin")
        actual, val = gt[attr]
        require(actual == kind, "wrong Metal builtin type")
        got.add(attr)
        env[arg] = kind, val
    require(got == set(gt), "missing builtin")
    return env


def effects(text: str, wide_lanes: int | None = None) -> list[Expr]:
    """Decode the actually stored scalar expressions, retaining FMA nodes."""
    text = re.sub(r"//[^\n]*", "", text)
    wide = wide_lanes is not None
    require(wide_lanes in (None, 32, 256), "unreviewed lane count")
    word = "uint64_t" if wide else "uint32_t"
    header, body = text.split(
        f"[[max_total_threads_per_threadgroup({max(64, wide_lanes or 0)})]]", 1
    )
    norm = " ".join(header.split())
    prefix = (
        "#include <metal_stdlib> using namespace metal; "
        "typedef unsigned int uint32_t; typedef unsigned char uint8_t; "
        "typedef unsigned short uint16_t; typedef unsigned long int uint64_t; "
        "typedef signed char int8_t; typedef signed short int16_t; "
        "typedef signed int int32_t; typedef signed long int int64_t; "
        f"struct info_st {{ {word} scalars_usize[{1 if wide else 2}]; float scalars_f32[8]; "
        f"uint32_t scalars_u32[2];{word} static_meta[2]; }};"
    )
    require(norm == prefix, "unsupported Metal scalar/header types or layout")
    name, region = body.split("{", 1)
    n = " ".join(name.split())
    header_pattern = (
        r"\[\[kernel\]\] void apply_single_qubit_kernel_[a-f0-9]+"
        r"\(device float \* const (\w+) \[\[buffer\(0\)\]\], "
        r"device float \* const (\w+) \[\[buffer\(1\)\]\], "
        r"constant info_st const\* const (\w+), (.*)\)"
    )
    sig = re.fullmatch(header_pattern, n)
    require(sig, "unsupported Metal entry signature")
    real, imag, info, builtins = sig.groups()
    require(len({real, imag, info}) == 3, "aliased parameter names")
    env = grid_builtins(builtins, {real, imag, info}, wide=wide)
    bound = {
        "scalars_usize": (word, ["count"]),
        "scalars_u32": ("uint32_t", ["stride", "high"]),
        "scalars_f32": ("float", [f"c{i}" for i in range(8)]),
    }
    refs = {real: "real", imag: "imag"}
    reserved = {real, imag, info}
    reads, writes = [], []
    stride = ("or", ("widen", "stride"), ("shl", ("widen", "high"), 32))
    if not wide:
        stride = ("narrow", stride)

    def put(var: str, kind: str, value: Expr) -> None:
        require(var not in reserved and var not in env, f"redeclared {var}")
        env[var] = kind, value

    def read(token: str, kind: str) -> Expr:
        if kind in ("uint32_t", "uint64_t") and token.isdecimal():
            v = int(token)
            require(v < 2 ** int(kind[4:6]), "integer literal exceeds type")
            return v
        actual, value = env[token]
        require(actual == kind, f"expected {kind}, got {actual} for {token}")
        return value

    def evaluate(expr: str, kind: str, active: bool) -> Expr:
        if expr.isidentifier() or expr.isdecimal():
            return read(expr, kind)
        m = re.fullmatch(r"(\w+)\[(\d+)\]", expr)
        if m:
            require(kind == "uint32_t", "grid lane must be u32")
            return read(m[1], "uint3")[int(m[2])]
        if expr.startswith(f"{arg}."):
            field, pos = re.fullmatch(rf"{arg}\.(\w+)\[(\d+)\]", expr).groups()
            actual, values = bound[field]
            require(actual == kind, "mismatching scalar block field")
            return values[int(pos)]
        m = re.fullmatch(r"(uint32_t|uint64_t)\((\w+)\)", expr)
        if m:
            src, value = env[m[2]]
            require(kind == m[1] and src in ("uint32_t", "uint64_t"), "unknown cast")
            if src == kind:
                return value
            return (("widen" if kind == "uint64_t" else "narrow"), value)
        m = re.fullmatch(r"(\w+) (\+|\*|/|%|<<|\||>=) (\w+)", expr)
        if m:
            a, op, b = m.groups()
            if op == ">=":
                require(kind == "bool" and not active, "invalid branch expression")
                return ("uge", read(a, word), read(b, word))
            require(kind in ("uint32_t", "uint64_t", "float"), "unrecognised arithmetic type")
            require(kind != "float" or (active and op in ("+", "*")), "illegal float arithmetic")
            require(active or op not in ("/", "%"), "division before guard")
            code = {
                "+": "fadd" if kind == "float" else "add",
                "*": "fmul" if kind == "float" else "mul",
                "/": "div",
                "%": "rem",
                "<<": "shl",
                "|": "or",
            }[op]
            x, y = read(a, kind), read(b, kind)
            if op in ("/", "%"):
                require(y == stride, "division or remainder must use the admitted stride")
            if op == "<<":
                require(kind != "float" and isinstance(y, int) and y < int(kind[4:6]), "bad shift")
            return term(code, x, y)
        m = re.fullmatch(r"fma\((\w+), (\w+), (\w+)\)", expr)
        if m:
            require(active and kind == "float", "invalid fma")
            return term("fma", *(read(x, kind) for x in m.groups()))
        if expr.startswith("-"):
            require(active and kind == "float", "invalid negation")
            return term("fneg", read(expr[1:], kind))
        if expr.startswith("*"):
            require(active and kind == "float" and not writes, "read is not before all writes")
            addr = read(expr[1:], "ptr")
            reads.append(addr)
            return f"a{len(reads) - 1}"
        raise ValueError(f"unrecognised Metal expression: {expr}")

    region = " ".join(region.split())
    prefix_pattern = (
        rf"constant {word} const\* const (\w+) ="
        rf" reinterpret_cast<constant {word} const\*>\({info} \+ 1\); "
        rf"constant info_st& (\w+) = \*{info}; "
        r"bool (\w+) = true; thread bool \* (\w+) = &(\w+);"
    )
    meta = re.match(prefix_pattern, region)
    require(meta and meta[3] == meta[5], "unsupported scalar pointer or initial guard")
    dyn, arg, flagcell, flagptr, _ = meta.groups()
    require(
        len({dyn, arg, flagcell, flagptr}) == 4
        and not {dyn, arg, flagcell, flagptr} & {real, imag, info, *env},
        "aliased metadata",
    )
    reserved.update((dyn, arg, flagcell, flagptr))
    i = re.fullmatch(
        rf" *(.*?)if\((\w+)\) {{ bool const (\w+) = false; \*{flagptr} = \3; }} "
        rf"bool const (\w+) = \*{flagptr}; if\(\4\) {{ (.*?) }} return; }}",
        region[meta.end() :],
    )
    require(i, "only one early-return flag and one active body are supported")

    def walk(statements: str, active: bool) -> None:
        require(statements.rstrip().endswith(";"), "missing statement delimiter")
        for st in statements.rstrip()[:-1].split(";"):
            st = st.strip()
            addr = re.fullmatch(r"device float \* const (\w+) = &(\w+)\[(\w+)\]", st)
            if addr:
                require(active, "unprotected data pointer")
                put(addr[1], "ptr", (refs[addr[2]], read(addr[3], word)))
                continue
            store = re.fullmatch(r"\*(\w+) = (\w+)", st)
            if store:
                require(active, "unprotected global write")
                writes.append((read(store[1], "ptr"), read(store[2], "float")))
                continue
            a = re.fullmatch(r"(uint32_t|uint64_t|float|bool) const (\w+) = (.*)", st)
            require(a, f"unrecognised Metal statement: {st}")
            put(a[2], a[1], evaluate(a[3], a[1], active))

    walk(i[1], False)
    j = ("add", ("mul", "block", 32), "lane")
    if wide:
        bx, by, bz, gx, gy, lane = (
            ("widen", key)
            for key in ("block_x", "block_y", "block_z", "groups_x", "groups_y", "lane")
        )
        block = ("add", ("add", ("mul", ("mul", bz, gy), gx), ("mul", by, gx)), bx)
        j = ("add", ("mul", block, wide_lanes), lane)
    require(read(i[2], "bool") == ("uge", j, "count"), "incorrect unsigned logical pair guard")
    walk(i[5], True)
    i0 = ("add", ("mul", ("div", j, stride), ("mul", stride, 2)), ("rem", j, stride))
    i1 = ("add", i0, stride)
    io = [("real", i0), ("imag", i0), ("real", i1), ("imag", i1)]
    require(
        reads == io and [addr for addr, _ in writes] == io,
        "wrong stride, component or memory-effect sequence",
    )
    return [value for _, value in writes]


def _decode(text: str, wide_lanes: int | None = None) -> list[str]:
    return [render(value) for value in effects(text, wide_lanes)]


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("msl", type=Path)
    parser.add_argument("--wide-lanes", type=int, choices=(32, 256))
    args = parser.parse_args()
    try:
        rows = _decode(args.msl.read_text(), args.wide_lanes)
    except (KeyError, ValueError, IndexError, AttributeError) as error:
        parser.exit(1, f"MSL refused: {error}\n")
    emit_rows(rows)


if __name__ == "__main__":
    _main()
