"""Lower the captured one-dimensional NVPTX/U32 single-pair path.

This is deliberately a partial decoder. An unsupported declaration, operation,
control-flow shape, type or unproved address expression is an error. Float
operations are emitted in an exact Rat model; this does not estimate device
roundoff (including fused rounding), or validate the JIT's machine code.
"""

import argparse
import re
from pathlib import Path

type Expr = int | str | tuple[Expr, ...]


def require(condition: object, detail: str) -> None:
    """Fail closed on an unrecognised or mismatched operation."""
    if not condition:
        raise ValueError(detail)


def term(op: str, *args: Expr) -> Expr:
    """Form a symbolic operation, eliminating only neutral zeros."""
    if op in ("add", "mul", "fadd", "fmul") and 0 in args:
        return (args[0] or args[1]) if op in ("add", "fadd") else 0
    return (op, *args)


def render(expr: Expr) -> str:
    """Emit the exact rational interpretation of a checked float expression."""
    if isinstance(expr, (int, str)):
        return str(expr)
    op, x, *ys = expr
    if op == "fneg":
        return f"(-{render(x)})"
    if op == "fma":
        y, z = ys
        return f"(({render(x)} * {render(y)}) + {render(z)})"
    if op in ("fmul", "fadd"):
        (y,) = ys
        return f"({render(x)} {'*' if op == 'fmul' else '+'} {render(y)})"
    raise ValueError(f"cannot lower {expr!r} to exact arithmetic")


def effects(text: str) -> list[Expr]:
    """Decode the checked effect rows without erasing their FMA nodes."""
    text = re.sub(r"//[^\n]*", "", text)
    header, body = text.split("{", 1)
    require(body.rstrip().endswith("}"), "missing entry end")
    normalized = " ".join(header.split())
    signature = (
        r"\.version 9\.3 \.target sm_89 \.address_size 64 "
        r"\.visible \.entry (apply_single_qubit_kernel_[a-f0-9]+)\( "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_0, "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_1, "
        r"\.param \.align 8 \.b8 \1_param_2\[56\] \) "
        r"\.reqntid 32, 1, 1"
    )
    header_match = re.fullmatch(signature, normalized)
    require(header_match, "unexpected NVPTX/U32 pair signature")
    name = header_match[1]
    addresses = {
        "%tid.x": ("u32", "lane"),
        "%ctaid.x": ("u32", "block"),
        "%ctaid.y": ("u32", 0),
        "%ctaid.z": ("u32", 0),
        "%nctaid.x": ("u32", "blocks"),
        "%nctaid.y": ("u32", 1),
    }
    words = {
        0: ("u32", "count"),
        40: ("u32", "stride"),
        44: ("u32", "high"),
        **{8 + 4 * i: ("f32", f"c{i}") for i in range(8)},
    }
    declared = {}
    reads = []
    writes = []
    guard = None
    exit_label = None
    ended = False
    instructions = 0

    def operand(token: str, kind: str) -> Expr:
        if kind == "u32" and token.isdecimal():
            value = int(token)
            require(value < 2**32, f"u32 literal: {token}")
            return value
        actual, value = addresses[token]
        require(actual == kind, f"{token}: wanted {kind} not {actual}")
        return value

    def put(reg: str, kind: str, value: Expr) -> None:
        require(reg not in addresses, f"reassigned {reg}")
        prefix, index = re.fullmatch(r"%([a-z]+)(\d+)", reg).groups()
        width = {"u32": "b32", "f32": "b32", "b64": "b64", "ptr": "b64", "pred": "pred"}[kind]
        actual, bound = declared[prefix]
        require(actual == width and int(index) < bound, f"{reg}: wrong register type")
        addresses[reg] = (kind, value)

    def pair_address(token: str) -> tuple[Expr, Expr]:
        require(token.startswith("[") and token.endswith("]"), f"expected address: {token}")
        base, index = operand(token[1:-1], "ptr")
        require(base in ("real", "imag"), f"unrecognised memory: {token}")
        return base, index

    for raw in body.rstrip()[:-1].splitlines():
        line = " ".join(raw.split())
        if not line:
            continue
        require(not ended, "instruction after return")
        if line.startswith(".reg "):
            require(instructions == 0, "register declaration inside entry")
            reg = re.fullmatch(r"\.reg \.(pred|b32|b64) %([a-z]+)<(\d+)>;", line)
            require(reg and reg[2] not in declared, "invalid register declaration")
            declared[reg[2]] = (reg[1], int(reg[3]))
            continue
        if line.endswith(":"):
            require(guard, "label before guard")
            require(line == f"{guard}:" and not exit_label, "unexpected control label")
            exit_label = line
            continue
        require(line.endswith(";"), f"no instruction delimiter: {line}")
        line = line[:-1]
        instructions += 1
        if exit_label:
            require(line == "ret", "out-of-range lane must only return")
            ended = True
            continue
        pred = re.fullmatch(r"@(%p\d+) bra (\$[A-Za-z_0-9]+)", line)
        if pred:
            require(not guard and not reads and not writes, "guard must dominate global IO")
            word = operand(pred[1], "pred")
            j = ("or", ("shl", "block", 5), "lane")
            require(
                word == ("uge", j, "count"), f"not the unsigned j >= pair_count guard: {word!r}"
            )
            guard = pred[2]
            continue
        op, items = line.split(" ", 1)
        if op == "ld.param.v2.b32":
            pair_load = re.fullmatch(r"\{(%r\d+), (%r\d+)\}, \[(\w+)\+(\d+)\]", items)
            require(pair_load and pair_load[3] == f"{name}_param_2", "wrong vector scalar block")
            offset = int(pair_load[4])
            require(offset in (8, 16, 24, 32), "wrong vector coefficient offset")
            put(pair_load[1], *words[offset])
            put(pair_load[2], *words[offset + 4])
            continue
        args = [a.strip() for a in items.split(",")]
        dest, *operands = args
        if op in ("ld.param.b32", "ld.param.b64"):
            (location,) = operands
            slot = re.fullmatch(rf"\[{name}_param_(\d)(?:\+(\d+))?\]", location)
            require(slot, "wrong scalar argument")
            section, byte = int(slot[1]), int(slot[2] or 0)
            if op == "ld.param.b32":
                require(
                    section == 2 and byte in words and words[byte][0] == "u32", "not an i32 field"
                )
                put(dest, *words[byte])
            else:
                require(section in (0, 1) and byte == 0, "bad 64-bit buffer slot")
                put(dest, "ptr", ("real" if section == 0 else "imag", None))
        elif op == "mov.u32":
            put(dest, "u32", operand(*operands, "u32"))
        elif op in {
            "mad.lo.s32",
            "shl.b32",
            "or.b32",
            "setp.ge.u32",
            "max.u32",
            "div.u32",
            "mul.lo.s32",
            "sub.s32",
            "add.s32",
        }:
            xs = [operand(x, "u32") for x in operands]
            if op == "div.u32":
                require(
                    guard and xs[1] == ("max", "stride", 1),
                    "unproved divisor or division before guard",
                )
            if op == "shl.b32":
                require(isinstance(xs[1], int) and xs[1] < 32, "invalid u32 shift")
            if op == "mad.lo.s32":
                a, b, c = xs
                value = term("add", term("mul", a, b), c)
            else:
                a, b = xs
                code = op.split(".")[0]
                value = term("uge" if code == "setp" else code, a, b)
            put(dest, "pred" if op == "setp.ge.u32" else "u32", value)
        elif op == "mul.wide.u32":
            index, size = [operand(x, "u32") for x in operands]
            require(size == 4, "f32 byte size must be 4")
            put(dest, "b64", index)
        elif op == "add.s64":
            a, b = operands
            base, index = operand(a, "ptr")
            require(index is None, "adding to a computed pointer")
            put(dest, "ptr", (base, operand(b, "b64")))
        elif op == "ld.global.b32":
            (slot,) = operands
            require(guard and not writes, "amplitude read is not before all amplitude writes")
            address = pair_address(slot)
            reads.append(address)
            put(dest, "f32", f"a{len(reads) - 1}")
        elif op == "st.global.b32":
            (value,) = operands
            require(guard, "amplitude write outside guard")
            writes.append((pair_address(dest), operand(value, "f32")))
        elif op in ("mul.rn.f32", "mul.f32", "neg.f32", "fma.rn.f32"):
            fn, arity = {"mul": ("fmul", 2), "neg": ("fneg", 1), "fma": ("fma", 3)}[
                op.split(".")[0]
            ]
            require(guard and len(operands) == arity, "malformed float op")
            put(dest, "f32", term(fn, *(operand(x, "f32") for x in operands)))
        else:
            raise ValueError(f"unrecognised PTX instruction: {op}")
    require(ended, "unterminated entry")
    j = ("or", ("shl", "block", 5), "lane")
    s = "stride"
    divisor = ("max", s, 1)
    q = ("div", j, divisor)
    rem = ("sub", j, ("mul", q, divisor))
    i0 = ("add", ("shl", ("mul", s, q), 1), rem)
    i1 = ("add", i0, s)
    io = [("real", i0), ("imag", i0), ("real", i1), ("imag", i1)]
    require(
        reads == io and [addr for addr, _ in writes] == io, "wrong peer, buffer, or effect ordering"
    )
    return [value for _, value in writes]


def _decode(text: str) -> list[str]:
    return [render(value) for value in effects(text)]


def emit_rows(rows: list[str]) -> None:
    """Give Lean four definitions from the checked generated stores."""
    for i, row in enumerate(rows):
        names = ["a0", "a1", "a2", "a3", "c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"]
        binders = " ".join(x if re.search(rf"\b{x}\b", row) else f"_{x}" for x in names)
        print(f"def capturedRow{i} ({binders} : Rat) : Rat :=")
        print(f"  {row}")


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ptx", type=Path)
    args = parser.parse_args()
    try:
        rows = _decode(args.ptx.read_text())
    except (KeyError, AttributeError, ValueError) as error:
        parser.exit(1, f"PTX refused: {error}\n")
    emit_rows(rows)


if __name__ == "__main__":
    _main()
