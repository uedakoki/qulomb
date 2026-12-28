"""Decode audited NVPTX U32 permutation kernels with their typed registers."""

import re

from effects import GATES, Effects, Expr, block_index, check_gate, parameters, require, unsigned


def decode(text: str, gate: str, lanes: int) -> list[str]:
    """Validate the two exits, metadata, address bytes and extracted effects."""
    header, body = re.sub(r"//[^\n]*", "", text).split("{", 1)
    metadata_bytes = 8 + 8 * GATES[gate] + 8
    sig = re.fullmatch(
        r"\.version 9\.3 \.target sm_89 \.address_size 64 "
        rf"\.visible \.entry (apply_{gate}_kernel_[a-f0-9]+)\( "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_0, "
        r"\.param \.u64 \.ptr \.global \.align 1 \1_param_1, "
        rf"\.param \.align 8 \.b8 \1_param_2\[{metadata_bytes}\] \) "
        rf"\.reqntid 32, {lanes // 32}, 1",
        " ".join(header.split()),
    )
    require(sig, "unexpected NVPTX U32 parameter/geometry signature")
    name = sig[1]
    decl, body = body.strip().split("mov.u32", 1)
    regs = re.fullmatch(
        r"\.reg \.pred %p<(\d+)>; \.reg \.b32 %r<(\d+)>; \.reg \.b64 %rd<(\d+)>;",
        " ".join(decl.split()),
    )
    require(regs, "wrong register declarations")
    limits = dict(zip(("p", "r", "rd"), map(int, regs.groups()), strict=True))
    env = {
        f"%{word}": ("u32", val)
        for word, val in {
            "tid.x": "local_x",
            "tid.y": "local_y",
            "ctaid.x": "x",
            "ctaid.y": "y",
            "ctaid.z": "z",
            "nctaid.x": "nx",
            "nctaid.y": "ny",
        }.items()
    }
    words = {0: "len", **{8 * (i + 1): q for i, q in enumerate(parameters(gate))}}
    effects = Effects()

    def read(val: str, kind: str) -> Expr:
        if kind == "u32" and val.isdecimal():
            return unsigned(val, 32)
        ty, expr = env[val]
        require(ty == kind, f"wrong PTX type for {val}")
        return expr

    def put(reg: str, kind: str, expr: Expr) -> None:
        m = re.fullmatch(r"%(p|r|rd)(\d+)", reg)
        expected = {"u32": "r", "b32": "r", "pred": "p", "byte": "rd", "ptr": "rd"}
        require(
            m and m[1] == expected[kind] and int(m[2]) < limits[m[1]] and reg not in env,
            "invalid register type, name or reassignment",
        )
        env[reg] = kind, expr

    def addr(token: str) -> Expr:
        require(token.startswith("[") and token.endswith("]"), "not a global pointer operand")
        plane, index = read(token[1:-1], "ptr")
        require(plane in ("re", "im") and index is not None, "invalid amplitude address")
        return plane, index

    def walk(code: str, memory: bool) -> None:
        for raw in code.splitlines():
            line = " ".join(raw.split())
            if not line:
                continue
            require(line.endswith(";"), "unterminated instruction")
            op, rest = line[:-1].split(" ", 1)
            dest, *xs = rest.split(", ")
            if op in ("ld.param.b32", "ld.param.b64"):
                (loc,) = xs
                binding = re.fullmatch(rf"\[{name}_param_([012])(?:\+(\d+))?\]", loc)
                require(binding, "wrong parameter binding")
                slot, offset = int(binding[1]), int(binding[2] or 0)
                if op == "ld.param.b32":
                    require(slot == 2 and (offset == 0 or offset in words), "non-position ABI slot")
                    put(dest, "u32", words[offset])
                else:
                    require(memory and slot in (0, 1) and offset == 0, "bad buffer parameter")
                    put(dest, "ptr", ("re" if slot == 0 else "im", None))
            elif op in ("mov.u32", "mov.b32"):
                put(dest, "u32", read(*xs, "u32"))
            elif op == "mad.lo.s32":
                a, b, c = [read(x, "u32") for x in xs]
                put(dest, "u32", ("+", ("*", a, b), c))
            elif op in ("shl.b32", "shr.u32", "and.b32", "or.b32", "xor.b32"):
                a, b = [read(x, "u32") for x in xs]
                symbol = {"shl": "<<", "shr": ">>", "and": "&", "or": "|", "xor": "^"}[
                    op.split(".")[0]
                ]
                put(dest, "u32", (symbol, a, b))
            elif op in ("setp.ge.u32", "setp.ne.b32"):
                a, b = [read(x, "u32") for x in xs]
                put(dest, "pred", (">=" if op == "setp.ge.u32" else "!=", a, b))
            elif op in ("not.pred", "or.pred"):
                require(len(xs) == (1 if op == "not.pred" else 2), "invalid predicate arity")
                put(dest, "pred", (op.split(".")[0], *(read(x, "pred") for x in xs)))
            elif op == "mul.wide.u32":
                a, b = [read(x, "u32") for x in xs]
                require(memory and b == 4, "wrong f32 address byte scale")
                put(dest, "byte", a)
            elif op == "add.s64":
                a, b = xs
                base, index = read(a, "ptr")
                require(memory and index is None, "invalid arithmetic on buffer")
                put(dest, "ptr", (base, read(b, "byte")))
            elif op == "ld.global.b32":
                (src,) = xs
                require(memory, "read before count/ownership checks")
                put(dest, "b32", effects.load(addr(src)))
            elif op == "st.global.b32":
                (src,) = xs
                require(memory, "write before count/ownership checks")
                effects.store(addr(dest), read(src, "b32"))
            else:
                raise ValueError(f"unknown PTX instruction: {op}")

    program = re.fullmatch(
        r"(.*?)@(%p\d+) bra\s+(\$\w+);(.*?)@(%p\d+) bra\s+\3;"
        r"(.*?)\3:\s*ret;\s*}",
        "mov.u32" + body,
        re.S,
    )
    require(program, "unexpected NVPTX control flow")
    walk(program[1], False)
    lane = "local_x" if lanes == 32 else ("|", ("<<", "local_y", 5), "local_x")
    index = ("|", ("<<", block_index(), lanes.bit_length() - 1), lane)
    require(read(program[2], "pred") == (">=", index, "len"), "wrong unsigned count guard")
    walk(program[4], False)
    check_gate(gate, index, read(program[5], "pred"), exit_predicate=True)
    walk(program[6], True)
    return effects.lower(gate, index)
