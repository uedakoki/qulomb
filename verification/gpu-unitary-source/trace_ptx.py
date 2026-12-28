"""Trace only the pinned UnitaryMatrix PTX instruction subset, no GPU/JIT."""

import re
from collections.abc import Callable

PLANES = [
    "input.re",
    "input.im",
    "output.re",
    "output.im",
    "matrix.re",
    "matrix.im",
    "masks.low",
    "masks.high",
]


type Grid = tuple[int, int, int, int, int, int]
type Scalars = tuple[int, int, int]
type Memory = Callable[[str, int], int | float]
type Event = tuple[str, str, int] | tuple[str, str, int, float]
type Runner = Callable[[Grid, Scalars, Memory, int | None], list[Event]]


def run(
    text: str,
    width: int,
    grid: Grid,
    scalars: Scalars,
    memory: Memory,
    read_limit: int | None = None,
) -> list[Event]:
    """Execute the bounded test trace with width-aware integer operations."""
    header, body = re.sub(r"//[^\n]*", "", text).split("{", 1)
    pointer = r"\.param \.u64 \.ptr \.global \.align 1 \1_param_"
    if not (
        sig := re.fullmatch(
            r"\.version 9\.3 \.target sm_89 \.address_size 64 "
            r"\.visible \.entry (apply_unitary_kernel_[a-f0-9]+)\( "
            + "".join(pointer + str(i) + ", " for i in range(8))
            + rf"\.param \.align 8 \.b8 \1_param_8\[{48 if width == 32 else 88}\] \) "
            r"\.reqntid 32, 1, 1",
            " ".join(header.split()),
        )
    ):
        raise ValueError("wrong complete unitary parameter binding or launch geometry")
    name = sig[1]
    decl, body = body.strip().split("mov.u32", 1)
    if not (
        regs := re.fullmatch(
            r"\.reg \.pred %p<(\d+)>; \.reg \.b32 %r<(\d+)>; \.reg \.b64 %rd<(\d+)>;",
            " ".join(decl.split()),
        )
    ):
        raise ValueError("wrong register declarations")
    limits = dict(zip(("p", "r", "rd"), map(int, regs.groups()), strict=True))
    code = []
    labels = {}
    for line in ("mov.u32" + body).strip().removesuffix("}").splitlines():
        line = " ".join(line.split())
        if not line or line == '.pragma "nounroll";':
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(code)
        elif line.endswith(";"):
            code.append(line[:-1])
        else:
            raise ValueError(f"unexpected PTX line: {line}")
    env: dict[str, int | float] = dict(
        zip(
            ("%tid.x", "%ctaid.x", "%ctaid.y", "%ctaid.z", "%nctaid.x", "%nctaid.y"),
            grid,
            strict=True,
        )
    )
    bases = {i: (i + 1) << 56 for i in range(8)}
    trace: list[Event] = []

    def value(token: str) -> int | float:
        if token == "0f00000000":
            return 0.0
        return env[token] if token.startswith("%") else int(token)

    def addr(token: str) -> tuple[str, int]:
        if not (m := re.fullmatch(r"\[(%rd\d+)(?:\+(-?\d+))?\]", token)):
            raise ValueError(f"bad global address: {token}")
        base = value(m[1])
        if not isinstance(base, int):
            raise ValueError("non-integer pointer base")
        byte = base + int(m[2] or 0)
        plane, loc = divmod(byte, 1 << 56)
        if not 1 <= plane <= 8 or loc % 4:
            raise ValueError(f"bad aligned buffer address: {byte}")
        return PLANES[plane - 1], loc // 4

    def put(dest: str, val: int | float) -> None:
        m = re.fullmatch(r"%(rd|r|p)(\d+)", dest)
        if not m or int(m[2]) >= limits[m[1]]:
            raise ValueError(f"invalid register: {dest}")
        env[dest] = val

    pc = 0
    for _ in range(2_000_000):
        line = code[pc]
        pc += 1
        if line.startswith("@"):
            pred, line = line.split(" ", 1)
            if bool(value(pred.removeprefix("@").removeprefix("!"))) == pred.startswith("@!"):
                continue
        if line == "ret":
            return trace
        op, operands = line.split(" ", 1)
        if op in ("bra", "bra.uni"):
            pc = labels[operands]
            continue
        dest, _, rest = operands.partition(", ")
        if op.startswith("ld.param."):
            if not (par := re.fullmatch(rf"(.*), \[{name}_param_([0-8])(?:\+(\d+))?\]", operands)):
                raise ValueError(f"invalid parameter read: {operands}")
            bank, offset = int(par[2]), int(par[3] or 0)
            if bank < 8 and offset == 0 and op == "ld.param.b64":
                put(par[1], bases[bank])
            elif bank == 8 and offset % (width // 8) == 0:
                item = offset // (width // 8)
                if op == f"ld.param.b{width}":
                    put(par[1], scalars[item])
                elif op == "ld.param.v2.b32" and width == 32:
                    a, b = par[1].removeprefix("{").removesuffix("}").split(", ")
                    put(a, scalars[item])
                    put(b, scalars[item + 1])
                else:
                    raise ValueError("wrong parameter scalar width")
            else:
                raise ValueError("wrong parameter binding")
            continue
        if op == "ld.global.nc.b32":
            plane, elem = addr(rest)
            trace.append(("read", plane, elem))
            if read_limit is not None and len(trace) == read_limit:
                return trace
            put(dest, memory(plane, elem))
            continue
        if op == "st.global.b32":
            plane, elem = addr(dest)
            trace.append(("write", plane, elem, value(rest)))
            continue
        mnemonic, _, ty = op.partition(".")
        xs = tuple(value(x) for x in rest.split(", "))
        if op in ("neg.f32", "mul.f32", "mul.rn.f32", "add.f32", "fma.rn.f32"):
            # Fixtures use small dyadic products and sums; no IEEE claim is made.
            v = {
                "neg": lambda a: -a,
                "mul": lambda a, b: a * b,
                "add": lambda a, b: a + b,
                "fma": lambda a, b, c: a * b + c,
            }[mnemonic](*xs)
        elif op in (
            "setp.ge.u32",
            "setp.ge.u64",
            "setp.lt.u32",
            "setp.lt.u64",
            "setp.ne.b32",
            "setp.ne.b64",
            "setp.eq.b32",
            "setp.eq.b64",
        ):
            v = {
                "ge": lambda a, b: a >= b,
                "lt": lambda a, b: a < b,
                "ne": lambda a, b: a != b,
                "eq": lambda a, b: a == b,
            }[ty.split(".")[0]](*xs)
        else:
            operations = {
                "mov.u32": lambda a: a,
                "mov.b32": lambda a: a,
                "mov.b64": lambda a: a,
                "cvt.u64.u32": lambda a: a,
                "cvt.u32.u64": lambda a: a,
                "mul.wide.u32": lambda a, b: a * b,
                "mad.lo.s32": lambda a, b, c: a * b + c,
                "mad.lo.s64": lambda a, b, c: a * b + c,
                "mul.lo.s32": lambda a, b: a * b,
                "mul.lo.s64": lambda a, b: a * b,
                "add.s32": lambda a, b: a + b,
                "add.s64": lambda a, b: a + b,
                "and.b32": lambda a, b: a & b,
                "and.b64": lambda a, b: a & b,
                "or.b32": lambda a, b: a | b,
                "or.b64": lambda a, b: a | b,
                "xor.b32": lambda a, b: a ^ b,
                "xor.b64": lambda a, b: a ^ b,
                "shl.b32": lambda a, b: a << b,
                "shl.b64": lambda a, b: a << b,
                "shr.u32": lambda a, b: a >> b,
                "shr.u64": lambda a, b: a >> b,
                "bfe.s32": _signed_bit,
                "bfe.s64": _signed_bit,
                "selp.b32": lambda a, b, p: a if p else b,
                "selp.b64": lambda a, b, p: a if p else b,
            }
            if op not in operations:
                raise ValueError(f"unsupported PTX instruction: {op}")
            v = operations[op](*xs)
            bits = (
                64
                if op in ("mul.wide.u32", "cvt.u64.u32")
                or (op.endswith("64") and op != "cvt.u32.u64")
                else 32
            )
            if isinstance(v, int):
                v &= (1 << bits) - 1
        put(dest, v)
    raise ValueError("instruction trace exceeds bounded fixture")


def _signed_bit(value: int, offset: int, width: int) -> int:
    if width != 1:
        raise ValueError("unreviewed PTX bit-field width")
    return -((value >> offset) & 1)
