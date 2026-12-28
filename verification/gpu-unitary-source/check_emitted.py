"""Independently compute ordered dense-unitary traces; compare compiler output."""

import hashlib
import re
import struct
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

from trace_msl import compile_msl, normalize_msl, trace
from trace_ptx import Event, Grid, Memory, Runner, Scalars, run

MASK_PLANES = ("masks.low", "masks.high")
COEFF = ("matrix.re", "matrix.im")
INPUT = ("input.re", "input.im")

MSL = {
    32: "3938dfb8da02feab7240a0b8a2849345554f07ad24188511b6d875e3d4a184e1",
    64: "b85d7881edebc129f5e0a5ab42e084e63048fd31b3ebcef18a9492c33b5f12e9",
}


def _receipt(base: Path, width: int, msl: str) -> None:
    stem = base / f"generic-unitary-U{width}"
    raw = hashlib.sha256(msl.encode()).hexdigest()
    if hashlib.sha256(normalize_msl(msl).encode()).hexdigest() != MSL[width]:
        raise ValueError(f"unreviewed MSL, raw sha256={raw}")
    tag = "qulomb_core::kernels::unitary::apply_unitary_kernel::ApplyUnitaryKernel"
    buffers = [
        "input_re",
        "input_im",
        "output_re",
        "output_im",
        "matrix_re",
        "matrix_im",
        "target_masks_low",
        "target_masks_high",
    ]
    expected = (
        f"name:{tag}id:KernelId{{type:{tag},address_type:U{width},"
        "cube_dim:Dim3{x:32,y:1,z:1,},mode:Unchecked,info:ApplyUnitaryKernelInfo{"
        + "".join(f"{name}:BufferCompilationArg{{inplace:None,}}," for name in buffers)
        + "len:(),arity:(),dim:(),},}"
    )
    if re.sub(r"\s+", "", stem.with_suffix(".meta").read_text()) != expected:
        raise ValueError("unreviewed KernelId or plane binding")
    b = 2**16
    n = 2**32 if width == 64 else 0
    data = (base / f"pack-U{width}.bin").read_bytes()
    word = "<11Q" if width == 64 else "<3I4x8I"
    if struct.unpack(word, data) != (b, 16, b, b, b, b, b, n, n, 16, 16):
        raise ValueError("unreviewed scalar or matrix-plane lengths from CubeCL packer")
    print(f"U{width} KernelId, genuine ABI bytes and normalized MSL: PASS, raw MSL sha256={raw}")


@dataclass
class Case:
    """One active, inactive or boundary invocation."""

    width: int
    targets: tuple[int, ...]
    out: int
    partial: bool = False
    inactive: bool = False
    wrapped: bool = False

    def fixture(self, invoke: str) -> tuple[Grid, Scalars, Memory, int | None, list[Event]]:
        """Construct independent expected per-plane indices and exact output."""
        out, targets = self.out, self.targets
        width = self.width
        masks = [2**q for q in targets]
        a = len(masks)
        d = 2**a
        # Derive local row by division; scatter the little-endian source column
        # onto the requested physical targets with arithmetic, not XOR.
        row = sum((out // mask % 2) * 2**j for j, mask in enumerate(masks))
        base = out - sum(mask for mask in masks if out // mask % 2)
        state_limit = out + 1 if not self.inactive else out
        expect: list[Event] = []
        if not self.inactive:
            mask_access = [
                ("read", limb, j)
                for j in range(a)
                for limb in (MASK_PLANES if width == 64 or invoke == "msl" else MASK_PLANES[:1])
            ]
            expect.extend(mask_access)
            acc = 0j
            for col in range(1 if self.partial else d):
                expect.extend(mask_access)
                dest = row * d + col
                if self.wrapped:
                    dest %= 2**32
                src = base + sum(mask for j, mask in enumerate(masks) if col // 2**j % 2)
                if self.partial:
                    expect.append(("read", COEFF[0], dest))
                    break
                expect.extend(("read", plane, dest) for plane in COEFF)
                expect.extend(("read", plane, src) for plane in INPUT)
                q = complex(*(_value(plane, dest) for plane in COEFF))
                v = complex(*(_value(plane, src) for plane in INPUT))
                acc += q * v
            if not self.partial:
                expect += [
                    ("write", "output.re", out, acc.real),
                    ("write", "output.im", out, acc.imag),
                ]

        def memory(plane: str, index: int) -> float | int:
            if plane == MASK_PLANES[0]:
                return masks[index] % (2**32)
            if plane == MASK_PLANES[1]:
                return masks[index] // (2**32)
            return _value(plane, index)

        # Exercise all grid-coordinate components and zero/one/last lane.
        group, lane = divmod(out, 32)
        nx, ny = 7, 3
        z, rem = divmod(group, nx * ny)
        y, x = divmod(rem, nx)
        cap = len(expect) if self.partial else None
        return (lane, x, y, z, nx, ny), (state_limit, a, d), memory, cap, expect


def _value(plane: str, index: int) -> float:
    scale = {"input.re": 7, "input.im": 5, "matrix.re": 13, "matrix.im": 17}[plane]
    return ((index * scale + scale // 2) % 31 - 15) / 16


def _check(actual: list[Event], expected: list[Event]) -> None:
    # Compilers may reorder independent reads (especially in unrolled loops).
    # Compare coefficient sequence per plane as well as all access multisets.
    if Counter(actual) != Counter(expected):
        delta = Counter(actual) - Counter(expected)
        missing = Counter(expected) - Counter(actual)
        raise ValueError(
            f"wrong trace: extra {list(delta.items())[:2]}; missing {list(missing.items())[:2]}"
        )

    def ordered(events: list[Event], plane: str) -> list[int]:
        return [i for op, p, i, *_ in events if op == "read" and p == plane]

    for plane in COEFF + INPUT:
        if ordered(actual, plane) != ordered(expected, plane):
            raise ValueError(f"wrong ordered {plane} column reads")


def _assert_case(case: Case, proto: str, runner: Runner) -> None:
    grid, scalars, memory, cap, expected = case.fixture(proto)
    actual = runner(grid, scalars, memory, cap)
    _check(actual, expected)


def traces(base: Path, scratch: Path) -> None:
    """Check the two concrete compiler programs at each admitted word size."""
    for width in (32, 64):
        stem = base / f"generic-unitary-U{width}"
        ptx = stem.with_suffix(".ptx").read_text()
        msl = stem.with_suffix(".msl").read_text()
        _receipt(base, width, msl)

        exec_ptx = partial(run, ptx, width)
        exec_msl = partial(trace, compile_msl(msl, width, scratch))

        top = 40 if width == 64 else 25
        # Remainder only, full unroll, full unroll + remainder, and padded guard.
        cases = [
            Case(width, (), 0),
            Case(width, (4, 1, 0), 23),
            Case(width, (2, 5, 0, 1), 0),
            Case(width, (top, 0, 3, 2, 1), (1 << top) + 15),
            Case(width, (3, 0, 7, 1, 8, 2, top, 4), (1 << top) + 23),
            Case(width, (top, 0, 3, 2, 1, 5, 6, 7, 4), (1 << top) + 30),
            Case(width, (top, 0, 3, 2, 1, 5, 6, 7, 4), (1 << top) + 31, inactive=True),
            # Boundary only: stop at the first coefficient load; sparse mock,
            # not a valid U32 host launch, nor a device or actual allocation.
            Case(width, tuple(range(17)), (1 << 17) - 1, partial=True, wrapped=width == 32),
        ]
        for case, (proto, runner) in product(cases, [("ptx", exec_ptx), ("msl", exec_msl)]):
            _assert_case(case, proto, runner)

        # Semantic tests bypass artifact authentication on purpose. Run the
        # exact changed instructions against the same independent oracle.
        bad_cases = [
            ("ptx", ptx.replace("neg.f32", "mov.b32"), cases[1]),
            ("msl", msl.replace("-v159", "v159"), cases[1]),
            ("msl", msl.replace("v132 * v186", "v132 + v186"), cases[1]),
        ]
        row = ("mul.lo.s32", "add.s32") if width == 32 else ("mul.lo.s64", "add.s64")
        bad_cases.append(("ptx", ptx.replace(*row), cases[1]))
        if width == 64:
            bad_cases += [
                ("ptx", ptx.replace(", 32;", ", 31;"), cases[3]),
                ("msl", msl.replace("const v64 = 32;", "const v64 = 31;"), cases[3]),
            ]
        for no, (proto, capture, case) in enumerate(bad_cases):
            if proto == "ptx":
                mutant = partial(run, capture, width)
            else:
                mutant = partial(trace, compile_msl(capture, width, scratch))

            try:
                _assert_case(case, proto, mutant)
            except ValueError as exc:
                if not str(exc).startswith(("wrong trace:", "wrong ordered ")):
                    raise
            else:
                raise ValueError(f"semantic mutation escaped: U{width} {proto} {no}")

        print(
            f"U{width}: {2 * len(cases)} complete/prefix MSL/PTX traces; "
            f"{len(bad_cases)} live negatives"
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="unitary-emitted-") as scratch:
        traces(Path(sys.argv[1]), Path(scratch))
