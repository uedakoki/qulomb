"""Check CubeCL CUDA LLVM modules emitted by the public precision matrix."""

import re
import sys
from hashlib import sha256
from pathlib import Path


def modules(log: str) -> dict[str, str]:
    """Read one LLVM body per emitted CUDA entry."""
    entries = {}
    blocks = log.split("[START_KERNEL_COMPILATION]")[1:]
    if not blocks or len(blocks) != log.count("[END_KERNEL_COMPILATION]"):
        raise ValueError("missing CUDA compilation records")
    for block in blocks:
        (body,) = re.findall(r"```ll\n(.*?)\n```", block.split("[END_KERNEL_COMPILATION]")[0], re.S)
        (kernel,) = re.findall(r"^define ptx_kernel void @(\w+)\(", body, re.M)
        if kernel in entries or 'target triple = "nvptx64-nvidia-cuda"' not in body:
            raise ValueError(f"unexpected CUDA module {kernel}")
        entries[kernel] = body
    return entries


def probability(body: str, precision: str, scalar: str, width: int) -> None:
    """Check SSA dependency from the two planes to the single result store."""
    lines = [line.strip() for line in body.splitlines()]
    (index,) = re.findall(r"icmp uge i32 (%\w+), %\w+", body)
    stores = [line for line in lines if line.startswith("store ")]
    if len(stores) != 1:
        raise ValueError("expected one probability store")
    end = lines.index(stores[0])
    rows = lines[end - 10 : end + 1]
    values = []
    for plane, pos in ((0, 0), (1, 3), (2, 8)):
        idx, addr, element = (row.split()[0] for row in rows[pos : pos + 3])
        if rows[pos : pos + 2] != [
            f"{idx} = zext i32 {index} to i64",
            f"{addr} = getelementptr inbounds nuw {scalar}, ptr addrspace(1) %{plane}, i64 {idx}",
        ]:
            raise ValueError("wrong CUDA probability plane or lane")
        if plane < 2:
            if (
                rows[pos + 2]
                != f"{element} = load {scalar}, ptr addrspace(1) {addr}, align {width}"
            ):
                raise ValueError("wrong probability input width")
            values.append(element)
    real, imag = values
    product, result = (row.split()[0] for row in rows[6:8])
    if (
        rows[6:8]
        != [
            f"{product} = fmul contract {scalar} {imag}, {imag}",
            f"{result} = call {scalar} @llvm.fmuladd.{precision}("
            f"{scalar} {real}, {scalar} {real}, {scalar} {product})",
        ]
        or stores[0] != f"store {scalar} {result}, ptr addrspace(1) {addr}, align {width}"
    ):
        raise ValueError("wrong CUDA probability arithmetic or output")


def inner_product(body: str, precision: str, scalar: str, width: int) -> None:
    """Trace kr, ki, br, bi through both complex products and the two folded stores."""
    ((i, pitch),) = re.findall(r"icmp uge i32 (%\w+), (%\w+)", body)
    (j,) = re.findall(rf"(%\w+) = add i32 {i}, {pitch}\n", body)
    lines = iter(body.split(f"{j} = add i32 {i}, {pitch}\n")[1].splitlines())

    def result(rhs: str) -> str:
        row = next(lines, "").strip()
        name, _, term = row.partition(" = ")
        if term != rhs:
            raise ValueError(f"CUDA inner product: expected {rhs}, got {row}")
        return name

    def pointer(plane: int, pos: str) -> str:
        idx = result(f"zext i32 {pos} to i64")
        return result(f"getelementptr inbounds nuw {scalar}, ptr addrspace(1) %{plane}, i64 {idx}")

    def dot(br: str, kr: str, bi: str, ki: str, imag: bool) -> str:
        if imag:
            kr, ki = ki, kr
        product = result(f"fmul contract {scalar} {bi}, {ki}")
        if imag:
            product = result(f"fneg {scalar} {product}")
        return result(
            f"call {scalar} @llvm.fmuladd.{precision}("
            f"{scalar} {br}, {scalar} {kr}, {scalar} {product})"
        )

    def store(pos: str, left: str, right: str) -> None:
        total = result(f"fadd contract {scalar} {left}, {right}")
        ptr = pointer(4, pos)
        if (
            next(lines, "").strip()
            != f"store {scalar} {total}, ptr addrspace(1) {ptr}, align {width}"
        ):
            raise ValueError("wrong inner product store")

    lanes = []
    real = []
    for pos in (i, j):
        lane = [
            result(f"load {scalar}, ptr addrspace(1) {pointer(plane, pos)}, align {width}")
            for plane in (2, 0, 3, 1)
        ]
        lanes.append(lane)
        real.append(dot(*lane, imag=False))
    store(i, *real)
    store(j, *(dot(*lane, imag=True) for lane in lanes))
    if len(re.findall(r"^  store ", body, re.M)) != 2:
        raise ValueError("unexpected inner product stores")


def main(path: Path) -> None:
    """Check the complete matrix receipt and both probability and complex overlap kernels."""
    entries = modules(path.read_text())
    for p, scalar, width in (("f32", "float", 4), ("f64", "double", 8)):
        (body,) = [
            v for k, v in entries.items() if k.startswith(f"probabilities_kernel_t_{p}_a_{p}_")
        ]
        probability(body, p, scalar, width)
        for before, after in (
            ("fmul contract", "fadd contract"),
            ("addrspace(1) %1,", "addrspace(1) %0,"),
            (f"store {scalar}", "store i32"),
        ):
            try:
                probability(body.replace(before, after), p, scalar, width)
            except ValueError:
                continue
            raise ValueError(f"accepted {p} IR mutation {after}")
        (overlap,) = [v for k, v in entries.items() if k.startswith(f"inner_product_f_{p}_")]
        inner_product(overlap, p, scalar, width)
        for before, after in (
            ("fneg ", "freeze "),
            ("addrspace(1) %2,", "addrspace(1) %3,"),
            ("@llvm.fmuladd.", "@llvm.fma."),
        ):
            try:
                inner_product(overlap.replace(before, after, 1), p, scalar, width)
            except ValueError:
                continue
            raise ValueError(f"accepted {p} inner product mutation {after}")
    observed = "".join(
        f"{sha256(body.encode()).hexdigest()}  {name}\n" for name, body in sorted(entries.items())
    )
    if observed != Path(__file__).with_name("llvm.sha256").read_text():
        raise ValueError("CUDA LLVM dispatch set or module body changed")
    print(f"{len(entries)} CUDA LLVM modules matched, 12 mutants rejected")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
