"""Authenticate generated PauliRotation ABI and replay selected sparse invocations."""

import argparse
import hashlib
import re
import struct
import subprocess
import tempfile
from pathlib import Path

BUILTINS = {
    "thread_index_in_threadgroup": "uint32_t",
    "threadgroup_position_in_grid": "uint3",
    "threadgroups_per_grid": "uint3",
}
SLOTS = (
    "re,im,len,arity,flip_mask_low,flip_mask_high,y_mask_low,y_mask_high,"
    "z_mask_low,z_mask_high,y_count_mod_four,cosine,sine"
)


def _abi(text: str, width: int) -> tuple[str, str, list[str]]:
    prefix, kernel = text.strip().split("[[kernel]] void ", 1)
    if not prefix.rstrip().endswith("[[max_total_threads_per_threadgroup(64)]]"):
        raise ValueError("unexpected Metal threadgroup attribute")
    header, _ = kernel.split(") {", 1)
    name, arguments = header.split("(", 1)
    if not re.fullmatch(r"apply_pauli_rotation_kernel_[a-f0-9]+", name):
        raise ValueError("wrong kernel entrypoint")
    real, imag, info, *builtins = arguments.split(", ")
    for slot, arg in enumerate((real, imag)):
        if not re.fullmatch(rf"device float \* const v\d+ \[\[buffer\({slot}\)\]\]", arg):
            raise ValueError("invalid SoA buffer slots")
    if not re.fullmatch(r"constant info_st const\* const v\d+", info):
        raise ValueError("invalid scalar and buffer metadata parameter")
    layout = re.search(r"struct info_st \{([^}]+)\};", prefix)
    word = f"uint{width}_t"
    if not layout or re.sub(r"\s+", "", layout[1]) != (
        f"{word}scalars_usize[2];floatscalars_f32[2];uint32_tscalars_u32[8];{word}static_meta[2];"
    ):
        raise ValueError("invalid Metal InfoBuilder layout")
    observed: list[str] = []
    for arg in builtins:
        match = re.fullmatch(r"(uint32_t|uint3) const (\w+)_v\d+ \[\[(\w+)\]\]", arg)
        if not match or match[2] != match[3] or match[1] != BUILTINS.get(match[3]):
            raise ValueError("invalid Metal grid builtin")
        observed.append(match[3])
    if sorted(observed) != sorted(BUILTINS):
        raise ValueError("missing or duplicate Metal grid builtin")
    return name, arguments, observed


def canonical_msl(text: str, width: int) -> str:
    """Normalize only the order of builtin arguments and local symbol spellings."""
    name, arguments, _ = _abi(text, width)
    fields = arguments.split(", ")
    ordered = ", ".join(fields[:3] + sorted(fields[3:], key=lambda arg: arg.split("[[", 1)[1]))
    ids: dict[str, int] = {}
    return re.sub(
        r"(?<![A-Za-z0-9])v\d+\b",
        lambda token: f"v{ids.setdefault(token[0], len(ids))}",
        text.replace(f"{name}({arguments})", f"{name}({ordered})", 1).strip(),
    )


def _shifts(text: str, width: int) -> None:
    constants = {
        key: int(value) for key, value in re.findall(r"uint\d+_t const (\w+) = (\d+);", text)
    }
    shifts = [
        (int(bits), constants.get(amount))
        for bits, amount in re.findall(r"uint(32|64)_t const \w+ = \w+ >> (\w+);", text)
    ]
    if not shifts or any(amount is None or amount >= bits for bits, amount in shifts):
        raise ValueError("unverified MSL right shift")
    high = [bits for bits, amount in shifts if amount == 32]
    if high != ([] if width == 32 else [64, 64]):
        raise ValueError("wrong high-word source")


def _replay(text: str, width: int, scratch: Path) -> None:
    name, _, roles = _abi(text, width)
    source = text.replace("#include <metal_stdlib>\nusing namespace metal;\n", "")
    source = source.replace("constant info_st&", "const info_st&")
    source = re.sub(r"\[\[[^\]]+\]\]\s*|\b(?:device|constant|thread) ", "", source)
    source, buffers = re.subn(
        r"float \* const (v\d+)(?=\s*, (?:float \* const|info_st))", r"Plane* const \1", source
    )
    source, accesses = re.subn(r"&(v\d+)\[(v\d+)\]", r"\1->at(\2)", source)
    if (buffers, accesses) != (2, 4):
        raise ValueError("unexpected sparse replay access count")
    args = {
        "thread_index_in_threadgroup": "uint32_t(index % 32)",
        "threadgroup_position_in_grid": (
            "uint3{uint32_t(index / 32 % NX), uint32_t(index / 32 / NX), 0}"
        ),
        "threadgroups_per_grid": "uint3{NX, NX, 1}",
    }
    template = Path(__file__).with_name("replay.cc").read_text()
    code = (
        template.replace("// GENERATED_KERNEL", source)
        .replace("KERNEL_ENTRY", name)
        .replace("KERNEL_BUILTINS", ", ".join(args[role] for role in roles))
    )
    cc = scratch / f"U{width}.cc"
    exe = cc.with_suffix("")
    cc.write_text(code)
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-ffp-contract=off",
            "-fsanitize=undefined",
            "-fno-sanitize-recover=undefined",
            f"-DADDRESS_WIDTH={width}",
            str(cc),
            "-o",
            str(exe),
        ],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


def check(directory: Path, width: int, expected: str, scratch: Path) -> None:
    """Verify launch metadata, known binary ABI, and unmodified emitted cell arithmetic."""
    base = directory / f"pauli-U{width}"
    path = base.with_suffix(".msl")
    text = path.read_text()
    compact = re.sub(r"\s+", "", base.with_suffix(".meta").read_text())
    name, _, _ = _abi(text, width)
    args = SLOTS.replace("re,im,", "").split(",")
    info = "re:BufferCompilationArg{inplace:None},im:BufferCompilationArg{inplace:None},"
    info += ",".join(f"{arg}:()" for arg in args)
    if (
        f"address_type:U{width},cube_dim:Dim3{{x:32,y:1,z:1}},mode:Unchecked," not in compact
        or f"info:ApplyPauliRotationKernelInfo{{{info}}}" not in compact
        or not compact.endswith(name)
    ):
        raise ValueError("kernel arguments or specialization changed")
    _shifts(text, width)
    word = "I" if width == 32 else "Q"
    length = 8 if width == 32 else 1 << 35
    abi = struct.pack(
        f"<2{word}2f8I2{word}", length, 3, 0.25, -0.75, 5, 1, 2, 8, 4, 16, 3, 0, length, length
    )
    if (directory / f"info-U{width}.bin").read_bytes() != abi:
        raise ValueError("native InfoBuilder bytes differ from the declared fields")
    actual = hashlib.sha256(canonical_msl(text, width).encode()).hexdigest()
    if actual != expected:
        raise ValueError(f"unknown emitted shader U{width}: {actual}")
    _replay(text, width, scratch)
    print(f"U{width} MSL signature, layout, shifts and sparse replay: PASS")


def main() -> None:
    """Check both pinned compiler specializations against the same witness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler_output", type=Path)
    args = parser.parse_args()
    pins = dict(
        line.split()[::-1]
        for line in Path(__file__).with_name("msl.sha256").read_text().splitlines()
    )
    with tempfile.TemporaryDirectory(prefix="pauli-msl-") as tmp:
        for width in (32, 64):
            check(args.compiler_output, width, pins[f"U{width}"], Path(tmp))


if __name__ == "__main__":
    main()
