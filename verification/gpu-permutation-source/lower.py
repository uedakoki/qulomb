"""Check actual offline permutation KernelId/source and lower it to Lean."""

import argparse
import re
from pathlib import Path

import msl
import ptx
from effects import GATES, emit, require


def metadata(path: Path, gate: str, planes: int) -> None:
    """Check all typed scalar and buffer positions in the observed KernelId."""
    tag = {
        "cnot": "controlled::apply_cnot_kernel::ApplyCnotKernel",
        "swap": "swap::apply_swap_kernel::ApplySwapKernel",
        "toffoli": "controlled::apply_toffoli_kernel::ApplyToffoliKernel",
    }[gate]
    fields = {
        "cnot": ("control", "target"),
        "swap": ("target1", "target2"),
        "toffoli": ("control1", "control2", "target"),
    }[gate]
    tails = "".join(f"{a}_{end}:()," for a in fields for end in ("low", "high"))
    tag = f"qulomb_core::kernels::{tag}"
    expected = (
        f"name:{tag}id:KernelId{{type:{tag},address_type:U32,"
        f"cube_dim:Dim3{{x:32,y:{planes},z:1,}},mode:Unchecked,info:{tag.split('::')[-1]}Info{{"
        f"re:BufferCompilationArg{{inplace:None,}},im:BufferCompilationArg{{inplace:None,}},{tails}"
        "len:(),},}"
    )
    require(re.sub(r"\s+", "", path.read_text()) == expected, "wrong complete permutation KernelId")


def main() -> None:
    """Translate one supported artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("gate", choices=GATES)
    parser.add_argument("planes", type=int, choices=(1, 8))
    args = parser.parse_args()
    try:
        metadata(args.metadata, args.gate, args.planes)
        require(args.source.suffix in (".ptx", ".msl"), "unsupported source extension")
        dialect = ptx if args.source.suffix == ".ptx" else msl
        emit(dialect.decode(args.source.read_text(), args.gate, args.planes * 32))
    except (ValueError, AttributeError, IndexError, KeyError, TypeError) as error:
        parser.exit(1, f"permutation refused: {error}\n")


if __name__ == "__main__":
    main()
