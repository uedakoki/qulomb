"""Check the producer ABI and the chosen CubeCL U32 kernel receipts."""

import argparse
import hashlib
import re
import sys
import tomllib
from pathlib import Path

from ptx import require

MATRIX = [part + rc for rc in ("00", "01", "10", "11") for part in ("r", "i")]
SCALARS = [
    "stride_low",
    "stride_high",
    "pair_count",
    *(f"m{rc}_{part}" for rc in ("00", "01", "10", "11") for part in ("re", "im")),
]


CHECKED_ABI = Path(__file__).with_name("host_abi.sha256")
# The update changed only launch_density_kraus. Pin both whole files, including all helpers.
CUDA_KERNELS_DENSITY = "0e2357b0dbd64ddda19ba0b3525652b289c0055c41245de270600688d09e7df5"
# Generic dense unitary changes only the address width of its separate scratch-based launch.
DENSE_UNITARY_PRODUCERS = {
    "simulator/metal/dispatch.rs": (
        "8a28ea9bf31fb8232ad2f66b207dc71e754e969f1f4831849d74774b1b6136bd"
    ),
    "simulator/runtime/cuda/kernels.rs": (
        "642439e6cfc2ad5c43a350efc48f7347bc71ee6e37529857c825b81e63d723c6"
    ),
}
CHECKED_FUSED_ABI = Path(__file__).with_name("fused_host_abi.sha256")
CHECKED_FUSED_PLAN = "f539040ebb17baf870271f44908222b6103fbbde766dfb322978310a24704131"
CHECKED_SHOT_ONLY = {
    "6e6ac83b9e50f9d7c943f1d697aa3c1d6413d82fc7eda506125153433a17f5c7",
    "31a9f3b15842f393969d1a947eabaaeb27bab0ac547bfaa3d518e32829b74b11",
}
SHOT_START = (
    b"    pub(crate) fn new_metal_shots(\n"
    b"        circuit: &Circuit,\n        shots: usize,\n        precision: Precision,\n"
    b"    ) -> Result<Self, CoreError> {\n"
)
SHOT_END = b"\n    }\n\n    #[cfg(test)]\n    pub(crate) fn new(\n"
CHECKED_LOCKS = {
    "cubecl-core": "5ae7fef8923f1362f3d211b93144097744f2e46232d9a63f99858480c492a2ed",
    "cubecl-cuda": "1d55b98f35f8e9fe6ec8a9b870100fb841a995b866ea3ca1a750d05c96fafc06",
    "cubecl-ir": "9714b8124a7736c9c694e23944048e77d6c1b33f3de8d13379a3a02d497eb0f5",
    "cubecl-metal": "888e4a690a66a484e8fec9e61598b0af1c44a6af20fed64d7c8fd4e628843d64",
    "cubecl-runtime": "cc18c95e3b851f50f807c40056e02b70d46773ca478b97ae4e93516d97cf9933",
}


def _body(src: Path, relative: str, name: str) -> str:
    text = (src / relative).read_text()
    pattern = rf"^([ \t]*)(?:(?:pub(?:\([^\n)]*\))?|const)\s+)*fn {name}\b.*?^\1\}}$"
    matches = list(re.finditer(pattern, text, re.M | re.S))
    require(len(matches) == 1, f"{relative}: expected one producer function")
    return re.sub(r"\s+|//[^\n]*", "", matches[0].group())


def _assert_source(root: Path, manifest: Path) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from check_capture_source import same_producer_with_shot_changes

    for line in manifest.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split()
        actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
        require(
            actual == digest
            or (relative == "simulator/runtime/cuda/kernels.rs" and actual == CUDA_KERNELS_DENSITY)
            or actual == DENSE_UNITARY_PRODUCERS.get(relative)
            or same_producer_with_shot_changes(relative, digest, actual),
            f"{relative}: source differs from the captured producer",
        )


def _rust_abi(root: Path) -> None:
    src = root / "crates" / "qulomb-core" / "src"
    locks = tomllib.loads((root / "Cargo.lock").read_text())["package"]
    for crate, checksum in CHECKED_LOCKS.items():
        declarations = [
            (p["version"], p.get("source"), p.get("checksum")) for p in locks if p["name"] == crate
        ]
        require(
            declarations
            == [("0.11.4", "registry+https://github.com/rust-lang/crates.io-index", checksum)],
            f"unchecked {crate} ABI",
        )
    _assert_source(src, CHECKED_ABI)
    check_pair_launch(src, captured=True)


def check_pair_launch(src: Path, *, captured: bool = False) -> None:
    """Keep the old producer separate from current explicit f32 instantiation."""
    specialization = "" if captured else "::<f32>"
    bounds = "" if captured else re.escape("<F: Float + LaunchArg>")
    scalar = "f32" if captured else "F"
    require(
        _body(src, "simulator/runtime/cuda/kernels.rs", "logical_lanes").partition("{")[2]
        == "logical_lanes_u64(valueasu64)}",
        "CUDA stride lane binding",
    )
    matrix = ",".join(MATRIX)
    for relative, head, sync, buffers, lanes in (
        (
            "simulator/metal/dispatch.rs",
            "letstride=logical_qubit_mask(target)?;",
            "letaddress_type=required_address_type(len,&[stride_lanes]);",
            ("re_handle", "im_handle"),
            ("stride_lanes.low", "stride_lanes.high"),
        ),
        (
            "simulator/runtime/cuda/kernels.rs",
            "letstride=1usize<<target;",
            "letaddress_type=cuda_address_type(context,len,&[stride])?;",
            ("buffers.real", "buffers.imag"),
            ("stride_low", "stride_high"),
        ),
    ):
        launch = _body(src, relative, "launch_single_qubit")
        pair = "letpair_count=len/2;"
        pack = f"let[{matrix}]=matrix.kernel_entries();"
        grid = "let(cube_count,cube_dim,address_type)=gate_grid("
        client = "client" if relative.startswith("simulator/metal") else "context.client()"
        cube = grid + f"{client},pair_count,address_type)"
        cube += ".map_err(CoreError::BackendExecutionFailed)?;" if client == "client" else "?;"
        arguments = ",".join(
            [client, "cube_count", "cube_dim", "address_type"]
            + [f"BufferArg::from_raw_parts({b}.clone(),len)" for b in buffers]
            + [*lanes, "pair_count", *MATRIX]
        )
        call = f"apply_single_qubit_kernel::launch_unchecked{specialization}({arguments},);"
        for part in (pair, head, sync, cube, pack, call):
            require(launch.count(part) == 1, f"{relative}: changed selected host launch")
    kernel = (src / "kernels" / "single_qubit.rs").read_text()
    pattern = (
        r'#\[cube\(launch_unchecked, address_type = "dynamic"\)\]\s*'
        r"///[^\n]*\npub fn apply_single_qubit_kernel" + bounds + r"\((.*?)\)\s*\{"
    )
    sig = re.findall(pattern, kernel, re.S)
    scalar_types = ["u32", "u32", "usize"] + [scalar] * 8
    expected = f"re:&mut[{scalar}],im:&mut[{scalar}]," + "".join(
        f"{a}:{kind}," for a, kind in zip(SCALARS, scalar_types, strict=True)
    )
    require(
        len(sig) == 1 and re.sub(r"\s+", "", sig[0]) == expected,
        "kernel argument types or order changed",
    )


def _metadata(path: Path, wide_planes: int | None = None) -> None:
    tag = "qulomb_core::kernels::single_qubit::apply_single_qubit_kernel::ApplySingleQubitKernel"
    require(wide_planes in (None, 1, 8), "unreviewed lane count")
    width = "U32" if wide_planes is None else "U64"
    expected = (
        f"name:{tag}id:KernelId{{type:{tag},address_type:{width},"
        f"cube_dim:Dim3{{x:32,y:{wide_planes or 1},z:1,}},"
        "mode:Unchecked,info:ApplySingleQubitKernelInfo{"
        "re:BufferCompilationArg{inplace:None,},im:BufferCompilationArg{inplace:None,},"
        + "".join(f"{arg}:()," for arg in SCALARS)
        + "},}"
    )
    require(
        re.sub(r"\s+", "", path.read_text()) == expected, f"{path}: wrong complete kernel metadata"
    )


FUSED_KERNEL = "apply_fused_single_qubit_run_kernel"
FUSED_BUFFERS = ("input_re", "input_im", "output_re", "output_im")
FUSED_LANES = [f"target{i}_{end}" for i in range(4) for end in ("low", "high")]
FUSED_COEFFICIENTS = [
    f"m{rc}_{part}{i}" for i in range(4) for rc in ("00", "01", "10", "11") for part in ("re", "im")
]


def fused_metadata(path: Path) -> tuple[int, int]:
    """Check the complete observed KernelId and return target and linear lane counts."""
    text = re.sub(r"\s+", "", path.read_text())
    dims = re.search(r"cube_dim:Dim3\{x:32,y:(1|4),z:1,\}", text)
    arity = re.search(r"target_count:([234]),", text)
    require(dims and arity, "wrong complete fused kernel metadata")
    y, n = int(dims[1]), int(arity[1])
    require(n != 2 or y == 1, "unobserved fused target/group shape")
    tag = f"qulomb_core::kernels::single_qubit::{FUSED_KERNEL}::ApplyFusedSingleQubitRunKernel"
    expected = (
        f"name:{tag}id:KernelId{{type:{tag},address_type:U32,"
        f"cube_dim:Dim3{{x:32,y:{y},z:1,}},mode:Unchecked,info:ApplyFusedSingleQubitRunKernelInfo{{"
        f"target_count:{n},combination_count:{1 << n},"
        + "".join(f"{k}:BufferCompilationArg{{inplace:None,}}," for k in FUSED_BUFFERS)
        + "".join(f"{k}:()," for k in [*FUSED_LANES, *FUSED_COEFFICIENTS, "len"])
        + "},}"
    )
    require(text == expected, "wrong complete fused kernel metadata")
    return n, 32 * y


def _fused_abi(root: Path, metadata: Path) -> None:
    _assert_source(root, CHECKED_FUSED_ABI)
    src = root / "crates" / "qulomb-core" / "src"
    plan = (src / "simulator/plan.rs").read_bytes()
    # The update changes shots, not the circuit-to-fusion route used by the artifact.
    front, shot, rest = plan.partition(SHOT_START)
    shot_only, other, tail = rest.partition(SHOT_END)
    require(
        plan.count(SHOT_START) == plan.count(SHOT_END) == 1
        and hashlib.sha256(shot_only).hexdigest() in CHECKED_SHOT_ONLY
        and hashlib.sha256(front + shot + other + tail).hexdigest() == CHECKED_FUSED_PLAN,
        "fused plan outside its shot-only constructor differs from the captured producer",
    )
    dispatch = "simulator/metal/dispatch.rs"
    launch = _body(src, dispatch, "launch_fused_single_qubit_chunk")
    run = _body(src, dispatch, "launch_cost_bounded_single_qubit_run")
    handles = ("re_handle", "im_handle", "output_re_handle", "output_im_handle")
    args = ["client", "cube_count", "cube_dim", "address_type"]
    args += [f"BufferArg::from_raw_parts({h}.clone(),len)" for h in handles]
    args += [f"target_lanes[{i}].{end}" for i in range(4) for end in ("low", "high")]
    args += [f"matrix_entries[{i}][{k}]" for i in range(4) for k in range(8)]
    args += ["len", "target_count", "combination_count"]
    for phrase in (
        "let(cube_count,cube_dim,address_type)=gate_grid(client,len,address_type).map_err(CoreError::BackendExecutionFailed)?;",
        "target_lanes[index]=logical_usize_lanes(target_matrix.target);",
        "matrix_entries[index]=target_matrix.matrix.kernel_entries();",
        "lettarget_count=target_matrices.len();",
        "letcombination_count=1usize<<target_count;",
        f"apply_fused_single_qubit_run_kernel::launch_unchecked({','.join(args)},);",
    ):
        require(launch.count(phrase) == 1, "wrong Metal fused launch")
    require(
        "forchunkintarget_matrices.chunks(MAX_FUSED_TARGETS_PER_DISPATCH)" in run
        and (
            "launch_fused_single_qubit_chunk(client,re_handle,im_handle,scratch_re,scratch_im,len,chunk,)?;"
            "std::mem::swap(re_handle,scratch_re);std::mem::swap(im_handle,scratch_im);"
        )
        in run,
        "wrong Metal fused chunk or scratch handoff",
    )
    sig = (
        "pubfn"
        + FUSED_KERNEL
        + "("
        + ",".join(
            [f"{k}:&[f32]" for k in FUSED_BUFFERS[:2]]
            + [f"{k}:&mut[f32]" for k in FUSED_BUFFERS[2:]]
            + [f"{k}:u32" for k in FUSED_LANES]
            + [f"{k}:f32" for k in FUSED_COEFFICIENTS]
            + [
                "len:usize",
                "#[comptime]target_count:usize",
                "#[comptime]combination_count:usize",
                "",
            ]
        )
        + "){"
    )
    require(
        _body(src, "kernels/single_qubit.rs", FUSED_KERNEL).startswith(sig),
        "wrong Metal fused kernel types",
    )
    fused_metadata(metadata)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("receipts", nargs=3, type=Path)
    parser.add_argument("--fused", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        _rust_abi(args.repo)
        for r in args.receipts:
            _metadata(r)
        for path in args.fused:
            _fused_abi(args.repo, path)
    except ValueError as exc:
        parser.exit(1, f"host/receipt refused: {exc}\n")


if __name__ == "__main__":
    _main()
