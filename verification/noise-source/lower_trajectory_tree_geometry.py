"""Project the checked GPU trajectory terminal launch and resource operands."""

import argparse
import re
from pathlib import Path
from runpy import run_path

from lower_gpu_density import dynamic_cube, extract

HERE = Path(__file__).resolve().parent
CORE = Path("crates/qulomb-core/src")
METAL = CORE / "simulator/metal/trajectory.rs"
CUDA = CORE / "simulator/runtime/cuda/trajectory.rs"
CUDA_KERNELS = CORE / "simulator/runtime/cuda/kernels.rs"
KERNELS = CORE / "kernels/trajectory.rs"
FIRST = "let mut node_count = len / 2;"
METAL_FENCE = "sync_client(&client, &[&outcome])?;"
METAL_READ = "let encoded = read_buffer(&client, outcome.clone())?;"


def _stages(text: str, bindings: dict[str, str]) -> str:
    """Retain the order of uniquely identified operations in one source region."""
    if any(text.count(token) != 1 for token in bindings.values()):
        raise ValueError("ambiguous or missing terminal effect in its actual region")
    return (
        "["
        + ", ".join(
            f".{name}" for name in sorted(bindings, key=lambda name: text.index(bindings[name]))
        )
        + "]"
    )


def _transaction(prefix: str, host: str) -> list[str]:
    pre, remaining = host.split("for _ in 0..shots {", maxsplit=1)
    shot, end = remaining.rsplit("\n    }", maxsplit=1)
    _require(
        pre,
        "if request.shots == 0 {\n        return Ok(StochasticResult::from_counts(Vec::new()));",
    )
    _require(end, "Ok(StochasticResult::from_counts(counts))")
    metal = prefix == "metal"
    if metal:
        _require(shot, 'checked_readback::<u64>(&encoded, 1, "Metal trajectory outcome")?[0]')
    _require(
        shot,
        "usize::try_from(selected).map_err(",
        "if selected_index >= len {\n            return Err(CoreError::BackendExecutionFailed(",
    )
    setup = _stages(
        pre,
        {
            "admit": "validate_request(&request, PlanBackendKind::",
            "reserve": "try_reserve_exact(",
            "allocation": (
                "let probability_tree = create_empty_buffer(&client, tree_bytes)?;"
                if metal
                else "let probability_tree = allocate_buffer(&context, sizing.tree_bytes)?;"
            ),
            "outcome": (
                "let outcome = create_empty_buffer(&client, std::mem::size_of::<u64>())?;"
                if metal
                else "let outcome = allocate_buffer(&context, sizing.outcome_bytes)?;"
            ),
            "initialize": "initialize_rng(request.seed)?;",
        },
    )
    if "let probability_tree =" in shot or "let outcome =" in shot:
        raise ValueError("the per-shot terminal must reuse the original handles")
    tail = _stages(
        shot,
        {
            "draw": "next_random(&mut rng) as f32",
            "launch": (
                "launch_terminal_sample("
                if metal
                else 'catch_stage("cuda", LifecycleStage::Launch, || {\n'
                "            kernels::launch_trajectory_probability_tree_leaves("
            ),
            "fence": METAL_FENCE if metal else "sync_client(&context, &[&outcome])?;",
            "read": METAL_READ
            if metal
            else (
                'let selected = read_u64_scalar(&context, &outcome, "CUDA trajectory outcome")?;'
            ),
            "validate": "if selected_index >= len",
            "insert": "increment_count(&mut counts, selected)?;",
        },
    )
    return [
        f"def {prefix}Setup : List Phase := {setup}",
        f"def {prefix}Tail : List Phase := {tail}",
    ]


def _require(body: str, *tokens: str) -> None:
    for token in tokens:
        if token not in body:
            raise ValueError(f"missing reached trajectory tree operand: {token}")


def _project(root: Path, shorten_metal: bool, move_read: bool) -> str:
    def body(path: Path, name: str) -> str:
        return extract((root / path).read_text(), name)

    metal_host = body(METAL, "run_trajectory")
    cuda_host = body(CUDA, "run_cuda_trajectory")
    cuda_sizes = body(CUDA, "checked_sizing")
    metal = body(METAL, "launch_terminal_sample")
    cuda_resources = body(CUDA, "preflight_device_allocations")
    _require(
        metal_host,
        "let tree_elements = len.checked_mul(2)",
        "tree_elements,\n        std::mem::size_of::<f32>()",
        "tree_bytes,\n        std::mem::size_of::<f32>()",
        "let probability_tree = create_empty_buffer(&client, tree_bytes)?;",
        "&state_re,\n            &state_im,\n            &probability_tree,\n            &outcome,",
        "sync_client(&client, &[&outcome])?;",
        "increment_count(&mut counts, selected)?;",
    )
    _require(
        cuda_host,
        "preflight_device_allocations(&context, &request, &sizing, &channel_layouts)?;",
        "let probability_tree = allocate_buffer(&context, sizing.tree_bytes)?;",
        "&state,\n                &probability_tree,\n                len,",
        "&probability_tree,\n                    len,\n                    node_count,\n"
        "                    node_count,",
        "&probability_tree,\n                &outcome,\n                len,",
        "sync_client(&context, &[&outcome])?;",
        "increment_count(&mut counts, selected)?;",
    )
    _require(
        cuda_sizes,
        "let tree_elements = len.checked_mul(2)",
        "checked_bytes::<f32>(tree_elements,",
    )
    _require(
        cuda_resources, "sizing.tree_bytes,", "resource::preflight_allocation(bytes, limit_bytes)?;"
    )
    _require(
        metal,
        "CubeDim::new(client, len)",
        "calculate_cube_count_elemwise(client, len, leaves_cube_dim)",
        "CubeDim::new(client, node_count)",
        "calculate_cube_count_elemwise(client, node_count, cube_dim)",
        "CubeDim::new(client, 1)",
        "calculate_cube_count_elemwise(client, 1, cube_dim)",
        "let node_start = node_count;",
        "BufferArg::from_raw_parts(state_re.clone(), len)",
        "BufferArg::from_raw_parts(state_im.clone(), len)",
        "BufferArg::from_raw_parts(outcome.clone(), 1)",
        "required_address_type(\n        tree_elements,",
        "validate_address_type(client, address_type)?;",
    )
    for name, work in (
        ("launch_trajectory_probability_tree_leaves", "len"),
        ("launch_trajectory_probability_tree_level", "node_count"),
        ("launch_sample_trajectory_outcome", "1"),
    ):
        launch = body(CUDA_KERNELS, name)
        _require(
            launch,
            f"CubeDim::new(context.client(), {work})",
            f"calculate_cube_count_elemwise(context.client(), {work}, cube_dim)",
            "BufferArg::from_raw_parts(probability_tree.clone(), tree_len)",
        )
    _require(
        body(CORE / "simulator/metal/resource.rs", "required_address_type"),
        "array_len > u32::MAX as usize",
    )
    _require(
        body(CUDA_KERNELS, "required_address_type"),
        "len > u32::MAX as usize",
    )
    if metal.count(FIRST) != 1 or cuda_host.count(FIRST) != 1:
        raise ValueError("expected exactly the reached deepest parent initialization")
    if shorten_metal:
        # A valid Rust edit to the authenticated function text, not a changed
        # digest, stale capture or an execution of uninitialised GPU storage.
        metal = metal.replace(FIRST, "let mut node_count = len / 4;")
    expressions = []
    for prefix, host in (("metal", metal), ("cuda", cuda_host)):
        (initial,) = re.findall(r"let mut node_count = len / (2|4);", host)
        _require(host, "while node_count > 0 {", "node_count /= 2;")
        expressions.append(f"def {prefix}First (len : Nat) : Nat := len / {initial}")
    if move_read:
        stock = f"{METAL_FENCE}\n        {METAL_READ}"
        if metal_host.count(stock) != 1:
            raise ValueError("expected exactly the audited adjacent fence/read")
        metal_host = metal_host.replace(stock, f"{METAL_READ}\n        {METAL_FENCE}")
    for path in (METAL, CUDA):
        _require(body(path, "increment_count"), "increment_gpu_count(counts, outcome, ||")
    _require(
        body(CORE / "simulator/trajectory.rs", "increment_gpu_count"),
        "counts.binary_search_by_key(&outcome, |(index, _)| *index)",
        ".checked_add(1).ok_or_else(overflow)?",
        "counts.insert(",
        "(outcome, 1)",
    )
    _require(
        body(CUDA, "read_u64_scalar"),
        ".read_one(handle.clone())",
        "let raw: [u8; 8] = bytes.try_into()",
        "Ok(u64::from_le_bytes(raw))",
    )
    _require(
        body(CORE / "simulator/metal/readback.rs", "checked_readback"),
        "if bytes.len() != expected_bytes",
        "if values.len() != expected_elements",
    )
    kernels = (root / KERNELS).read_text()
    _require(
        dynamic_cube(kernels, "trajectory_probability_tree_leaves_kernel"),
        "if index >= len {",
        "let real = state_re[index];",
        "let imaginary = state_im[index];",
        "probability_tree[len + index] = real * real + imaginary * imaginary;",
    )
    _require(
        dynamic_cube(kernels, "trajectory_probability_tree_level_kernel"),
        "if index >= node_count {",
        "let node = node_start + index;",
        "probability_tree[node * 2usize] + probability_tree[node * 2usize + 1usize]",
    )
    _require(
        dynamic_cube(kernels, "sample_trajectory_outcome_kernel"),
        "if ABSOLUTE_POS != 0usize {",
        "outcome[0] = (node - len) as u64;",
        "outcome[0] = len as u64;",
    )
    return "\n".join(
        (
            "namespace NativeTrajectoryGeometry",
            *expressions,
            "inductive Phase where",
            "  | admit | reserve | allocation | outcome | initialize",
            "  | draw | launch | fence | read | validate | insert",
            "  deriving DecidableEq",
            *_transaction("metal", metal_host),
            *_transaction("cuda", cuda_host),
            "def treeElements (len : Nat) : Nat := len * 2",
            "def treeBytes (len : Nat) : Nat := treeElements len * 4",
            "def next (count : Nat) : Nat := count / 2",
            "def leaf (len lane : Nat) : Nat := len + lane",
            "def parent (count lane : Nat) : Nat := count + lane",
            "def children (node : Nat) : Prod Nat Nat := (node * 2, node * 2 + 1)",
            "def sampleWork : Nat := 1",
            "end NativeTrajectoryGeometry\n",
        )
    )


def _raw_geometry(root: Path) -> str:
    raw = root / "verification/raw-gpu-geometry"
    source = run_path(str(raw / "check.py"))
    receipt, families, _ = source["_host"]()
    if receipt != (raw / "host.sha256").read_text():
        raise ValueError("changed reviewed CubeCL launcher families")
    return source["_model"](families)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--raw-grid", action="store_true")
    parser.add_argument("--skip-metal-level", action="store_true")
    parser.add_argument("--move-metal-read-before-fence", action="store_true")
    args = parser.parse_args()
    (args.out / "NativeTrajectoryGeometry.lean").write_text(
        _project(args.root, args.skip_metal_level, args.move_metal_read_before_fence)
    )
    if args.raw_grid:
        (args.out / "NativeRawGrid.lean").write_text(_raw_geometry(args.root))
