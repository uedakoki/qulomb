"""Compile the actual CUDA dispatcher against a small typed recording boundary."""

import argparse
import re
import subprocess
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract
from lower_mixed import DIRECT, RETURN, SCALAR, STALE, STALE_RETURN, active_source, projection

SOURCE = Path("crates/qulomb-core/src/simulator/runtime/cuda")
HERE = Path(__file__).resolve().parent
CORE = Path("crates/qulomb-core/src")
PLANES = "    std::mem::swap(&mut buffers.real, &mut scratch.real);"
SWAP_IMAG = "    std::mem::swap(&mut buffers.imag, &mut scratch.imag);"
IMAG_DECODE = 'decode_f32_readback(imag, expected_len, baseline, "imag")'
COMPONENTS = "(&self.real, &self.imag)"
PAGE_HELPERS = (
    "max_allocation_bytes",
    "state_component_bytes",
    "checked_device_bytes",
    "unitary_resource_allocation_bytes",
    "preflight_allocation",
)
HOST = {
    "circuit.rs": ("host_plan",),
    "simulator/dispatch.rs": ("run_cuda_f32",),
    "simulator/fusion/planner.rs": ("plan_operations", "plan_next"),
    "simulator/fusion/assembly.rs": ("lower_operations", "assemble_single_qubit_run"),
    "simulator/plan.rs": (
        "host_plan_key_with_fusion",
        "build",
        "largest_unitary",
        "lower_cuda_fused_operations",
        "new_with_readback_and_output_phase_and_fusion",
    ),
    "simulator/runtime.rs": ("run_cuda_f32", "catch_stage"),
    "simulator/runtime/cuda/device.rs": ("initialize_client", "open_client"),
    "simulator/runtime/cuda/execution.rs": (
        "run_f32",
        "execute_to_device",
        "preflight_f32_request",
        "validate_f32_gates",
        "preflight_gate",
        "preflight_device_allocations",
        "readback_state",
        "readback_statevector",
        "from_readback",
        "decode_f32_readback",
        "validate_normalized",
        "completed",
        "observed_statevector",
        "components",
        "sync_client",
    ),
    "simulator/runtime/cuda/kernels.rs": (
        "execute_prepared_gate",
        "execute_prepared_gate_with_offset",
        "launch_gate",
        "launch_unitary",
    ),
    "simulator/runtime/cuda/resource.rs": PAGE_HELPERS,
}


def receipt(root: Path) -> str:
    """Bind inspected callers, plan selection, preflight, and terminal seams."""
    entries = []
    for file, names in HOST.items():
        source = (root / CORE / file).read_text()
        for name in names:
            digest = sha256(extract(source, name).encode()).hexdigest()
            entries.append(f"{digest}  {file}:{name}")
    return "\n".join(entries) + "\n"


def swap_tail(root: Path) -> str:
    """Keep the actual post-launch tail, including its return."""
    unitary = extract((root / SOURCE / "kernels.rs").read_text(), "launch_unitary")
    return unitary[unitary.index(PLANES) : unitary.rindex("}")]


def lower_swaps(tail: str) -> str:
    """Recognize just separate same-plane swaps and the success return."""
    pattern = r"std::mem::swap\(&mut buffers\.(real|imag), &mut scratch\.\1\);"
    fields = re.findall(pattern, tail)
    if len(set(fields)) != len(fields) or re.sub(pattern, "", tail).strip() != "Ok(())":
        raise ValueError("unknown post-launch CUDA handle update")
    re_owner = "!r" if "real" in fields else "r"
    im_owner = "!i" if "imag" in fields else "i"
    return (
        f"def NativeCuda.afterUnitary (r i : Bool) : Bool \u00d7 Bool := ({re_owner}, {im_owner})\n"
    )


def lower_diagonal_capability(root: Path) -> str:
    """Translate the used NoDiagonal profile's literal implementation."""
    planner = (root / CORE / "simulator/fusion/planner.rs").read_text()
    _, _, scope = planner.partition("impl DiagonalCapabilityProfile for NoDiagonalCapability {")
    capability = extract(scope.split("\n}", 1)[0], "supports_diagonal_gate")
    value = capability.partition("{")[2].rsplit("}", 1)[0].strip()
    if value not in {"true", "false"}:
        raise ValueError("nonliteral CUDA diagonal capability")
    return f"def NativeCuda.diagonalEligible : Bool := {value}\n"


def source_fixture(execution: str, tail: str) -> str:
    """Insert actual recipe and swap statements without recreating either."""
    return (
        (HERE / "trace.rs.in")
        .read_text()
        .replace("// RUN_STATEVECTOR", extract(execution, "run_f32"))
        .replace("// EXECUTE_TO_DEVICE", extract(execution, "execute_to_device"))
        .replace("// SWAP_AFTER_LAUNCH", tail)
    )


def page_fixture(root: Path, widened: bool) -> str:
    """Compile the live page guard and metadata helpers, not an allocator."""
    source = (root / SOURCE / "resource.rs").read_text()
    helpers = "\n".join(extract(source, name) for name in PAGE_HELPERS)
    if widened:
        site = "if bytes > limit_bytes {"
        if helpers.count(site) != 1:
            raise ValueError("missing CUDA page comparison mutation site")
        helpers = helpers.replace(site, "if bytes > limit_bytes.saturating_mul(2) {")
    execution = (root / SOURCE / "execution.rs").read_text()
    return (
        (HERE / "page.rs.in")
        .read_text()
        .replace("// PAGE_HELPERS", helpers)
        .replace("// POST_CONTEXT_PREFLIGHT", extract(execution, "preflight_device_allocations"))
    )


def readback_fixture(root: Path, fault: str) -> str:
    """Decode separate actual planes without reading any device."""
    execution = (root / SOURCE / "execution.rs").read_text()
    constructor = extract(execution, "from_readback")
    components = extract(execution, "components")
    if fault == "decoder":
        if constructor.count(IMAG_DECODE) != 1:
            raise ValueError("missing CUDA imaginary readback mutation site")
        constructor = constructor.replace(IMAG_DECODE, IMAG_DECODE.replace("(imag,", "(real,"))
    if fault == "components":
        if components.count(COMPONENTS) != 1:
            raise ValueError("missing CUDA terminal component mutation site")
        components = components.replace(COMPONENTS, "(&self.real, &self.real)")
    return (
        (HERE / "readback.rs.in")
        .read_text()
        .replace("// FROM_READBACK", constructor)
        .replace("// COMPONENTS", components)
        .replace("// DECODE_F32_READBACK", extract(execution, "decode_f32_readback"))
        .replace("// COMPLETED", extract(execution, "completed"))
        .replace("// OBSERVED_STATEVECTOR", extract(execution, "observed_statevector"))
    )


def compile_probe(path: Path, source: str, accepted: bool, check: str) -> None:
    """Require a compiled positive, or the named assertion on the compiled mutant."""
    rust = path / "trace.rs"
    binary = rust.with_suffix("")
    rust.write_text(source)
    subprocess.run(
        ["rustc", "--edition=2021", "--crate-name", "cuda_trace", str(rust), "-o", str(binary)],
        check=True,
    )
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    rust.with_suffix(".log").write_text(run.stdout + run.stderr)
    if (run.returncode == 0) != accepted or (not accepted and check not in run.stderr):
        raise RuntimeError(f"wrong scoped CUDA result: {path.name}: {run.stderr}")
    print(f"{path.name}: {'PASS' if accepted else 'rejected by ' + check}")


def main() -> None:
    """Run positive and source-derived negative selections using the same recorder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mixed-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir()
    host = receipt(args.root)
    (args.output / "host.sha256").write_text(host)
    if host != (HERE / "host.sha256").read_text():
        raise ValueError("CUDA schedule route source changed; compare actual host.sha256")
    active_source(args.root)
    execution = (args.root / SOURCE / "execution.rs").read_text()
    tail = swap_tail(args.root)
    cases = (
        ("baseline", tail, True),
        (
            "one-plane-only",
            tail.replace(SWAP_IMAG, ""),
            False,
        ),
    )
    for name, route_tail, accepted in cases:
        if not accepted and route_tail == tail:
            raise ValueError(f"missing semantic mutant site: {name}")
        path = args.output / name
        path.mkdir()
        (path / "NativeCuda.lean").write_text(
            lower_swaps(route_tail) + lower_diagonal_capability(args.root)
        )
        if args.mixed_only:
            (args.output / "NativeCudaMixed.lean").write_text(projection(args.root, execution))
            return
        compile_probe(
            path,
            source_fixture(execution, route_tail),
            accepted,
            "assertion `left == right` failed",
        )
    (args.output / "NativeCudaMixed.lean").write_text(projection(args.root, execution))
    advance = "remaining = &remaining[run.count..];"
    if execution.count(advance) != 1:
        raise ValueError("missing CUDA rotation advance mutation site")
    replay = execution.replace(advance, "remaining = tail;")
    path = args.output / "replayed-rotation"
    path.mkdir()
    compile_probe(path, source_fixture(replay, tail), False, "(53, 3, 4), (52, 3, 4)")
    scalar = (args.root / SCALAR).read_text()
    sign = "fma(m00_re, a0_re, F::new(-0.0f32)) - fma(m00_im, a0_im, F::new(-0.0f32))"
    if scalar.count(sign) != 1:
        raise ValueError("missing CUDA scalar coefficient mutation site")
    flipped = scalar.replace(sign, sign.replace(" - ", " + "))
    path = args.output / "scalar-sign"
    path.mkdir()
    (path / "single_qubit.rs").write_text(flipped)
    (path / "NativeCudaMixed.lean").write_text(
        projection(args.root, execution, scalar_source=flipped)
    )
    if execution.count(RETURN) != 1:
        raise ValueError("missing CUDA return mutation site")
    old = execution.replace(RETURN, STALE_RETURN)
    path = args.output / "old-bank"
    path.mkdir()
    (path / "execution.rs").write_text(old)
    (path / "NativeCudaMixed.lean").write_text(projection(args.root, old))
    compile_probe(path, source_fixture(old, tail), False, "(80, 1, 2), (81, 3, 4)")
    swapped = args.output / "swapped-upload-planes"
    swapped.mkdir()
    (swapped / "NativeCudaMixed.lean").write_text(
        projection(args.root, execution, swap_upload=True)
    )
    # Replace the argument in the real raw wrapper. The same historical
    # recording boundary checks sequence identities, not just swap counts.
    if execution.count(DIRECT) != 1:
        raise ValueError("missing CUDA raw gate descriptor mutation site")
    stale = execution.replace(DIRECT, STALE)
    wrong = args.output / "stale-generic-descriptor"
    wrong.mkdir()
    (wrong / "execution.rs").write_text(stale)
    (wrong / "NativeCudaMixed.lean").write_text(projection(args.root, stale))
    compile_probe(
        wrong,
        source_fixture(stale, tail),
        False,
        "(40, 1, 2), (50, 3, 4), (51, 3, 4), (52, 3, 4), "
        "(40, 3, 4), (70, 1, 2), (80, 1, 2), (81, 1, 2)",
    )
    for name, widened in (("page-baseline", False), ("page-limit-widened", True)):
        path = args.output / name
        path.mkdir()
        compile_probe(
            path, page_fixture(args.root, widened), not widened, "CUDA unitary page limit"
        )
    for downstream in ("baseline", "decoder", "components"):
        path = args.output / f"readback-{downstream}"
        path.mkdir()
        compile_probe(
            path,
            readback_fixture(args.root, downstream),
            downstream == "baseline",
            "distinct CUDA imaginary readback",
        )


if __name__ == "__main__":
    main()
