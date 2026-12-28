"""Check the Metal raw-state allocation path, without opening a device."""

import os
import re
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from unittest import TestCase

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAIR = HERE.parent / "pair-index"
sys.path[:0] = [str(PAIR), str(HERE.parent / "noise-source")]
from extract_host_state_numbers import check_materialization, check_publication, lower  # noqa: E402
from extract_initial_state_handoff import _rust  # noqa: E402
from lower_entry import check_largest_unitary, ordered  # noqa: E402
from lower_gpu_density import extract  # noqa: E402

CORE = "crates/qulomb-core/src"
PLAN = f"{CORE}/simulator/plan.rs"
RESOURCE = f"{CORE}/simulator/resource.rs"
METAL = f"{CORE}/simulator/metal"
NATIVE = "crates/qulomb-python/src/statevector.rs"
WRAPPER = "python/qulomb/statevector.py"
SCAN = "for member in plan.device_allocations()"
SKIP = "for member in plan.device_allocations().iter().take(2)"


def _body(path: str, name: str) -> str:
    return _rust(ROOT, path, (name,))


def _exact(source: str, *parts: str) -> None:
    offset = 0
    for part in parts:
        if source.count(part) != 1 or (found := source.index(part)) < offset:
            raise ValueError(f"changed Metal raw resource source: {part}")
        offset = found + len(part)


def _custody() -> None:
    # The existing whole-module custody also pins active re-exports and excludes
    # a second, cfg-selected definition in place of a recognized function.
    rows = dict(
        reversed(line.split())
        for line in (HERE.parent / "raw-gpu-geometry/admission.sha256").read_text().splitlines()
    )
    for path in [
        PLAN,
        RESOURCE,
        f"{CORE}/statevector.rs",
        f"{CORE}/simulator/mod.rs",
        f"{METAL}.rs",
        *(
            f"{METAL}/{leaf}.rs"
            for leaf in ("execution", "resource", "device", "readback", "runtime")
        ),
    ]:
        if sha256((ROOT / path).read_bytes()).hexdigest() != rows[path]:
            raise ValueError(f"changed active Metal raw resource source: {path}")
    # Bind the active public dispatch import as well as the error carrier and
    # translator. An unchanged run_statevector body does not pin its Metal alias.
    public_paths = {
        f"{CORE}/error.rs",
        "crates/qulomb-python/src/error.rs",
        "crates/qulomb-python/src/simulator/core.rs",
        "python/qulomb/_error_translation.py",
    }
    public_rows = {
        path: digest
        for digest, path, marker in (
            line.split()
            for line in (HERE.parent / "pauli-egress/sources.sha256").read_text().splitlines()
            if line and not line.startswith("#")
        )
        if marker == "*" and path in public_paths
    }
    for path in public_paths:
        if sha256((ROOT / path).read_bytes()).hexdigest() != public_rows[path]:
            raise ValueError(f"changed public Metal route or error transport: {path}")


def _members(plan: str) -> str:
    """Project the ordered device members from the live Metal plan."""
    # Only the members of the concrete device list in the selected no-extras
    # raw route; host descriptor lists are not members of this page scan.
    unit, pushes = plan.split("let mut device_allocations =", 1)
    state, rest = pushes.split("if fused_scratch_bytes != 0 {", 1)
    fused, rest = rest.split("if let Some(unitary_device_allocations)", 1)
    _, rest = rest.split("if diagonal_gate_count != 0 {", 1)
    diagonal, _ = rest.split("device_allocations.extend_from_slice(extra_device_allocations)", 1)
    unit = unit.split("let unitary_device_allocations = if unitary_matrix_bytes != 0 {", 1)[1]
    _exact(state, "if backend.uses_device_allocations() {")
    _exact(rest, "device_allocations.extend_from_slice(extra_device_allocations);")
    _exact(
        plan,
        "device_allocations.extend(unitary_device_allocations);",
        "device_allocations.extend_from_slice(extra_device_allocations);",
    )
    tags = {
        "state_bytes": "plane",
        "fused_scratch_bytes": "plane",
        "unitary_matrix_bytes": "matrix",
        "unitary_target_bytes": "target",
        "diagonal_descriptor_bytes": "descriptor",
        "diagonal_phase_bytes": "phase",
    }

    def group(source: str) -> str:
        return (
            "["
            + ", ".join(
                f"(.{role[0].lower() + role[1:]}, s.{tags[size]})"
                for role, size in re.findall(
                    r"DeviceAllocationMember::(\w+)\(\s*(\w+),?\s*\)", source
                )
            )
            + "]"
        )

    return " ++\n  ".join(
        [group(state)]
        + [
            f"(if s.{flag} then {group(text)} else [])"
            for flag, text in (("fused", fused), ("unitary", unit), ("diagonal", diagonal))
        ]
    )


def _check_plan(source: str) -> str:
    check_largest_unitary(source)
    _exact(
        extract(source, "build"),
        "if run.target_matrices().len() >= 2",
        "PlanBackend::MetalDirect | PlanBackend::MetalFused(_) => 3,",
        "let largest = largest_unitary(&circuit, generic_arity);",
        "if let Some((arity, convert)) = largest {",
        "unitary_matrix_bytes = super::resource::unitary_plane_bytes(arity)?;",
    )
    plan = extract(source, "new_with_readback_and_output_phase_and_fusion")
    ordered(
        plan,
        "let (device_state, scratch, output, reduction_peak) = "
        "device_lifetime_groups(&device_allocations)?;",
        "let gate_workspace = match backend {"
        '#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]'
        "PlanBackend::Gpu(_) => host.cpu_gate_scratch.total_bytes, _ => scratch, };",
        "let gate_phase = plan_host.checked_add(device_state)"
        ".and_then(|sum| sum.checked_add(gate_workspace))",
        ".and_then(|sum| sum.checked_add(host.unitary_staging_bytes))",
        "readback_host_lifetime(circuit.n_qubits(), options.precision, readback)?;",
        ".and_then(|sum| sum.checked_add(readback_host))",
    )
    return plan


def _projection(preflight: str, plan: str) -> str:
    """Check the reached Rust seams and lower the checked page walk."""
    align = _body(f"{METAL}/resource.rs", "checked_aligned_bytes")
    limit = _body(f"{METAL}/resource.rs", "preflight_allocation")
    # Both admitted loops are legal active Rust. The second is the isolated
    # counterexample: compare only state planes, omit any compound members.
    if preflight.count(SCAN) != 1:
        raise ValueError("changed planned device page scan")
    tail = preflight.split(SCAN, 1)[1]
    match = re.fullmatch(
        r"(\.iter\(\)\.take\(2\))?\s*\{\s*preflight_allocation\(member\.bytes\(\), limits\)\?;"
        r"\s*\}\s*Ok\(\(\)\)\s*\}",
        tail,
    )
    if not match:
        raise ValueError("changed Metal per-member check or propagation")
    _exact(
        align,
        "if alignment <= 1",
        "let remainder = bytes % alignment;",
        "if remainder == 0",
        ".checked_add(alignment - remainder)",
        ".ok_or(CoreError::ResourceSizeOverflow",
    )
    _exact(
        limit,
        "if limits.alignment_bytes == 0",
        "let aligned_bytes = checked_aligned_bytes(",
        "if aligned_bytes > limits.max_allocation_bytes",
        "requested_bytes: aligned_bytes,",
        "limit_bytes: limits.max_allocation_bytes,",
    )
    _exact(
        _body(f"{METAL}/execution.rs", "execute_to_device_with_fusion"),
        "execute_to_device_with_fusion_and_extra(circuit, options, gate_fusion, &[], readback)",
    )
    _exact(
        _body(f"{METAL}/execution.rs", "run_with_options_and_metrics_inner"),
        "gate_fusion, PlanReadback::StateVector)?;",
        "sync_client(",
        "execution.re_handle)?;",
        "execution.im_handle)?;",
        "let mut state = execution.state;",
    )
    _exact(
        _body(f"{METAL}/execution.rs", "execute_plan_to_device_with_lifecycle_and_allocation"),
        "metal_client()?;",
        "validate_address_type(",
        "resource_limits(&client)?;",
        "preflight_execution_buffers(plan, len, limits)?;",
        "plan.initial_state().materialize(len, options.precision)?;",
        "f32::as_bytes(state_re)",
        "f32::as_bytes(state_im)",
        "let mut fused_scratch",
        "let mut unitary_scratch",
        "let diagonal_payload",
        "let allocation = allocate(&client)?;",
    )
    _exact(
        _body("crates/qulomb-python/src/simulator/core.rs", "run_statevector"),
        "Device::Metal =>",
        "metal::run_with_options_and_metrics(circuit, options)",
        "metal::run_unfused_with_options_and_metrics(circuit, options)",
    )
    _exact(
        _body(f"{CORE}/statevector.rs", "checked"),
        ".checked_mul(scalar_bytes)",
        "precision.logical_element_bytes()",
        "state_len.checked_mul(logical_element_bytes)",
    )
    _exact(
        _body(RESOURCE, "device_lifetime_groups"),
        "DeviceAllocationMember::StateReal(bytes)",
        "DeviceAllocationMember::StateImaginary(bytes)",
        "DeviceAllocationMember::FusedScratchReal(bytes)",
        "DeviceAllocationMember::FusedScratchImaginary(bytes)",
        "DeviceAllocationMember::UnitaryScratchReal(bytes)",
        "DeviceAllocationMember::DiagonalPhaseImaginary(bytes)",
    )
    _exact(
        _body(RESOURCE, "readback_host_lifetime"),
        "PlanReadback::StateVector =>",
        "estimate.persistent_bytes(),",
        "estimate.single_allocation_bytes(),",
    )
    _exact(
        _body(f"{CORE}/statevector.rs", "for_statevector_with_lifetime_summaries"),
        "let execution_peak = persistent_bytes.checked_add(temporary_peak.0)",
    )
    walk = "xs.take 2" if match[1] else "xs"
    return f"""namespace NativeMetalRawResource
open MetalRawResource
def members (s : Sizes) : List Member :=
  {_members(plan)}
def walk (xs : List Member) : List Member := {walk}
abbrev exceedsPage (aligned limit : Nat) := aligned > limit
-- planHost includes temporary host staging at dispatch.
def phases (planHost : Nat) (s : Sizes) : Prod Nat Nat :=
  (2 * s.plane + planHost + ((members s).map Prod.snd).sum,
    2 * s.plane + 2 * s.plane + 2 * s.plane)
def complexWidth : Nat := 8
end NativeMetalRawResource
"""


def _main(out: Path) -> None:
    """Check source custody and run the three scoped Lean cases."""
    out.mkdir()
    if not subprocess.check_output(["lean", "--version"], text=True).startswith(
        "Lean (version 4.36.0,"
    ):
        raise ValueError("Metal raw resource check requires Lean 4.36.0")
    _custody()
    host = "\n".join(
        (
            (PAIR / "ScalarAngle.lean").read_text(),
            check_materialization(ROOT),
            lower((ROOT / NATIVE).read_text(), (ROOT / WRAPPER).read_text()),
            check_publication(ROOT),
        )
    )
    spec = (HERE / "RawResource.lean").read_text()
    source = (ROOT / PLAN).read_text()
    plan = _check_plan(source)
    for old, new, reason in (
        (">= generic_arity", "> generic_arity", ">= generic_arity"),
        ("_ => scratch,", "_ => 0,", "let gate_workspace"),
        ("sum.checked_add(gate_workspace)", "sum.checked_add(0)", "let gate_phase"),
    ):
        with TestCase().assertRaisesRegex(ValueError, reason):
            _check_plan(source.replace(old, new, 1))
    stock = _body(f"{METAL}/resource.rs", "preflight_execution_buffers")
    counterexample = stock.replace(SCAN, SKIP, 1)
    env = {**os.environ, "LEAN_NUM_THREADS": "1"}
    for name, source in (
        ("stock", stock),
        ("partial-member-scan", counterexample),
        ("restored", stock),
    ):
        check = out / f"{name}.lean"
        text = _projection(source, plan)
        (out / f"{name}.source").write_text(text)
        check.write_text(host + "\n" + spec.replace("-- NATIVE_RESOURCE", text))
        result = subprocess.run(
            ["lean", "-DwarningAsError=true", check.name],
            cwd=out,
            env=env,
            capture_output=True,
            text=True,
        )
        log = result.stdout + result.stderr
        (out / f"{name}.log").write_text(log)
        if name == "partial-member-scan":
            if (
                result.returncode != 1
                or "⊢ walk (members s) = required s" not in log
                or "Except.error (Reject.page 256 32)" not in log
            ):
                raise ValueError(f"partial member scan did not reject the order law:\n{log}")
        else:
            if result.returncode != 0:
                raise ValueError(log)
    for suffix in ("source", "log"):
        if (out / f"stock.{suffix}").read_bytes() != (out / f"restored.{suffix}").read_bytes():
            raise ValueError("changed restored Metal raw resource evidence")
    print("Metal raw device admission and publication: stock / typed partial-scan red / restored")


if __name__ == "__main__":
    _main(Path(sys.argv[1]).resolve())
