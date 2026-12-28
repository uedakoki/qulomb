"""Compile the real shot admission arithmetic against synthetic device properties."""

import ast
import hashlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

from lower_shot_outcome_width import _lower as _lower_width
from lower_shot_schedule import _function
from lower_shot_schedule import _lower as _lower_schedule

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = Path("crates/qulomb-core/src")
SIM = CORE / "simulator"
METAL = SIM / "metal"
CUDA = SIM / "runtime/cuda"
SHOTS = SIM / "runtime/shots.rs"

# These are the call sites at which the checked metadata becomes a launch or public
# error. Code below these named seams keeps the previous source/ABI/driver assumptions.
SEAMS = {
    Path("python/qulomb/simulator.py"): ("run_shots", "_native_circuit", "__init__"),
    Path("python/qulomb_quri/sampler.py"): ("create_shot_runner",),
    Path("python/qulomb_quri/convert.py"): ("_convert_shot_circuit",),
    Path("crates/qulomb-python/src/simulator.rs"): ("run_shots",),
    Path("crates/qulomb-python/src/error.rs"): (
        "to_py_err",
        "category_for_core_code",
        "attach_py_error_metadata",
    ),
    Path("crates/qulomb-python/src/simulator/core.rs"): ("run_shots",),
    Path("python/qulomb/_error_translation.py"): (
        "raise_public_native_error",
        "native_error_code",
        "_native_resource_bytes",
    ),
    Path("python/qulomb/errors.py"): (
        "ExecutionError",
        "_PublicErrorMetadata",
        "_resource_bytes_or_none",
        "category_for_code",
        "MAX_RESOURCE_BYTES",
        "_ERROR_CATEGORIES",
    ),
    CORE / "error.rs": ("code",),
    SIM / "plan.rs": ("new_metal_shots",),
    SIM / "dispatch.rs": ("run_cuda_shots", "run_vulkan_shots"),
    SIM / "gpu/shots.rs": ("shots", "initialize", "measure", "execute"),
    SIM / "runtime.rs": ("run_cuda_shots",),
    METAL / "resource.rs": ("resource_limits", "preflight_allocation"),
    METAL / "sampling.rs": (
        "run_shots_with_metrics",
        "preflight",
        "geometry",
        "gate",
        "finish",
        "launch_sparse_aggregation",
    ),
    CUDA / "execution.rs": (
        "run_cuda_shots",
        "run_shots",
        "upload_measurements",
        "preflight",
        "geometry",
        "gate",
        "finish",
    ),
    SHOTS: (
        "run",
        "execute_batch",
        "batch_capacity",
        "launch_initialize_shots",
        "launch_measurement_probabilities",
        "launch_measurement_sample_write",
        "launch_measurement_collapse",
    ),
    SIM / "wide_measurement.rs": ("enqueue",),
}


def _text(path: Path) -> str:
    return (ROOT / path).read_bytes().decode()


def _functions(path: Path, names: str) -> str:
    return "\n\n".join(_function(ROOT, path, name) for name in names.split())


def _struct(path: Path, name: str) -> str:
    (result,) = re.findall(
        rf"^(?:pub(?:\([^\n]+\))? )?struct {name} \{{[\s\S]+?^\}}",
        _text(path),
        flags=re.M,
    )
    return result


def _impl(path: Path, name: str) -> str:
    (result,) = re.findall(rf"^impl {name} \{{[\s\S]+?^\}}", _text(path), flags=re.M)
    return result


def _constant(path: Path, name: str) -> str:
    (result,) = re.findall(
        rf"^(?:pub(?:\([^\n]+\))? )?const {name}: usize = [^;]+;", _text(path), flags=re.M
    )
    return result


def is_public_seam(path: str) -> bool:
    """Identify admission receipt rows used equally by the CPU public shot route."""
    return path.startswith(("python/", "crates/qulomb-python/")) or path == str(CORE / "error.rs")


def seam_receipt(*, public_only: bool = False) -> str:
    """Hash the complete named product call sites without altering literals."""
    rows = []
    for path, names in SEAMS.items():
        if public_only and not is_public_seam(str(path)):
            continue
        for name in names:
            if path.suffix == ".py":
                source = _text(path)
                (node,) = (
                    node
                    for node in ast.walk(ast.parse(source))
                    if (isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name)
                    or (
                        isinstance(node, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                    )
                )
                body = ast.get_source_segment(source, node)
                if body is None:
                    raise ValueError(f"missing function source: {path}:{name}")
            else:
                body = _function(ROOT, path, name)
            rows.append(f"{hashlib.sha256(body.encode()).hexdigest()}  {path}:{name}\n")
    if not public_only:
        for name in ("Row", "Buffers"):
            digest = hashlib.sha256(_impl(SHOTS, name).encode()).hexdigest()
            rows.append(f"{digest}  {SHOTS}:impl {name}\n")
    # Pin named import edges too: a function body alone does not identify
    # a translator or the QURI-selected public Simulator.
    for path, bindings in (
        (Path("python/qulomb/simulator.py"), ("_raise_public_native_error", "NativeSimulator")),
        (Path("python/qulomb_quri/sampler.py"), ("Simulator", "_convert_shot_circuit")),
    ):
        module = ast.parse(_text(path))
        for label in bindings:
            matches = [
                (node.level, node.module, alias.name, alias.asname)
                for node in ast.walk(module)
                if isinstance(node, ast.ImportFrom)
                for alias in node.names
                if (alias.asname or alias.name) == label
            ]
            if len(matches) != 1 or any(
                isinstance(node, ast.Name)
                and node.id == label
                and isinstance(node.ctx, (ast.Store, ast.Del))
                for node in ast.walk(module)
            ):
                raise ValueError(f"unreviewed import binding: {path}:{label}")
            digest = hashlib.sha256(repr(matches).encode()).hexdigest()
            rows.append(f"{digest}  {path}:import {label}\n")
    error_path = CORE / "error.rs"
    digest = hashlib.sha256(_impl(error_path, "CoreErrorCode").encode()).hexdigest()
    rows.append(f"{digest}  {error_path}:impl CoreErrorCode\n")
    return "".join(rows)


def _generated() -> str:
    mres = METAL / "resource.rs"
    simple = SIM / "resource.rs"
    wide = SIM / "wide_measurement.rs"
    kernels = CUDA / "kernels.rs"
    execution = CUDA / "execution.rs"
    metals = METAL / "sampling.rs"
    wide_kernel = CORE / "kernels/measurement_wide.rs"
    metal_entry = _function(ROOT, metals, "run_shots_with_metrics")
    descriptors = metal_entry.split("    let client = metal_client()?;", 1)[1].split(
        "    let actual_seed =", 1
    )[0]
    shared = _function(ROOT, SHOTS, "run")
    batch_preflight = shared.split("    let max_outcomes = measurements", 1)[1].split(
        "    let mut buffers = Buffers::allocate(", 1
    )[0]
    planner = _function(ROOT, SIM / "plan.rs", "new_metal_shots")
    planner_prefix = planner.split("    ) -> Result<Self, CoreError> {\n", 1)[1].split(
        "        validate_metal_shot_peak(circuit)?;", 1
    )[0]
    cuda_entry = _function(ROOT, execution, "run_cuda_shots")
    cuda_before_allocate = cuda_entry.split("    let context = dispatch.initialize_client()?;", 1)[
        1
    ].split("    layout.upload_measurements(&context)?;", 1)[0]
    enqueue = _function(ROOT, wide, "enqueue")
    enqueue_plan = enqueue.split("        let rows = tree.rows;", 1)[1].split(
        "        let [seed_low, seed_high]", 1
    )[0]
    chunks = {
        "COMMON": "\n\n".join(
            [
                _functions(CORE / "statevector.rs", "state_len").replace("pub fn", "fn", 1),
                _functions(simple, "measurement_outcome_words"),
                _constant(wide, "MAX_LEVELS"),
                "#[derive(Clone, Copy, Default)]\n" + _struct(wide, "Level"),
                # The probe keeps this arithmetic at crate root; only the
                # definition's visibility and module prefix are adjusted.
                _struct(wide, "WideTree").replace("pub(super) struct", "struct", 1),
                _impl(wide, "WideTree")
                .replace("pub(super) fn", "fn")
                .replace("super::resource::", "resource::", 1),
                _functions(wide, "size_error"),
                *(_constant(wide_kernel, name) for name in ("TILE", "LIMBS", "RECORD")),
                _functions(
                    kernels, "checked_shot_cube_count checked_wide_static_grid wide_grid_error"
                ),
            ]
        ),
        "BATCH": "\n\n".join(
            [
                _constant(SHOTS, "MAX_BATCH_SHOTS"),
                _struct(SHOTS, "Measurement"),
                "#[derive(Clone, Copy)]\n" + _struct(SHOTS, "Layout"),
                "#[derive(Clone, Copy)]\n" + _struct(SHOTS, "Footprint"),
                _struct(SHOTS, "Row"),
                _impl(SHOTS, "Row"),
                _functions(SHOTS, "size_error batch_capacity"),
            ]
        ),
        "BATCH_PREFLIGHT": "    let max_outcomes = measurements" + batch_preflight,
        "METAL": "\n\n".join(
            [
                "#[derive(Clone, Copy)]\n" + _struct(mres, "MetalResourceLimits"),
                _struct(simple, "MetalShotGrid"),
                _struct(simple, "MetalShotLayout"),
                _impl(simple, "MetalShotLayout"),
                _impl(simple, "MetalShotGrid"),
                _functions(
                    mres,
                    "checked_allocation_bytes checked_aligned_bytes "
                    "preflight_allocation required_address_type validate_address_type "
                    "resource_limits",
                ),
                _functions(metals, "shot_launch_geometry shot_address_type"),
                _functions(CORE / "statevector.rs", "try_reserve_vec<T>"),
            ]
        ),
        "METAL_PLAN": planner_prefix,
        "METAL_PREFLIGHT": descriptors,
        "METAL_LAYOUT": metal_entry.split("        shots::Layout {", 1)[1].split("        },", 1)[
            0
        ],
        "METAL_BACKEND": _functions(metals, "preflight geometry"),
        "CUDA": "\n\n".join(
            [
                "use shots::Measurement as CudaShotMeasurement;",
                _struct(execution, "CudaShotMeasurementInput"),
                "pub(super) " + _struct(execution, "CudaShotLayout"),
                _functions(
                    execution,
                    "validate_measurement_count preflight_cuda_shots validate_shot_measurement "
                    "validate_target",
                ),
                _functions(CORE / "statevector.rs", "try_reserve_vec<T>").replace(
                    "fn try_reserve_vec<T>", "fn host_reserve_vec<T>", 1
                ),
                _functions(execution, "preflight_shot_device_allocations"),
            ]
        ),
        "CUDA_PEAK": _functions(
            simple, "unitary_plane_bytes cuda_unitary_staging_bytes cuda_unitary_upload_peak"
        ).replace("pub(super)", "pub(crate)"),
        "CUDA_RESOURCE": _functions(
            CUDA / "resource.rs",
            "state_buffers_bytes state_component_bytes checked_device_bytes max_allocation_bytes "
            "preflight_allocation unitary_resource_allocation_bytes",
        ),
        "CUDA_GEOMETRY": _functions(
            kernels, "preflight_shot_grid wide_geometry required_address_type cuda_address_type"
        ),
        "CUDA_PREFLIGHT": cuda_before_allocate,
        "CUDA_LAYOUT": cuda_entry.split("        shots::Layout {", 1)[1].split("        },", 1)[0],
        "CUDA_BACKEND": _functions(execution, "preflight geometry"),
        "ACTIVE": "        let rows = tree.rows;" + enqueue_plan,
    }
    probe = (HERE / "shot_admission_probe.rs.in").read_text()
    for key, body in chunks.items():
        probe = probe.replace(f"@{key}@", body)
    return probe


def _replay(out: Path, name: str, source: str, expect: str | None = None) -> None:
    rs = out / f"{name}.rs"
    rs.write_text(source)
    binary = out / name
    subprocess.run(
        ["rustc", "--edition=2024", "-A", "dead_code", str(rs), "-o", str(binary)], check=True
    )
    run = subprocess.run([binary], capture_output=True, text=True, check=False)
    (out / f"{name}.log").write_text(run.stdout + run.stderr)
    if expect is None:
        run.check_returncode()
    elif run.returncode == 0 or expect not in run.stderr:
        raise ValueError(f"live admission mutation not rejected by its checked oracle: {name}")
    print(f"{name}: {'agrees with the oracle' if expect is None else 'rejected'}", flush=True)


def _main() -> None:
    out = Path(sys.argv[1]).resolve()
    out.mkdir()
    version = subprocess.check_output(["lean", "--version"], text=True)
    if not version.startswith("Lean (version 4.36.0,"):
        raise ValueError("pinned Lean 4.36.0 required")
    (out / "source.txt").write_text(
        subprocess.check_output(
            ["git", "-C", str(ROOT), "log", "-1", "--format=%H %T %P"], text=True
        )
    )
    pinned = seam_receipt()
    if pinned != (HERE / "shot_admission_source.sha256").read_text():
        raise ValueError("unreviewed product shot resource/dispatch/error seam")
    (out / "source-receipt.sha256").write_text(pinned)
    # Keep the documented CUDA generic-grid assumption tied to the audited
    # upstream version; the existing schedule lowerer pins its runtime too.
    packages = tomllib.loads(_text(Path("Cargo.lock")))["package"]
    core = [
        (pkg["version"], pkg.get("checksum")) for pkg in packages if pkg["name"] == "cubecl-core"
    ]
    if core != [("0.11.4", "5ae7fef8923f1362f3d211b93144097744f2e46232d9a63f99858480c492a2ed")]:
        raise ValueError("recheck the CubeCL generic grid premise")
    (out / "ActualShotSchedule.lean").write_text(_lower_schedule(ROOT))
    (out / "ActualShotOutcomeWidth.lean").write_text(_lower_width(ROOT))
    command = ["lean", "-DwarningAsError=true"]
    subprocess.run(
        [*command, "-o", "ActualShotOutcomeWidth.olean", "ActualShotOutcomeWidth.lean"],
        cwd=out,
        check=True,
    )
    lean = subprocess.check_output(
        [*command, str(HERE / "ShotAdmission.lean")],
        cwd=out,
        env=os.environ | {"LEAN_PATH": str(out)},
        text=True,
    )
    if "sorryAx" in lean:
        raise ValueError("admission theorem is incomplete")
    (out / "lean.log").write_text(version + lean)
    probe = _generated()
    _replay(out, "admission", probe)
    for tag, old, new, want in (
        (
            "early-descriptor-reserve",
            "if targets.iter().any(|&t| u32::try_from(t).is_err()) {",
            "let _ = try_reserve_vec::<u8>(4)?; "
            "if targets.iter().any(|&t| u32::try_from(t).is_err()) {",
            "pending gate must win",
        ),
        (
            "metal-unrounded-quota",
            "if aligned_bytes > limits.max_allocation_bytes {",
            "if bytes > limits.max_allocation_bytes {",
            "Metal aligned quota",
        ),
        (
            "smallest-buffer",
            "max_outcome_count.max(outcome_count)",
            "max_outcome_count.min(outcome_count)",
            "CUDA widest backing",
        ),
        (
            "dropped-axes",
            "if z > max_z {",
            "if z > max_z.saturating_add(1) {",
            "CUDA axes capacity",
        ),
        (
            "forgot-fixed-bytes",
            "budget.saturating_sub(fixed) / per_row",
            "budget / per_row",
            "joint shot capacity",
        ),
        (
            "forgot-page-limit",
            ".min(allocation / member)",
            ".min(usize::MAX)",
            "joint shot capacity",
        ),
        (
            "forgot-scratch",
            "if scratch { self.state } else { 0 }",
            "0usize",
            "packed batch budget",
        ),
    ):
        if probe.count(old) != 1:
            raise ValueError(f"missing exact production mutation term: {tag}")
        _replay(out, tag, probe.replace(old, new, 1), want)


if __name__ == "__main__":
    _main()
