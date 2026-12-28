"""Regression probes for the actual PauliRotation route and admission guards."""

import argparse
import subprocess
from pathlib import Path

from check_source import (
    CATALOG,
    CONVERTER,
    CORE,
    CUDA,
    METAL_EXECUTION,
    PYTHON,
    RUN_HOST,
    RUN_KERNEL,
    RUST,
    check_source,
)
from lower_gpu_density import extract

ROUTE = "run_with_options_and_metrics_inner(circuit, options, false)"
ARITY = "    minimum, maximum = _arity_bounds(arity)\n"
ATTRIBUTE = 'address_type = "dynamic"'
CATALOG_ROW = '        "pauli_rotation",\n        (1, None),\n        0,'


def check_metal_flag(source: str, scratch: Path, expected: bool) -> None:
    """Compile only the actual two route functions against a bool-recording stub."""
    entrypoints = (
        extract(source, "run_with_options_and_metrics"),
        extract(source, "run_unfused_with_options_and_metrics"),
    )
    work = scratch / f"metal-{expected}.rs"
    work.write_text(
        """pub struct Circuit;
pub struct RunOptions<'a>(&'a ());
pub type MetalRunResult = bool;
pub type CoreError = ();
fn run_with_options_and_metrics_inner(
    _: &Circuit, options: RunOptions<'_>, fused: bool,
) -> Result<MetalRunResult, CoreError> {
    let _ = options.0;
    Ok(fused)
}
"""
        + "\n".join(entrypoints)
        + f"""
fn main() {{
    assert!(run_with_options_and_metrics(&Circuit, RunOptions(&())).unwrap());
    assert_eq!(
        run_unfused_with_options_and_metrics(&Circuit, RunOptions(&())).unwrap(),
        {str(expected).lower()},
    );
}}
"""
    )
    binary = work.with_suffix("")
    subprocess.run(["rustc", "--edition=2021", str(work), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def main() -> None:
    """Confirm the live dependencies are not optional in the source proof."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("scratch", type=Path)
    args = parser.parse_args()
    stage = args.scratch / "route-mutants"
    for file in RUST.keys() | PYTHON.keys() | {CATALOG}:
        dst = stage / file
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((args.root / file).read_bytes())
    check_source(stage)
    metal = (stage / METAL_EXECUTION).read_text()
    check_metal_flag(metal, stage, expected=False)
    cases = (
        (
            CORE + "simulator/dispatch.rs",
            "Precision::F32 => run_cuda_f32(circuit, options, gate_fusion)",
            "Precision::F32 => run_cuda_f32(circuit, options, false)",
            "dispatch.rs:run_cuda",
        ),
        (
            CORE + "simulator/density.rs",
            "Precision::F32 => super::runtime::run_cuda_density(request)",
            "Precision::F32 => run_gpu(super::gpu::Gpu::Cuda, &request)",
            "density.rs:run_cuda",
        ),
        (
            CUDA + "execution.rs",
            "remaining = &remaining[run.count..];",
            "remaining = tail;",
            "unrecognized rotation prefix in execute_to_device",
        ),
        (
            CUDA + "execution.rs",
            "&buffers.real,\n                            &buffers.imag,",
            "&buffers.imag,\n                            &buffers.real,",
            "unrecognized rotation prefix in execute_to_device",
        ),
        (
            METAL_EXECUTION,
            "rotation::launch_rotation_run(client, re_handle, im_handle, len, run)",
            "rotation::launch_rotation_run(client, im_handle, re_handle, len, run)",
            "unrecognized Metal rotation operands",
        ),
        (RUN_HOST, "MAX_ROTATIONS: usize = 32", "MAX_ROTATIONS: usize = 33", f"{RUN_HOST}:*"),
        (RUN_HOST, "term.flip != run.flip", "term.flip == run.flip", "rotation_run"),
        (RUN_HOST, "phase & !anchor", "phase & anchor", "rotation_term"),
        (RUN_HOST, "x: c * x - s * z", "x: c * x + s * z", "compose"),
        (RUN_HOST, " / (1.0 + r)", " / (1.0 - r)", "coefficients"),
        (RUN_HOST, "span[k] ^ relative", "span[k] | relative", "rotation_run"),
        (RUN_KERNEL, "y = -y;", "z = -z;", "apply_rotation_run_kernel"),
        (RUN_KERNEL, "- y * br + x * bi", "- y * br - x * bi", "apply_rotation_run_kernel"),
        (
            METAL_EXECUTION,
            ROUTE,
            ROUTE.replace("false", "true"),
            "run_unfused_with_options_and_metrics",
        ),
        (
            CONVERTER,
            ARITY,
            ARITY + '    if field == "control" and maximum == 0:\n        return\n',
            "_validate_quri_qubit_arity",
        ),
        (
            CONVERTER,
            "    return targets\n\n\ndef _read_and_validate_controls",
            '    return targets[::-1] if name == "PauliRotation" else targets\n\n\n'
            "def _read_and_validate_controls",
            "_read_and_validate_targets",
        ),
        (
            "python/qulomb/simulator.py",
            "return self._run_with_gate_fusion(circuit, initial_state, gate_fusion=False)",
            "return self._run_with_gate_fusion(circuit, initial_state, gate_fusion=True)",
            "_run_unfused",
        ),
        (CATALOG, CATALOG_ROW, CATALOG_ROW[:-2] + "1,", f"{CATALOG}:PauliRotation"),
        (
            CATALOG,
            '"Pauli", CompatibilityClass.DIRECT_CONCRETE, "pauli",',
            '"Pauli", CompatibilityClass.DIRECT_CONCRETE, "identity",',
            f"{CATALOG}:Pauli",
        ),
        (
            CORE + "kernels/pauli_rotation.rs",
            ATTRIBUTE,
            ATTRIBUTE.replace('"dynamic"', '" dynamic"'),
            "CubeCL dynamic address attribute",
        ),
    )
    for file, old, new, diagnostic in cases:
        path = stage / file
        source = path.read_text()
        if source.count(old) != 1:
            raise AssertionError(f"lost mutation site: {file}")
        changed = source.replace(old, new)
        path.write_text(changed)
        try:
            check_source(stage)
        except ValueError as exc:
            if diagnostic not in str(exc):
                raise
        else:
            raise AssertionError(f"mutant passed source proof: {file}")
        finally:
            path.write_text(source)
        if file == METAL_EXECUTION and old == ROUTE:
            check_metal_flag(changed, stage, expected=True)
        print(f"Rejected route mutant: {diagnostic}")


if __name__ == "__main__":
    main()
