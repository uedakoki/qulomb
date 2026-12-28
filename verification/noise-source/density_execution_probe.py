"""Check exact density input/launch seams and execute extracted Rust host and kernel bodies."""

import re
import subprocess
import sys
from pathlib import Path

from lower_density_observable import _function_digest
from lower_gpu_density import extract
from negative_gpu_density import replace_once
from quri_pauli import pauli_ids

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/"
METAL = CORE + "simulator/metal/density.rs"
CUDA = CORE + "simulator/runtime/cuda/density.rs"
CUDA_RES = CORE + "simulator/runtime/cuda/resource.rs"
PY_SIM = "python/qulomb/simulator.py"
CELL = CORE + "kernels/density.rs"
SEAMS = {
    METAL: (
        "initialize_density launch_pure_state_density "
        "apply_density_operations launch_conjugate_density_imaginary launch_kraus_channel"
    ),
    CUDA: "initialize_density apply_density_operations apply_kraus_channel",
    CORE + "simulator/metal/resource.rs": "create_buffer",
    CUDA_RES: "initialize_from_parts upload_f32 f32_bytes upload",
    CORE + "simulator/metal/dispatch.rs": (
        "launch_gate_with_offset offset_qubit launch_unitary_with_offset"
    ),
    CORE + "simulator/runtime/cuda/kernels.rs": (
        "launch_density_initialize launch_pure_state_density launch_conjugate_density_imaginary "
        "execute_prepared_gate_with_offset launch_gate offset_qubit launch_unitary"
    ),
    CORE + "simulator/runtime/cuda/execution.rs": "validate_f32_density_gates",
    CORE + "simulator/density.rs": "validate_density_request validate_initial_state",
    CELL: (
        "initialize_density_kernel pure_state_density_kernel conjugate_density_imaginary_kernel"
    ),
    "crates/qulomb-python/src/simulator/density.rs": "validate_initial_state",
    "crates/qulomb-python/src/simulator/request.rs": (
        "prepare_initial_state as_borrowed try_split_complex32"
    ),
    PY_SIM: "_normalize_density_initial_state",
    "python/qulomb/_simulator_input.py": "normalize_initial_state _normalize_statevector",
    "python/qulomb_quri/density.py": "_initial_state _materialize_initial_state _density_request",
    "python/qulomb_quri/convert.py": (
        "convert_circuit _convert_circuit _gate_name _append_concrete_gate _convert_direct_gate"
    ),
    "python/qulomb_quri/_density_noise.py": (
        "_scheduled_noise _append_noise_pairs _plan_noise_model _materialize_noise_plan"
    ),
}
BODY = {
    "METAL": (METAL, "apply_density_operations"),
    "CUDA": (CUDA, "apply_density_operations"),
    "CUDA_UPLOAD": (CUDA_RES, "initialize_from_parts"),
    "BASIS": (CELL, "initialize_density_kernel"),
    "PURE": (CELL, "pure_state_density_kernel"),
    "CONJUGATE": (CELL, "conjugate_density_imaginary_kernel"),
}

# Real, compiling edits to the checked declarations; the executable oracle must reject them.
MUTANTS = {
    "cuda_upload_planes": (
        "CUDA_UPLOAD",
        "Ok(Self { real, imag })",
        "Ok(Self { real: imag, imag: real })",
        "upload",
    ),
    "metal_terminal": ("METAL", "0..=gates.len()", "0..gates.len()", "schedule"),
    "metal_first_error": (
        "METAL",
        "launch_kraus_channel(",
        "let _ = launch_kraus_channel(",
        "schedule",
    ),
    "cuda_right_offset": (
        "CUDA",
        "matrix_len, gate, 0, workspace",
        "matrix_len, gate, qubit_count, workspace",
        "schedule",
    ),
    "cuda_lost_conjugation": (
        "CUDA",
        'catch_stage("cuda", LifecycleStage::Launch, || {\n'
        "                kernels::launch_conjugate_density_imaginary("
        "context, &state.imag, matrix_len)\n            })?;",
        "let _ = (&state.imag, matrix_len);",
        "schedule",
    ),
    "basis_plane": ("BASIS", "re[index] = F::new(1.0_f32)", "im[index] = F::new(1.0_f32)", "cell"),
    "outer_transpose": (
        "PURE",
        "row_im * column_re - row_re * column_im",
        "row_re * column_im - row_im * column_re",
        "cell",
    ),
    "conjugation_padding": ("CONJUGATE", "index >= matrix_len", "index > matrix_len", "cell"),
}


def _source_map(root: Path) -> dict[str, str]:
    return {path: (root / path).read_bytes().decode("utf-8") for path in SEAMS}


def _fingerprints(sources: dict[str, str]) -> dict[str, str]:
    pauli_ids(sources["python/qulomb_quri/convert.py"])
    return {
        f"{path}:{name}": _function_digest(path, name, sources[path])
        for path, names in SEAMS.items()
        for name in names.split()
    }


def _run_probe(sources: dict[str, str], output: Path, mutant: str) -> None:
    template = HERE.joinpath("density_execution_probe.rs.in").read_text()
    for role, (path, name) in BODY.items():
        body = extract(sources[path], name)
        if mutant and role == MUTANTS[mutant][0]:
            _, old, new, _ = MUTANTS[mutant]
            if mutant == "metal_first_error":
                body = replace_once(
                    body,
                    "                limits,\n            )?;",
                    "                limits,\n            );",
                )
            body = (
                body.replace(old, new, 1)
                if mutant == "cuda_lost_conjugation"
                else replace_once(body, old, new)
            )
            if mutant == "cuda_lost_conjugation" and body.count(new) != 1:
                raise ValueError("unexpected CUDA conjugation source")
        if path == CELL:
            # Specialize the shared cell at the GPU launch type.
            body = replace_once(body, "<F: Float>", "").replace("[F]", "[f32]")
            for constant in ("0.0_f32", "1.0_f32"):
                body = body.replace(f"F::new({constant})", constant)
            body = replace_once(body, "ABSOLUTE_POS", "absolute_pos")
            body = re.sub(r"(?<=fn )\w+\(", lambda m: m[0] + "absolute_pos: usize,", body, count=1)
        template = replace_once(template, f"@{role}@", body)
    path = output / f"{mutant or 'positive'}.rs"
    path.write_text(template)
    binary = path.with_suffix("")
    subprocess.run(
        ["rustc", "--edition", "2024", "--test", str(path), "-o", str(binary)], check=True
    )
    report = subprocess.run([str(binary)], text=True, capture_output=True, check=False)
    path.with_suffix(".log").write_text(report.stdout + report.stderr)
    if not mutant:
        report.check_returncode()
    else:
        expected = {
            "schedule": "extracted_schedule_checks_placement_planes_and_first_error",
            "cell": "extracted_cell_source_checks_guard_and_two_plane_roles",
            "upload": "extracted_cuda_upload_retains_real_and_imaginary_roles",
        }[MUTANTS[mutant][3]]
        if report.returncode != 101 or f"test {expected} ... FAILED" not in report.stdout:
            raise ValueError(f"expected execution (not compilation) to reject {mutant}")


def _check_seams(sources: dict[str, str], expected: dict[str, str]) -> None:
    actual = _fingerprints(sources)
    if expected.keys() != actual.keys():
        raise ValueError("density execution seam inventory changed")
    for name in actual:
        if expected[name] != actual[name]:
            raise ValueError(f"changed density execution seam: {name}")


def _check_input_mutant(sources: dict[str, str], expected: dict[str, str]) -> None:
    original = sources[PY_SIM]
    # Unit-norm, same shape and dtype, but conjugates valid contiguous QURI input.
    mutant = replace_once(
        original,
        "return normalizer.normalize_initial_state(array)",
        "return normalizer.normalize_initial_state(array.conjugate())",
    )
    try:
        _check_seams({**sources, PY_SIM: mutant}, expected)
    except ValueError as rejection:
        if str(rejection) != (
            f"changed density execution seam: {PY_SIM}:_normalize_density_initial_state"
        ):
            raise
    else:
        raise ValueError("the density input seam accepted a conjugated statevector")
    print("Rejected: live contiguous statevector conjugation in the public density bridge")


def _check(root: Path, output: Path) -> None:
    sources = _source_map(root)
    expected = dict(
        line.split()
        for line in HERE.joinpath("density_execution_source.sha256").read_text().splitlines()
    )
    _check_seams(sources, expected)
    _check_input_mutant(sources, expected)
    for mutant in ("", *MUTANTS):
        _run_probe(sources, output, mutant)
    print(
        "Extracted Rust schedule/cells/upload PASS; "
        f"{len(MUTANTS)} compiling source mutations rejected"
    )


if __name__ == "__main__":
    _check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
