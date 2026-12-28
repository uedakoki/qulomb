"""Replay actual shared trajectory terminal sources and sorted sparse aggregation."""

import re
import subprocess
import sys
from pathlib import Path
from runpy import run_path

from lower_density_observable import _function_digest
from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src/"
CELL = CORE + "kernels/trajectory.rs"
SHARED = CORE + "simulator/trajectory.rs"
METAL = CORE + "simulator/metal/trajectory.rs"
CUDA = CORE + "simulator/runtime/cuda/trajectory.rs"
BINDING_REQUEST = "crates/qulomb-python/src/simulator/request.rs"
SAMPLING = CORE + "simulator/cpu/sampling.rs"
BODY = {
    "PARSE_DEVICE": (BINDING_REQUEST, "parse_device"),
    "CUDA_ACCESSOR": (CUDA, "run_trajectory"),
    "CUDA_RUNTIME": (CORE + "simulator/runtime.rs", "run_cuda_trajectory"),
    "CUDA_ENTRY": (CORE + "simulator/trajectory.rs", "run_cuda"),
    "NATIVE_TRAJECTORY": ("crates/qulomb-python/src/simulator/core.rs", "run_trajectory"),
    "LEAVES": (CELL, "trajectory_probability_tree_leaves_kernel"),
    "LEVEL": (CELL, "trajectory_probability_tree_level_kernel"),
    "PICK": (CELL, "sample_trajectory_outcome_kernel"),
    "METAL_CHANNEL": (METAL, "apply_channel"),
    "CUDA_CHANNEL": (CUDA, "apply_channel"),
    "SELECT": (CORE + "simulator/trajectory.rs", "select_branch"),
    "INVALID": (CORE + "simulator/trajectory.rs", "invalid_branch_probability"),
    "SCAN": (CORE + "simulator/cpu/measurement.rs", "scan_distribution"),
    "ADVANCE": (CORE + "simulator/cpu/measurement.rs", "advance_distribution"),
    "HISTOGRAM": (SHARED, "increment_gpu_count"),
    "METAL_COUNT": (METAL, "increment_count"),
    "CUDA_COUNT": (CUDA, "increment_count"),
    "METAL_LOOP": (METAL, "run_trajectory"),
    "CUDA_LOOP": (CUDA, "run_cuda_trajectory"),
    "SEED_INIT": (SAMPLING, "initialize_rng"),
}
MUTANTS = {
    "cuda_f32_runs_shared": (
        "CUDA_ENTRY",
        "crate::simulator::runtime::run_cuda_trajectory(request)",
        "gpu::run(super::gpu::Gpu::Cuda, request)",
        "selected_native_cuda_propagates",
    ),
    "cuda_f64_runs_f32": (
        "CUDA_ENTRY",
        "gpu::run(super::gpu::Gpu::Cuda, request)",
        "crate::simulator::runtime::run_cuda_trajectory(request)",
        "selected_native_cuda_f64",
    ),
    "cuda_f64_runs_vulkan": (
        "CUDA_ENTRY",
        "super::gpu::Gpu::Cuda",
        "super::gpu::Gpu::Vulkan",
        "selected_native_cuda_f64",
    ),
    "cuda_dispatch_runs_cpu": (
        "CUDA_ACCESSOR",
        "run_cuda_trajectory(self, request)",
        "crate::simulator::trajectory::run_cpu(request)",
        "selected_native_cuda",
    ),
    "cuda_routes_to_cpu": (
        "PARSE_DEVICE",
        "Ok(Device::Cuda)",
        "Ok(Device::Cpu)",
        "request_device::selected_device",
    ),
    "stale_metal_imaginary": (
        "METAL_CHANNEL",
        "std::mem::swap(state_im, scratch_im);",
        "",
        "actual_shot_loops",
    ),
    "stale_cuda_pair": (
        "CUDA_CHANNEL",
        "std::mem::swap(state, scratch);",
        "",
        "actual_shot_loops",
    ),
    "partial_metal": (
        "METAL_LOOP",
        "sync_client(&client, &[&outcome])?;",
        "if let Err(e) = sync_client(&client, &[&outcome]) { "
        "if counts.is_empty() { return Err(e); } "
        "return Ok(StochasticResult::from_counts(counts)); }",
        "actual_shot_loops",
    ),
    "stale_reset": (
        "METAL_LOOP",
        "&initial_re_handle,\n            &initial_im_handle,",
        "&scratch_re,\n            &initial_im_handle,",
        "actual_shot_loops",
    ),
    "skip_terminal_placement": (
        "CUDA_LOOP",
        "0..=request.circuit.gates().len()",
        "0..request.circuit.gates().len()",
        "actual_shot_loops",
    ),
    "return_partial_on_invalid": (
        "CUDA_LOOP",
        "return Err(CoreError::BackendExecutionFailed(\n"
        '                "CUDA trajectory sampler found no positive finite outcome".to_owned(),\n'
        "            ));",
        "return Ok(StochasticResult::from_counts(counts));",
        "actual_shot_loops",
    ),
    "real_only": ("LEAVES", "imaginary * imaginary", "real * real", "terminal_tree"),
    "left_twice": ("LEVEL", "node * 2usize + 1usize", "node * 2usize", "terminal_tree"),
    "closed_boundary": (
        "PICK",
        "threshold < left_probability",
        "threshold <= left_probability",
        "terminal_tree",
    ),
    "wrong_residual": (
        "PICK",
        "threshold -= left_probability",
        "threshold -= right_probability",
        "terminal_tree",
    ),
    "wrong-key": ("PICK", "(node - len) as u64", "(node - len + 1usize) as u64", "terminal_tree"),
    "valid_zero_on_invalid": (
        "PICK",
        "outcome[0] = len as u64",
        "outcome[0] = 0",
        "terminal_invalid",
    ),
    "narrow_count_key": (
        "HISTOGRAM",
        "counts.insert(position, (outcome, 1))",
        "counts.insert(position, (u64::from(outcome as u32), 1))",
        "trajectory_sparse",
    ),
    "reset_numeric_seed": (
        "METAL_LOOP",
        "initialize_rng(request.seed)?;",
        "initialize_rng(Some(0))?;",
        "actual_shot_loops",
    ),
}

SEAMS = {
    CELL: (
        "trajectory_probability_tree_leaves_kernel trajectory_probability_tree_level_kernel "
        "sample_trajectory_outcome_kernel"
    ),
    METAL: "run_trajectory initial_state_parts launch_terminal_sample increment_count",
    CUDA: "run_trajectory run_cuda_trajectory initial_state_parts read_u64_scalar increment_count",
    CORE + "simulator/runtime/cuda/kernels.rs": (
        "launch_trajectory_probability_tree_leaves launch_trajectory_probability_tree_level "
        "launch_sample_trajectory_outcome execute_prepared_gate cuda_address_type"
    ),
    CORE + "simulator/runtime/cuda/execution.rs": "sync_client",
    CORE + "simulator/metal/device.rs": "sync_client",
    CORE + "simulator/metal/resource.rs": "create_buffer read_buffer",
    CORE + "simulator/runtime/cuda/resource.rs": "initialize_from_parts upload_f32 f32_bytes",
    CORE + "simulator/metal/readback.rs": "checked_readback",
    CORE + "simulator/runtime.rs": "run_cuda_trajectory",
    SHARED: "run_cuda into_counts from_counts gpu_initial_state_parts increment_gpu_count",
    "crates/qulomb-python/src/simulator/core.rs": "run_trajectory",
    "crates/qulomb-python/src/simulator.rs": "new run_trajectory",
    "crates/qulomb-python/src/simulator/trajectory.rs": "prepare_channels",
    BINDING_REQUEST: "parse_device prepare_initial_state as_borrowed try_split_complex32",
    "crates/qulomb-python/src/error.rs": "to_py_err",
    "python/qulomb/simulator.py": "__init__ _run_trajectory _prepare_initial_state",
    "python/qulomb/_error_translation.py": "raise_public_native_error",
    "python/qulomb/_simulator_input.py": "normalize_initial_state _normalize_statevector",
    "python/qulomb/_protocols.py": "native_args",
    "python/qulomb_quri/state.py": "_convert_state",
    "python/qulomb_quri/_density_noise.py": (
        "_scheduled_noise _append_noise_pairs _plan_noise_model _materialize_noise_plan"
    ),
    "python/qulomb_quri/sampler.py": (
        "_stochastic_trajectory_counts create_stochastic_vector_sampler "
        "create_stochastic_vector_state_sampler"
    ),
}


def _seams(root: Path) -> dict[str, str]:
    return {
        f"{path}:{name}": _function_digest(path, name, (root / path).read_bytes().decode("utf-8"))
        for path, names in SEAMS.items()
        for name in names.split()
    }


def _seeded_loop(host: str) -> tuple[str, str, str]:
    opener = "    for _ in 0..shots {"
    prefix, sep, loop = host.partition(opener)
    if not sep or "initialize_rng(" in loop or loop.count("next_random(&mut rng)") != 1:
        raise ValueError("expected one CUDA/Metal cursor outside the shot loop")
    (seed,) = re.findall(
        r"let mut rng = initialize_rng\((request\.seed|Some\([0-9]+\))\)\?;", prefix
    )
    if re.findall(r"apply_channel\([\s\S]*?(&mut rng),\s*\)\?;", loop) != ["&mut rng"]:
        raise ValueError("expected the actual current cursor at the channel boundary")
    return seed, f"let mut rng = initialize_rng({seed})?;", opener + loop[: loop.rindex("}")]


def _seed_projection(root: Path, out: Path) -> str:
    # Use the same source extraction and arithmetic witness as explicit CPU shots.
    reference = run_path(str(root / "verification/measurement-source/lower_seeded_trace.py"))
    rng, lean = reference["cpu_rng_source"]("actualGpu")
    for device, role in (("metal", "METAL_LOOP"), ("cuda", "CUDA_LOOP")):
        path, name = BODY[role]
        host = extract((root / path).read_text(), name)
        seed, _, _ = _seeded_loop(host)
        supplied = "word" if seed == "request.seed" else seed[5:-1]
        argument = "word" if seed == "request.seed" else "_word"
        lean += f"def {device}Initial ({argument} : BitVec 64) : BitVec 64 := {supplied}\n"
    (out / "ActualGpuTrajectorySeed.lean").write_text(
        "import Init.Data.BitVec.Lemmas\nnamespace ActualGpuTrajectorySeed\n"
        + lean
        + "end ActualGpuTrajectorySeed\n"
    )
    return rng


def _run(root: Path, out: Path, mutant: str, rng: str) -> None:
    template = replace_once(
        HERE.joinpath("trajectory_terminal_probe.rs.in").read_text(), "@RNG@", rng
    )
    reduction = (root / CORE / "simulator/reduction.rs").read_text().split("#[cfg(kani)]")[0]
    template = replace_once(template, "@REDUCTION@", reduction.replace("pub(super) ", ""))
    for role, (path, name) in BODY.items():
        source = (root / path).read_text(encoding="utf-8")
        if mutant == "wrong-key" and role == "PICK":
            _, old, new, _ = MUTANTS[mutant]
            source = replace_once(source, old, new)
            (out / "wrong-key-kernel.rs").write_text(source)
        body = extract(source, name)
        if role.endswith("_LOOP"):
            _, init, loop = _seeded_loop(body)
            body = init + "\n" + replace_once(loop, "apply_channel(", "visit_channel(")
            # Observe, but don't replace, the actual updated word and f32 cast.
            observer = "client" if role == "METAL_LOOP" else "context"
            draw = "let threshold = next_random(&mut rng) as f32;"
            body = replace_once(
                body, draw, f"{draw}\n        {observer}.terminal_draw(&rng, threshold);"
            )
        if mutant and mutant != "wrong-key" and role == MUTANTS[mutant][0]:
            _, old, new, _ = MUTANTS[mutant]
            body = replace_once(body, old, new)
        if role in ("SELECT", "INVALID", "SCAN", "ADVANCE"):
            body = body[body.index("fn ") :]
        if role in ("CUDA_ACCESSOR", "CUDA_RUNTIME"):
            # The helper extractor keeps the signature/body but drops scoped visibility.
            # The fixture nests the actual modules and exposes just their parent call.
            visibility = "pub(super)" if role == "CUDA_ACCESSOR" else "pub(crate)"
            body = replace_once(body, f"fn {name}(", f"{visibility} fn {name}(")
        if role == "HISTOGRAM":
            body = body.removeprefix("pub(super) ")
        elif role.endswith("_COUNT"):
            body = replace_once(body, "fn increment_count(", "pub(super) fn increment_count(")
        elif path == CELL:
            body = replace_once(body, "ABSOLUTE_POS", "absolute_pos")
            body = replace_once(body, f"fn {name}(", f"fn {name}(absolute_pos: usize,")
            if role == "PICK":
                body = replace_once(body, ".is_inf()", ".is_infinite()")
        template = replace_once(template, f"@{role}@", body)
    src = out / f"{mutant or 'positive'}.rs"
    src.write_text(template)
    binary = src.with_suffix("")
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2024",
            "--test",
            "--cfg",
            'feature="cuda"',
            "--cfg",
            'feature="metal"',
            str(src),
            "-o",
            str(binary),
        ],
        check=True,
    )
    run = subprocess.run([str(binary)], text=True, capture_output=True, check=False)
    src.with_suffix(".log").write_text(run.stdout + run.stderr)
    if mutant:
        test_prefix = MUTANTS[mutant][3]
        if run.returncode != 101 or not re.search(
            rf"test {test_prefix}\w+ \.\.\. FAILED", run.stdout
        ):
            raise ValueError(f"expected real execution failure, not a compile error: {mutant}")
    else:
        run.check_returncode()


def _check(root: Path, out: Path) -> None:
    # The GPU loop and RNG functions must be active, not named cfg-decoys.
    # Reuse the whole public/native source archive of the existing state path.
    subprocess.run(
        [
            sys.executable,
            "-B",
            str(root / "verification/check_capture_source.py"),
            str(root),
            str(HERE / "trajectory-state-live.sha256"),
        ],
        check=True,
    )
    expected = dict(
        line.split()
        for line in HERE.joinpath("trajectory_terminal_source.sha256").read_text().splitlines()
    )
    got = _seams(root)
    if got.keys() != expected.keys():
        raise ValueError("trajectory terminal source inventory changed")
    for seam in got:
        if got[seam] != expected[seam]:
            raise ValueError(f"review changed trajectory terminal seam: {seam}")
    rng = _seed_projection(root, out)
    for mutant in ("", *MUTANTS):
        _run(root, out, mutant, rng)
    print(f"PASS actual tree and histogram; rejected {len(MUTANTS)} compiling source mutations")


if __name__ == "__main__":
    if sys.argv[1] == "--seed-projection":
        _seed_projection(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        _check(Path(sys.argv[1]), Path(sys.argv[2]))
