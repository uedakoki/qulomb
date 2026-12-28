"""Compile a tiny native-source replay of Kraus masses, draw and rescaling."""

import re
import subprocess
import sys
from pathlib import Path

from lower_gpu_density import dynamic_cube, extract, squash
from negative_gpu_density import replace_once
from trajectory_host_probe import check_host
from trajectory_normalization_probe import specialize

HERE = Path(__file__).resolve().parent
CORE = "crates/qulomb-core/src"
STAGES = {
    "metal": "simulator/metal/trajectory.rs",
    "cuda": "simulator/runtime/cuda/trajectory.rs",
}
KERNELS = {
    "apply_kraus_statevector_kernel": "trajectory.rs",
    "normalize_trajectory_state_kernel": "trajectory.rs",
    "probabilities_kernel": "probability.rs",
    "pairwise_sum_kernel": "pauli_expectation.rs",
    "copy_expectation_scalar_kernel": "pauli_expectation.rs",
}
CPU = {
    "density.rs": "embed_local",
    "cpu/sampling.rs": "advance_rng next_random",
    "cpu/measurement.rs": "scan_distribution advance_distribution",
}
NEGATIVES = {
    "lost_imaginary": ("re * re + im * im", "re * re + im * 0.0", "GPU"),
    "reused_left": ("contributions[right]", "contributions[absolute_pos]", "GPU"),
    "cpu_square_before_widen": (
        "real * real + imaginary * imaginary // f32",
        "f64::from((real as f32).powi(2) + (imaginary as f32).powi(2))",
        "CPU f32",
    ),
    "cpu_f64_square_narrowed": (
        "real * real + imaginary * imaginary // f64",
        "f64::from((real * real + imaginary * imaginary) as f32)",
        "CPU f64",
    ),
}


def lean_leaves(core: Path) -> str:
    """Project the two named scalar effects of the existing norm dispatch."""
    cpu = (core / "simulator/trajectory/cpu.rs").read_text()
    if not squash(extract(cpu, "probability")).endswith(
        "{letreal:f64=self.re[index].into();letimaginary:f64=self.im[index].into();"
        "real*real+imaginary*imaginary}"
    ) or "norm.add(self.probability(embed_local(base,row,targets)));" not in squash(
        extract(cpu, "apply_kraus")
    ):
        raise ValueError("CPU trajectory must widen each component before squaring")
    leaf = squash(
        dynamic_cube((core / "kernels/probability.rs").read_text(), "probabilities_kernel")
    )
    pair = squash(
        dynamic_cube((core / "kernels/pauli_expectation.rs").read_text(), "pairwise_sum_kernel")
    )
    amplitude = extract((core / "kernels/measurement.rs").read_text(), "amplitude_weight")
    if squash(amplitude) != "fnamplitude_weight<F:Float>(re:F,im:F)->F{re*re+im*im}":
        raise ValueError("changed shared amplitude weight")
    if not leaf.endswith(
        "{ifABSOLUTE_POS>=len{terminate!();}"
        "letreal=A::cast_from(re[ABSOLUTE_POS]);letimag=A::cast_from(im[ABSOLUTE_POS]);"
        "probabilities[ABSOLUTE_POS]=amplitude_weight::<A>(real,imag);}"
    ):
        raise ValueError("changed branch norm square/plane binding")
    if not pair.endswith(
        "{ifABSOLUTE_POS>=stride{terminate!();}"
        "letright=ABSOLUTE_POS+stride;ifright<len{"
        "letsum=contributions[ABSOLUTE_POS]+contributions[right];"
        "contributions[ABSOLUTE_POS]=sum;}}"
    ):
        raise ValueError("changed branch norm reduction inputs/outputs")
    return """namespace NativeBranchMass
def leaf (mul add : Rat → Rat → Rat) (real imaginary : Rat) : Rat :=
  add (mul real real) (mul imaginary imaginary)
def pair (add : Rat → Rat → Rat) (atLane : Nat → Rat) (lane stride : Nat) : Rat :=
  add (atLane lane) (atLane (lane + stride))
end NativeBranchMass"""


def _cpu_source(core: Path, scalar: str) -> str:
    """Replay the CPU launch, ordered sum and normalization on stack buffers."""
    kernels = (core / "kernels/trajectory.rs").read_text()
    cpu = (core / "simulator/trajectory/cpu.rs").read_text()
    apply = extract(cpu, "apply_kraus")
    norm = apply[apply.index("let mut norm =") : apply.rindex("}")]
    norm = replace_once(norm, "self.probability(", f"probability_{scalar}(re, im, ")
    probability = extract(cpu, "probability")
    probability = replace_once(
        probability,
        "fn probability(&self,",
        f"fn probability_{scalar}(re: &[{scalar}], im: &[{scalar}],",
    )
    probability = probability.replace("self.", "")
    probability = replace_once(
        probability,
        "real * real + imaginary * imaginary",
        f"real * real + imaginary * imaginary // {scalar}",
    )
    scale = extract(cpu, "normalize")
    guard = scale[scale.index("if !norm.is_finite()") : scale.index("let len =")]
    (inverse,) = re.findall(r"(norm\.sqrt\(\)\.recip\(\)),", scale)
    names = ("apply_kraus_statevector_kernel", "normalize_trajectory_state_kernel")
    lanes = []
    for name in names:
        source = specialize(dynamic_cube(kernels, name), scalar, "f64")
        source = source.replace("ABSOLUTE_POS", "absolute_pos").replace("terminate!()", "return")
        lanes.append(
            replace_once(source, f"fn {name}(", f"fn {name}_{scalar}(absolute_pos: usize, ")
        )
    return "\n".join(
        [
            *lanes,
            probability,
            f"""
fn apply_kraus_{scalar}(x: &[{scalar}], y: &[{scalar}], re: &mut [{scalar}], im: &mut [{scalar}],
                      channel: &KrausChannel, branch: usize) -> Result<f64, CoreError> {{
    let len = x.len();
    let targets = channel.targets();
    let dimension = channel.dimension();
    let operator = &channel.operators()[branch];
    let indices: Vec<_> = targets.iter().map(|&target| target as u32).collect();
    for lane in 0..=len {{
        apply_kraus_statevector_kernel_{scalar}(lane, x, y, re, im,
            &operator.real.map(|v| v as {scalar}), &operator.imaginary.map(|v| v as {scalar}),
            &indices, len, dimension, targets.len());
    }}
    {norm}
}}
fn normalize_{scalar}(re: &mut [{scalar}], im: &mut [{scalar}], norm: f64)
    -> Result<(), CoreError> {{
    {guard}
    let len = re.len();
    for lane in 0..=len {{
        normalize_trajectory_state_kernel_{scalar}(lane, re, im, len, {inverse});
    }}
    Ok(())
}}""",
        ]
    )


def lower(root: Path) -> str:
    """Use stock source bodies outside the external device/allocator seams."""
    check_host(root)
    core = root / CORE
    native = [
        extract((core / "simulator" / path).read_text(), name)
        for path, names in CPU.items()
        for name in names.split()
    ]
    native.extend(
        extract((core / "simulator/trajectory.rs").read_text(), name)
        for name in ("select_branch", "invalid_branch_probability")
    )
    reduction = (core / "simulator/reduction.rs").read_text().split("#[cfg(kani)]", 1)[0]
    native.append(reduction)
    lean_leaves(core)
    native.extend(_cpu_source(core, scalar) for scalar in ("f32", "f64"))

    weight = extract((core / "kernels/measurement.rs").read_text(), "amplitude_weight")
    native.append(replace_once(weight, "<F: Float>", "").replace(" F", " f32"))
    for name, path in KERNELS.items():
        source = specialize(dynamic_cube((core / "kernels" / path).read_text(), name), "f32", "f32")
        if name == "probabilities_kernel":
            source = replace_once(source, "<T: Float, A: Float>", "")
            source = source.replace("[T]", "[f32]").replace("[A]", "[f32]")
            source = source.replace("A::cast_from", "f32::from").replace("::<A>", "")
        source = source.replace("ABSOLUTE_POS", "absolute_pos").replace("terminate!()", "return")
        native.append(replace_once(source, f"fn {name}(", f"fn {name}(absolute_pos: usize, "))

    template = HERE.joinpath("branch_roundoff_probe.rs.in").read_text()
    for backend, path in STAGES.items():
        file = (core / path).read_text()
        norm = extract(file, "device_norm")
        runs = re.findall(r"let mut stride = len / 2;\s*while stride > 0 \{[^{}]+\}", norm)
        if len(runs) != 1:
            raise ValueError(f"changed {backend} trajectory norm passes")
        args = {
            "metal": "launch_pairwise_sum(client, contributions, stride, len)?;",
            "cuda": "kernels::launch_pairwise_sum(context, contributions, stride, len)?;",
        }[backend]
        loop = replace_once(runs[0], args, "launch_pairwise_sum(&mut contributions, stride, len);")
        template = replace_once(template, f"@{backend.upper()}_PASSES@", loop)
        scale = re.findall(r"let inverse_norm = [^;]+;", extract(file, "apply_channel"))
        if len(scale) != 1:
            raise ValueError(f"changed {backend} scale")
        template = replace_once(template, f"@{backend.upper()}_SCALE@", scale[0])

    # Keep Metal's actual probability checks, accumulator, strict crossing,
    # and last-positive fallback. Replace only the device-call work above
    # the scalar checks, with scalars supplied by the replayed norm cutout.
    metal = extract((core / STAGES["metal"]).read_text(), "apply_channel")
    tail = metal[
        metal.index("        if !probability.is_finite()") : metal.index("    let operator =")
    ]
    template = replace_once(template, "@METAL_SELECT@", tail)
    period = 2**64
    quarter_seed = (2**62 - 1) * pow(6_364_136_223_846_793_005, -1, period) % period
    template = template.replace("@QUARTER_SEED@", str(quarter_seed))
    return replace_once(template, "@SOURCE@", "\n".join(native).replace("pub(super) ", ""))


def run(src: Path, source: str, rejected: str = "") -> None:
    """Distinguish behavioral assertion failures from compilation failures."""
    src.write_text(source)
    binary = src.with_suffix("")
    subprocess.run(
        ["rustc", "--edition", "2024", "--test", str(src), "-o", str(binary)],
        check=True,
    )
    execution = subprocess.run(
        [str(binary), "--nocapture"], capture_output=True, text=True, check=False
    )
    src.with_suffix(".log").write_text(execution.stdout + execution.stderr)
    if rejected:
        if (
            execution.returncode != 101
            or f"independent {rejected} branch masses" not in execution.stderr
        ):
            raise ValueError(f"expected the numerical witness to reject {src.stem}")
    else:
        execution.check_returncode()


if __name__ == "__main__":
    if sys.argv[1:] == ["--lean"]:
        print(lean_leaves(HERE.parent.parent / CORE))
        sys.exit()
    output = Path(sys.argv[1]).resolve()
    output.mkdir()
    source = lower(HERE.parent.parent)
    run(output / "positive.rs", source)
    for name, (old, new, rejected) in NEGATIVES.items():
        run(output / f"{name}.rs", replace_once(source, old, new), rejected)
