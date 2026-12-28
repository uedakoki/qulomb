"""Replay selected, normalized GPU lane source through a finite interference fixture."""

import subprocess
import sys
from pathlib import Path

from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
NAMES = (
    "apply_kraus_statevector_kernel",
    "normalize_trajectory_state_kernel",
    "trajectory_probability_tree_leaves_kernel",
    "trajectory_probability_tree_level_kernel",
    "sample_trajectory_outcome_kernel",
)


def specialize(body: str, scalar: str, accumulator: str) -> str:
    """Instantiate CubeCL scalar operations on host f32 or f64 slices."""
    if "fn apply_kraus_statevector_kernel<" in body:
        body = replace_once(body, "<F: Float>", "").replace("[F]", f"[{scalar}]")
        body = body.replace("F::new(0.0f32)", f"0.0{scalar}")
    if "fn normalize_trajectory_state_kernel<" in body:
        body = replace_once(body, "<F: Float, A: Float + LaunchArg>", "")
        body = body.replace("[F]", f"[{scalar}]").replace(
            "inverse_norm: A", f"inverse_norm: {accumulator}"
        )
        for lane in ("state_re[index]", "state_im[index]"):
            result = f"{lane} *= inverse_norm;"
            if scalar != accumulator:
                result = f"{lane} = ({accumulator}::from({lane}) * inverse_norm) as {scalar};"
            body = replace_once(
                body,
                f"{lane} = F::cast_from(A::cast_from({lane}) * inverse_norm);",
                result,
            )
    return body


def _replay(root: Path, out: Path, variant: str) -> None:
    kernels = (root / "crates/qulomb-core/src/kernels/trajectory.rs").read_text()
    bodies = []
    for name in NAMES:
        body = extract(kernels, name)
        body = specialize(body, "f32", "f32")
        body = replace_once(body, "ABSOLUTE_POS", "absolute_pos")
        body = replace_once(body, f"fn {name}(", f"fn {name}(absolute_pos: usize,")
        if name == "sample_trajectory_outcome_kernel":
            body = replace_once(body, ".is_inf()", ".is_infinite()")
        if name == "normalize_trajectory_state_kernel" and variant == "wrong-normal-phase":
            body = replace_once(
                body, "state_im[index] *= inverse_norm;", "state_im[index] *= -inverse_norm;"
            )
        bodies.append(body)
    template = (HERE / "trajectory_normalization_probe.rs.in").read_text()
    source = out / f"{variant}.rs"
    source.write_text(replace_once(template, "@KERNELS@", "\n\n".join(bodies)))
    binary = source.with_suffix("")
    subprocess.run(["rustc", "--edition", "2024", str(source), "-o", str(binary)], check=True)
    result = subprocess.run([str(binary)], check=False, capture_output=True, text=True)
    (out / f"{variant}.log").write_text(result.stdout + result.stderr)
    expected = 1 if variant == "wrong-normal-phase" else 0
    if f"normalized mass near 1; actual terminal key {expected}\n" not in result.stdout:
        raise ValueError(f"probe did not reach required terminal key: {variant}")
    if expected == 0 and result.returncode != 0:
        raise ValueError(f"stock phase probe failed: {variant}")
    if expected == 1 and (
        result.returncode == 0
        or "normalized phase must survive to the public basis key" not in result.stderr
    ):
        raise ValueError("phase mutant did not fail specifically at the terminal key")
    print(f"{variant}: terminal key {expected}, normalized mass retained")


if __name__ == "__main__":
    for mode in ("positive", "wrong-normal-phase"):
        _replay(Path(sys.argv[1]), Path(sys.argv[2]), mode)
