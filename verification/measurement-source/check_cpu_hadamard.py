"""Compile the live CPU H and measurement leaves against the independent cells."""

import hashlib
import re
import sys
from pathlib import Path

from lower_gpu_density import extract
from lower_seeded_trace import cpu_rng_source

HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1] / "crates/qulomb-core/src"
KERNEL = "simulator/cpu/kernels.rs"
SINGLE = "kernels/single_qubit.rs"
MEAS = "simulator/cpu/measurement.rs"
REDUCTION = "simulator/reduction.rs"
DEVICE = "kernels/measurement.rs"
MARGINAL = "kernels/probability.rs"
ACCUMULATOR = "kernels/pauli_expectation.rs"

SEAMS = {
    "gate.rs": "single_qubit_matrix single_qubit_matrix_f64",
    KERNEL: "launch_f32 launch_f64 launch launch_single",
    SINGLE: "restore_logical_index apply_single_qubit_kernel",
    MEAS: "measurement_outcome_count sample collapse select_measurement_outcome "
    "scan_distribution advance_distribution collapse_scale_f64",
    "simulator/cpu/reduction.rs": "marginal_into",
    DEVICE: "projected_outcome amplitude_weight cpu_measurement_norm_kernel "
    "collapsed_component cpu_measurement_collapse_kernel",
    MARGINAL: "cpu_marginal_probabilities_kernel marginal_probability",
    ACCUMULATOR: "compensated_add",
}


def named(path: str, names: str) -> list[str]:
    """Read the requested production functions in order."""
    source = (CORE / path).read_bytes().decode()
    return [extract(source, name) for name in names.split()]


def accumulator() -> str:
    """Extract the CPU compensated sum without its proof harness."""
    source = (CORE / REDUCTION).read_bytes().decode()
    return source[source.index("#[derive(Default)]") : source.index("#[cfg(kani)]")]


def coefficient(bits: int) -> str:
    """Read the conversion the CPU passes to matrix.re.map and matrix.im.map."""
    text = (CORE / KERNEL).read_text()
    (impl,) = re.findall(rf"^impl Amplitude for f{bits} \{{(.*?)^\}}$", text, re.M | re.S)
    return extract(impl, "coefficient")


def bindings() -> str:
    """Fingerprint the reviewed function bodies and reduction code."""
    bodies = [
        (f"{path}:{name}", body)
        for path, names in SEAMS.items()
        for name, body in zip(names.split(), named(path, names), strict=True)
    ]
    for bits in (32, 64):
        bodies.append((f"{KERNEL}:f{bits}:coefficient", coefficient(bits)))
    bodies.append((f"{REDUCTION}:CompensatedSum", accumulator()))
    return "".join(
        f"{hashlib.sha256(body.encode()).hexdigest()}  {label}\n" for label, body in bodies
    )


def _local(body: str) -> str:
    return re.sub(r"\bpub(?:\((?:super|in [^)]+)\))? ", "", body)


def probe() -> str:
    """Build the isolated Rust probe from the live CPU leaves."""
    cast, gate = named("gate.rs", SEAMS["gate.rs"])
    amplitude = re.search(r"let h = [^;]+;", gate)
    arm = re.search(r"Self::H \{ target } => Some(\(\(.*?\n\s*\)\)),", gate, re.DOTALL)
    projection = re.search(r"self\.single_qubit_matrix_f64\(\)\.map\(.*\n\s*}\)", cast, re.DOTALL)
    if amplitude is None or arm is None or projection is None:
        raise ValueError("changed H coefficient, selected arm or f32 cast")
    matrix = (
        "fn stock64(target: &usize) -> Option<(usize, SingleQubitMatrixF64)> {\n"
        f"{amplitude[0]}\nSome{arm[1]}\n}}\n"
        "fn stock32(target: &usize) -> Option<(usize, SingleQubitMatrix)> {\n"
        + projection[0].replace("self.single_qubit_matrix_f64()", "stock64(target)")
        + "\n}\n"
    )
    # Replay the launch bodies with explicit lane indices. The one-lane
    # marginal launch visits both bins in order. All arithmetic is unchanged.
    kernels = []
    for file in (SINGLE, DEVICE, MARGINAL, ACCUMULATOR):
        for body in named(file, SEAMS[file]):
            if "ABSOLUTE_POS" in body:
                body = body.replace("(\n", "(lane: usize,\n", 1).replace("ABSOLUTE_POS", "lane")
            kernels.append(body.replace("terminate!();", "return;"))
    for bits in (32, 64):
        matrix += (
            coefficient(bits)
            .replace("Self", f"f{bits}")
            .replace("fn coefficient(", f"fn coefficient{bits}(")
            + "\n"
        )
    pieces = {
        "MATRIX": matrix,
        "KERNEL": "\n".join(kernels),
        "MEAS": "\n".join(
            named(
                MEAS,
                "select_measurement_outcome scan_distribution advance_distribution "
                "collapse_scale_f64",
            )
        ),
        "MASS": accumulator(),
        "RNG": cpu_rng_source()[0],
    }
    template = (HERE / "cpu_hadamard_probe.rs.in").read_text()
    for key, value in pieces.items():
        template = template.replace(f"@{key}@", _local(value))
    return template


if __name__ == "__main__":
    if bindings() != (HERE / "cpu-hadamard-source.sha256").read_text():
        raise ValueError("changed active CPU H/measurement source")
    Path(sys.argv[1]).write_text(probe())
