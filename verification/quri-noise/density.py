"""Connect the two Rust density schedulers to the same boundary predicate."""

import re
import sys
from pathlib import Path

import density_execution_probe as probe
import lower_cpu_sampler as sampler
import lower_gpu_density_host as gpu
from lower_gpu_density import extract, squash
from negative_gpu_density import replace_once

BASE = Path("crates/qulomb-core/src/simulator")
SCHEDULE = """
let mut gate = 0;
let mut app = 0;
loop {
    if app < applications.len() && after_gate(&applications[app]) OP gate {
        perform(Scheduled::Channel(&applications[app]))?;
        app += 1;
    } else if gate < gates.len() {
        perform(Scheduled::Gate(&gates[gate]))?;
        gate += 1;
    } else {
        return Ok(());
    }
}
"""


def project(schedule: str, cube: str) -> str:
    """Read the shared loop guard and the actual precision and result planes."""
    body = extract(schedule, "try_schedule")
    (op,) = re.findall(r"after_gate\(&applications\[app\]\) (==|!=) gate", body)
    gpu.require_body(body, SCHEDULE.replace("OP", op), "shared cursor and first error")
    gpu.require(
        extract(schedule, "run_cuda"),
        """match request.options.precision {
          Precision::F32 => super::runtime::run_cuda_density(request),
          Precision::F64 => run_gpu(super::gpu::Gpu::Cuda, &request),
        }""",
        "CUDA density precision",
    )
    gpu.require(
        extract(schedule, "run_vulkan"), "run_gpu(super::gpu::Gpu::Vulkan, &request)", "Vulkan"
    )
    gpu.require(
        extract(schedule, "run_gpu"),
        "Ok(cube::execute_gpu(&client, request, len, estimate))",
        "shared request",
    )
    dispatch = extract(cube, "execute_gpu").partition("{")[2].removesuffix("}")
    gpu.require_body(
        extract(cube, "execute"), f"host::with_client(|client| {dispatch})", "precision"
    )
    actual = sampler.project(cube, sampler._host(Path("python/qulomb_quri")))
    commit = actual[actual.index("def commit") : actual.index("end ActualSampler")]
    relation = {"==": "=", "!=": "≠"}[op]
    return f"""{sampler.channel_source(cube, Path.cwd())}
namespace PublicNoise
abbrev due (j k : Nat) : Prop := j {relation} k
inductive Precision where | f32 | f64
{commit}
end PublicNoise
"""


def emit(out: Path) -> None:
    """Check launch and readback on all three native hosts."""
    gpu.check(Path.cwd())
    probe._check(Path.cwd(), out)
    for path, entry, args in (
        (probe.CUDA, "run_cuda_density", "request.circuit.gates(),request.channel_applications,"),
        (probe.METAL, "run_density", "request.circuit,request.channel_applications,limits,"),
    ):
        source = Path(path).read_text()
        run = extract(source, entry)
        gpu.require(run, "if request.options.precision != Precision::F32 {", entry)
        gpu.require(run, f"request.circuit.n_qubits(),{args})?;drop(", entry)
        loop = squash(extract(source, "apply_density_operations"))
        gpu.require(
            loop,
            """let mut application_index = 0;
            for boundary in 0..=gates.len() {
                while application_index < channel_applications.len()
                   && channel_applications[application_index].after_gate() == boundary {""",
            entry,
        )
        gpu.require(
            loop, ")?; application_index += 1; } if let Some(gate) = gates.get(boundary) {", entry
        )
    schedule = (BASE / "density.rs").read_text()
    cube = (BASE / "density/cube.rs").read_text()
    (out / "DensityGuard.lean").write_text(project(schedule, cube))
    reversed_guard = replace_once(
        schedule, "after_gate(&applications[app]) == gate", "after_gate(&applications[app]) != gate"
    )
    (out / "BadGuard.lean").write_text(project(reversed_guard, cube))
    stale = replace_once(cube, sampler.SWAP, sampler._stale(8))
    (out / "StalePlane.lean").write_text(project(schedule, stale))
    reversed_targets = replace_once(
        cube,
        "for &target in channel.targets() {",
        "for &target in channel.targets().iter().rev() {",
    )
    (out / "ReversedTargets.lean").write_text(project(schedule, reversed_targets))
    for original, changed, label in (
        ("app += 1;", "app += 2;", "shared cursor and first error"),
        (
            "perform(Scheduled::Gate(&gates[gate]))?;",
            "perform(Scheduled::Gate(&gates[gate]));",
            "shared cursor and first error",
        ),
        (
            "Precision::F64 => run_gpu(super::gpu::Gpu::Cuda, &request)",
            "Precision::F64 => super::runtime::run_cuda_density(request)",
            "CUDA density precision",
        ),
    ):
        try:
            project(replace_once(schedule, original, changed), cube)
        except ValueError as err:
            if str(err) != f"unsupported density host source: {label}":
                raise
        else:
            raise ValueError(f"accepted changed density source: {changed}")


if __name__ == "__main__":
    emit(Path(sys.argv[1]))
