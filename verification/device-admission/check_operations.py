"""Compare the live Rust dispatch arms with Lean's selected GPU and precision."""

import subprocess
import tempfile
from pathlib import Path

from check_source import BRIDGE, CORE, HERE, _compile, _read, _rust_type
from lower_gpu_density import extract
from negative_gpu_density import replace_once

PROJECTION = """
open DeviceAdmission in
#eval show IO Unit from do
  let ready : GpuChecks := ⟨true, true, true, true, true, true, true, true⟩
  let build : Build := ⟨false, true, true, .linux⟩
  for d in [Device.cuda, .vulkan] do
    for p in [Precision.f32, .f64] do
      for op in [Operation.state, .density, .probabilities, .prepared, .shots, .trajectory] do
        match dispatch build false d p (fun _ _ _ => ready)
            (fun o dev prec => .ok (o, dev, prec)) op with
        | .ok (o, dev, prec) =>
          IO.println s!"route {repr o} {deviceName dev} {precisionName prec}"
        | .error _ => throw (IO.userError "expected an admitted request")
"""


def probe() -> str:
    """Keep the actual enum cases, bridge bodies and density request dispatch."""
    bridge = BRIDGE + "simulator/core.rs"
    source = _read(bridge)
    density = extract(_read(BRIDGE + "simulator/density.rs"), "run")
    _, request = density.split("let density_request = DensityRequest {")
    options = request.split("options: ", 1)[1].split(",\n            channel_applications:", 1)[0]
    dispatch = request.split(".detach(|| ", 1)[1].split(")\n            .map_err", 1)[0]
    parts = [
        _rust_type(bridge, "pub(super) struct StateVectorCoreResult"),
        _rust_type(bridge, "pub(super) enum ProbabilityValues"),
        _rust_type(bridge, "pub(super) struct ProbabilityCoreResult"),
        *(
            extract(source, fn)
            for fn in (
                "run_statevector",
                "probabilities",
                "prepare_state",
                "run_shots",
                "run_trajectory",
            )
        ),
    ]
    template = (HERE / "operations.rs.in").read_text()
    for tag, code in (
        (
            "DEVICE",
            "#[derive(Debug, Clone, Copy)]\n" + _rust_type(CORE + "device.rs", "pub enum Device"),
        ),
        (
            "PRECISION",
            "#[derive(Debug, Clone, Copy)]\n"
            + _rust_type(CORE + "statevector.rs", "pub enum Precision"),
        ),
        ("DENSITY_OPTIONS", options),
        ("DENSITY_DISPATCH", dispatch),
        ("BODIES", "\n".join(parts)),
    ):
        template = replace_once(template, f"@{tag}@", code)
    return template


def main() -> None:
    """Require the positive match and independently detectable wrong routes."""
    model = (HERE / "Admission.lean").read_text() + PROJECTION
    rows = subprocess.check_output(
        ["lean", "-DwarningAsError=true", "--stdin", "Admission.lean"], text=True, input=model
    ).splitlines()
    expected = [line.split(".")[-1] for line in rows if line.startswith("route ")]
    if len(expected) != 24 or any("sorryAx" in line for line in rows):
        raise ValueError("incomplete GPU operation model")
    with tempfile.TemporaryDirectory() as directory:

        def observe(name: str, source: str) -> list[str]:
            binary = _compile(source, Path(directory) / name, ("cuda", "vulkan"))
            return subprocess.check_output([binary], text=True).lower().splitlines()

        source = probe()
        if observe("actual", source) != expected:
            raise ValueError("GPU operation or precision changed")
        for name, old, new in (
            (
                "state",
                "::run_cuda(circuit, options, gate_fusion)",
                "::run_vulkan(circuit, options, gate_fusion)",
            ),
            (
                "density",
                "density::run_vulkan(density_request)",
                "density::run_cuda(density_request)",
            ),
            ("fallback", "trajectory::run_vulkan(request)", "trajectory::run_cpu(request)"),
            (
                "narrow",
                "run_cuda_shots(circuit, shots, precision,",
                "run_cuda_shots(circuit, shots, Precision::F32,",
            ),
        ):
            if observe(name, replace_once(source, old, new)) == expected:
                raise ValueError(f"undetected {name}")
        print("24 GPU operation routes agree with Lean, CPU fallback and f32 narrowing rejected")


if __name__ == "__main__":
    main()
