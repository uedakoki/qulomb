"""Exercise the shared launch projection independently of the byte receipts."""

import subprocess
import tempfile
from pathlib import Path

from check_host import VULKAN, lower_precision, lower_selection
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
CORE = Path("crates/qulomb-core/src")
GPU = "simulator/gpu.rs"


def check(root: Path, stage: Path) -> None:
    """Require each change to fail at its own projection or Lean conclusion."""
    for name in (
        GPU,
        VULKAN,
        "simulator/gpu/shots.rs",
        "simulator/trajectory/gpu.rs",
        "simulator/density/cube.rs",
        "statevector.rs",
    ):
        path = stage / CORE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((root / CORE / name).read_bytes())
    admission = (HERE.parent / "device-admission/Admission.lean").read_text()
    proofs = (HERE / "Precision.lean").read_text()
    re = "let mut re = runtime::host::upload(&client, real)?;"
    im = "let mut im = runtime::host::upload(&client, imag)?;"
    for name, old, new, reason in (
        (
            GPU,
            "resident.read(&resident.im, imag)?;",
            "resident.read(&resident.re, imag)?;",
            "changed readback planes",
        ),
        (
            GPU,
            "bytes.len() != size_of_val(dst)",
            "bytes.len() > size_of_val(dst)",
            "incomplete readback",
        ),
        (GPU, f"{re}\n        {im}", f"{im}\n        {re}", "issued"),
        (
            "statevector.rs",
            "Self::F64 => std::mem::size_of::<f64>()",
            "Self::F64 => std::mem::size_of::<f32>()",
            "width",
        ),
        (
            VULKAN,
            "precision == Precision::F64 && !features.contains(wgpu::Features::SHADER_F64)",
            "precision == Precision::F32 && !features.contains(wgpu::Features::SHADER_F64)",
            "shaderAllowed",
        ),
        (VULKAN, " && info.name == adapter_name", "", "sourceSelect"),
    ):
        path = stage / CORE / name
        source = path.read_text()
        path.write_text(replace_once(source, old, new))
        try:
            if reason == "sourceSelect":
                model = (HERE / "Selection.lean").read_text() + lower_selection(stage)
            else:
                model = admission + lower_precision(stage) + proofs
        except ValueError as error:
            if str(error) != reason:
                raise
        else:
            result = subprocess.run(
                ["lean", "-DwarningAsError=true", "--stdin"],
                input=model,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 1 or reason not in result.stdout:
                raise ValueError(f"{reason}: unexpected result: {result.stdout}{result.stderr}")
        path.write_text(source)
        print(f"Rejected {reason}")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        check(Path.cwd(), Path(directory))
