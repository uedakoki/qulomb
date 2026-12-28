"""Reuse the actual placement, precision, CPU controller and branch scanner projections."""

import sys
from pathlib import Path

import check_noise_admission as admission
from lower_cpu_public import factory_operands
from lower_cpu_trajectory import CPU, lower, lower_selector
from lower_density_factory import _python
from negative_gpu_density import replace_once


def emit(root: Path, out: Path) -> None:
    """Check the active source and emit parameters for the public noise theorems."""
    payload = (root / admission.ADAPTER).read_text()
    admission._check_sources(root, payload)
    admission._source_negatives(root, out)
    admission._lean(root, out)
    (out / "joined.lean").rename(out / "NoiseAdmission.lean")
    _python(root)
    narrowed = out / admission.DENSITY
    narrowed.parent.mkdir(parents=True)
    narrowed.write_text(
        replace_once(
            (root / admission.DENSITY).read_text(),
            "precision=precision,\n        initial_state=statevector,",
            'precision="f32",\n        initial_state=statevector,',
        )
    )
    try:
        _python(out)
    except ValueError as exc:
        if str(exc) != "density preflight/run changed request roles":
            raise
    else:
        raise ValueError("forced f32 escaped density request validation")
    factory_operands()
    trajectory = (root / "crates/qulomb-core/src/simulator/trajectory.rs").read_text()
    native = lower(trajectory)
    # Keep the live scanner equations. Only the argument record is specialized
    # here, as the statement does not require Mathlib or the random-word generator.
    scan, _ = lower_selector(root).split("def scanWord")
    signature, body = scan.split(" :\n")
    if signature != "def scan (p : Primitives Payload \u211a \u211a E)":
        raise ValueError("unknown scan arguments")
    scanner = """namespace NativeCpuTrajectory
structure Scanner where
  positive : Rat → Bool
  less : Rat → Rat → Bool
  sub : Rat → Rat → Rat
def scan (p : Scanner) :
"""
    (out / "NativeCpuTrajectory.lean").write_text(
        native + scanner + body.replace("\u211a", "Rat") + "end NativeCpuTrajectory\n"
    )
    stale = out / "stale.rs"
    stale.write_text(replace_once(CPU.read_text(), "shot.restore(&initial)?;", ""))
    try:
        lower(trajectory, stale)
    except ValueError as exc:
        if str(exc) != "unsupported CPU trajectory path: run":
            raise
    else:
        raise ValueError("missing shot reset escaped the CPU projection")


if __name__ == "__main__":
    emit(Path.cwd(), Path(sys.argv[1]))
