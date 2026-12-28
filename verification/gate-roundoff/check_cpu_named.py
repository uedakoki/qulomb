"""Exercise the CPU coefficient projection and reject changed CubeCL operands."""

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEARCH = [
    str(HERE.parent / name)
    for name in (
        "noise-source",
        "pair-index",
        "metal-sequence",
        "gpu-unitary-source",
        "heterogeneous-plan-source",
    )
]
sys.path[:0] = SEARCH
from public_dense_source import shared_call  # noqa: E402

core = ROOT / "crates/qulomb-core/src"
cpu = (core / "simulator/cpu/kernels.rs").read_text()
gate = (core / "gate.rs").read_text()
rotation = (core / "simulator/runtime/rotation.rs").read_text()
single = (core / "kernels/single_qubit.rs").read_text()
kernel = (core / "kernels/two_qubit.rs").read_text()
generated = subprocess.check_output(
    [sys.executable, "-B", HERE / "lower_cpu_named.py", ROOT],
    env=os.environ | {"PYTHONPATH": os.pathsep.join(SEARCH)},
    text=True,
)
raw = (HERE.parent / "heterogeneous-plan-source/CpuRaw.lean").read_text()
raw = raw.split("inductive Backend where", 1)[0] + "end CpuRaw\n"
check = (
    generated.replace("import CpuWrites", raw, 1)
    + """
example (p : CpuRaw.Precision) (stored64 : Bool) (a b : Nat) (narrow : Rat → Rat) :
    CpuNamed.unitaryCall p stored64 a b narrow =
      (a, b, if stored64 && (match p with | .f32 => true | .f64 => false) then narrow else id) := by
  cases p <;> cases stored64 <;> rfl
"""
)
subprocess.run(["lean", "-DwarningAsError=true", "--stdin"], input=check, text=True, check=True)
for old, new in (
    ("run::<f64>(circuit, re, im", "run::<f32>(circuit, re, im"),
    ("barrier.gate(), 0", "barrier.gate(), 1"),
    ("[index(a)?, index(b)?]", "[index(b)?, index(a)?]"),
    ("value as f32", "-value as f32"),
    ("r[15],", "i[15],"),
):
    if cpu.count(old) != 1:
        raise ValueError(f"expected one CPU operand: {old}")
    try:
        shared_call(cpu.replace(old, new), gate, rotation, single, kernel)
    except ValueError as error:
        if "missing or reordered Dense operand" not in str(error):
            raise
    else:
        raise ValueError(f"accepted mutation: {new}")
print("CPU unitary coefficient handoff checked; five mutations rejected")
