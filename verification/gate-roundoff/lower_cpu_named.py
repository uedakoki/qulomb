"""Reuse the named Rust coefficient projection without importing a second pair-index library."""

import sys
from pathlib import Path

from lower_entry import named
from lower_scalar_cpu import _compact
from public_dense_source import shared_call

core = Path(sys.argv[1]) / "crates/qulomb-core/src"
gate = (core / "gate.rs").read_text()
if _compact(gate, "sin_cos_to_f32") != (
    "fnsin_cos_to_f32(angle:f64)->(f32,f32){let(sine,cosine)=angle.sin_cos();"
    "(sineasf32,cosineasf32)}"
):
    raise ValueError("changed sine/cosine cast order")
decls = named(gate, (core / "simulator/fusion/planner.rs").read_text())
prefix = "import MetalExecution\nnamespace MetalEntry\nopen FusedMetal\n"
if not decls.startswith(prefix) or not decls.endswith("end MetalEntry\n"):
    raise ValueError("changed named projection module")
print("import CpuWrites\nnamespace CpuNamed")
print("abbrev C := Prod Rat Rat\nabbrev Matrix := Bool → Bool → C")
print(decls.removeprefix(prefix).removesuffix("end MetalEntry\n"), end="")
print("def unitaryCall (p : CpuRaw.Precision) (stored64 : Bool) (a b : Nat)")
print("    (narrow : Rat → Rat) : Prod Nat (Prod Nat (Rat → Rat)) := match p with")
print(
    shared_call(
        (core / "simulator/cpu/kernels.rs").read_text(),
        gate,
        (core / "simulator/runtime/rotation.rs").read_text(),
        (core / "kernels/single_qubit.rs").read_text(),
        (core / "kernels/two_qubit.rs").read_text(),
    )
)
print("end CpuNamed")
