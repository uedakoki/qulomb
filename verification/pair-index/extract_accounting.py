"""Connect retained storage and Rust result widths to PreparedAccounting.step."""

import re
from pathlib import Path

from extract_prepared_ownership import _rust_function


def _body(source: str, name: str) -> str:
    return "".join(_rust_function(source, name).partition("{")[2].split())


def project(state: str, prepared: str) -> str:
    """Translate only the audited size selection, with no default for unknown widths."""
    storage = _body(state, "precision")
    if storage != (
        "match&self.storage{StateVectorStorage::F32{..}=>Precision::F32,"
        "StateVectorStorage::F64{..}=>Precision::F64,}}"
    ):
        raise ValueError("changed CPU storage precision")
    preflight = _body(prepared, "preflight_reduction_accounting")
    if not preflight.startswith(
        "letscalar_bytes=match&self.backend{"
        "Some(PreparedBackend::Cpu(state))=>state.precision().scalar_bytes(),"
        '#[cfg(any(feature="cuda",all(feature="vulkan",target_os="linux")))]'
        "Some(PreparedBackend::Gpu(state))=>state.precision.scalar_bytes(),"
        "_=>std::mem::size_of::<f32>(),};"
        "letpayload_bytes=value_count.checked_mul(scalar_bytes).ok_or("
    ):
        raise ValueError("changed prepared result width")
    sizes = re.fullmatch(
        r"matchself\{Self::F32=>std::mem::size_of::<f(32|64)>\(\),"
        r"Self::F64=>std::mem::size_of::<f(32|64)>\(\),\}\}",
        _body(state, "scalar_bytes"),
    )
    if not sizes:
        raise ValueError("changed scalar size calculation")
    single, double = (int(bits) // 8 for bits in sizes.groups())
    return f"""namespace PreparedAccounting
def sourceBytes : Precision → Nat
  | .f32 => {single}
  | .f64 => {double}

theorem source_bytes (p : Precision) : sourceBytes p = p.bytes := by cases p <;> rfl

theorem source_charge (p : Precision) (limit : Nat) (old : Counters) (op : Attempt) :
    let result := step limit old op p
    result.1.estimate = old.estimate + sourceBytes p * result.2 ∧
    result.1.actual = old.actual + sourceBytes p * result.2 := by
  rw [source_bytes]
  exact step_charges_only_results p limit old op
end PreparedAccounting"""


if __name__ == "__main__":
    core = Path(__file__).resolve().parents[2] / "crates/qulomb-core/src"
    print(
        project((core / "statevector.rs").read_text(), (core / "simulator/prepared.rs").read_text())
    )
