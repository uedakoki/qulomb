"""Project the active Rust raw CPU width, plane, and basis-selection seams."""

import re
import sys
from hashlib import sha256
from pathlib import Path

from lower_gpu_density import extract
from negative_gpu_density import replace_once

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORE = "crates/qulomb-core/src/"
PLAN = CORE + "simulator/plan.rs"
STATE = CORE + "statevector.rs"
EXEC = CORE + "simulator/cpu/execution.rs"
RESOURCE = (
    "let resource_estimate = ResourceEstimate::for_statevector_with_lifetime_summaries(\n"
    "            circuit.n_qubits(),\n"
    "            options.precision,\n"
    "            (0, 0),"
)
SWAPPED = RESOURCE.replace(
    "options.precision,",
    "match options.precision { Precision::F32 => Precision::F64, "
    "Precision::F64 => Precision::F32 },",
)
F64_CLEAR = "StateVectorPartsMut::F64 { re, .. } => {\n                re[0] = 0.0;"
F64_MISSED_CLEAR = F64_CLEAR.replace("re[0]", "re[index]")


def _custody() -> None:
    authorities = {
        "raw-gpu-geometry/admission.sha256": (
            PLAN,
            STATE,
            CORE + "simulator/mod.rs",
        ),
        "gpu-unitary-source/host.sha256": (EXEC,),
        "pauli-egress/sources.sha256": (CORE + "simulator/cpu.rs", CORE + "error.rs"),
    }
    for manifest, files in authorities.items():
        rows = [
            line.split()
            for line in (HERE.parent / manifest).read_text().splitlines()
            if line and not line.startswith("#")
        ]
        for path in files:
            (expected,) = [row[0] for row in rows if row[1:2] == [path]]
            if sha256((ROOT / path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"changed active raw CPU basis source: {path}")


def _order(body: str, *parts: str) -> None:
    compact = re.sub(r"\s+", "", body)
    at = -1
    for raw in parts:
        part = re.sub(r"\s+", "", raw)
        if compact.count(part) != 1 or compact.index(part) <= at:
            raise ValueError(f"changed raw CPU basis operand or order: {raw}")
        at = compact.index(part)


def _wrappers() -> None:
    src = (ROOT / EXEC).read_text()
    _order(extract(src, "run"), "run_with_options(circuit,", "Precision::F32", "InitialState::Zero")
    _order(extract(src, "run_with_options"), "run_with_options_and_fusion(circuit, options, true)")
    _order(
        extract(src, "run_unfused_with_options"),
        "run_with_options_and_fusion(circuit, options, false)",
    )
    _order(
        extract(src, "run_no_readback_with_options"),
        "let _ = run_with_options_and_fusion(circuit, options, gate_fusion)?;",
        "Ok(())",
    )
    _order(
        extract(src, "run_with_options_and_fusion"),
        "run_with_options_and_fusion_and_extra(circuit, options, gate_fusion, None)",
    )
    _order(
        extract(src, "run_with_options_and_fusion_and_extra"),
        "ExecutionPlan::new_with_readback(",
        "cpu_plan_backend(options.precision, gate_fusion)",
        "PlanReadback::NoReadback",
        "execute_plan(&plan)",
    )
    _order(
        extract(src, "execute_plan"),
        "let estimate = plan.resource_estimate();",
        "let mut state = plan.initial_state().materialize(",
        "crate::statevector::state_len(circuit.n_qubits())?",
        "plan.options().precision",
        "match (state.precision(), plan.backend())",
        "Ok(state)",
    )


def _project(plan: str, state: str) -> str:
    invocation = extract(plan, "new_with_readback_and_output_phase_and_fusion")
    (resource,) = [call for call in (RESOURCE, SWAPPED) if invocation.count(call) == 1]
    _order(
        invocation,
        "circuit.validate()?;",
        "let len = state_len(circuit.n_qubits())?;",
        "let initial_state = ValidatedInitialState::validate(options, backend, len)?;",
        "validate_gate_capabilities(circuit, backend)?;",
        "let host = circuit.host_plan(host_key)?;",
        "let circuit = &host.circuit;",
        resource,
    )
    _order(
        extract(plan, "validate"),
        "InitialState::Basis(index) => {",
        "if index >= len",
        "return Err(CoreError::BasisIndexOutOfRange { index, state_len: len, });",
        "Self::Basis(index)",
        "backend.validate_precision(options.precision)?;",
    )
    _order(
        extract(plan, "materialize"),
        "Self::Zero => StateVector::try_zero_with_validated_len(len, precision)",
        "Self::Basis(index) => StateVector::try_basis_with_validated_len(len, index, precision)",
    )
    _order(
        extract(state, "state_len"),
        "1usize.checked_shl(u32::try_from(n_qubits).unwrap_or(u32::MAX))",
        ".ok_or(CoreError::QubitCountTooLarge(n_qubits))",
    )
    _order(
        extract(state, "checked"),
        "let state_len = state_len(n_qubits)?;",
        "let scalar_bytes = precision.scalar_bytes();",
        ".checked_mul(scalar_bytes)",
        'operation: "state_len * scalar_bytes"',
        "let logical_element_bytes = precision.logical_element_bytes();",
        "state_len.checked_mul(logical_element_bytes)",
        'operation: "state_len * logical_element_bytes"',
    )
    _order(
        extract(state, "scalar_bytes"),
        "Self::F32 => std::mem::size_of::<f32>()",
        "Self::F64 => std::mem::size_of::<f64>()",
    )
    _order(extract(state, "logical_element_bytes"), "self.scalar_bytes() * 2")
    _order(
        extract(state, "for_statevector_with_lifetime_summaries"),
        "let sizing = StateVectorSizing::checked(n_qubits, precision)?;",
    )
    _order(
        extract(state, "try_zeroed_vec"),
        "try_reserve_vec::<T>(len)?;",
        "values.resize(len, T::default());",
    )
    _order(
        extract(state, "try_reserve_vec"),
        "len.checked_mul(std::mem::size_of::<T>())",
        ".try_reserve_exact(len)",
        "CoreError::ResourceAllocationFailed { requested_bytes: bytes,",
    )
    zero = extract(state, "try_zero_with_validated_len")
    basis = extract(state, "try_basis_with_validated_len")
    (clear,) = [code for code in (F64_CLEAR, F64_MISSED_CLEAR) if basis.count(code) == 1]
    _order(
        basis,
        "Self::try_zero_with_validated_len(len, precision)?",
        "StateVectorPartsMut::F32 { re, .. } => { re[0] = 0.0; re[index] = 1.0; }",
        clear,
        "re[index] = 1.0; } } Ok(state)",
    )  # Last write, after clearing.
    for p in ("32", "64"):
        arm = zero.split(f"Precision::F{p} =>", 1)[1].split("Precision::F", 1)[0]
        _order(
            arm,
            f"let mut re = try_zeroed_vec::<f{p}>(len)?;",
            "re[0] = 1.0;",
            f"im: try_zeroed_vec::<f{p}>(len)?",
        )
    route = "requested64" if resource == RESOURCE else "!requested64"
    clear_index = "0" if clear == F64_CLEAR else "if precision64 then index else 0"
    clear_args = (
        "(_precision64 : Bool) (_index : Nat)"
        if clear == F64_CLEAR
        else "(precision64 : Bool) (index : Nat)"
    )
    return (
        "import Std\nnamespace ActualCpuBasis\n"
        f"def resourceUses64 (requested64 : Bool) : Bool := {route}\n"
        "def scalarBytes (precision64 : Bool) : Nat := if precision64 then 8 else 4\n"
        # Emitted only for the exact checked public wrappers (including ? on discard).
        "def defaultPrecision64 : Bool := false\n"
        "def configuredFusion : Bool := true\n"
        "def unfusedFusion : Bool := false\n"
        f"def clearIndex {clear_args} : Nat := {clear_index}\n"
        "end ActualCpuBasis\n"
    )


def main(out: Path) -> None:
    """Write the normally checked source lift and two exact source alternatives."""
    _custody()
    _wrappers()
    plan, state = ((ROOT / path).read_text() for path in (PLAN, STATE))
    for name, request, storage in (
        ("stock", plan, state),
        ("wrong-precision", replace_once(plan, RESOURCE, SWAPPED), state),
        ("wrong-clear", plan, replace_once(state, F64_CLEAR, F64_MISSED_CLEAR)),
    ):
        loc = out / name
        loc.mkdir(parents=True)
        (loc / "ActualCpuBasis.lean").write_text(_project(request, storage))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
