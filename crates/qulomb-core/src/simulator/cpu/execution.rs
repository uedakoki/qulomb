//! CPU statevector execution and immutable plan consumption.
//!
//! This module consumes the common [`ExecutionPlan`] exactly as constructed.
//! It owns CPU backend selection, precision dispatch, initial-state
//! materialization, and the translation from lowered operations to numerical
//! kernels; it does not revalidate or rebuild the plan.

use crate::{
    circuit::Circuit,
    error::CoreError,
    statevector::{Precision, StateVector},
};

use super::super::{
    DeviceAllocationMember, ExecutionPlan, PlanBackend, PlanBackendKind, PlanReadback,
};
use super::{InitialState, RunOptions};

/// Execute `circuit` with the CPU backend using default `f32` options.
///
/// # Errors
///
/// Returns an error when checked statevector sizing fails, initial-state
/// validation fails, or allocation is rejected by the host allocator.
pub fn run(circuit: &Circuit) -> Result<StateVector, CoreError> {
    run_with_options(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
}

/// Execute `circuit` with the CPU backend.
///
/// # Errors
///
/// Returns an error when the requested precision and initial state combination
/// violates the experimental execution contract.
pub fn run_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<StateVector, CoreError> {
    run_with_options_and_fusion(circuit, options, true)
}

/// Execute `circuit` with CPU fusion disabled.
///
/// This internal verification boundary lets tests and benchmarks compare the
/// default optimized path with the original gate-by-gate execution path.
///
/// # Errors
///
/// Returns an error when the requested precision and initial state combination
/// violates the experimental execution contract.
pub fn run_unfused_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<StateVector, CoreError> {
    run_with_options_and_fusion(circuit, options, false)
}

/// Execute `circuit` with CPU fusion options and discard the host statevector.
///
/// # Errors
///
/// Returns an error when the requested precision and initial state combination
/// violates the experimental execution contract.
pub fn run_no_readback_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<(), CoreError> {
    let _ = run_with_options_and_fusion(circuit, options, gate_fusion)?;
    Ok(())
}

fn run_with_options_and_fusion(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<StateVector, CoreError> {
    run_with_options_and_fusion_and_extra(circuit, options, gate_fusion, None)
}

fn run_with_options_and_fusion_and_extra(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
    extra_temporary_bytes: Option<usize>,
) -> Result<StateVector, CoreError> {
    let extra = extra_temporary_bytes.map(DeviceAllocationMember::Output);
    let plan = ExecutionPlan::new_with_readback(
        circuit,
        options,
        cpu_plan_backend(options.precision, gate_fusion),
        extra.as_slice(),
        PlanReadback::NoReadback,
    )?;
    execute_plan(&plan)
}

/// Consume a validated immutable CPU execution plan.
pub(crate) fn execute_plan(plan: &ExecutionPlan<'_>) -> Result<StateVector, CoreError> {
    let circuit = plan.circuit();
    let estimate = plan.resource_estimate();
    if estimate.required_bytes() > estimate.estimated_peak_bytes()
        || !matches!(
            estimate
                .persistent_bytes()
                .checked_add(estimate.temporary_bytes()),
            Some(execution_peak) if execution_peak <= estimate.estimated_peak_bytes()
        )
        || estimate.single_allocation_bytes() > estimate.estimated_peak_bytes()
    {
        return Err(CoreError::BackendExecutionFailed(
            "execution plan resource or lowering invariants are inconsistent".to_owned(),
        ));
    }
    let mut state = plan.initial_state().materialize(
        crate::statevector::state_len(circuit.n_qubits())?,
        plan.options().precision,
    )?;
    match (state.precision(), plan.backend()) {
        (Precision::F32, PlanBackend::CpuSequential(operations)) => {
            super::kernels::run_f32(circuit, &mut state, Some(operations))
        }
        (Precision::F64, PlanBackend::CpuSequential(operations)) => {
            super::kernels::run_f64(circuit, &mut state, Some(operations))
        }
        (Precision::F32, PlanBackend::CpuDirect) => {
            super::kernels::run_f32(circuit, &mut state, None)
        }
        (Precision::F64, PlanBackend::CpuDirect) => {
            super::kernels::run_f64(circuit, &mut state, None)
        }
        _ => {
            return Err(CoreError::BackendExecutionFailed(
                "CPU received an incompatible execution plan".to_owned(),
            ))
        }
    }?;
    Ok(state)
}

pub(super) fn cpu_plan_backend(precision: Precision, gate_fusion: bool) -> PlanBackendKind {
    match (precision, gate_fusion) {
        (Precision::F32, true) => PlanBackendKind::CpuSequential,
        (Precision::F64, true) => PlanBackendKind::CpuSequentialF64,
        (Precision::F32 | Precision::F64, false) => PlanBackendKind::CpuDirect,
    }
}
