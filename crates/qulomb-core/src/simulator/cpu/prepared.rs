//! CPU-owned prepared-state construction and no-readback adapter.
//!
//! The common prepared-state lifecycle remains in [`super::super::prepared`].
//! This module only connects a CPU execution plan to that lifecycle; plan
//! construction and CPU execution stay delegated to their existing owners.

use crate::{circuit::Circuit, error::CoreError};

use super::super::{prepared_state_accounting, ExecutionPlan, PlanReadback, PreparedState};
use super::{execute_plan, RunOptions};

/// Prepare a CPU-owned state for repeated internal no-readback operations.
///
/// The circuit is snapshotted and the validated initial state is copied once;
/// subsequent operations never inspect caller-owned data.
#[doc(hidden)]
pub fn prepare_state(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    let backend = super::execution::cpu_plan_backend(options.precision, gate_fusion);
    let plan =
        ExecutionPlan::new_with_readback(circuit, options, backend, &[], PlanReadback::NoReadback)?;
    let accounting = prepared_state_accounting(&plan)?;
    let state = execute_plan(&plan)?;
    let host = plan.into_host();
    Ok(PreparedState::new_cpu(host, state, accounting))
}
