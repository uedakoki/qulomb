//! Canonical fusion metrics and storage accounting.
//!
//! Every value here is derived from a planner representation.  In particular,
//! fused payload bytes and source payload bytes are intentionally separate so
//! a block cannot be counted once as a fused matrix and again as source input.

use crate::error::CoreError;

use super::{
    assembly::{AssembledSingleQubitRun, LoweredOperation},
    planner::{FusedSingleQubitRun, GenericBarrierReason, PlannedOperation},
};

#[derive(Debug, Clone, Copy, Default, Eq, PartialEq)]
pub(crate) struct PlanningMetrics {
    pub(crate) planned_operation_count: usize,
    pub(crate) single_qubit_fused_run_count: usize,
    pub(crate) diagonal_run_count: usize,
    pub(crate) generic_barrier_count: usize,
    pub(crate) generic_fallback_count: usize,
    pub(crate) fallback_reason: Option<GenericBarrierReason>,
}

pub(crate) fn planning_metrics(operations: &[PlannedOperation]) -> PlanningMetrics {
    let mut metrics = PlanningMetrics {
        planned_operation_count: operations.len(),
        ..PlanningMetrics::default()
    };
    for operation in operations {
        match operation {
            PlannedOperation::DiagonalRun(_) => metrics.diagonal_run_count += 1,
            PlannedOperation::FusedSingleQubitRun(_) => {
                metrics.single_qubit_fused_run_count += 1;
            }
            PlannedOperation::GenericBarrier(barrier) => {
                metrics.generic_barrier_count += 1;
                metrics.fallback_reason.get_or_insert(barrier.reason());
            }
        }
    }
    metrics
}

pub(crate) fn storage_bytes<T>(
    values: &Vec<T>,
    operation: &'static str,
) -> Result<usize, CoreError> {
    values
        .capacity()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct StorageAllocationSummary {
    pub(crate) total_bytes: usize,
    pub(crate) largest_bytes: usize,
}

impl StorageAllocationSummary {
    fn add(&mut self, bytes: usize, operation: &'static str) -> Result<(), CoreError> {
        self.total_bytes = self
            .total_bytes
            .checked_add(bytes)
            .ok_or(CoreError::ResourceSizeOverflow { operation })?;
        self.largest_bytes = self.largest_bytes.max(bytes);
        Ok(())
    }
}

pub(crate) fn planned_storage_summary(
    values: &Vec<PlannedOperation>,
) -> Result<StorageAllocationSummary, CoreError> {
    let mut summary = StorageAllocationSummary::default();
    summary.add(
        storage_bytes(values, "planned operation storage")?,
        "planned storage allocation sum",
    )?;
    for operation in values {
        match operation {
            PlannedOperation::DiagonalRun(run) => {
                summary.add(run.gate_storage_bytes()?, "planned storage allocation sum")?
            }
            PlannedOperation::FusedSingleQubitRun(run) => {
                summary.add(
                    run.target_order_storage_bytes()?,
                    "planned storage allocation sum",
                )?;
                summary.add(
                    run.source_gate_storage_bytes()?,
                    "planned storage allocation sum",
                )?;
            }
            PlannedOperation::GenericBarrier(_) => {}
        }
    }
    Ok(summary)
}

pub(crate) fn lowered_storage_summary(
    values: &Vec<LoweredOperation>,
) -> Result<StorageAllocationSummary, CoreError> {
    let mut summary = StorageAllocationSummary::default();
    summary.add(
        storage_bytes(values, "lowered operation storage")?,
        "lowered storage allocation sum",
    )?;
    for operation in values {
        match operation {
            LoweredOperation::DiagonalRun(run) => {
                summary.add(run.gate_storage_bytes()?, "lowered storage allocation sum")?
            }
            LoweredOperation::FusedSingleQubitRun(run) => {
                summary.add(
                    run.target_matrix_storage_bytes()?,
                    "lowered storage allocation sum",
                )?;
                summary.add(
                    run.source_gate_storage_bytes()?,
                    "lowered storage allocation sum",
                )?;
            }
            LoweredOperation::SingleQubitMatrix(_)
            | LoweredOperation::SingleQubitGate(_)
            | LoweredOperation::GenericBarrier(_) => {}
        }
    }
    Ok(summary)
}

impl crate::simulator::fusion::planner::DiagonalRun {
    fn gate_storage_bytes(&self) -> Result<usize, CoreError> {
        self.gate_capacity()
            .checked_mul(std::mem::size_of::<crate::gate::Gate>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "planned diagonal gate storage",
            })
    }
}

impl FusedSingleQubitRun {
    fn target_order_storage_bytes(&self) -> Result<usize, CoreError> {
        self.target_order_capacity()
            .checked_mul(std::mem::size_of::<usize>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "planned fused target order storage",
            })
    }

    fn source_gate_storage_bytes(&self) -> Result<usize, CoreError> {
        self.source_gate_capacity()
            .checked_mul(std::mem::size_of::<crate::gate::Gate>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "planned fused source gate storage",
            })
    }
}

impl AssembledSingleQubitRun {
    fn target_matrix_storage_bytes(&self) -> Result<usize, CoreError> {
        self.target_matrix_capacity()
            .checked_mul(std::mem::size_of::<
                crate::simulator::fusion::assembly::FusedTargetMatrix,
            >())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "lowered fused target matrix storage",
            })
    }

    fn source_gate_storage_bytes(&self) -> Result<usize, CoreError> {
        self.source_gate_capacity()
            .checked_mul(std::mem::size_of::<crate::gate::Gate>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "planned fused source gate storage",
            })
    }
}
