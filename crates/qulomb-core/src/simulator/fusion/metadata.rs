//! Canonical fusion metrics and storage accounting.
//!
//! Every value here is derived from a planner representation.  In particular,
//! fused payload bytes and source payload bytes are intentionally separate so
//! a block cannot be counted once as a fused matrix and again as source input.

use crate::{error::CoreError, gate::Gate};

use super::{
    assembly::{AssembledSingleQubitRun, FusedTargetMatrix, LoweredOperation},
    planner::{DiagonalRun, FusedSingleQubitRun, GenericBarrierReason, PlannedOperation},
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
    capacity_bytes::<T>(values.capacity(), operation)
}

fn capacity_bytes<T>(capacity: usize, operation: &'static str) -> Result<usize, CoreError> {
    capacity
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
    const SUM: &str = "planned storage allocation sum";
    let mut summary = StorageAllocationSummary::default();
    summary.add(storage_bytes(values, "planned operation storage")?, SUM)?;
    for operation in values {
        match operation {
            PlannedOperation::DiagonalRun(run) => summary.add(run.gate_storage_bytes()?, SUM)?,
            PlannedOperation::FusedSingleQubitRun(run) => {
                summary.add(run.target_order_storage_bytes()?, SUM)?;
                summary.add(run.source_gate_storage_bytes()?, SUM)?;
            }
            PlannedOperation::GenericBarrier(_) => {}
        }
    }
    Ok(summary)
}

pub(crate) fn lowered_storage_summary(
    values: &Vec<LoweredOperation>,
) -> Result<StorageAllocationSummary, CoreError> {
    const SUM: &str = "lowered storage allocation sum";
    let mut summary = StorageAllocationSummary::default();
    summary.add(storage_bytes(values, "lowered operation storage")?, SUM)?;
    for operation in values {
        match operation {
            LoweredOperation::DiagonalRun(run) => summary.add(run.gate_storage_bytes()?, SUM)?,
            LoweredOperation::FusedSingleQubitRun(run) => {
                summary.add(run.target_matrix_storage_bytes()?, SUM)?;
                summary.add(run.source_gate_storage_bytes()?, SUM)?;
            }
            LoweredOperation::SingleQubitMatrix(_)
            | LoweredOperation::SingleQubitGate(_)
            | LoweredOperation::GenericBarrier(_) => {}
        }
    }
    Ok(summary)
}

impl DiagonalRun {
    fn gate_storage_bytes(&self) -> Result<usize, CoreError> {
        capacity_bytes::<Gate>(self.gate_capacity(), "planned diagonal gate storage")
    }
}

impl FusedSingleQubitRun {
    fn target_order_storage_bytes(&self) -> Result<usize, CoreError> {
        capacity_bytes::<usize>(
            self.target_order_capacity(),
            "planned fused target order storage",
        )
    }

    fn source_gate_storage_bytes(&self) -> Result<usize, CoreError> {
        capacity_bytes::<Gate>(
            self.source_gate_capacity(),
            "planned fused source gate storage",
        )
    }
}

impl AssembledSingleQubitRun {
    fn target_matrix_storage_bytes(&self) -> Result<usize, CoreError> {
        capacity_bytes::<FusedTargetMatrix>(
            self.target_matrix_capacity(),
            "lowered fused target matrix storage",
        )
    }

    fn source_gate_storage_bytes(&self) -> Result<usize, CoreError> {
        capacity_bytes::<Gate>(
            self.source_gate_capacity(),
            "planned fused source gate storage",
        )
    }
}
