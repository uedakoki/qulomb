//! Backend-neutral fusion planning.
//!
//! This module owns candidate detection, grouping, precedence, and the
//! immutable descriptors consumed by the lowering and metadata modules.  It
//! deliberately retains validated gate handles instead of materializing
//! arbitrary matrix payloads.

mod order;

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, Pauli},
    statevector::try_reserve_vec,
};

#[derive(Debug, PartialEq)]
pub(crate) enum PlannedOperation {
    DiagonalRun(DiagonalRun),
    FusedSingleQubitRun(FusedSingleQubitRun),
    GenericBarrier(GenericBarrier),
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum GenericBarrierReason {
    NonDiagonalBarrier,
    DiagonalInventoryUnsupported,
    DiagonalBackendUnsupported,
}

impl GenericBarrierReason {
    #[allow(dead_code)]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::NonDiagonalBarrier => "non_diagonal_barrier",
            Self::DiagonalInventoryUnsupported => "diagonal_inventory_unsupported",
            Self::DiagonalBackendUnsupported => "diagonal_backend_unsupported",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GenericBarrier {
    gate: Gate,
    reason: GenericBarrierReason,
}

impl GenericBarrier {
    pub(crate) fn gate(&self) -> &Gate {
        &self.gate
    }

    pub(crate) const fn reason(&self) -> GenericBarrierReason {
        self.reason
    }

    #[cfg(test)]
    pub(crate) fn from_parts_for_test(gate: Gate, reason: GenericBarrierReason) -> Self {
        Self { gate, reason }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct DiagonalRun {
    gates: Vec<Gate>,
}

impl DiagonalRun {
    pub(crate) fn gates(&self) -> &[Gate] {
        &self.gates
    }

    pub(crate) fn gate_capacity(&self) -> usize {
        self.gates.capacity()
    }

    #[cfg(test)]
    pub(crate) fn from_gates_for_test(gates: Vec<Gate>) -> Self {
        Self { gates }
    }
}

pub(crate) trait DiagonalCapabilityProfile {
    fn supports_diagonal_gate(&self, gate: &Gate) -> bool;
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CpuDiagonalCapability;

impl DiagonalCapabilityProfile for CpuDiagonalCapability {
    fn supports_diagonal_gate(&self, _gate: &Gate) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MetalF32DiagonalCapability;

impl DiagonalCapabilityProfile for MetalF32DiagonalCapability {
    fn supports_diagonal_gate(&self, _gate: &Gate) -> bool {
        true
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct NoDiagonalCapability;

impl DiagonalCapabilityProfile for NoDiagonalCapability {
    fn supports_diagonal_gate(&self, _gate: &Gate) -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FusedSingleQubitRun {
    /// First-seen target order for the candidate run.  The planner owns
    /// grouping and ordering only; matrix payloads are assembled later.
    target_order: Vec<usize>,
    source_gates: Vec<Gate>,
}

impl FusedSingleQubitRun {
    pub(crate) fn target_order(&self) -> &[usize] {
        &self.target_order
    }

    pub(crate) fn source_gates(&self) -> &[Gate] {
        &self.source_gates
    }

    pub(crate) fn target_order_capacity(&self) -> usize {
        self.target_order.capacity()
    }

    pub(crate) fn source_gate_capacity(&self) -> usize {
        self.source_gates.capacity()
    }

    #[cfg(test)]
    pub(crate) fn from_parts(target_order: Vec<usize>, source_gates: Vec<Gate>) -> Self {
        Self {
            target_order,
            source_gates,
        }
    }
}

/// Build the source-order, capability-aware Stage 0 plan.  Diagonal
/// classification always precedes single-qubit fusion classification, so a
/// gate is claimed by exactly one owner.
pub(crate) fn plan_operations(
    circuit: &Circuit,
    capability: &impl DiagonalCapabilityProfile,
) -> Result<Vec<PlannedOperation>, CoreError> {
    let gates = circuit.gates();
    order::collect(
        try_reserve_vec::<PlannedOperation>(gates.len())?,
        gates.len(),
        |index| plan_next(gates, index, capability),
    )
}

fn plan_next(
    gates: &[Gate],
    start: usize,
    capability: &impl DiagonalCapabilityProfile,
) -> Result<(PlannedOperation, usize), CoreError> {
    let barrier = |reason| {
        (
            PlannedOperation::GenericBarrier(GenericBarrier {
                gate: gates[start].clone(),
                reason,
            }),
            start + 1,
        )
    };
    match diagonal_classification(&gates[start]) {
        DiagonalClassification::Eligible if capability.supports_diagonal_gate(&gates[start]) => {
            let end = order::span(gates, start, |gate| {
                matches!(
                    diagonal_classification(gate),
                    DiagonalClassification::Eligible
                ) && capability.supports_diagonal_gate(gate)
            });
            let mut run = try_reserve_vec::<Gate>(end - start)?;
            run.extend(gates[start..end].iter().cloned());
            return Ok((
                PlannedOperation::DiagonalRun(DiagonalRun { gates: run }),
                end,
            ));
        }
        DiagonalClassification::Eligible => {
            return Ok(barrier(GenericBarrierReason::DiagonalBackendUnsupported));
        }
        DiagonalClassification::InventoryUnsupported => {
            return Ok(barrier(GenericBarrierReason::DiagonalInventoryUnsupported));
        }
        DiagonalClassification::NotDiagonal => {}
    }
    if gates[start].single_qubit_matrix().is_none() {
        return Ok(barrier(GenericBarrierReason::NonDiagonalBarrier));
    }
    let end = order::span(gates, start, |gate| {
        diagonal_classification(gate) == DiagonalClassification::NotDiagonal
            && gate.single_qubit_matrix().is_some()
    });
    let run_len = end - start;
    let mut target_order = try_reserve_vec::<usize>(run_len)?;
    let mut source_gates = try_reserve_vec::<Gate>(run_len)?;
    for gate in &gates[start..end] {
        let Some((target, _matrix)) = gate.single_qubit_matrix() else {
            return Err(CoreError::InvalidInput(
                "single-qubit planner received a non-matrix gate",
            ));
        };
        order::remember(&mut target_order, target);
        source_gates.push(gate.clone());
    }
    Ok((
        PlannedOperation::FusedSingleQubitRun(FusedSingleQubitRun {
            target_order,
            source_gates,
        }),
        end,
    ))
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
enum DiagonalClassification {
    Eligible,
    InventoryUnsupported,
    NotDiagonal,
}

fn diagonal_classification(gate: &Gate) -> DiagonalClassification {
    match gate {
        Gate::Z { .. }
        | Gate::S { .. }
        | Gate::Sdag { .. }
        | Gate::T { .. }
        | Gate::Tdag { .. }
        | Gate::Rz { .. }
        | Gate::U1 { .. }
        | Gate::GlobalPhase { .. }
        | Gate::Cz { .. } => DiagonalClassification::Eligible,
        Gate::Pauli { paulis, .. } | Gate::PauliRotation { paulis, .. }
            if paulis.iter().all(|pauli| *pauli == Pauli::Z) =>
        {
            DiagonalClassification::Eligible
        }
        Gate::MultiControlled { matrix, .. } if strict_diagonal(&matrix.re, &matrix.im, 2) => {
            DiagonalClassification::Eligible
        }
        Gate::UnitaryMatrix(unitary) if unitary.is_strict_diagonal() => {
            if unitary.targets().len() <= 2 {
                DiagonalClassification::Eligible
            } else {
                DiagonalClassification::InventoryUnsupported
            }
        }
        _ => DiagonalClassification::NotDiagonal,
    }
}

fn strict_diagonal<T: PartialEq + Default>(re: &[T], im: &[T], dim: usize) -> bool {
    (0..dim).all(|row| {
        (0..dim).all(|column| {
            row == column
                || (re[row * dim + column] == T::default()
                    && im[row * dim + column] == T::default())
        })
    })
}
