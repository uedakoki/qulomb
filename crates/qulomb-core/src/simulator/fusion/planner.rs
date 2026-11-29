//! Backend-neutral fusion planning.
//!
//! This module owns candidate detection, grouping, precedence, and the
//! immutable descriptors consumed by the lowering and metadata modules.  It
//! deliberately retains validated gate handles instead of materializing
//! arbitrary matrix payloads.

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
    let mut operations = try_reserve_vec::<PlannedOperation>(circuit.gates().len())?;
    let gates = circuit.gates();
    let mut index = 0;
    while index < gates.len() {
        match diagonal_classification(&gates[index]) {
            DiagonalClassification::Eligible
                if capability.supports_diagonal_gate(&gates[index]) =>
            {
                let run_start = index;
                while index < gates.len()
                    && matches!(
                        diagonal_classification(&gates[index]),
                        DiagonalClassification::Eligible
                    )
                    && capability.supports_diagonal_gate(&gates[index])
                {
                    index += 1;
                }
                let mut run = try_reserve_vec::<Gate>(index - run_start)?;
                run.extend(gates[run_start..index].iter().cloned());
                operations.push(PlannedOperation::DiagonalRun(DiagonalRun { gates: run }));
                continue;
            }
            DiagonalClassification::Eligible => {
                operations.push(PlannedOperation::GenericBarrier(GenericBarrier {
                    gate: gates[index].clone(),
                    reason: GenericBarrierReason::DiagonalBackendUnsupported,
                }));
                index += 1;
                continue;
            }
            DiagonalClassification::InventoryUnsupported => {
                operations.push(PlannedOperation::GenericBarrier(GenericBarrier {
                    gate: gates[index].clone(),
                    reason: GenericBarrierReason::DiagonalInventoryUnsupported,
                }));
                index += 1;
                continue;
            }
            DiagonalClassification::NotDiagonal => {}
        }
        if gates[index].single_qubit_matrix().is_none() {
            operations.push(PlannedOperation::GenericBarrier(GenericBarrier {
                gate: gates[index].clone(),
                reason: GenericBarrierReason::NonDiagonalBarrier,
            }));
            index += 1;
            continue;
        }
        let run_start = index;
        while index < gates.len() {
            if diagonal_classification(&gates[index]) != DiagonalClassification::NotDiagonal {
                break;
            }
            if gates[index].single_qubit_matrix().is_none() {
                break;
            }
            index += 1;
        }
        let run_len = index - run_start;
        let mut target_order = try_reserve_vec::<usize>(run_len)?;
        let mut source_gates = try_reserve_vec::<Gate>(run_len)?;
        for gate in &gates[run_start..index] {
            let Some((target, _matrix)) = gate.single_qubit_matrix() else {
                return Err(CoreError::InvalidInput(
                    "single-qubit planner received a non-matrix gate",
                ));
            };
            if !target_order.contains(&target) {
                target_order.push(target);
            }
            source_gates.push(gate.clone());
        }
        operations.push(PlannedOperation::FusedSingleQubitRun(FusedSingleQubitRun {
            target_order,
            source_gates,
        }));
    }
    Ok(operations)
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
