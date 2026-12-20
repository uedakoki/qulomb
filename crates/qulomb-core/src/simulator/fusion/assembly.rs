//! Backend-neutral fusion assembly and lowering.
//!
//! The planner owns which gates belong to a run.  This module only translates
//! that immutable decision into a backend capability's lowered operations; it
//! never searches the source circuit or reclassifies a gate.

mod order;

use crate::{
    error::CoreError,
    gate::{Gate, SingleQubitMatrix},
    statevector::try_reserve_vec,
};

use super::planner::{DiagonalRun, FusedSingleQubitRun, GenericBarrier, PlannedOperation};

/// A materialized one-qubit fusion payload.  The planner returns only the
/// target grouping and source gate snapshot; this type is created here at the
/// explicit assembly boundary immediately before backend lowering.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct AssembledSingleQubitRun {
    target_matrices: Vec<FusedTargetMatrix>,
    source_gates: Vec<Gate>,
}

impl AssembledSingleQubitRun {
    pub(crate) fn target_matrices(&self) -> &[FusedTargetMatrix] {
        &self.target_matrices
    }

    pub(crate) fn target_matrix_capacity(&self) -> usize {
        self.target_matrices.capacity()
    }

    pub(crate) fn source_gate_capacity(&self) -> usize {
        self.source_gates.capacity()
    }

    #[cfg(test)]
    pub(crate) fn from_parts(
        target_matrices: Vec<FusedTargetMatrix>,
        source_gates: Vec<Gate>,
    ) -> Self {
        Self {
            target_matrices,
            source_gates,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FusedTargetMatrix {
    pub(crate) target: usize,
    pub(crate) matrix: SingleQubitMatrix,
}

#[allow(dead_code)]
#[derive(Debug, PartialEq)]
pub(crate) enum LoweredOperation {
    DiagonalRun(DiagonalRun),
    SingleQubitMatrix(FusedTargetMatrix),
    SingleQubitGate(Gate),
    FusedSingleQubitRun(AssembledSingleQubitRun),
    GenericBarrier(GenericBarrier),
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum LoweringCapability {
    SequentialSingleQubit,
    SequentialSingleQubitF64,
    FusedSingleQubitRun,
}

/// Lower Stage 0 planner operations without changing their ownership.
///
/// In particular, a diagonal run remains a diagonal run and a generic barrier
/// remains a barrier.  Only the single-qubit fusion representation varies by
/// backend capability.
pub(crate) fn lower_operations(
    planned_operations: &[PlannedOperation],
    capability: LoweringCapability,
) -> Result<Vec<LoweredOperation>, CoreError> {
    let lowered_len = match capability {
        LoweringCapability::SequentialSingleQubit
        | LoweringCapability::SequentialSingleQubitF64 => {
            planned_operations
                .iter()
                .try_fold(0usize, |count, operation| {
                    let additional = match operation {
                        PlannedOperation::FusedSingleQubitRun(run) => match capability {
                            LoweringCapability::SequentialSingleQubit => run.target_order().len(),
                            LoweringCapability::SequentialSingleQubitF64 => {
                                run.source_gates().len()
                            }
                            LoweringCapability::FusedSingleQubitRun => {
                                return Err(CoreError::BackendExecutionFailed(
                                    "fused lowering capability selected for sequential sizing"
                                        .to_owned(),
                                ))
                            }
                        },
                        PlannedOperation::DiagonalRun(_) | PlannedOperation::GenericBarrier(_) => 1,
                    };
                    count
                        .checked_add(additional)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "lowered operation count",
                        })
                })?
        }
        LoweringCapability::FusedSingleQubitRun => planned_operations.len(),
    };
    let mut lowered = try_reserve_vec::<LoweredOperation>(lowered_len)?;
    for operation in planned_operations {
        match operation {
            PlannedOperation::DiagonalRun(run) => {
                lowered.push(LoweredOperation::DiagonalRun(run.clone()));
            }
            PlannedOperation::FusedSingleQubitRun(run) => match capability {
                LoweringCapability::SequentialSingleQubit => {
                    let assembled = assemble_single_qubit_run(run)?;
                    lowered.extend(
                        assembled
                            .target_matrices
                            .into_iter()
                            .map(LoweredOperation::SingleQubitMatrix),
                    );
                }
                LoweringCapability::SequentialSingleQubitF64 => {
                    lowered.extend(
                        run.source_gates()
                            .iter()
                            .cloned()
                            .map(LoweredOperation::SingleQubitGate),
                    );
                }
                LoweringCapability::FusedSingleQubitRun => {
                    lowered.push(LoweredOperation::FusedSingleQubitRun(
                        assemble_single_qubit_run(run)?,
                    ));
                }
            },
            PlannedOperation::GenericBarrier(barrier) => {
                lowered.push(LoweredOperation::GenericBarrier(barrier.clone()))
            }
        }
    }
    Ok(lowered)
}

/// Assemble the composed f32 payload for one immutable planner candidate.
///
/// The source gate snapshot is already known to contain only single-qubit
/// matrix candidates.  Assembly therefore extracts each source payload and
/// combines matrices for the planner's first-seen target order; it does not
/// search the circuit or make another ownership/classification decision.
pub(crate) fn assemble_single_qubit_run(
    run: &FusedSingleQubitRun,
) -> Result<AssembledSingleQubitRun, CoreError> {
    let mut target_matrices = try_reserve_vec::<FusedTargetMatrix>(run.target_order().len())?;
    for &target in run.target_order() {
        let composed = order::compose_target(
            run.source_gates(),
            target,
            &Gate::single_qubit_matrix,
            multiply_single_qubit_matrices,
        )
        .map_err(|()| {
            CoreError::InvalidInput("single-qubit assembly received a non-matrix gate")
        })?;
        let Some(matrix) = composed else {
            return Err(CoreError::InvalidInput(
                "single-qubit assembly target has no source gate",
            ));
        };
        target_matrices.push(FusedTargetMatrix { target, matrix });
    }
    Ok(AssembledSingleQubitRun {
        target_matrices,
        source_gates: run.source_gates().to_vec(),
    })
}

fn multiply_single_qubit_matrices(
    lhs: SingleQubitMatrix,
    rhs: SingleQubitMatrix,
) -> SingleQubitMatrix {
    let mut re = [0.0; 4];
    let mut im = [0.0; 4];
    for row in 0..2 {
        for col in 0..2 {
            let out = row * 2 + col;
            for mid in 0..2 {
                let lhs_index = row * 2 + mid;
                let rhs_index = mid * 2 + col;
                re[out] +=
                    lhs.re[lhs_index] * rhs.re[rhs_index] - lhs.im[lhs_index] * rhs.im[rhs_index];
                im[out] +=
                    lhs.re[lhs_index] * rhs.im[rhs_index] + lhs.im[lhs_index] * rhs.re[rhs_index];
            }
        }
    }
    SingleQubitMatrix { re, im }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{
        assemble_single_qubit_run, lower_operations, AssembledSingleQubitRun, FusedTargetMatrix,
        LoweredOperation, LoweringCapability,
    };
    use crate::gate::{Gate, SingleQubitMatrix};
    use crate::simulator::fusion::planner::{
        FusedSingleQubitRun, GenericBarrierReason, PlannedOperation,
    };

    #[test]
    fn lowering_consumes_a_frozen_plan_without_replanning() {
        let source_gates = vec![Gate::H { target: 1 }, Gate::X { target: 0 }];
        let frozen_candidate = FusedSingleQubitRun::from_parts(vec![1, 0], source_gates.clone());
        let frozen_run = AssembledSingleQubitRun::from_parts(
            vec![
                FusedTargetMatrix {
                    target: 1,
                    matrix: SingleQubitMatrix {
                        re: [
                            std::f32::consts::FRAC_1_SQRT_2,
                            std::f32::consts::FRAC_1_SQRT_2,
                            std::f32::consts::FRAC_1_SQRT_2,
                            -std::f32::consts::FRAC_1_SQRT_2,
                        ],
                        im: [0.0; 4],
                    },
                },
                FusedTargetMatrix {
                    target: 0,
                    matrix: SingleQubitMatrix {
                        re: [0.0, 1.0, 1.0, 0.0],
                        im: [0.0; 4],
                    },
                },
            ],
            source_gates.clone(),
        );
        let planned = [PlannedOperation::FusedSingleQubitRun(frozen_candidate)];

        let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun).unwrap();
        assert_eq!(
            lowered,
            vec![LoweredOperation::FusedSingleQubitRun(frozen_run.clone())]
        );

        let sequential =
            lower_operations(&planned, LoweringCapability::SequentialSingleQubitF64).unwrap();
        assert_eq!(
            sequential,
            source_gates
                .into_iter()
                .map(LoweredOperation::SingleQubitGate)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn assembly_fixture_composes_b_a_and_preserves_declared_target_order() {
        let candidate = FusedSingleQubitRun::from_parts(
            vec![2, 0, 1],
            vec![
                Gate::H { target: 2 },
                Gate::X { target: 0 },
                Gate::X { target: 2 },
                Gate::Y { target: 1 },
            ],
        );
        let assembled = assemble_single_qubit_run(&candidate).unwrap();
        assert_eq!(
            assembled
                .target_matrices()
                .iter()
                .map(|entry| entry.target)
                .collect::<Vec<_>>(),
            vec![2, 0, 1]
        );
        let h = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!(assembled.target_matrices()[0].matrix.re, [h, -h, h, h]);
        assert_eq!(assembled.target_matrices()[0].matrix.im, [0.0; 4]);
        assert_eq!(
            assembled.target_matrices()[1].matrix.re,
            [0.0, 1.0, 1.0, 0.0]
        );
        assert_eq!(assembled.target_matrices()[2].matrix.re, [0.0; 4]);
        assert_eq!(
            assembled.target_matrices()[2].matrix.im,
            [0.0, -1.0, 1.0, 0.0]
        );
    }

    #[test]
    fn shared_gpu_lowerer_uses_the_late_rounded_named_matrix_in_source_order() {
        use crate::{circuit::CircuitBuilder, simulator::fusion::planner};

        let mut builder = CircuitBuilder::new(3).unwrap();
        builder.rx(2, 1e40).unwrap();
        builder.ry(0, 2.1).unwrap();
        builder.u2(2, f64::MAX, f64::MAX).unwrap();
        let circuit = builder.build().unwrap();
        let plan = planner::plan_operations(&circuit, &planner::NoDiagonalCapability).unwrap();
        let lowered = lower_operations(&plan, LoweringCapability::FusedSingleQubitRun).unwrap();
        let [LoweredOperation::FusedSingleQubitRun(run)] = lowered.as_slice() else {
            panic!("one fused run")
        };
        let [first, second] = run.target_matrices() else {
            panic!("two target matrices")
        };
        assert_eq!((first.target, second.target), (2, 0));
        // MPFR phases and independent U2 * RX matrix, row-major.
        let want = [
            (0x3fcec1bc5ac4eb31, 0xbfe53e03faa9e968),
            (0x3fcf2d9252fec5e3, 0xbfe547fbd1302b68),
            (0xbfd002b7f2242e9b, 0xbfe533e9dd83317c),
            (0x3fcf9935fc628a17, 0x3fe52a36a4536e08),
        ];
        for (i, (r, j)) in want.into_iter().enumerate() {
            assert!((f64::from(first.matrix.re[i]) - f64::from_bits(r)).abs() <= 1e-6);
            assert!((f64::from(first.matrix.im[i]) - f64::from_bits(j)).abs() <= 1e-6);
        }
        assert_eq!(second.matrix.re[0].to_bits(), 0x3efe_c1a2);
    }

    #[test]
    fn assembly_fixture_preserves_barriers() {
        let diagonal = Gate::Z { target: 0 };
        let generic = Gate::Cnot {
            control: 1,
            target: 0,
        };
        let planned = [
            PlannedOperation::DiagonalRun(
                crate::simulator::fusion::planner::DiagonalRun::from_gates_for_test(vec![
                    diagonal.clone()
                ]),
            ),
            PlannedOperation::GenericBarrier(
                crate::simulator::fusion::planner::GenericBarrier::from_parts_for_test(
                    generic.clone(),
                    GenericBarrierReason::NonDiagonalBarrier,
                ),
            ),
        ];
        let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun).unwrap();
        assert!(matches!(lowered[0], LoweredOperation::DiagonalRun(_)));
        assert!(matches!(lowered[1], LoweredOperation::GenericBarrier(_)));
    }
}
