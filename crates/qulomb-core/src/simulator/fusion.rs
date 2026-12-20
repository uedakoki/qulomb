//! Gate-fusion ownership boundaries.
//!
//! `planner` decides which source gates belong to each operation, `assembly`
//! lowers that immutable decision for a backend capability, and `metadata`
//! derives resource/count information from the same representation.  The
//! facade keeps the simulator's private imports stable while preventing a
//! backend from re-running planner logic.

#[allow(unused_imports)]
pub(crate) use assembly::{
    assemble_single_qubit_run, lower_operations, AssembledSingleQubitRun, FusedTargetMatrix,
    LoweredOperation, LoweringCapability,
};
#[allow(unused_imports)]
pub(crate) use metadata::{
    lowered_storage_summary, planned_storage_summary, planning_metrics, storage_bytes,
    PlanningMetrics, StorageAllocationSummary,
};
#[allow(unused_imports)]
pub(crate) use planner::{
    plan_operations, CpuDiagonalCapability, DiagonalCapabilityProfile, DiagonalRun,
    FusedSingleQubitRun, GenericBarrier, GenericBarrierReason, MetalF32DiagonalCapability,
    NoDiagonalCapability, PlannedOperation,
};

mod assembly;
mod metadata;
mod planner;

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{
        lower_operations, plan_operations, planning_metrics, CpuDiagonalCapability,
        GenericBarrierReason, LoweredOperation, LoweringCapability, MetalF32DiagonalCapability,
        NoDiagonalCapability, PlannedOperation,
    };
    use crate::{circuit::CircuitBuilder, gate::SingleQubitMatrixF64};

    macro_rules! circuit {
        ($n_qubits:expr) => {{
            CircuitBuilder::new($n_qubits).unwrap().build().unwrap()
        }};
        ($n_qubits:expr, $( $method:ident ( $( $arg:expr ),* ) );+ $(;)?) => {{
            let mut builder = CircuitBuilder::new($n_qubits).unwrap();
            $(builder.$method($($arg),*).unwrap();)+
            builder.build().unwrap()
        }};
    }

    #[test]
    fn diagonal_precedence_and_metrics_match_contract_examples() {
        let coexistence = circuit!(1, z(0); h(0); s(0));
        let planned = plan_operations(&coexistence, &CpuDiagonalCapability).unwrap();
        assert!(matches!(
            planned.as_slice(),
            [
                PlannedOperation::DiagonalRun(_),
                PlannedOperation::FusedSingleQubitRun(_),
                PlannedOperation::DiagonalRun(_)
            ]
        ));
        let metrics = planning_metrics(&planned);
        assert_eq!(metrics.planned_operation_count, 3);
        assert_eq!(metrics.diagonal_run_count, 2);
        assert_eq!(metrics.single_qubit_fused_run_count, 1);
        assert_eq!(metrics.generic_barrier_count, 0);
        assert_eq!(metrics.generic_fallback_count, 0);

        let contiguous = circuit!(2, z(0); cz(0, 1); s(1));
        let planned = plan_operations(&contiguous, &CpuDiagonalCapability).unwrap();
        let [PlannedOperation::DiagonalRun(run)] = planned.as_slice() else {
            panic!("expected one maximal diagonal run");
        };
        assert_eq!(run.gates().len(), 3);
        assert_eq!(
            planning_metrics(&planned),
            super::PlanningMetrics {
                planned_operation_count: 1,
                diagonal_run_count: 1,
                ..super::PlanningMetrics::default()
            }
        );
    }

    #[test]
    fn planner_reports_deterministic_generic_barrier_reasons() {
        let mut diagonal_identity = vec![0.0f32; 64];
        for index in 0..8 {
            diagonal_identity[index * 8 + index] = 1.0;
        }
        let strict_three = circuit!(
            3,
            unitary_matrix(&[2, 0, 1], &diagonal_identity, &[0.0; 64])
        );
        let planned = plan_operations(&strict_three, &CpuDiagonalCapability).unwrap();
        let [PlannedOperation::GenericBarrier(barrier)] = planned.as_slice() else {
            panic!("expected inventory barrier");
        };
        assert_eq!(
            barrier.reason(),
            GenericBarrierReason::DiagonalInventoryUnsupported
        );
        assert_eq!(barrier.reason().as_str(), "diagonal_inventory_unsupported");

        let unsupported = circuit!(1, z(0));
        let planned = plan_operations(&unsupported, &NoDiagonalCapability).unwrap();
        let [PlannedOperation::GenericBarrier(barrier)] = planned.as_slice() else {
            panic!("expected backend barrier");
        };
        assert_eq!(
            barrier.reason(),
            GenericBarrierReason::DiagonalBackendUnsupported
        );

        let swap = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let non_diagonal = circuit!(2, unitary_matrix(&[1, 0], &swap, &[0.0; 16]));
        let planned = plan_operations(&non_diagonal, &CpuDiagonalCapability).unwrap();
        let [PlannedOperation::GenericBarrier(barrier)] = planned.as_slice() else {
            panic!("expected non-diagonal barrier");
        };
        assert_eq!(barrier.reason(), GenericBarrierReason::NonDiagonalBarrier);
    }

    #[test]
    fn metal_f32_profile_claims_maximal_diagonal_runs_at_planner_boundary() {
        let coexistence = circuit!(1, z(0); h(0); s(0));
        let planned = plan_operations(&coexistence, &MetalF32DiagonalCapability).unwrap();
        assert!(matches!(
            planned.as_slice(),
            [
                PlannedOperation::DiagonalRun(_),
                PlannedOperation::FusedSingleQubitRun(_),
                PlannedOperation::DiagonalRun(_)
            ]
        ));

        let contiguous = circuit!(2, z(0); cz(0, 1); s(1));
        let planned = plan_operations(&contiguous, &MetalF32DiagonalCapability).unwrap();
        let [PlannedOperation::DiagonalRun(run)] = planned.as_slice() else {
            panic!("expected one maximal Metal diagonal run");
        };
        assert_eq!(run.gates().len(), 3);

        let mut diagonal_identity = vec![0.0f32; 64];
        for index in 0..8 {
            diagonal_identity[index * 8 + index] = 1.0;
        }
        let strict_three = circuit!(
            3,
            unitary_matrix(&[2, 0, 1], &diagonal_identity, &[0.0; 64])
        );
        let planned = plan_operations(&strict_three, &MetalF32DiagonalCapability).unwrap();
        let [PlannedOperation::GenericBarrier(barrier)] = planned.as_slice() else {
            panic!("expected Metal inventory barrier for a 3-qubit diagonal matrix");
        };
        assert_eq!(
            barrier.reason(),
            GenericBarrierReason::DiagonalInventoryUnsupported
        );
    }

    #[test]
    fn planner_classifies_controlled_complex_matrices_by_both_components() {
        let phase = SingleQubitMatrixF64 {
            re: [0.6, 0.0, 0.0, 0.8],
            im: [0.8, 0.0, 0.0, -0.6],
        };
        let x = SingleQubitMatrixF64 {
            re: [0.0, 1.0, 1.0, 0.0],
            im: [0.0; 4],
        };
        let imaginary_x = SingleQubitMatrixF64 {
            re: [0.0; 4],
            im: [0.0, 1.0, 1.0, 0.0],
        };
        let circuit = circuit!(
            2,
            multi_controlled(vec![0], 1, phase);
            multi_controlled(vec![0], 1, x);
            multi_controlled(vec![0], 1, imaginary_x)
        );

        let planned = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();
        let [PlannedOperation::DiagonalRun(diagonal), PlannedOperation::GenericBarrier(real_off_diagonal), PlannedOperation::GenericBarrier(imaginary_off_diagonal)] =
            planned.as_slice()
        else {
            panic!("only the controlled phase is strictly diagonal");
        };
        assert_eq!(diagonal.gates(), &circuit.gates()[..1]);
        assert_eq!(
            real_off_diagonal.reason(),
            GenericBarrierReason::NonDiagonalBarrier
        );
        assert_eq!(
            imaginary_off_diagonal.reason(),
            GenericBarrierReason::NonDiagonalBarrier
        );
    }

    #[test]
    fn planner_groups_same_target_run_without_materializing_matrix() {
        let circuit = circuit!(1, x(0); x(0));
        let operations = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let [PlannedOperation::FusedSingleQubitRun(run)] = operations.as_slice() else {
            panic!("expected one fused run");
        };
        assert_eq!(run.target_order(), &[0]);
        assert_eq!(run.source_gates().len(), 2);
    }

    #[test]
    fn assembly_preserves_same_target_circuit_order() {
        let circuit = circuit!(1, h(0); x(0));
        let operations = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let [PlannedOperation::FusedSingleQubitRun(run)] = operations.as_slice() else {
            panic!("expected one fused run");
        };
        let assembled = super::assemble_single_qubit_run(run).unwrap();
        let [target_matrix] = assembled.target_matrices() else {
            panic!("expected one target matrix");
        };
        let h = std::f32::consts::FRAC_1_SQRT_2;
        assert_eq!(target_matrix.matrix.re, [h, -h, h, h]);
        assert_eq!(target_matrix.matrix.im, [0.0; 4]);
    }

    #[test]
    fn planner_keeps_mixed_targets_in_one_run() {
        let circuit = circuit!(3, h(0); ry(2, 0.3); x(1));
        let operations = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let [PlannedOperation::FusedSingleQubitRun(run)] = operations.as_slice() else {
            panic!("expected one fused run");
        };
        assert_eq!(run.target_order().to_vec(), vec![0, 2, 1],);
    }

    #[test]
    fn mixed_plan_boundaries_preserve_source_order_across_register_widths() {
        for width in [2, 5, 8] {
            let high = width - 1;
            let circuit = circuit!(
                width,
                rx(high, 0.4);
                ry(0, 0.5);
                rx(high, -0.7);
                rz(high, 0.6);
                cnot(0, high);
                ry(high, 0.8)
            );
            let source = circuit.gates();
            let planned = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();
            let [PlannedOperation::FusedSingleQubitRun(first), PlannedOperation::DiagonalRun(diagonal), PlannedOperation::GenericBarrier(barrier), PlannedOperation::FusedSingleQubitRun(last)] =
                planned.as_slice()
            else {
                panic!("expected four contiguous operations");
            };
            assert_eq!(first.target_order(), &[high, 0]);
            assert_eq!(first.source_gates(), &source[..3]);
            assert_eq!(diagonal.gates(), &source[3..4]);
            assert_eq!(barrier.gate(), &source[4]);
            assert_eq!(last.target_order(), &[high]);
            assert_eq!(last.source_gates(), &source[5..]);

            let lowered =
                lower_operations(&planned, LoweringCapability::SequentialSingleQubitF64).unwrap();
            let [LoweredOperation::SingleQubitGate(a), LoweredOperation::SingleQubitGate(b), LoweredOperation::SingleQubitGate(c), LoweredOperation::DiagonalRun(d), LoweredOperation::GenericBarrier(e), LoweredOperation::SingleQubitGate(f)] =
                lowered.as_slice()
            else {
                panic!("f64 must retain gate order and both kinds of boundaries");
            };
            assert_eq!(
                [a, b, c, &d.gates()[0], e.gate(), f],
                [&source[0], &source[1], &source[2], &source[3], &source[4], &source[5]]
            );
        }
    }

    #[test]
    fn planner_splits_runs_at_multi_qubit_barriers() {
        let circuit = circuit!(2, h(0); cnot(0, 1); x(1));
        let operations = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        assert!(matches!(
            operations.as_slice(),
            [
                PlannedOperation::FusedSingleQubitRun(_),
                PlannedOperation::GenericBarrier(_),
                PlannedOperation::FusedSingleQubitRun(_)
            ]
        ));
    }

    #[test]
    fn planner_includes_one_qubit_unitary_matrix_in_run() {
        let x_re = [0.0, 1.0, 1.0, 0.0];
        let x_im = [0.0; 4];
        let circuit = circuit!(1, h(0); unitary_matrix(&[0], &x_re, &x_im));
        let operations = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let [PlannedOperation::FusedSingleQubitRun(run)] = operations.as_slice() else {
            panic!("expected one fused run");
        };
        assert_eq!(run.target_order().len(), 1);
    }

    #[test]
    fn lowering_expands_fused_run_for_sequential_backends() {
        let circuit = circuit!(3, h(0); x(2); ry(1, -0.41));
        let planned = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let lowered =
            lower_operations(&planned, LoweringCapability::SequentialSingleQubit).unwrap();

        let targets = lowered
            .iter()
            .map(|operation| match operation {
                LoweredOperation::SingleQubitMatrix(target_matrix) => target_matrix.target,
                _ => panic!("expected only single-qubit lowered operations"),
            })
            .collect::<Vec<_>>();
        assert_eq!(targets, vec![0, 2, 1]);
    }

    #[test]
    fn lowering_preserves_mixed_target_run_for_run_dispatch_backends() {
        let circuit = circuit!(3, h(0); x(2); ry(1, -0.41));
        let planned = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();

        let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun).unwrap();

        let [LoweredOperation::FusedSingleQubitRun(run)] = lowered.as_slice() else {
            panic!("expected one fused run lowered operation");
        };
        assert_eq!(
            run.target_matrices()
                .iter()
                .map(|matrix| matrix.target)
                .collect::<Vec<_>>(),
            vec![0, 2, 1],
        );
    }

    #[test]
    fn planner_barriers_own_the_circuit_snapshot_payload() {
        let re = [
            0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let im = [0.0; 16];
        let circuit = circuit!(2, unitary_matrix(&[0, 1], &re, &im); cnot(0, 1));
        let planned = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();
        let PlannedOperation::GenericBarrier(barrier) = planned.first().unwrap() else {
            panic!("expected barrier operation");
        };
        assert_eq!(barrier.gate(), &circuit.gates()[0]);
    }
}
