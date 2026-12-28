// Append only to a disposable simulator/plan.rs in an isolated checkout.
#[cfg(test)]
mod metal_sequence_probe {
    use super::*;
    use crate::circuit::CircuitBuilder;

    #[test]
    fn metal_mixed_plan_has_chunks_and_separate_scratch() {
        let mut b = CircuitBuilder::new(6).unwrap();
        b.x(0).unwrap();
        b.x(1).unwrap();
        b.h(2).unwrap();
        b.x(3).unwrap();
        b.x(4).unwrap();
        b.x(5).unwrap();
        b.s(2).unwrap();
        let mut re = [0.0; 64];
        let mut im = [0.0; 64];
        for first in [0, 4] {
            re[first * 8 + first] = 1.0;
            re[(first + 3) * 8 + first + 3] = 1.0;
            im[(first + 1) * 8 + first + 2] = 1.0;
            im[(first + 2) * 8 + first + 1] = 1.0;
        }
        b.unitary_matrix(&[4, 2, 3], &re, &im).unwrap();
        b.s(4).unwrap();
        b.z(0).unwrap();
        for q in [0, 1, 3, 4] {
            b.x(q).unwrap();
        }
        b.y(5).unwrap();
        let circuit = b.build().unwrap();
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        };
        let make = |kind| {
            ExecutionPlan::new_with_readback(
                &circuit,
                options,
                kind,
                &[],
                PlanReadback::StateVector,
            )
            .unwrap()
        };
        let plan = make(PlanBackendKind::MetalFused);
        let PlanBackend::MetalFused(ops) = plan.backend() else {
            panic!("wrong Metal plan");
        };
        use crate::simulator::fusion::LoweredOperation::*;
        let [
            FusedSingleQubitRun(a),
            DiagonalRun(d1),
            GenericBarrier(g),
            DiagonalRun(d2),
            FusedSingleQubitRun(b),
        ] = ops.as_slice()
        else {
            panic!("wrong Metal mixed operation sequence");
        };
        let targets = |run: &crate::simulator::fusion::AssembledSingleQubitRun| {
            run.target_matrices()
                .iter()
                .map(|m| m.target)
                .collect::<Vec<_>>()
        };
        assert_eq!(targets(a), [0, 1, 2, 3, 4, 5]);
        assert_eq!(targets(b), [0, 1, 3, 4, 5]);
        let tail = b.target_matrices().last().unwrap().matrix;
        assert_eq!(tail.re, [0.0; 4]);
        assert_eq!(tail.im, [0.0, -1.0, 1.0, 0.0]);
        assert_eq!(d1.gates(), &circuit.gates()[6..7]);
        assert_eq!(g.gate(), &circuit.gates()[7]);
        let Gate::UnitaryMatrix(generic) = g.gate() else {
            panic!("the gap must use a generic unitary");
        };
        assert_eq!(generic.targets(), &[4, 2, 3]);
        assert!(g.gate().two_qubit_matrix().is_none());
        assert_eq!(d2.gates(), &circuit.gates()[8..10]);
        use DeviceAllocationMember::*;
        let members = plan.device_allocations();
        for member in [
            FusedScratchReal(256),
            FusedScratchImaginary(256),
            UnitaryScratchReal(256),
            UnitaryScratchImaginary(256),
        ] {
            assert!(members.contains(&member));
        }
        let direct = make(PlanBackendKind::MetalDirect);
        assert!(matches!(direct.backend(), PlanBackend::MetalDirect));
        assert_eq!(direct.circuit().gates(), circuit.gates());
        assert!(!direct.device_allocations().contains(&FusedScratchReal(256)));
        assert!(
            direct
                .device_allocations()
                .contains(&UnitaryScratchReal(256))
        );
    }
}
