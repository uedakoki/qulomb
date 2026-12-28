// Append only to a disposable copy of simulator/fusion.rs. No device is opened.
#[cfg(test)]
mod heterogeneous_plan_probe {
    use super::*;
    use crate::{circuit::CircuitBuilder, gate::Gate};

    #[test]
    fn heterogeneous_plan_and_lowering_follow_actual_gate_order() {
        let mut b = CircuitBuilder::new(4).unwrap();
        b.rz(0, 0.369).unwrap();
        b.cz(0, 2).unwrap();
        b.h(0).unwrap();
        b.ry(2, -0.27).unwrap();
        b.rx(0, 0.73).unwrap();
        b.cnot(0, 3).unwrap();
        b.u1(3, 0.24).unwrap();
        b.cz(2, 3).unwrap();
        b.h(3).unwrap();
        b.s(3).unwrap();
        let circuit = b.build().unwrap();
        let source = circuit.gates();
        let plan = plan_operations(&circuit, &CpuDiagonalCapability).unwrap();
        assert_eq!(plan, plan_operations(&circuit, &MetalF32DiagonalCapability).unwrap());
        let [PlannedOperation::DiagonalRun(a), PlannedOperation::FusedSingleQubitRun(b),
            PlannedOperation::GenericBarrier(c), PlannedOperation::DiagonalRun(d),
            PlannedOperation::FusedSingleQubitRun(e), PlannedOperation::DiagonalRun(f)] = plan.as_slice()
        else {
            panic!("expected D F B D F D, got {plan:?}");
        };
        assert_eq!(a.gates(), &source[..2]);
        assert_eq!(b.source_gates(), &source[2..5]);
        assert_eq!(b.target_order(), &[0, 2]);
        assert_eq!(c.gate(), &source[5]);
        assert_eq!(c.reason(), GenericBarrierReason::NonDiagonalBarrier);
        assert_eq!(d.gates(), &source[6..8]);
        assert_eq!(e.source_gates(), &source[8..9]);
        assert_eq!(f.gates(), &source[9..10]);

        let f64 = lower_operations(&plan, LoweringCapability::SequentialSingleQubitF64).unwrap();
        let expanded: Vec<Gate> = f64.iter().flat_map(|op| match op {
            LoweredOperation::DiagonalRun(run) => run.gates().to_vec(),
            LoweredOperation::GenericBarrier(barrier) => vec![barrier.gate().clone()],
            LoweredOperation::SingleQubitGate(gate) => vec![gate.clone()],
            _ => panic!("CPU f64 received a composed f32 matrix"),
        }).collect();
        assert_eq!(expanded, source);

        let f32 = lower_operations(&plan, LoweringCapability::SequentialSingleQubit).unwrap();
        let [_, LoweredOperation::SingleQubitMatrix(first), LoweredOperation::SingleQubitMatrix(second),
            LoweredOperation::GenericBarrier(barrier), ..] = f32.as_slice()
        else {
            panic!("expected two assembled f32 targets before the barrier");
        };
        assert_eq!((first.target, second.target), (0, 2));
        assert_eq!(barrier.gate(), &source[5]);
    }
}
