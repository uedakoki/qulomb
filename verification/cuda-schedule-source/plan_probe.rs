// Append to simulator/plan.rs in an isolated copy. The plan probe never opens CUDA.
#[cfg(all(test, feature = "cuda"))]
mod cuda_schedule_probe {
    use super::*;
    use crate::{circuit::CircuitBuilder, simulator::run_cuda_f32};

    fn circuit() -> Circuit {
        let mut b = CircuitBuilder::new(3).unwrap();
        b.h(0).unwrap();
        b.rx(0, std::f64::consts::FRAC_PI_2).unwrap();
        b.cnot(0, 1).unwrap();
        let (mut re, mut im) = ([0.0; 16], [0.0; 16]);
        for input in 0..4 {
            let hi = input >> 1;
            let row = input ^ hi;
            if hi == 0 {
                re[4 * row + input] = 1.0;
            } else {
                im[4 * row + input] = 1.0;
            }
        }
        b.unitary_matrix(&[2, 0], &re, &im).unwrap();
        b.x(2).unwrap();
        re.fill(0.0);
        im.fill(0.0);
        for input in 0..4 {
            let hi = input >> 1;
            let row = 2 * (input & 1) + hi;
            re[4 * row + input] = if hi == 0 { 1.0 } else { -1.0 };
        }
        b.unitary_matrix(&[2, 0], &re, &im).unwrap();
        b.z(1).unwrap();
        b.h(2).unwrap();
        b.x(2).unwrap();
        b.build().unwrap()
    }

    #[test]
    fn cuda_mixed_real_plan_orders_payloads_before_device() {
        let circuit = circuit();
        let plan = |fusion, initial_state| {
            ExecutionPlan::new_with_readback_and_fusion(
                &circuit,
                RunOptions {
                    precision: Precision::F32,
                    initial_state,
                },
                PlanBackendKind::CudaDirect,
                &[],
                PlanReadback::StateVector,
                fusion,
            )
        };
        let first = plan(true, InitialState::Zero).unwrap();
        let warm = plan(true, InitialState::Basis(1)).unwrap();
        assert!(Arc::ptr_eq(&first.host, &warm.host));
        assert!(plan(true, InitialState::Basis(8)).is_err());
        assert_eq!(circuit.host_plan_build_count(), 1);
        let off = plan(false, InitialState::Zero).unwrap();
        assert!(off.cuda_fused_operations().is_none());
        assert!(!Arc::ptr_eq(&first.host, &off.host));
        assert_eq!(circuit.host_plan_build_count(), 2);
        assert_eq!(off.circuit().gates(), circuit.gates());

        // Verify the live Arc still owns distinct 2q payloads and original barriers.
        let [LoweredOperation::FusedSingleQubitRun(a), LoweredOperation::GenericBarrier(cx), LoweredOperation::GenericBarrier(u), LoweredOperation::FusedSingleQubitRun(x), LoweredOperation::GenericBarrier(v), LoweredOperation::GenericBarrier(z), LoweredOperation::FusedSingleQubitRun(hx)] =
            first.cuda_fused_operations().unwrap()
        else {
            panic!("unexpected CUDA plan")
        };
        let source = circuit.gates();
        assert_eq!(
            [cx.gate(), u.gate(), v.gate(), z.gate()],
            [&source[2], &source[3], &source[5], &source[6]]
        );
        assert_eq!(
            z.reason(),
            crate::simulator::fusion::GenericBarrierReason::DiagonalBackendUnsupported
        );
        let [a] = a.target_matrices() else {
            panic!("unexpected first fused run")
        };
        let [x] = x.target_matrices() else {
            panic!("unexpected middle fused run")
        };
        let [hx] = hx.target_matrices() else {
            panic!("unexpected final fused run")
        };
        assert_eq!((a.target, x.target, hx.target), (0, 2, 2));
        // RX(π/2) H has (1-i)/2 and (1+i)/2 as its two first-row entries.
        for (actual, expected) in a
            .matrix
            .kernel_entries()
            .into_iter()
            .zip([0.5, -0.5, 0.5, 0.5, 0.5, -0.5, -0.5, -0.5])
        {
            assert!((actual - expected).abs() <= f32::EPSILON);
        }
    }

    #[test]
    fn cuda_mixed_rejects_bad_initial_state_before_unsupported_gate_and_device() {
        let mut builder = CircuitBuilder::new_with_clbits(3, 1).unwrap();
        builder.h(0).unwrap();
        builder.measure(vec![2], vec![0]).unwrap();
        let unsupported = builder.build().unwrap();
        let options = |initial_state| RunOptions {
            precision: Precision::F32,
            initial_state,
        };
        assert_eq!(
            run_cuda_f32(&unsupported, options(InitialState::Basis(8)), true).unwrap_err(),
            CoreError::BasisIndexOutOfRange {
                index: 8,
                state_len: 8
            },
        );
        assert_eq!(
            run_cuda_f32(&unsupported, options(InitialState::Basis(0)), true).unwrap_err(),
            CoreError::UnsupportedCapability("cuda gate is outside the f32 core parity contract"),
        );
    }
}
