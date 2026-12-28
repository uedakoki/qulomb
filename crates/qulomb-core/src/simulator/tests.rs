//! Facade-level simulator contract tests.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use super::{
    DeviceAllocationMember, ExecutionPlan, HostAllocationMember, InitialState, MetalShotLayout,
    PlanBackend, PlanBackendKind, PlanReadback, PreparedBackend, RunOptions,
};

macro_rules! circuit {
    ($n_qubits:expr) => {{
        crate::circuit::CircuitBuilder::new($n_qubits)
            .unwrap()
            .build()
            .unwrap()
    }};
    ($n_qubits:expr, $( $method:ident ( $( $arg:expr ),* ) );+ $(;)?) => {{
        let mut builder = crate::circuit::CircuitBuilder::new($n_qubits).unwrap();
        $(builder.$method($($arg),*).unwrap();)+
        builder.build().unwrap()
    }};
}

#[test]
fn metal_shot_layout_checks_dimensions_and_overflow() {
    let layout = MetalShotLayout::checked(3, 65, 4, 2).unwrap();
    assert_eq!(layout.state_len, 8);
    assert_eq!(layout.classical_limbs, 2);
    assert_eq!(layout.max_outcomes, 4);
    assert!(MetalShotLayout::checked(usize::MAX, 0, 1, 0).is_err());
    assert!(MetalShotLayout::checked(3, 0, usize::MAX, 0).is_err());
}

#[test]
#[cfg(target_pointer_width = "64")]
fn metal_shot_plan_checks_peak_and_descriptors_before_reserving() {
    use crate::error::CoreError;

    let huge = circuit!(60);
    let wide = crate::circuit::CircuitBuilder::new_with_clbits(1, (1usize << 32) + 1);
    let mut builder = wide.unwrap();
    builder.measure(vec![0], vec![1usize << 32]).unwrap();
    let unsupported = builder.build().unwrap();
    super::plan::inject_host_plan_build_failure();
    assert!(matches!(
        ExecutionPlan::new_metal_shots(&huge, 1, Precision::F32),
        Err(CoreError::ResourceSizeOverflow {
            operation: "Metal shot minimum execution peak"
        })
    ));
    assert!(matches!(
        ExecutionPlan::new_metal_shots(&unsupported, 1, Precision::F32),
        Err(CoreError::UnsupportedCapability(_))
    ));
    // Neither rejection consumed the injected allocation failure.
    assert!(matches!(
        ExecutionPlan::new_metal_shots(&circuit!(59), 1, Precision::F32),
        Err(CoreError::ResourceAllocationFailed {
            requested_bytes: 0,
            ..
        })
    ));
}

#[test]
#[cfg(target_pointer_width = "64")]
fn metal_shot_plan_rejects_only_unrepresentable_destinations_before_device_use() {
    use crate::{circuit::CircuitBuilder, error::CoreError};

    let boundary = 1usize << 32;
    let circuit_for = |cbit| {
        let mut builder = CircuitBuilder::new_with_clbits(1, boundary + 1).unwrap();
        builder.x(0).unwrap();
        builder.measure(vec![0], vec![cbit]).unwrap();
        builder.build().unwrap()
    };
    let wide = circuit_for(boundary);
    assert!(matches!(
        ExecutionPlan::new_metal_shots(&wide, 1, Precision::F32),
        Err(CoreError::UnsupportedCapability(
            "metal measurement classical indices must fit in u32"
        ))
    ));
    assert!(matches!(
        ExecutionPlan::new_metal_shots(&wide, 1, Precision::F64),
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64"
        ))
    ));
    // This checks only descriptors, not the total width, and allocates no device memory.
    assert!(ExecutionPlan::new_metal_shots(&circuit_for(boundary - 1), 1, Precision::F32).is_ok());
    assert!(ExecutionPlan::new_metal_shots(&wide, 0, Precision::F32).is_ok());
}

#[test]
fn bounded_shot_layout_mutations_fail_without_panicking_or_allocating() {
    for seed in 0..64_usize {
        let (n_qubits, n_clbits, shots, max_measurement_targets) = match seed % 4 {
            0 => (usize::MAX, 0, 1, 0),
            1 => (3, usize::MAX, 1, 0),
            2 => (3, 0, usize::MAX, 0),
            _ => (3, 0, 1, usize::BITS as usize),
        };
        let result = std::panic::catch_unwind(|| {
            MetalShotLayout::checked(n_qubits, n_clbits, shots, max_measurement_targets)
        });
        assert!(result.is_ok(), "seed {seed} panicked");
        assert!(result.unwrap().is_err(), "seed {seed} was accepted");
    }
}

#[test]
fn host_plan_cache_reuses_warm_entry_and_replaces_by_static_key() {
    let circuit = circuit!(1, h(0));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };

    for _ in 0..100 {
        ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[]).unwrap();
    }
    assert_eq!(circuit.host_plan_build_count(), 1);

    ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuDirect, &[]).unwrap();
    assert_eq!(circuit.host_plan_build_count(), 2);
    ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[]).unwrap();
    assert_eq!(circuit.host_plan_build_count(), 3);

    let fresh_snapshot = circuit.clone();
    ExecutionPlan::new(
        &fresh_snapshot,
        options,
        PlanBackendKind::CpuSequential,
        &[],
    )
    .unwrap();
    assert_eq!(fresh_snapshot.host_plan_build_count(), 1);
}

#[test]
fn host_plan_cache_validates_warm_inputs_without_rebuilding() {
    let circuit = circuit!(1, h(0));
    let valid = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    ExecutionPlan::new(&circuit, valid, PlanBackendKind::CpuSequential, &[]).unwrap();
    assert_eq!(circuit.host_plan_build_count(), 1);

    let bad_re = [f32::NAN, 0.0];
    let bad_im = [0.0_f32, 0.0];
    let invalid = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &bad_re,
            im: &bad_im,
        },
    };
    assert!(ExecutionPlan::new(&circuit, invalid, PlanBackendKind::CpuSequential, &[]).is_err());

    ExecutionPlan::new(&circuit, valid, PlanBackendKind::CpuSequential, &[]).unwrap();
    assert_eq!(circuit.host_plan_build_count(), 1);
}

#[test]
fn host_plan_cache_accounts_for_this_raw_and_returned_buffer() {
    let circuit = circuit!(1, h(0));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let plan = |raw_words, returned_bytes| {
        ExecutionPlan::new_with_readback(
            &circuit,
            options,
            PlanBackendKind::CpuSequential,
            &[],
            PlanReadback::buffer(raw_words, 4, returned_bytes, 1).unwrap(),
        )
        .unwrap()
    };
    // The two layouts intentionally have different element counts as well
    // as different element widths (the host may return a packed byte Vec).
    let short = plan(8, 52);
    // Metadata only: cross the fixed plan peak without allocating either buffer.
    let long = plan(128, 768);
    assert!(Arc::ptr_eq(&short.host, &long.host));
    assert_eq!(circuit.host_plan_build_count(), 1);
    for (plan, raw, returned) in [(&short, 32, 52), (&long, 512, 768)] {
        let members = plan.host_allocations();
        assert!(members.contains(&HostAllocationMember::ReadbackBytes(raw)));
        assert!(members.contains(&HostAllocationMember::ReturnedVec(returned)));
    }
    // Raw readback and the final vector coexist. At the larger size their
    // sum dominates the fixed plan peak, so either half cannot be dropped.
    assert_eq!(long.resource_estimate().temporary_bytes(), 512 + 768);
}

#[test]
fn host_plan_cache_serializes_same_key_builds_and_releases_replaced_entry() {
    let circuit = Arc::new(circuit!(1, h(0)));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let mut workers = Vec::new();
    for _ in 0..8 {
        let circuit = Arc::clone(&circuit);
        let barrier = Arc::clone(&barrier);
        workers.push(std::thread::spawn(move || {
            barrier.wait();
            ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[])
                .unwrap()
                .host
        }));
    }
    let first = workers.pop().unwrap().join().unwrap();
    for worker in workers {
        assert!(Arc::ptr_eq(&first, &worker.join().unwrap()));
    }
    assert_eq!(circuit.host_plan_build_count(), 1);

    let old = Arc::downgrade(&first);
    ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuDirect, &[]).unwrap();
    assert!(old.upgrade().is_some());
    drop(first);
    assert!(old.upgrade().is_none());
}

#[test]
fn host_plan_cache_failure_keeps_the_previous_entry() {
    let circuit = circuit!(1, h(0));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let warm = ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[])
        .unwrap()
        .host;
    assert_eq!(circuit.host_plan_build_count(), 1);

    super::plan::inject_host_plan_build_failure();
    let failure =
        ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuDirect, &[]).unwrap_err();
    assert_eq!(
        failure,
        CoreError::ResourceAllocationFailed {
            requested_bytes: 0,
            message: "injected host plan build failure".to_owned(),
        }
    );
    assert_eq!(circuit.host_plan_build_count(), 1);

    let still_warm = ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[])
        .unwrap()
        .host;
    assert!(Arc::ptr_eq(&warm, &still_warm));
    assert_eq!(circuit.host_plan_build_count(), 1);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_fused_lowering_is_cached_and_fusion_mode_is_keyed() {
    let circuit = circuit!(1, h(0); rx(0, 0.25));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };

    let fused = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        PlanReadback::StateVector,
        true,
    )
    .unwrap();
    assert!(fused.cuda_fused_operations().is_some());
    assert_eq!(circuit.host_plan_build_count(), 1);

    let fused_again = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        PlanReadback::StateVector,
        true,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&fused.host, &fused_again.host));
    assert!(fused_again.cuda_fused_operations().is_some());
    assert_eq!(circuit.host_plan_build_count(), 1);

    let unfused = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        PlanReadback::StateVector,
        false,
    )
    .unwrap();
    assert!(unfused.cuda_fused_operations().is_none());
    assert_eq!(circuit.host_plan_build_count(), 2);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_cached_host_plan_does_not_cache_per_call_readback_accounting() {
    let circuit = circuit!(1, h(0));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let first_readback = PlanReadback::buffer(2, 4, 2, 4).unwrap();
    let second_readback = PlanReadback::buffer(1024, 4, 1024, 4).unwrap();
    let first = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        first_readback,
        true,
    )
    .unwrap();
    let second = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        second_readback,
        true,
    )
    .unwrap();
    assert!(Arc::ptr_eq(&first.host, &second.host));
    assert_eq!(circuit.host_plan_build_count(), 1);
    assert_ne!(
        first.resource_estimate().temporary_bytes(),
        second.resource_estimate().temporary_bytes()
    );
    assert!(first
        .host_allocations()
        .contains(&HostAllocationMember::ReadbackBytes(8)));
    assert!(second
        .host_allocations()
        .contains(&HostAllocationMember::ReadbackBytes(4096)));
}

use crate::{
    circuit::CircuitBuilder,
    error::CoreError,
    simulator::fusion::{
        lower_operations, plan_operations, CpuDiagonalCapability, FusedTargetMatrix,
        LoweredOperation, LoweringCapability, PlannedOperation,
    },
    statevector::{state_len, Precision},
};

#[test]
fn prepared_cpu_state_dispatches_once_and_reuses_without_readback() {
    let circuit = circuit!(1, x(0));
    let prepared = crate::simulator::cpu::prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(1),
        },
        true,
    )
    .unwrap();
    #[allow(irrefutable_let_patterns)]
    let PreparedBackend::Cpu(state) = prepared.backend.as_ref().unwrap() else {
        panic!("expected CPU prepared state");
    };
    let crate::statevector::StateVectorParts::F32 { re, im } = state.parts() else {
        panic!("expected f32 prepared state");
    };
    assert_eq!(re, &[1.0, 0.0]);
    assert_eq!(im, &[0.0, 0.0]);
    prepared.run_no_readback().unwrap();
    prepared.run_no_readback().unwrap();
    assert_eq!(prepared.accounting().unwrap().actual_readback_bytes, 0);
}

#[test]
fn prepared_cpu_state_copies_f32_and_f64_initial_inputs_at_prepare() {
    let circuit = circuit!(1);
    let mut f32_re = [1.0_f32, 0.0];
    let f32_im = [0.0_f32, 0.0];
    let f32_prepared = crate::simulator::cpu::prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &f32_re,
                im: &f32_im,
            },
        },
        true,
    )
    .unwrap();
    f32_re[0] = 0.0;
    f32_re[1] = 1.0;
    assert_eq!(f32_re, [0.0, 1.0]);
    #[allow(irrefutable_let_patterns)]
    let PreparedBackend::Cpu(state) = f32_prepared.backend.as_ref().unwrap() else {
        panic!("expected CPU prepared state");
    };
    let crate::statevector::StateVectorParts::F32 { re, .. } = state.parts() else {
        panic!("expected f32 prepared state");
    };
    assert_eq!(re, &[1.0, 0.0]);

    let mut f64_re = [1.0_f64, 0.0];
    let f64_im = [0.0_f64, 0.0];
    let f64_prepared = crate::simulator::cpu::prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &f64_re,
                im: &f64_im,
            },
        },
        true,
    )
    .unwrap();
    f64_re[0] = 0.0;
    f64_re[1] = 1.0;
    assert_eq!(f64_re, [0.0, 1.0]);
    #[allow(irrefutable_let_patterns)]
    let PreparedBackend::Cpu(state) = f64_prepared.backend.as_ref().unwrap() else {
        panic!("expected CPU prepared state");
    };
    let crate::statevector::StateVectorParts::F64 { re, .. } = state.parts() else {
        panic!("expected f64 prepared state");
    };
    assert_eq!(re, &[1.0, 0.0]);
}

#[test]
fn prepared_reduction_validation_precedes_accounting_overflow_and_is_atomic() {
    let circuit = circuit!(1);
    let mut prepared = crate::simulator::cpu::prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
    )
    .unwrap();
    prepared.accounting.estimated_readback_bytes = usize::MAX;
    prepared.accounting.actual_readback_bytes = usize::MAX;
    let before = prepared.accounting;

    assert_eq!(
        prepared.single_term_z_expectation(&[1]),
        Err(CoreError::QubitOutOfRange(1))
    );
    assert_eq!(
        prepared.multi_term_z_expectations(&[]),
        Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term"
        ))
    );
    assert_eq!(prepared.accounting, before);
    assert_eq!(
        prepared.single_term_z_expectation(&[0]),
        Err(CoreError::ResourceSizeOverflow {
            operation: "prepared reduction estimated readback bytes"
        })
    );
    assert_eq!(prepared.accounting, before);

    prepared.accounting.estimated_readback_bytes = 0;
    let before_actual_overflow = prepared.accounting;
    assert_eq!(
        prepared.single_term_z_expectation(&[0]),
        Err(CoreError::ResourceSizeOverflow {
            operation: "prepared reduction actual readback bytes"
        })
    );
    assert_eq!(prepared.accounting, before_actual_overflow);
}

#[test]
fn statevector_plans_reject_measurement_before_cpu_or_metal_execution() {
    let mut builder = CircuitBuilder::new_with_clbits(1, 1).unwrap();
    builder.measure(vec![0], vec![0]).unwrap();
    let circuit = builder.build().unwrap();
    for backend in [PlanBackendKind::CpuDirect, PlanBackendKind::MetalDirect] {
        let error = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            backend,
            &[],
        )
        .unwrap_err();
        assert_eq!(
            error,
            CoreError::UnsupportedCapability("measurement requires run_shots")
        );
    }
}

#[test]
fn metal_f32_plan_lowers_diagonal_runs_and_accounts_compact_payloads() {
    let coexistence = circuit!(1, z(0); h(0); s(0));
    let plan = ExecutionPlan::new(
        &coexistence,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalFused,
        &[],
    )
    .unwrap();
    let PlanBackend::MetalFused(operations) = plan.backend() else {
        panic!("expected Metal fused plan");
    };
    assert!(matches!(
        operations.as_slice(),
        [
            LoweredOperation::DiagonalRun(_),
            LoweredOperation::FusedSingleQubitRun(_),
            LoweredOperation::DiagonalRun(_)
        ]
    ));
    let metrics = plan.planning_metrics().unwrap();
    assert_eq!(metrics.planned_operation_count, 3);
    assert_eq!(metrics.diagonal_run_count, 2);
    assert_eq!(metrics.single_qubit_fused_run_count, 1);
    let descriptor_bytes = 2 * 7 * std::mem::size_of::<u32>();
    let phase_bytes = 2 * 4 * std::mem::size_of::<f32>();
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::DiagonalDescriptors(
            descriptor_bytes
        )));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::DiagonalPhaseReal(phase_bytes)));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::DiagonalPhaseImaginary(phase_bytes)));
    assert!(plan
        .host_allocations()
        .contains(&HostAllocationMember::DiagonalDescriptorsUpload(
            descriptor_bytes
        )));

    let contiguous = circuit!(2, z(0); cz(0, 1); s(1));
    let plan = ExecutionPlan::new(
        &contiguous,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalFused,
        &[],
    )
    .unwrap();
    let PlanBackend::MetalFused(operations) = plan.backend() else {
        panic!("expected Metal fused plan");
    };
    let [LoweredOperation::DiagonalRun(run)] = operations.as_slice() else {
        panic!("expected one contiguous diagonal run");
    };
    assert_eq!(run.gates().len(), 3);
    assert_eq!(plan.planning_metrics().unwrap().diagonal_run_count, 1);
}

#[test]
fn execution_plan_accounts_exact_construction_and_execution_peaks() {
    // One gate makes every planner/lowering Vec capacity exact: one top
    // planned Vec, one nested target Vec, one top lowered Vec, and one
    // nested lowered Vec.  This is deliberately not an inequality check.
    let circuit = circuit!(2, h(0); h(1));
    let plan = ExecutionPlan::new(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalFused,
        &[],
    )
    .unwrap();
    assert_eq!(plan.circuit().gates().len(), 2);
    let PlanBackend::MetalFused(operations) = plan.backend() else {
        panic!("expected Metal fused plan");
    };
    assert_eq!(operations.len(), 1);
    let estimate = plan.resource_estimate();
    assert_eq!(
        plan.device_allocations(),
        [
            DeviceAllocationMember::StateReal(state_len(2).unwrap() * std::mem::size_of::<f32>()),
            DeviceAllocationMember::StateImaginary(
                state_len(2).unwrap() * std::mem::size_of::<f32>()
            ),
            DeviceAllocationMember::FusedScratchReal(
                state_len(2).unwrap() * std::mem::size_of::<f32>()
            ),
            DeviceAllocationMember::FusedScratchImaginary(
                state_len(2).unwrap() * std::mem::size_of::<f32>()
            ),
        ]
    );
    let snapshot = plan.circuit().snapshot_storage_bytes().unwrap();
    let planned = plan_operations(plan.circuit(), &CpuDiagonalCapability).unwrap();
    let planned_top = planned.capacity() * std::mem::size_of::<PlannedOperation>();
    let [PlannedOperation::FusedSingleQubitRun(planned_run)] = planned.as_slice() else {
        panic!("expected one planned fused run");
    };
    let planned_nested = planned_run.target_order_capacity() * std::mem::size_of::<usize>();
    let planned_source =
        planned_run.source_gate_capacity() * std::mem::size_of::<crate::gate::Gate>();
    let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun).unwrap();
    let lowered_top = lowered.capacity() * std::mem::size_of::<LoweredOperation>();
    let [LoweredOperation::FusedSingleQubitRun(lowered_run)] = lowered.as_slice() else {
        panic!("expected one lowered fused run");
    };
    let lowered_nested =
        lowered_run.target_matrix_capacity() * std::mem::size_of::<FusedTargetMatrix>();
    let lowered_source =
        lowered_run.source_gate_capacity() * std::mem::size_of::<crate::gate::Gate>();
    let state_component = 4 * std::mem::size_of::<f32>();
    let descriptor_storage = 4 * std::mem::size_of::<DeviceAllocationMember>()
        + 2 * std::mem::size_of::<HostAllocationMember>();
    let plan_host = snapshot + lowered_top + lowered_nested + lowered_source + descriptor_storage;
    let construction = (snapshot
        + planned_top
        + planned_nested
        + planned_source
        + lowered_top
        + lowered_nested
        + lowered_source)
        .max(plan_host);
    let persistent = 2 * state_component;
    let execution_temporary = plan_host + 4 * state_component;
    let execution = persistent + execution_temporary;

    assert_eq!(estimate.persistent_bytes(), persistent);
    assert_eq!(
        plan.host_allocations(),
        [
            HostAllocationMember::CircuitSnapshot(snapshot),
            HostAllocationMember::LoweredOperations(lowered_top + lowered_nested + lowered_source),
        ]
    );
    assert_eq!(estimate.temporary_bytes(), execution_temporary);
    assert_eq!(estimate.estimated_peak_bytes(), construction.max(execution));
    assert_eq!(
        estimate.required_bytes(),
        snapshot
            .max(planned_top)
            .max(planned_nested)
            .max(planned_source)
            .max(lowered_top)
            .max(lowered_nested)
            .max(lowered_source)
            .max(descriptor_storage)
            .max(state_component)
    );
}

#[test]
fn same_target_fusion_order() {
    use super::cpu;
    use crate::statevector::StateVectorParts;
    use LoweredOperation::{SingleQubitGate, SingleQubitMatrix};

    // X swaps the two equal outputs of H; in reverse, H acts on |1>.
    let h = std::f64::consts::FRAC_1_SQRT_2;
    for (circuit, expected) in [
        (circuit!(1, h(0); x(0)), [h, h, 0.0, 0.0]),
        (circuit!(1, x(0); h(0)), [h, -h, 0.0, 0.0]),
    ] {
        for (precision, backend, tolerance) in [
            (Precision::F32, PlanBackendKind::CpuSequential, 1e-5),
            (Precision::F64, PlanBackendKind::CpuSequentialF64, 1e-12),
        ] {
            let options = RunOptions {
                precision,
                initial_state: InitialState::Zero,
            };
            let plan = ExecutionPlan::new(&circuit, options, backend, &[]).unwrap();
            let PlanBackend::CpuSequential(operations) = plan.backend() else {
                panic!("expected a planned CPU run");
            };
            // Only f32 assembles a matrix. The f64 plan preserves both gates.
            assert!(matches!(
                (precision, operations.as_slice()),
                (Precision::F32, [SingleQubitMatrix(_)])
                    | (Precision::F64, [SingleQubitGate(_), SingleQubitGate(_)])
            ));
            for state in [
                cpu::execute_plan(&plan).unwrap(),
                cpu::run_unfused_with_options(&circuit, options).unwrap(),
            ] {
                assert_eq!(state.precision(), precision);
                assert_eq!(state.len(), 2);
                let actual = match state.parts() {
                    StateVectorParts::F32 { re, im } => [re[0], re[1], im[0], im[1]].map(f64::from),
                    StateVectorParts::F64 { re, im } => [re[0], re[1], im[0], im[1]],
                };
                for (value, oracle) in actual.into_iter().zip(expected) {
                    assert!(
                        (value - oracle).abs() <= tolerance,
                        "{precision:?}: {actual:?} vs {expected:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn fusion_stops_at_cnot() {
    use super::cpu;
    use crate::statevector::StateVectorParts;
    use LoweredOperation::{GenericBarrier, SingleQubitMatrix};

    // Prepend X² to both X and H so each side actually composes matrices.
    let circuit = circuit!(2, x(0); x(0); x(0); cnot(0, 1); x(0); x(0); h(0));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let plan = ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[]).unwrap();
    let PlanBackend::CpuSequential(ops) = plan.backend() else {
        panic!("expected a planned CPU run");
    };
    assert!(matches!(
        ops.as_slice(),
        [
            SingleQubitMatrix(_),
            GenericBarrier(_),
            SingleQubitMatrix(_)
        ]
    ));

    let h = std::f32::consts::FRAC_1_SQRT_2;
    for state in [
        cpu::execute_plan(&plan).unwrap(),
        cpu::run_unfused_with_options(&circuit, options).unwrap(),
    ] {
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("expected f32 amplitudes");
        };
        assert_eq!(state.len(), 4);
        for (i, expected) in [0.0, 0.0, h, -h].into_iter().enumerate() {
            assert!(
                (re[i] - expected).abs() <= 1e-5 && im[i].abs() <= 1e-5,
                "{re:?} + i{im:?}"
            );
        }
    }
}

#[test]
fn diagonal_phases_stop_at_cnot() {
    use super::cpu;
    use crate::statevector::StateVectorParts;
    use LoweredOperation::{DiagonalRun, GenericBarrier};

    // Moving either phase across CNOT cancels both without changing Z probabilities.
    let circuit = circuit!(2, h(0); h(1); s(1); cnot(0, 1); sdag(1));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let plan = ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[]).unwrap();
    let PlanBackend::CpuSequential(ops) = plan.backend() else {
        panic!("expected a planned CPU run");
    };
    assert!(matches!(
        ops.as_slice(),
        [.., DiagonalRun(_), GenericBarrier(_), DiagonalRun(_)]
    ));

    for state in [
        cpu::execute_plan(&plan).unwrap(),
        cpu::run_unfused_with_options(&circuit, options).unwrap(),
    ] {
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("expected f32 amplitudes");
        };
        assert_eq!(state.len(), 4);
        for (i, (r, j)) in [(0.5, 0.0), (0.0, 0.5), (0.5, 0.0), (0.0, -0.5)]
            .into_iter()
            .enumerate()
        {
            assert!(
                (re[i] - r).abs() <= 1e-5 && (im[i] - j).abs() <= 1e-5,
                "{re:?} + i{im:?}"
            );
        }
    }
}

fn mixed_optimizer_circuit() -> crate::circuit::Circuit {
    circuit!(2, x(1); h(0); h(1); z(1); cz(0, 1); h(0); x(1); x(0))
}

fn assert_mixed_optimizer_amplitudes(state: &crate::statevector::StateVector, basis: usize) {
    use crate::statevector::StateVectorParts;

    // Sequential reference amplitudes in little-endian order.
    let signs = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0],
        [0.0, -1.0, 1.0, 0.0],
    ];
    let check = |i, re: f64, im: f64, sign: f64, tolerance| {
        let expected = sign * std::f64::consts::FRAC_1_SQRT_2;
        assert!(
            (re - expected).abs() <= tolerance && im.abs() <= tolerance,
            "input {basis}, output {i}: {re}+{im}i, expected {expected}"
        );
    };
    assert_eq!(state.len(), 4);
    for (i, sign) in signs[basis].into_iter().enumerate() {
        match state.parts() {
            StateVectorParts::F32 { re, im } => {
                check(i, f64::from(re[i]), f64::from(im[i]), sign, 1e-5);
            }
            StateVectorParts::F64 { re, im } => check(i, re[i], im[i], sign, 1e-12),
        }
    }
}

#[test]
fn mixed_optimizer_runs_match_independent_amplitudes() {
    use super::cpu;
    use crate::gate::Gate;
    use LoweredOperation::{DiagonalRun, SingleQubitMatrix};

    let circuit = mixed_optimizer_circuit();
    for basis in 0..4 {
        for (precision, backend) in [
            (Precision::F32, PlanBackendKind::CpuSequential),
            (Precision::F64, PlanBackendKind::CpuSequentialF64),
        ] {
            let options = RunOptions {
                precision,
                initial_state: InitialState::Basis(basis),
            };
            let plan = ExecutionPlan::new(&circuit, options, backend, &[]).unwrap();
            for state in [
                cpu::execute_plan(&plan).unwrap(),
                cpu::run_unfused_with_options(&circuit, options).unwrap(),
            ] {
                assert_eq!(state.precision(), precision);
                assert_mixed_optimizer_amplitudes(&state, basis);
            }
            if precision == Precision::F32 {
                let PlanBackend::CpuSequential(ops) = plan.backend() else {
                    panic!("expected a planned CPU run");
                };
                let [SingleQubitMatrix(a), SingleQubitMatrix(b), DiagonalRun(diag), SingleQubitMatrix(c), SingleQubitMatrix(d)] =
                    ops.as_slice()
                else {
                    panic!("expected fusion, one diagonal run, then fusion");
                };
                assert_eq!([a.target, b.target, c.target, d.target], [1, 0, 0, 1]);
                assert_eq!(
                    diag.gates(),
                    [
                        Gate::Z { target: 1 },
                        Gate::Cz {
                            control: 0,
                            target: 1
                        }
                    ]
                );
            }
        }
    }
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_mixed_optimizer_runs_match_independent_amplitudes() {
    use super::metal;

    let circuit = mixed_optimizer_circuit();
    for basis in 0..4 {
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(basis),
        };
        let optimized = metal::run_with_options_and_metrics(&circuit, options).unwrap();
        let direct = metal::run_unfused_with_options_and_metrics(&circuit, options).unwrap();
        assert_eq!(optimized.kernel_dispatch_count, 3);
        assert_eq!(direct.kernel_dispatch_count, 8);
        for state in [optimized.state, direct.state] {
            assert_eq!(state.precision(), Precision::F32);
            assert_mixed_optimizer_amplitudes(&state, basis);
        }
    }
}

#[test]
fn cpu_plan_empty_and_one_gate_keep_only_host_members() {
    let empty = circuit!(1);
    let one_gate = circuit!(1, h(0));
    for circuit in [&empty, &one_gate] {
        let plan = ExecutionPlan::new(
            circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::CpuSequential,
            &[],
        )
        .unwrap();
        assert!(plan.device_allocations().is_empty());
        assert!(matches!(
            plan.host_allocations()[0],
            HostAllocationMember::CircuitSnapshot(_)
        ));
    }
    let plan = ExecutionPlan::new(
        &one_gate,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::CpuSequential,
        &[DeviceAllocationMember::Output(24)],
    )
    .unwrap();
    assert!(plan
        .host_allocations()
        .contains(&HostAllocationMember::Output(24)));
    assert_eq!(plan.circuit().gates().len(), 1);
    assert_eq!(one_gate.gates().len(), 1);
}

#[test]
fn plan_is_a_snapshot_when_source_is_extended_after_construction() {
    let source = circuit!(1);
    let plan = ExecutionPlan::new(
        &source,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::CpuSequential,
        &[],
    )
    .unwrap();
    let extended_source = circuit!(1, h(0));
    assert!(plan.circuit().gates().is_empty());
    assert_eq!(extended_source.gates().len(), 1);
}

#[test]
fn metal_empty_one_and_two_target_plans_have_exact_scratch_members() {
    let empty = circuit!(2);
    let one_target = circuit!(2, h(0));
    let two_target = circuit!(2, h(0); h(1));
    let state_bytes = state_len(2).unwrap() * std::mem::size_of::<f32>();
    for circuit in [&empty, &one_target] {
        let plan = ExecutionPlan::new(
            circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalFused,
            &[],
        )
        .unwrap();
        assert_eq!(
            plan.device_allocations(),
            [
                DeviceAllocationMember::StateReal(state_bytes),
                DeviceAllocationMember::StateImaginary(state_bytes),
            ]
        );
    }
    let plan = ExecutionPlan::new(
        &two_target,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalFused,
        &[],
    )
    .unwrap();
    assert_eq!(
        plan.device_allocations(),
        [
            DeviceAllocationMember::StateReal(state_bytes),
            DeviceAllocationMember::StateImaginary(state_bytes),
            DeviceAllocationMember::FusedScratchReal(state_bytes),
            DeviceAllocationMember::FusedScratchImaginary(state_bytes),
        ]
    );
}

#[test]
fn metal_unitary_resource_members_track_concrete_payloads_and_lifetimes() {
    let mut re = vec![0.0f64; 64];
    let im = vec![0.0f64; 64];
    for index in 0..8 {
        re[index * 8 + index] = 1.0;
    }
    let circuit = circuit!(
        3,
        unitary_matrix_f64(&[2, 0, 1], &re, &im);
        unitary_matrix_f64(&[2, 0, 1], &re, &im)
    );
    let plan = ExecutionPlan::new(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalDirect,
        &[],
    )
    .unwrap();
    let state_bytes = state_len(3).unwrap() * std::mem::size_of::<f32>();
    let matrix_bytes = 64 * std::mem::size_of::<f32>();
    let target_bytes = 3 * std::mem::size_of::<u32>();
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryScratchReal(state_bytes)));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryScratchImaginary(
            state_bytes
        )));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryMatrixReal(matrix_bytes)));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryMatrixImaginary(
            matrix_bytes
        )));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryTargetMasksLow(target_bytes)));
    assert!(plan
        .device_allocations()
        .contains(&DeviceAllocationMember::UnitaryTargetMasksHigh(
            target_bytes
        )));
    assert!(plan
        .host_allocations()
        .contains(&HostAllocationMember::UnitaryHostConversionReal(
            matrix_bytes
        )));
    assert!(plan.host_allocations().contains(
        &HostAllocationMember::UnitaryHostConversionImaginary(matrix_bytes)
    ));
    let estimate = plan.resource_estimate();
    assert_eq!(estimate.persistent_bytes(), 2 * state_bytes);
    assert!(estimate.required_bytes() >= state_bytes);
    let descriptor_storage = std::mem::size_of_val(plan.device_allocations())
        + std::mem::size_of_val(plan.host_allocations());
    let snapshot = plan.circuit().snapshot_storage_bytes().unwrap();
    let plan_host = snapshot + 2 * matrix_bytes + descriptor_storage;
    let gate_phase =
        plan_host + 2 * state_bytes + 2 * state_bytes + 2 * matrix_bytes + 2 * target_bytes;
    assert!(estimate.temporary_bytes() >= gate_phase);
    assert!(estimate.temporary_bytes() < gate_phase + 2 * matrix_bytes + 2 * target_bytes);
    assert!(
        estimate.estimated_peak_bytes() >= estimate.persistent_bytes() + estimate.temporary_bytes()
    );
}

#[test]
fn metal_density_unitary_peak_is_independent_of_stored_precision() {
    for (arity, expected) in [(1, 152), (2, 560), (3, 2120)] {
        let dim = 1usize << arity;
        let len = dim * dim;
        let targets = &[0, 1, 2][..arity];
        let mut re = vec![0.0f32; len];
        for row in 0..dim {
            re[row * dim + row] = 1.0;
        }
        let narrow = circuit!(arity, unitary_matrix(targets, &re, &vec![0.0; len]));
        let wide: Vec<_> = re.into_iter().map(f64::from).collect();
        let wide = circuit!(arity, unitary_matrix_f64(targets, &wide, &vec![0.0; len]));
        for circuit in [narrow, wide] {
            let peak =
                super::density::estimate_metal_density_peak_bytes(&circuit, &[], false, dim, 0);
            assert_eq!(peak.unwrap(), expected);
        }
    }
}

#[test]
fn generic_unitary_peak_charges_conversion_only_during_a_wide_upload() {
    let re = std::array::from_fn::<_, 16, _>(|i| f64::from(i % 5 == 0));
    let narrow = circuit!(
        2,
        unitary_matrix(&[1, 0], &re.map(|x| x as f32), &[0.0; 16])
    );
    let wide = circuit!(2, unitary_matrix_f64(&[1, 0], &re, &[0.0; 16]));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let fast = ExecutionPlan::new(&wide, options, PlanBackendKind::MetalDirect, &[]).unwrap();
    assert_eq!(fast.device_allocations().len(), 2);
    for backend in [
        PlanBackendKind::MetalShots,
        #[cfg(feature = "cuda")]
        PlanBackendKind::CudaDirect,
    ] {
        let borrowed = ExecutionPlan::new(&narrow, options, backend, &[]).unwrap();
        let converted = ExecutionPlan::new(&wide, options, backend, &[]).unwrap();
        assert_eq!(
            borrowed.device_allocations(),
            converted.device_allocations()
        );
        assert!(converted
            .device_allocations()
            .contains(&DeviceAllocationMember::UnitaryMatrixReal(64)));
        assert!(converted
            .host_allocations()
            .contains(&HostAllocationMember::UnitaryHostConversionReal(64)));
        assert!(converted
            .host_allocations()
            .contains(&HostAllocationMember::UnitaryHostConversionImaginary(64)));
        let descriptors = 2 * size_of::<HostAllocationMember>();
        assert_eq!(
            converted.resource_estimate().temporary_bytes(),
            borrowed.resource_estimate().temporary_bytes() + descriptors + 128
        );
    }
    let cuda = |circuit| {
        super::density::estimate_cuda_density_peak_bytes(circuit, &[], false, 0, 0).unwrap()
    };
    // Four density planes, two device coefficients, one byte staging plane,
    // two device and two host mask lanes, logical masks and shifted targets.
    assert_eq!(
        cuda(&narrow),
        4 * 64 + 3 * 64 + 4 * 8 + 4 * size_of::<usize>()
    );
    assert_eq!(cuda(&wide), cuda(&narrow) + 128);
}

#[test]
fn metal_unitary_descriptor_reservation_matches_exact_members() {
    let mut re = vec![0.0f32; 64];
    let im = vec![0.0f32; 64];
    for index in 0..8 {
        re[index * 8 + index] = 1.0;
    }
    let circuit = circuit!(
        3,
        h(0);
        h(1);
        unitary_matrix(&[2, 0, 1], &re, &im)
    );
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };

    for (backend, expected_device_members, expected_capacity) in [
        (PlanBackendKind::MetalDirect, 8, 10),
        (PlanBackendKind::MetalFused, 10, 10),
    ] {
        let plan = ExecutionPlan::new(&circuit, options, backend, &[]).unwrap();
        assert_eq!(plan.device_allocations().len(), expected_device_members);
        assert_eq!(plan.device_allocations.capacity(), expected_capacity);

        let device_descriptor_storage =
            expected_capacity * std::mem::size_of::<DeviceAllocationMember>();
        let host_descriptor_storage =
            plan.host_allocations.capacity() * std::mem::size_of::<HostAllocationMember>();
        let host_payload_storage = plan
            .host_allocations()
            .iter()
            .map(|member| match member {
                HostAllocationMember::CircuitSnapshot(bytes)
                | HostAllocationMember::LoweredOperations(bytes)
                | HostAllocationMember::UnitaryHostConversionReal(bytes)
                | HostAllocationMember::UnitaryHostConversionImaginary(bytes)
                | HostAllocationMember::DiagonalDescriptorsUpload(bytes)
                | HostAllocationMember::DiagonalPhaseRealUpload(bytes)
                | HostAllocationMember::DiagonalPhaseImaginaryUpload(bytes) => *bytes,
                HostAllocationMember::Output(_)
                | HostAllocationMember::ReadbackBytes(_)
                | HostAllocationMember::ReturnedVec(_) => 0,
            })
            .sum::<usize>();
        assert!(!plan.host_allocations().iter().any(|member| matches!(
            member,
            HostAllocationMember::UnitaryHostConversionReal(_)
                | HostAllocationMember::UnitaryHostConversionImaginary(_)
        )));
        let staging =
            3 * (2 * size_of::<u32>() + size_of::<crate::statevector::LogicalIndexLanes>());
        let plan_host = host_payload_storage + device_descriptor_storage + host_descriptor_storage;
        let (device_state, scratch, output, reduction_peak) =
            super::device_lifetime_groups(plan.device_allocations()).unwrap();
        assert_eq!(output, 0);
        assert_eq!(reduction_peak, (0, 0));
        assert_eq!(
            plan.resource_estimate().temporary_bytes(),
            plan_host + device_state + scratch + staging
        );
        assert!(plan.resource_estimate().required_bytes() >= device_descriptor_storage);
    }
}

#[test]
fn constructor_rejects_incompatible_backend_precision_before_planning() {
    let circuit = circuit!(1, h(0));
    let f64_options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };
    assert!(matches!(
        ExecutionPlan::new(&circuit, f64_options, PlanBackendKind::CpuSequential, &[]),
        Err(crate::error::CoreError::UnsupportedCapability(
            "CPU sequential lowering supports only f32"
        ))
    ));
    assert!(matches!(
        ExecutionPlan::new(&circuit, f64_options, PlanBackendKind::MetalDirect, &[]),
        Err(crate::error::CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64"
        ))
    ));
    assert!(ExecutionPlan::new(&circuit, f64_options, PlanBackendKind::CpuDirect, &[]).is_ok());
}

#[test]
fn output_descriptors_allow_multiple_payloads_but_other_roles_are_unique() {
    let circuit = circuit!(1);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let plan = ExecutionPlan::new(
        &circuit,
        options,
        PlanBackendKind::CpuSequential,
        &[
            DeviceAllocationMember::Output(8),
            DeviceAllocationMember::Output(16),
        ],
    )
    .unwrap();
    assert!(plan.host_allocations().ends_with(&[
        HostAllocationMember::Output(8),
        HostAllocationMember::Output(16)
    ]));
    assert!(matches!(
        ExecutionPlan::new(
            &circuit,
            options,
            PlanBackendKind::MetalDirect,
            &[
                DeviceAllocationMember::Contribution(4),
                DeviceAllocationMember::Contribution(4),
            ],
        ),
        Err(crate::error::CoreError::InvalidInput(
            "execution plan device allocation members must be unique"
        ))
    ));
}

#[test]
fn pre_dispatch_outputs_are_included_in_gate_phase_peak() {
    let circuit = circuit!(1);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let outputs = [
        DeviceAllocationMember::Output(8),
        DeviceAllocationMember::Output(16),
    ];
    let plan = ExecutionPlan::new_with_readback_and_pre_dispatch_outputs(
        &circuit,
        options,
        PlanBackendKind::MetalFused,
        &outputs,
        PlanReadback::NoReadback,
    )
    .unwrap();
    let snapshot = plan.circuit().snapshot_storage_bytes().unwrap();
    let plan_host = snapshot
        + plan.device_allocations.capacity() * std::mem::size_of::<DeviceAllocationMember>()
        + plan.host_allocations.capacity() * std::mem::size_of::<HostAllocationMember>();
    let (device_state, scratch, output, reduction_peak) =
        super::device_lifetime_groups(plan.device_allocations()).unwrap();
    let expected_gate = plan_host + device_state + scratch + output;
    let expected_reduction = device_state + output + reduction_peak.0;
    assert_eq!(
        plan.resource_estimate().temporary_bytes(),
        expected_gate.max(expected_reduction)
    );

    let ordinary = ExecutionPlan::new_with_readback(
        &circuit,
        options,
        PlanBackendKind::MetalFused,
        &outputs,
        PlanReadback::NoReadback,
    )
    .unwrap();
    assert_eq!(
        plan.resource_estimate().temporary_bytes(),
        ordinary.resource_estimate().temporary_bytes() + output
    );
}

#[test]
fn cpu_reduction_output_overlaps_live_plan_and_required_is_individual_maximum() {
    let circuit = circuit!(1);
    let snapshot = circuit.snapshot_storage_bytes().unwrap();
    let outputs = [
        DeviceAllocationMember::Output(8),
        DeviceAllocationMember::Output(128),
    ];
    let plan = ExecutionPlan::new_with_readback(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::CpuSequential,
        &outputs,
        PlanReadback::NoReadback,
    )
    .unwrap();
    let device_descriptors = 6 * std::mem::size_of::<DeviceAllocationMember>();
    let host_descriptors = 4 * std::mem::size_of::<HostAllocationMember>();
    let plan_host = snapshot + device_descriptors + host_descriptors;
    let state_component = state_len(1).unwrap() * std::mem::size_of::<f32>();
    let estimate = plan.resource_estimate();
    assert_eq!(estimate.temporary_bytes(), plan_host + 8 + 128);
    assert_eq!(
        estimate.required_bytes(),
        snapshot
            .max(device_descriptors)
            .max(host_descriptors)
            .max(128)
            .max(state_component)
    );
}

fn cpu_working_bytes(plan: &ExecutionPlan<'_>) -> usize {
    let descriptors = plan.device_allocations.capacity() * size_of::<DeviceAllocationMember>()
        + plan.host_allocations.capacity() * size_of::<HostAllocationMember>();
    let host_plan = plan
        .host_allocations()
        .iter()
        .map(|member| match *member {
            HostAllocationMember::CircuitSnapshot(bytes)
            | HostAllocationMember::LoweredOperations(bytes) => bytes,
            HostAllocationMember::Output(_) => 0,
            _ => panic!("unexpected host allocation {member:?}"),
        })
        .sum::<usize>();
    plan.resource_estimate().temporary_bytes() - descriptors - host_plan
}

#[test]
fn cpu_gate_buffers_match_residency_and_largest_launch() {
    let mut matrix = [0.0; 64];
    for row in 0..8 {
        matrix[row * 9] = 1.0;
    }
    let permutation = [
        0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let empty = circuit!(3);
    let small = circuit!(3, unitary_matrix_f64(&[0, 1], &permutation, &[0.0; 16]));
    let diagonal = circuit!(3, z(0); s(1); h(2); z(1));
    let wide = circuit!(3, z(0); s(1); unitary_matrix_f64(&[2, 0, 1], &matrix, &[0.0; 64]);
        unitary_matrix_f64(&[2, 0, 1], &matrix, &[0.0; 64]));
    for (precision, fused) in [
        (Precision::F32, PlanBackendKind::CpuSequential),
        (Precision::F64, PlanBackendKind::CpuSequentialF64),
    ] {
        let options = RunOptions {
            precision,
            initial_state: InitialState::Zero,
        };
        let working = |circuit: &crate::circuit::Circuit, backend| {
            cpu_working_bytes(&ExecutionPlan::new(circuit, options, backend, &[]).unwrap())
        };
        let scalar = precision.scalar_bytes();
        let pair = 2 * 8 * scalar;
        let largest_run = 2 * 2 * (7 * size_of::<u32>() + 8 * scalar);
        assert_eq!(working(&diagonal, fused), pair + largest_run);
        assert_eq!(working(&diagonal, PlanBackendKind::CpuDirect), pair);
        for backend in [fused, PlanBackendKind::CpuDirect] {
            assert_eq!(working(&empty, backend), 0);
            assert_eq!(working(&small, backend), pair);
            assert_eq!(
                working(&wide, backend),
                2 * pair + 3 * 64 * scalar + 4 * 3 * size_of::<u32>()
            );
        }
    }
}

#[test]
fn cpu_pauli_reuses_gate_storage_and_reserves_each_output_once() {
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };
    let plan = |circuit: &crate::circuit::Circuit, terms, scalar| {
        ExecutionPlan::new_cpu_pauli(
            circuit,
            options,
            PlanBackendKind::CpuSequentialF64,
            terms,
            scalar,
        )
        .unwrap()
    };
    let empty = circuit!(3);
    let pair = 2 * 8 * size_of::<f64>();
    assert_eq!(cpu_working_bytes(&plan(&empty, 1, true)), pair + 8 + 20);
    let diagonal = circuit!(3, z(0); s(1));
    let gate = 2 * 2 * (7 * 4 + 8 * 8);
    for terms in [1, 128] {
        let output = terms * 8;
        let masks = terms * 20;
        let reduction = output + 2 * masks;
        let batch = plan(&diagonal, terms, false);
        assert_eq!(
            cpu_working_bytes(&batch),
            pair + output + gate.max(reduction)
        );
        assert!(batch.resource_estimate().required_bytes() >= masks);
    }
}

#[test]
fn cpu_preflight_rejects_overflow_before_allocating_state_or_reduction_buffers() {
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let backend = PlanBackendKind::CpuDirect;
    let circuit = circuit!(1);
    for terms in [usize::MAX, usize::MAX / 16, usize::MAX / 32] {
        assert!(matches!(
            ExecutionPlan::new_cpu_pauli(&circuit, options, backend, terms, false),
            Err(CoreError::ResourceSizeOverflow { .. })
        ));
    }
    // One complex state fits, but materializing a second one would overflow.
    let width = usize::BITS as usize - 4;
    ExecutionPlan::new(&circuit!(width), options, backend, &[]).unwrap();
    assert!(matches!(
        ExecutionPlan::new(&circuit!(width, h(0)), options, backend, &[]),
        Err(CoreError::ResourceSizeOverflow { .. })
    ));
}

#[test]
fn metal_state_readback_overlaps_both_device_handles_after_plan_drop() {
    let circuit = circuit!(1);
    let snapshot = circuit.snapshot_storage_bytes().unwrap();
    let plan = ExecutionPlan::new_with_readback(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalDirect,
        &[],
        PlanReadback::StateVector,
    )
    .unwrap();
    let state_component = state_len(1).unwrap() * std::mem::size_of::<f32>();
    let device_state = 2 * state_component;
    let plan_host = snapshot
        + 4 * std::mem::size_of::<DeviceAllocationMember>()
        + 2 * std::mem::size_of::<HostAllocationMember>();
    let estimate = plan.resource_estimate();
    // Gate has the plan plus device state; readback has the two live
    // device handles plus both host re/im buffers after the plan dropped.
    assert_eq!(
        estimate.temporary_bytes(),
        (plan_host + device_state).max(2 * device_state)
    );
    assert_eq!(estimate.persistent_bytes(), device_state);
}

#[test]
fn metal_single_z_readback_is_raw_f32_without_a_returned_vec() {
    let circuit = circuit!(10);
    let len = state_len(circuit.n_qubits()).unwrap();
    let scalar_bytes = std::mem::size_of::<f32>();
    let readback = PlanReadback::buffer(1, scalar_bytes, 0, std::mem::size_of::<f64>()).unwrap();
    assert_eq!(
        readback,
        PlanReadback::Buffer {
            raw_bytes: scalar_bytes,
            final_vec_bytes: 0,
        }
    );
    assert_ne!(readback, PlanReadback::NoReadback);

    let plan = ExecutionPlan::new_with_readback(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::MetalDirect,
        &[DeviceAllocationMember::Output(scalar_bytes)],
        readback,
    )
    .unwrap();
    assert!(plan.host_allocations().ends_with(&[
        HostAllocationMember::ReadbackBytes(scalar_bytes),
        HostAllocationMember::ReturnedVec(0),
    ]));

    let (device_state, _, device_output, _) =
        super::device_lifetime_groups(plan.device_allocations()).unwrap();
    let (host_readback, largest_readback) =
        super::readback_host_lifetime(circuit.n_qubits(), Precision::F32, readback).unwrap();
    assert_eq!(host_readback, scalar_bytes);
    assert_eq!(largest_readback, scalar_bytes);
    assert_eq!(
        device_state + device_output + host_readback,
        2 * len * scalar_bytes + scalar_bytes + scalar_bytes,
    );

    // Mutation evidence: omitting the raw `Bytes` allocation removes
    // exactly one f32 scalar from the readback lifetime group.
    let omitted_raw = PlanReadback::buffer(0, scalar_bytes, 0, std::mem::size_of::<f64>()).unwrap();
    let (omitted_host, _) =
        super::readback_host_lifetime(circuit.n_qubits(), Precision::F32, omitted_raw).unwrap();
    assert_eq!(host_readback - omitted_host, scalar_bytes);
}

#[test]
fn metal_vector_readback_accounts_raw_bytes_and_returned_vec_for_each_layout() {
    let circuit = circuit!(10);
    let len = state_len(circuit.n_qubits()).unwrap();
    for (name, raw_element_bytes, final_element_bytes) in [
        (
            "probabilities",
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
        ),
        (
            "sample counts",
            std::mem::size_of::<u32>(),
            std::mem::size_of::<u32>(),
        ),
        (
            "ideal counts",
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f32>(),
        ),
        (
            "multi-term expectations",
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f64>(),
        ),
        (
            "general Pauli expectations",
            std::mem::size_of::<f32>(),
            std::mem::size_of::<f64>(),
        ),
    ] {
        let raw_bytes = len * raw_element_bytes;
        let final_vec_bytes = len * final_element_bytes;
        let plan = ExecutionPlan::new_with_readback(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalDirect,
            &[DeviceAllocationMember::Output(raw_bytes)],
            PlanReadback::buffer(len, raw_element_bytes, len, final_element_bytes).unwrap(),
        )
        .unwrap();
        let device_state = 2 * len * std::mem::size_of::<f32>();
        let expected_readback_peak = device_state + raw_bytes + raw_bytes + final_vec_bytes;
        assert_eq!(
            plan.resource_estimate().temporary_bytes(),
            expected_readback_peak,
            "{name}",
        );
        assert_eq!(
            plan.resource_estimate().required_bytes(),
            final_vec_bytes
                .max(raw_bytes)
                .max(len * std::mem::size_of::<f32>()),
            "{name}",
        );
        assert!(plan
            .host_allocations()
            .contains(&HostAllocationMember::ReadbackBytes(raw_bytes)));
        assert!(plan
            .host_allocations()
            .contains(&HostAllocationMember::ReturnedVec(final_vec_bytes)));

        // Mutation evidence: omitting either simultaneous host allocation
        // underestimates the runtime-derived readback peak.
        for readback in [
            PlanReadback::Buffer {
                raw_bytes: 0,
                final_vec_bytes,
            },
            PlanReadback::Buffer {
                raw_bytes,
                final_vec_bytes: 0,
            },
        ] {
            let mutated = ExecutionPlan::new_with_readback(
                &circuit,
                RunOptions {
                    precision: Precision::F32,
                    initial_state: InitialState::Zero,
                },
                PlanBackendKind::MetalDirect,
                &[DeviceAllocationMember::Output(raw_bytes)],
                readback,
            )
            .unwrap();
            assert!(
                mutated.resource_estimate().temporary_bytes()
                    < plan.resource_estimate().temporary_bytes(),
                "{name}",
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_probability_readback_accounts_one_output_and_probability_payload() {
    let circuit = circuit!(3);
    let len = state_len(circuit.n_qubits()).unwrap();
    let probability_bytes = len * std::mem::size_of::<f32>();
    let readback = PlanReadback::buffer(
        len,
        std::mem::size_of::<f32>(),
        len,
        std::mem::size_of::<f32>(),
    )
    .unwrap();
    let plan = ExecutionPlan::new_with_readback_and_fusion(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        PlanBackendKind::CudaDirect,
        &[DeviceAllocationMember::Output(probability_bytes)],
        readback,
        true,
    )
    .unwrap();

    assert_eq!(
        plan.device_allocations()
            .iter()
            .filter(|member| matches!(member, DeviceAllocationMember::Output(_)))
            .copied()
            .collect::<Vec<_>>(),
        [DeviceAllocationMember::Output(probability_bytes)]
    );
    assert!(plan
        .host_allocations()
        .contains(&HostAllocationMember::ReadbackBytes(probability_bytes)));
    assert!(plan
        .host_allocations()
        .contains(&HostAllocationMember::ReturnedVec(probability_bytes)));

    let (device_state, scratch, output, _) =
        super::device_lifetime_groups(plan.device_allocations()).unwrap();
    let (host_readback, _) =
        super::readback_host_lifetime(circuit.n_qubits(), Precision::F32, readback).unwrap();
    assert_eq!(device_state, 2 * probability_bytes);
    assert_eq!(scratch, 0);
    assert_eq!(output, probability_bytes);
    assert_eq!(host_readback, 2 * probability_bytes);
    assert!(plan.resource_estimate().temporary_bytes() >= device_state + output + host_readback);
}

#[test]
fn readback_layout_overflow_is_checked_before_execution() {
    assert_eq!(
        PlanReadback::buffer(usize::MAX, 2, 0, 1),
        Err(crate::error::CoreError::ResourceSizeOverflow {
            operation: "raw readback element count * element bytes",
        })
    );
    assert_eq!(
        PlanReadback::buffer(0, 1, usize::MAX, 2),
        Err(crate::error::CoreError::ResourceSizeOverflow {
            operation: "returned Vec element count * element bytes",
        })
    );
}
