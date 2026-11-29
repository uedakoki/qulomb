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
    let mut re = vec![0.0f32; 64];
    let im = vec![0.0f32; 64];
    for index in 0..8 {
        re[index * 8 + index] = 1.0;
    }
    let circuit = circuit!(
        3,
        unitary_matrix(&[2, 0, 1], &re, &im);
        unitary_matrix(&[2, 0, 1], &re, &im)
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
        let plan_host = host_payload_storage + device_descriptor_storage + host_descriptor_storage;
        let (device_state, scratch, output, reduction_peak) =
            super::device_lifetime_groups(plan.device_allocations()).unwrap();
        assert_eq!(output, 0);
        assert_eq!(reduction_peak, (0, 0));
        assert_eq!(
            plan.resource_estimate().temporary_bytes(),
            plan_host + device_state + scratch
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
