use super::super::fusion::LoweredOperation;
use super::{
    device::{metal_client, sync_client},
    dispatch::{
        build_diagonal_payload, launch_cost_bounded_single_qubit_run, launch_diagonal_run,
        launch_gate, launch_single_qubit, UnitaryScratch,
    },
    metrics::MetalRunResult,
    readback::checked_readback,
    resource::{
        create_buffer, create_empty_buffer, logical_usize_lanes, preflight_execution_buffers,
        preflight_then_work, read_buffer, required_address_type, resource_limits,
        validate_address_type,
    },
    runtime::{
        enter_lifecycle_allocation, launch_kernel, map_lifecycle_work_result, MetalExecutionPhase,
        MetalExecutionPhaseRecord,
    },
};
use crate::{
    circuit::Circuit,
    error::CoreError,
    simulator::{
        runtime::rotation::{self, rotation_run, RotationRun},
        DeviceAllocationMember, ExecutionPlan, InitialState, PlanBackend, PlanBackendKind,
        PlanReadback, RunOptions,
    },
    statevector::{state_len, Precision, StateVector, StateVectorParts, StateVectorPartsMut},
};
use cubecl::prelude::*;
use std::time::Instant;

#[cfg(test)]
const BLOCK_SIZE: usize = 256;

pub(super) struct DeviceExecution {
    pub(super) state: StateVector,
    pub(super) client: Client,
    pub(super) re_handle: cubecl::server::Handle,
    pub(super) im_handle: cubecl::server::Handle,
    pub(super) len: usize,
    pub(super) kernel_dispatch_count: usize,
}
/// Execute `circuit` with the Metal backend.
///
/// # Errors
///
/// Returns an error when the backend cannot complete execution.
pub fn run(circuit: &Circuit) -> Result<StateVector, CoreError> {
    Ok(run_with_metrics(circuit)?.state)
}

/// Execute `circuit` with the Metal backend and explicit run options.
///
/// # Errors
///
/// Returns an error when the requested initial state is not supported by Metal
/// or the backend cannot complete execution.
pub fn run_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<StateVector, CoreError> {
    Ok(run_with_options_and_metrics(circuit, options)?.state)
}

/// Execute `circuit` with the Metal backend and fusion disabled.
///
/// This internal verification boundary compares the default optimized path
/// with the original gate-by-gate path.
///
/// # Errors
///
/// Returns an error when the requested initial state is not supported by Metal
/// or the backend cannot complete execution.
pub fn run_unfused_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<StateVector, CoreError> {
    Ok(run_unfused_with_options_and_metrics(circuit, options)?.state)
}

/// Execute `circuit` with the Metal backend and expose readback timing.
///
/// # Errors
///
/// Returns an error when the backend cannot complete execution.
pub fn run_with_metrics(circuit: &Circuit) -> Result<MetalRunResult, CoreError> {
    run_with_options_and_metrics(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
}

/// Execute `circuit` with explicit run options and expose readback timing.
///
/// # Errors
///
/// Returns an error when the requested initial state is not supported by Metal
/// or the backend cannot complete execution.
pub fn run_with_options_and_metrics(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<MetalRunResult, CoreError> {
    run_with_options_and_metrics_inner(circuit, options, true)
}

/// Execute `circuit` with explicit run options, fusion disabled, and readback timing.
///
/// # Errors
///
/// Returns an error when the requested initial state is not supported by Metal
/// or the backend cannot complete execution.
pub fn run_unfused_with_options_and_metrics(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<MetalRunResult, CoreError> {
    run_with_options_and_metrics_inner(circuit, options, false)
}

/// Execute `circuit` on Metal without reading any host-visible result.
///
/// # Errors
///
/// Returns an error when the requested initial state is not supported by Metal
/// or the backend cannot complete execution.
pub fn run_no_readback_with_options(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<(), CoreError> {
    let execution =
        execute_to_device_with_fusion(circuit, options, gate_fusion, PlanReadback::NoReadback)?;
    sync_client(
        &execution.client,
        &[&execution.re_handle, &execution.im_handle],
    )?;
    Ok(())
}

fn run_with_options_and_metrics_inner(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<MetalRunResult, CoreError> {
    let execution =
        execute_to_device_with_fusion(circuit, options, gate_fusion, PlanReadback::StateVector)?;

    sync_client(
        &execution.client,
        &[&execution.re_handle, &execution.im_handle],
    )?;
    let transfer_started = Instant::now();
    let re = read_buffer(&execution.client, execution.re_handle)?;
    let im = read_buffer(&execution.client, execution.im_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let re = checked_readback::<f32>(&re, execution.len, "statevector real")?;
    let im = checked_readback::<f32>(&im, execution.len, "statevector imaginary")?;
    let mut state = execution.state;
    let StateVectorPartsMut::F32 {
        re: state_re,
        im: state_im,
    } = state.parts_mut()
    else {
        return Err(CoreError::BackendExecutionFailed(
            "metal readback requires an f32 statevector".to_owned(),
        ));
    };
    state_re.copy_from_slice(re);
    state_im.copy_from_slice(im);
    Ok(MetalRunResult {
        state,
        host_device_transfer_seconds,
        kernel_dispatch_count: execution.kernel_dispatch_count,
    })
}

pub(super) fn execute_to_device_with_fusion(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
    readback: PlanReadback,
) -> Result<DeviceExecution, CoreError> {
    execute_to_device_with_fusion_and_extra(circuit, options, gate_fusion, &[], readback)
}

pub(super) fn execute_to_device_with_fusion_and_extra(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
    extra_allocations: &[DeviceAllocationMember],
    readback: PlanReadback,
) -> Result<DeviceExecution, CoreError> {
    let plan = ExecutionPlan::new_with_readback(
        circuit,
        options,
        if gate_fusion {
            PlanBackendKind::MetalFused
        } else {
            PlanBackendKind::MetalDirect
        },
        extra_allocations,
        readback,
    )?;
    execute_plan_to_device(&plan)
}

pub(super) fn execute_plan_to_device(
    plan: &ExecutionPlan<'_>,
) -> Result<DeviceExecution, CoreError> {
    execute_plan_to_device_with_lifecycle(plan, None)
}

fn execute_plan_to_device_with_lifecycle(
    plan: &ExecutionPlan<'_>,
    lifecycle: Option<&mut MetalExecutionPhaseRecord>,
) -> Result<DeviceExecution, CoreError> {
    let (execution, ()) =
        execute_plan_to_device_with_lifecycle_and_allocation(plan, lifecycle, |_| Ok(()))?;
    Ok(execution)
}

fn launch_rotation_run(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    run: &RotationRun,
) -> Result<(), CoreError> {
    launch_kernel("metal Pauli rotation run launch failed", || {
        rotation::launch_rotation_run(client, re_handle, im_handle, len, run)
    })?
    .map_err(CoreError::BackendExecutionFailed)
}

pub(super) fn execute_plan_to_device_with_lifecycle_and_allocation<T, F>(
    plan: &ExecutionPlan<'_>,
    lifecycle: Option<&mut MetalExecutionPhaseRecord>,
    allocate: F,
) -> Result<(DeviceExecution, T), CoreError>
where
    F: FnOnce(&Client) -> Result<T, CoreError>,
{
    let circuit = plan.circuit();
    let options = plan.options();
    let len = state_len(circuit.n_qubits())?;
    // CubeCL exposes max_page_size/alignment only through an initialized
    // Client. Client initialization therefore precedes resource-limit
    // lookup, but every buffer creation and kernel dispatch remains behind
    // the checked preflight seam below.
    let client = metal_client()?;
    let state_address_type = required_address_type(len, &[logical_usize_lanes(len - 1)]);
    validate_address_type(&client, state_address_type)?;
    let limits = resource_limits(&client)?;
    preflight_execution_buffers(plan, len, limits)?;
    let mut lifecycle = lifecycle;
    enter_lifecycle_allocation(&mut lifecycle);
    let work_result = preflight_then_work(limits, &[], || {
        let state = plan.initial_state().materialize(len, options.precision)?;
        let StateVectorParts::F32 {
            re: state_re,
            im: state_im,
        } = state.parts()
        else {
            return Err(CoreError::BackendExecutionFailed(
                "metal execution requires an f32 statevector".to_owned(),
            ));
        };
        let mut re_handle = create_buffer(&client, f32::as_bytes(state_re))?;
        let mut im_handle = create_buffer(&client, f32::as_bytes(state_im))?;
        let mut fused_scratch = if let (Some(re_bytes), Some(im_bytes)) = (
            plan.device_allocations()
                .iter()
                .find_map(|member| match member {
                    DeviceAllocationMember::FusedScratchReal(bytes) => Some(*bytes),
                    _ => None,
                }),
            plan.device_allocations()
                .iter()
                .find_map(|member| match member {
                    DeviceAllocationMember::FusedScratchImaginary(bytes) => Some(*bytes),
                    _ => None,
                }),
        ) {
            Some((
                create_empty_buffer(&client, re_bytes)?,
                create_empty_buffer(&client, im_bytes)?,
            ))
        } else {
            None
        };
        let mut unitary_scratch = if let (Some(re_bytes), Some(im_bytes)) = (
            plan.device_allocations()
                .iter()
                .find_map(|member| match member {
                    DeviceAllocationMember::UnitaryScratchReal(bytes) => Some(*bytes),
                    _ => None,
                }),
            plan.device_allocations()
                .iter()
                .find_map(|member| match member {
                    DeviceAllocationMember::UnitaryScratchImaginary(bytes) => Some(*bytes),
                    _ => None,
                }),
        ) {
            Some(UnitaryScratch {
                re: create_empty_buffer(&client, re_bytes)?,
                im: create_empty_buffer(&client, im_bytes)?,
            })
        } else {
            None
        };
        let diagonal_payload = match plan.backend() {
            PlanBackend::MetalFused(operations) => build_diagonal_payload(&client, operations)?,
            _ => None,
        };
        let allocation = allocate(&client)?;
        let mut kernel_dispatch_count = 0;
        let mut diagonal_gate_offset = 0usize;

        if let Some(record) = lifecycle.as_deref_mut() {
            record.enter(MetalExecutionPhase::Dispatch);
        }
        if let PlanBackend::MetalFused(operations) = plan.backend() {
            let mut remaining = operations.as_slice();
            while let Some((operation, tail)) = remaining.split_first() {
                if let Some(run) = rotation_run(remaining, len) {
                    launch_rotation_run(&client, &re_handle, &im_handle, len, &run)?;
                    kernel_dispatch_count += 1;
                    remaining = &remaining[run.count..];
                    continue;
                }
                remaining = tail;
                match operation {
                    LoweredOperation::FusedSingleQubitRun(run) => {
                        let dispatches = launch_cost_bounded_single_qubit_run(
                            &client,
                            &mut re_handle,
                            &mut im_handle,
                            len,
                            run,
                            &mut fused_scratch,
                        )?;
                        kernel_dispatch_count += dispatches;
                    }
                    LoweredOperation::GenericBarrier(barrier) => {
                        launch_gate(
                            &client,
                            &mut re_handle,
                            &mut im_handle,
                            len,
                            barrier.gate(),
                            &mut unitary_scratch,
                        )?;
                        kernel_dispatch_count += 1;
                    }
                    LoweredOperation::SingleQubitMatrix(target_matrix) => {
                        launch_single_qubit(
                            &client,
                            &re_handle,
                            &im_handle,
                            len,
                            target_matrix.target,
                            target_matrix.matrix,
                        )?;
                        kernel_dispatch_count += 1;
                    }
                    LoweredOperation::DiagonalRun(run) => {
                        let Some(payload) = diagonal_payload.as_ref() else {
                            return Err(CoreError::BackendExecutionFailed(
                                "metal diagonal payload was not preallocated".to_owned(),
                            ));
                        };
                        launch_diagonal_run(
                            &client,
                            &re_handle,
                            &im_handle,
                            len,
                            payload,
                            diagonal_gate_offset,
                            run.gates().len(),
                        )?;
                        diagonal_gate_offset = diagonal_gate_offset
                            .checked_add(run.gates().len())
                            .ok_or(CoreError::ResourceSizeOverflow {
                                operation: "Metal diagonal run offset",
                            })?;
                        kernel_dispatch_count += 1;
                    }
                    LoweredOperation::SingleQubitGate(_) => {
                        unreachable!("Metal does not use f64 sequential gate lowering")
                    }
                }
            }
            debug_assert_eq!(
                diagonal_gate_offset,
                diagonal_payload
                    .as_ref()
                    .map_or(0, |payload| payload.gate_count)
            );
        } else if matches!(plan.backend(), PlanBackend::MetalDirect) {
            for gate in circuit.gates() {
                launch_gate(
                    &client,
                    &mut re_handle,
                    &mut im_handle,
                    len,
                    gate,
                    &mut unitary_scratch,
                )?;
                kernel_dispatch_count += 1;
            }
        } else {
            return Err(CoreError::BackendExecutionFailed(
                "Metal received an incompatible execution plan".to_owned(),
            ));
        }
        Ok((
            state,
            re_handle,
            im_handle,
            kernel_dispatch_count,
            allocation,
        ))
    });
    let (state, re_handle, im_handle, kernel_dispatch_count, allocation) =
        map_lifecycle_work_result(work_result, lifecycle.as_deref())?;
    Ok((
        DeviceExecution {
            state,
            client,
            re_handle,
            im_handle,
            len,
            kernel_dispatch_count,
        },
        allocation,
    ))
}

#[cfg(test)]
#[allow(
    clippy::expect_used,
    clippy::items_after_test_module,
    clippy::unwrap_used
)]
mod tests {
    use super::super::{
        dispatch::{
            cost_bounded_fused_dispatch_count, encode_diagonal_gate, MAX_FUSED_TARGETS_PER_DISPATCH,
        },
        reduction::{
            checked_prepared_pairwise_dispatch_count, reduction_device_allocations,
            reduction_max_allocation_bytes, MetalReductionStrategy,
        },
        resource::checked_allocation_bytes,
        sampling::run_shots_with_metrics,
    };
    use super::*;
    use crate::{
        circuit::CircuitBuilder,
        simulator::{device_lifetime_groups, Pauli, RunOptions},
        statevector::try_reserve_vec,
    };

    fn encoded_diagonal_factor(
        index: usize,
        gate_count: usize,
        descriptors: &[u32],
        phase_re: &[f32],
        phase_im: &[f32],
    ) -> (f32, f32) {
        let mut accumulated = (1.0f32, 0.0f32);
        for gate in 0..gate_count {
            let base = gate * 7;
            let selector0 =
                u64::from(descriptors[base + 1]) | (u64::from(descriptors[base + 2]) << 32);
            let selector1 =
                u64::from(descriptors[base + 3]) | (u64::from(descriptors[base + 4]) << 32);
            let condition =
                u64::from(descriptors[base + 5]) | (u64::from(descriptors[base + 6]) << 32);
            let logical = index as u64;
            if logical & condition != condition {
                continue;
            }
            let local = if descriptors[base] == 1 {
                ((logical & selector0).count_ones() & 1) as usize
            } else {
                usize::from(logical & selector0 != 0) + 2 * usize::from(logical & selector1 != 0)
            };
            let phase = gate * 4 + local;
            accumulated = (
                accumulated.0 * phase_re[phase] - accumulated.1 * phase_im[phase],
                accumulated.0 * phase_im[phase] + accumulated.1 * phase_re[phase],
            );
        }
        accumulated
    }

    #[test]
    fn compact_diagonal_encoding_matches_cpu_for_full_metal_inventory() {
        let controlled = crate::gate::SingleQubitMatrixF64 {
            re: [1.0, 0.0, 0.0, -1.0],
            im: [0.0; 4],
        };
        let one_re = [0.0, 0.0, 0.0, 0.0];
        let one_im = [1.0, 0.0, 0.0, -1.0];
        let mut two_re = [0.0f32; 16];
        let mut two_im = [0.0f32; 16];
        two_re[0] = 1.0;
        two_im[5] = 1.0;
        two_re[10] = -1.0;
        two_im[15] = -1.0;
        let mut builder = CircuitBuilder::new(3).unwrap();
        builder.z(0).unwrap();
        builder.s(1).unwrap();
        builder.sdag(2).unwrap();
        builder.t(0).unwrap();
        builder.tdag(1).unwrap();
        builder.rz(2, 0.37).unwrap();
        builder.u1(0, -0.23).unwrap();
        builder.global_phase(0.19).unwrap();
        builder.cz(2, 0).unwrap();
        builder.pauli(vec![0, 2], vec![Pauli::Z, Pauli::Z]).unwrap();
        builder
            .pauli_rotation(vec![2, 1], vec![Pauli::Z, Pauli::Z], 0.41)
            .unwrap();
        builder.multi_controlled(vec![0, 1], 2, controlled).unwrap();
        builder.unitary_matrix(&[1], &one_re, &one_im).unwrap();
        builder.unitary_matrix(&[2, 0], &two_re, &two_im).unwrap();
        let circuit = builder.build().unwrap();

        let mut descriptors = try_reserve_vec::<u32>(circuit.gates().len() * 7).unwrap();
        let mut phase_re = try_reserve_vec::<f32>(circuit.gates().len() * 4).unwrap();
        let mut phase_im = try_reserve_vec::<f32>(circuit.gates().len() * 4).unwrap();
        for gate in circuit.gates() {
            encode_diagonal_gate(gate, &mut descriptors, &mut phase_re, &mut phase_im).unwrap();
        }
        assert_eq!(descriptors.len(), circuit.gates().len() * 7);
        assert_eq!(phase_re.len(), circuit.gates().len() * 4);
        assert_eq!(phase_im.len(), circuit.gates().len() * 4);

        let norm = 1.0f32 / (8.0f32).sqrt();
        let initial_re = [norm; 8];
        let initial_im = [0.0f32; 8];
        let state = crate::simulator::cpu::run_with_options(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::F32StateVector {
                    re: &initial_re,
                    im: &initial_im,
                },
            },
        )
        .unwrap();
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("expected f32 CPU state");
        };
        for index in 0..8 {
            let phase = encoded_diagonal_factor(
                index,
                circuit.gates().len(),
                &descriptors,
                &phase_re,
                &phase_im,
            );
            assert!((re[index] - norm * phase.0).abs() <= 1e-6);
            assert!((im[index] - norm * phase.1).abs() <= 1e-6);
        }
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal runtime"]
    fn shot_execution_reports_only_two_compact_final_readbacks() {
        let mut builder = CircuitBuilder::new_with_clbits(1, 1).unwrap();
        builder.x(0).unwrap();
        builder.measure(vec![0], vec![0]).unwrap();
        let circuit = builder.build().unwrap();
        let result = run_shots_with_metrics(&circuit, 3, Precision::F32, Some(7)).unwrap();
        assert_eq!(result.counts, vec![(vec![1], 3)]);
        assert_eq!(result.trajectory_readbacks, 0);
        assert_eq!(result.final_readbacks, 2);
        assert_eq!(result.host_device_transfer_bytes, 16 + 4 * 4);
    }

    #[test]
    fn descriptor_lifetime_sum_overflow_is_stable() {
        assert_eq!(
            device_lifetime_groups(&[
                DeviceAllocationMember::StateReal(usize::MAX),
                DeviceAllocationMember::StateImaginary(1),
            ]),
            Err(CoreError::ResourceSizeOverflow {
                operation: "device state lifetime sum"
            })
        );
    }

    #[test]
    fn reduction_peak_accounts_contribution_and_partial_lifetimes_exactly() {
        let len = BLOCK_SIZE * BLOCK_SIZE + 1;
        let scalar = std::mem::size_of::<f32>();
        let first_partial = BLOCK_SIZE + 1;
        let next_partial = 2;

        assert_eq!(
            reduction_max_allocation_bytes(len, MetalReductionStrategy::Block).unwrap(),
            (len + first_partial).max(first_partial + next_partial) * scalar,
        );
        assert_eq!(
            reduction_max_allocation_bytes(len, MetalReductionStrategy::FusedBlock).unwrap(),
            (first_partial + next_partial) * scalar,
        );
    }

    #[test]
    fn block_descriptor_keeps_concrete_members_and_exact_phase_peak() {
        let len = BLOCK_SIZE * BLOCK_SIZE + 1;
        let scalar = std::mem::size_of::<f32>();
        let members = reduction_device_allocations(len, MetalReductionStrategy::Block).unwrap();
        assert_eq!(
            members,
            [
                DeviceAllocationMember::Contribution(len * scalar),
                DeviceAllocationMember::PartialCurrent((BLOCK_SIZE + 1) * scalar),
                DeviceAllocationMember::PartialNext(2 * scalar),
            ]
        );
        let (_, _, _, peak) = device_lifetime_groups(&members).unwrap();
        assert_eq!(peak, ((len + BLOCK_SIZE + 1) * scalar, len * scalar));
    }

    #[test]
    fn reduction_accounting_overflows_before_client_or_device_work() {
        assert_eq!(
            checked_allocation_bytes(usize::MAX, 2, "test multiplication"),
            Err(CoreError::ResourceSizeOverflow {
                operation: "test multiplication",
            })
        );
        let len = (usize::MAX / std::mem::size_of::<f32>()).saturating_sub(1);
        assert_eq!(
            reduction_max_allocation_bytes(len, MetalReductionStrategy::Block),
            Err(CoreError::ResourceSizeOverflow {
                operation: "reduction contribution and partial peak sum",
            })
        );
    }

    #[test]
    fn prepared_pairwise_dispatch_count_is_checked_before_device_work() {
        assert_eq!(checked_prepared_pairwise_dispatch_count(8, 3), Ok((3, 9)));
        assert_eq!(
            checked_prepared_pairwise_dispatch_count(4, usize::MAX),
            Err(CoreError::ResourceSizeOverflow {
                operation: "prepared reduction dispatch count",
            })
        );
        assert_eq!(
            checked_prepared_pairwise_dispatch_count(usize::MAX, 1),
            Err(CoreError::ResourceSizeOverflow {
                operation: "prepared pairwise padded reduction length",
            })
        );
    }

    #[test]
    fn mixed_target_fusion_dispatches_in_cost_bounded_chunks() {
        assert_eq!(MAX_FUSED_TARGETS_PER_DISPATCH, 4);
        assert_eq!(1usize << MAX_FUSED_TARGETS_PER_DISPATCH, 16);
        assert_eq!(cost_bounded_fused_dispatch_count(0), 0);
        assert_eq!(cost_bounded_fused_dispatch_count(1), 1);
        assert_eq!(cost_bounded_fused_dispatch_count(4), 1);
        assert_eq!(cost_bounded_fused_dispatch_count(5), 2);
        assert_eq!(cost_bounded_fused_dispatch_count(12), 3);
        assert_eq!(cost_bounded_fused_dispatch_count(13), 4);
    }
}
