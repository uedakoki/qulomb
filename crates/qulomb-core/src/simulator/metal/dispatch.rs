use super::super::fusion::{AssembledSingleQubitRun, FusedTargetMatrix, LoweredOperation};
use super::{
    resource::{
        checked_allocation_bytes, create_buffer, logical_lanes, logical_usize_lanes,
        preflight_allocation, required_address_type, resource_limits, validate_address_type,
    },
    runtime::launch_kernel,
};
use crate::{
    error::CoreError,
    gate::{Gate, SingleQubitMatrix, TwoQubitMatrix},
    kernels::{
        controlled::{apply_cnot_kernel, apply_cz_kernel, apply_toffoli_kernel},
        diagonal::apply_diagonal_run_kernel,
        multi_controlled::apply_multi_controlled_kernel,
        pauli_rotation::apply_pauli_rotation_kernel,
        single_qubit::{apply_fused_single_qubit_run_kernel, apply_single_qubit_kernel},
        swap::apply_swap_kernel,
        two_qubit::apply_two_qubit_kernel,
        unitary::apply_unitary_kernel,
    },
    simulator::Pauli,
    statevector::{logical_qubit_mask, try_reserve_vec, LogicalIndexLanes},
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

pub(super) const MAX_FUSED_TARGETS_PER_DISPATCH: usize = 4;

pub(super) struct UnitaryScratch {
    pub(super) re: cubecl::server::Handle,
    pub(super) im: cubecl::server::Handle,
}

// All diagonal runs share one compact upload. It stores only selector/condition
// masks and diagonal phase values, never dense gate matrices or statevector
// intermediates; each run addresses its contiguous slice in one dispatch.
pub(super) struct DiagonalPayload {
    descriptors: cubecl::server::Handle,
    phase_re: cubecl::server::Handle,
    phase_im: cubecl::server::Handle,
    descriptor_len: usize,
    phase_len: usize,
    pub(super) gate_count: usize,
}
pub(super) fn build_diagonal_payload(
    client: &Client,
    operations: &[LoweredOperation],
) -> Result<Option<DiagonalPayload>, CoreError> {
    let gate_count = operations
        .iter()
        .filter_map(|operation| match operation {
            LoweredOperation::DiagonalRun(run) => Some(run.gates().len()),
            _ => None,
        })
        .try_fold(0usize, |count, run_len| {
            count
                .checked_add(run_len)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "Metal diagonal gate count",
                })
        })?;
    if gate_count == 0 {
        return Ok(None);
    }
    let descriptor_len = gate_count
        .checked_mul(7)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal diagonal descriptor elements",
        })?;
    let phase_len = gate_count
        .checked_mul(4)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal diagonal phase elements",
        })?;
    let mut descriptors = try_reserve_vec::<u32>(descriptor_len)?;
    let mut phase_re = try_reserve_vec::<f32>(phase_len)?;
    let mut phase_im = try_reserve_vec::<f32>(phase_len)?;
    for operation in operations {
        if let LoweredOperation::DiagonalRun(run) = operation {
            for gate in run.gates() {
                encode_diagonal_gate(gate, &mut descriptors, &mut phase_re, &mut phase_im)?;
            }
        }
    }
    if descriptors.len() != descriptor_len
        || phase_re.len() != phase_len
        || phase_im.len() != phase_len
    {
        return Err(CoreError::BackendExecutionFailed(
            "metal diagonal payload shape is inconsistent".to_owned(),
        ));
    }
    Ok(Some(DiagonalPayload {
        descriptors: create_buffer(client, u32::as_bytes(&descriptors))?,
        phase_re: create_buffer(client, f32::as_bytes(&phase_re))?,
        phase_im: create_buffer(client, f32::as_bytes(&phase_im))?,
        descriptor_len,
        phase_len,
        gate_count,
    }))
}

struct DiagonalDescriptor {
    kind: u32,
    selector0: u64,
    selector1: u64,
    condition: u64,
    phases: [(f32, f32); 4],
}

fn push_diagonal_descriptor(
    descriptors: &mut Vec<u32>,
    phase_re: &mut Vec<f32>,
    phase_im: &mut Vec<f32>,
    descriptor: DiagonalDescriptor,
) {
    descriptors.extend_from_slice(&[
        descriptor.kind,
        descriptor.selector0 as u32,
        (descriptor.selector0 >> 32) as u32,
        descriptor.selector1 as u32,
        (descriptor.selector1 >> 32) as u32,
        descriptor.condition as u32,
        (descriptor.condition >> 32) as u32,
    ]);
    for (re, im) in descriptor.phases {
        phase_re.push(re);
        phase_im.push(im);
    }
}

pub(super) fn encode_diagonal_gate(
    gate: &Gate,
    descriptors: &mut Vec<u32>,
    phase_re: &mut Vec<f32>,
    phase_im: &mut Vec<f32>,
) -> Result<(), CoreError> {
    if let Some((target, matrix)) = gate.single_qubit_matrix() {
        push_diagonal_descriptor(
            descriptors,
            phase_re,
            phase_im,
            DiagonalDescriptor {
                kind: 0,
                selector0: logical_qubit_mask(target)?,
                selector1: 0,
                condition: 0,
                phases: [
                    (matrix.re[0], matrix.im[0]),
                    (matrix.re[3], matrix.im[3]),
                    (1.0, 0.0),
                    (1.0, 0.0),
                ],
            },
        );
        return Ok(());
    }
    if let Some((targets, matrix)) = gate.two_qubit_matrix() {
        push_diagonal_descriptor(
            descriptors,
            phase_re,
            phase_im,
            DiagonalDescriptor {
                kind: 0,
                selector0: logical_qubit_mask(targets[0])?,
                selector1: logical_qubit_mask(targets[1])?,
                condition: 0,
                phases: [
                    (matrix.re[0], matrix.im[0]),
                    (matrix.re[5], matrix.im[5]),
                    (matrix.re[10], matrix.im[10]),
                    (matrix.re[15], matrix.im[15]),
                ],
            },
        );
        return Ok(());
    }
    match gate {
        Gate::GlobalPhase { phi } => {
            let (im, re) = (*phi as f32).sin_cos();
            push_diagonal_descriptor(
                descriptors,
                phase_re,
                phase_im,
                DiagonalDescriptor {
                    kind: 0,
                    selector0: 0,
                    selector1: 0,
                    condition: 0,
                    phases: [(re, im); 4],
                },
            );
        }
        Gate::Cz { control, target } => {
            push_diagonal_descriptor(
                descriptors,
                phase_re,
                phase_im,
                DiagonalDescriptor {
                    kind: 0,
                    selector0: logical_qubit_mask(*control)?,
                    selector1: logical_qubit_mask(*target)?,
                    condition: 0,
                    phases: [(1.0, 0.0), (1.0, 0.0), (1.0, 0.0), (-1.0, 0.0)],
                },
            );
        }
        Gate::Pauli { targets, .. } => {
            let mask = targets.iter().try_fold(0u64, |mask, target| {
                logical_qubit_mask(*target).map(|bit| mask | bit)
            })?;
            push_diagonal_descriptor(
                descriptors,
                phase_re,
                phase_im,
                DiagonalDescriptor {
                    kind: 1,
                    selector0: mask,
                    selector1: 0,
                    condition: 0,
                    phases: [(1.0, 0.0), (-1.0, 0.0), (1.0, 0.0), (1.0, 0.0)],
                },
            );
        }
        Gate::PauliRotation { targets, angle, .. } => {
            let mask = targets.iter().try_fold(0u64, |mask, target| {
                logical_qubit_mask(*target).map(|bit| mask | bit)
            })?;
            let (sine, cosine) = ((*angle as f32) * 0.5).sin_cos();
            push_diagonal_descriptor(
                descriptors,
                phase_re,
                phase_im,
                DiagonalDescriptor {
                    kind: 1,
                    selector0: mask,
                    selector1: 0,
                    condition: 0,
                    phases: [(cosine, -sine), (cosine, sine), (1.0, 0.0), (1.0, 0.0)],
                },
            );
        }
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => {
            let condition = controls.iter().try_fold(0u64, |mask, control| {
                logical_qubit_mask(*control).map(|bit| mask | bit)
            })?;
            push_diagonal_descriptor(
                descriptors,
                phase_re,
                phase_im,
                DiagonalDescriptor {
                    kind: 0,
                    selector0: logical_qubit_mask(*target)?,
                    selector1: 0,
                    condition,
                    phases: [
                        (matrix.re[0] as f32, matrix.im[0] as f32),
                        (matrix.re[3] as f32, matrix.im[3] as f32),
                        (1.0, 0.0),
                        (1.0, 0.0),
                    ],
                },
            );
        }
        _ => {
            return Err(CoreError::BackendExecutionFailed(
                "metal diagonal lowering received an ineligible gate".to_owned(),
            ));
        }
    }
    Ok(())
}

pub(super) fn launch_diagonal_run(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    payload: &DiagonalPayload,
    run_start: usize,
    run_gate_count: usize,
) -> Result<(), CoreError> {
    let run_end = run_start
        .checked_add(run_gate_count)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal diagonal run end",
        })?;
    if run_gate_count == 0 || run_end > payload.gate_count {
        return Err(CoreError::BackendExecutionFailed(
            "metal diagonal run range is inconsistent".to_owned(),
        ));
    }
    let expected_descriptor_len =
        payload
            .gate_count
            .checked_mul(7)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal diagonal descriptor elements",
            })?;
    let expected_phase_len =
        payload
            .gate_count
            .checked_mul(4)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal diagonal phase elements",
            })?;
    if payload.descriptor_len != expected_descriptor_len || payload.phase_len != expected_phase_len
    {
        return Err(CoreError::BackendExecutionFailed(
            "metal diagonal payload shape is inconsistent".to_owned(),
        ));
    }
    let last_local_gate = run_gate_count - 1;
    let last_gate =
        run_start
            .checked_add(last_local_gate)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal diagonal last gate index",
            })?;
    let last_descriptor_index = last_gate
        .checked_mul(7)
        .and_then(|index| index.checked_add(6))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal diagonal descriptor index",
        })?;
    let last_phase_index = last_gate
        .checked_mul(4)
        .and_then(|index| index.checked_add(3))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal diagonal phase index",
        })?;
    debug_assert!(last_descriptor_index < payload.descriptor_len);
    debug_assert!(last_phase_index < payload.phase_len);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(
        len.max(payload.descriptor_len).max(payload.phase_len),
        &[
            logical_usize_lanes(run_start),
            logical_usize_lanes(run_gate_count),
            logical_usize_lanes(last_local_gate),
            logical_usize_lanes(last_gate),
            logical_usize_lanes(last_descriptor_index),
            logical_usize_lanes(last_phase_index),
        ],
    );
    validate_address_type(client, address_type)?;
    // SAFETY: The state handles contain `len` f32 amplitudes. The private payload
    // constructor created its handles from vectors whose exact lengths are
    // revalidated above as `gate_count * 7` descriptors and `gate_count * 4`
    // phases, and the non-empty checked run range stays within that gate count.
    // All kernel arithmetic through the final local/absolute gate, descriptor,
    // and phase indices was checked above, and the address type covers those
    // logical values and every array length and is supported by the client.
    launch_kernel("metal diagonal run kernel launch failed", || unsafe {
        apply_diagonal_run_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(payload.descriptors.clone(), payload.descriptor_len),
            BufferArg::from_raw_parts(payload.phase_re.clone(), payload.phase_len),
            BufferArg::from_raw_parts(payload.phase_im.clone(), payload.phase_len),
            len,
            run_start,
            run_gate_count,
        );
    })
}

fn offset_qubit(target: usize, offset: usize) -> Result<usize, CoreError> {
    let target = target.checked_add(offset).ok_or(CoreError::InvalidInput(
        "metal gate qubit offset is too large",
    ))?;
    logical_qubit_mask(target)?;
    Ok(target)
}

pub(super) fn launch_gate(
    client: &Client,
    re_handle: &mut cubecl::server::Handle,
    im_handle: &mut cubecl::server::Handle,
    len: usize,
    gate: &Gate,
    unitary_scratch: &mut Option<UnitaryScratch>,
) -> Result<(), CoreError> {
    launch_gate_with_offset(client, re_handle, im_handle, len, gate, 0, unitary_scratch)
}

pub(super) fn launch_gate_with_offset(
    client: &Client,
    re_handle: &mut cubecl::server::Handle,
    im_handle: &mut cubecl::server::Handle,
    len: usize,
    gate: &Gate,
    target_offset: usize,
    unitary_scratch: &mut Option<UnitaryScratch>,
) -> Result<(), CoreError> {
    if let Some((target, matrix)) = gate.single_qubit_matrix() {
        return launch_single_qubit(
            client,
            re_handle,
            im_handle,
            len,
            offset_qubit(target, target_offset)?,
            matrix,
        );
    }
    if let Some((targets, matrix)) = gate.two_qubit_matrix() {
        let targets = [
            offset_qubit(targets[0], target_offset)?,
            offset_qubit(targets[1], target_offset)?,
        ];
        return launch_two_qubit(client, re_handle, im_handle, len, targets, matrix);
    }
    match gate {
        Gate::Cnot { control, target } => launch_cnot(
            client,
            re_handle,
            im_handle,
            len,
            offset_qubit(*control, target_offset)?,
            offset_qubit(*target, target_offset)?,
        ),
        Gate::Cz { control, target } => launch_cz(
            client,
            re_handle,
            im_handle,
            len,
            offset_qubit(*control, target_offset)?,
            offset_qubit(*target, target_offset)?,
        ),
        Gate::Swap { target1, target2 } => launch_swap(
            client,
            re_handle,
            im_handle,
            len,
            offset_qubit(*target1, target_offset)?,
            offset_qubit(*target2, target_offset)?,
        ),
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => launch_toffoli(
            client,
            re_handle,
            im_handle,
            len,
            offset_qubit(*control1, target_offset)?,
            offset_qubit(*control2, target_offset)?,
            offset_qubit(*target, target_offset)?,
        ),
        Gate::GlobalPhase { phi } => {
            let (sine, cosine) = (*phi as f32).sin_cos();
            // A global phase is independent of qubit placement.
            launch_single_qubit(
                client,
                re_handle,
                im_handle,
                len,
                0,
                SingleQubitMatrix {
                    re: [cosine, 0.0, 0.0, cosine],
                    im: [sine, 0.0, 0.0, sine],
                },
            )
        }
        Gate::Pauli { targets, paulis } => {
            for (&target, &pauli) in targets.iter().zip(paulis) {
                let matrix = match pauli {
                    Pauli::X => SingleQubitMatrix {
                        re: [0.0, 1.0, 1.0, 0.0],
                        im: [0.0; 4],
                    },
                    Pauli::Y => SingleQubitMatrix {
                        re: [0.0; 4],
                        im: [0.0, -1.0, 1.0, 0.0],
                    },
                    Pauli::Z => SingleQubitMatrix {
                        re: [1.0, 0.0, 0.0, -1.0],
                        im: [0.0; 4],
                    },
                };
                launch_single_qubit(
                    client,
                    re_handle,
                    im_handle,
                    len,
                    offset_qubit(target, target_offset)?,
                    matrix,
                )?;
            }
            Ok(())
        }
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => {
            let mut controls_mask = 0u64;
            for &control in controls {
                controls_mask |= logical_qubit_mask(offset_qubit(control, target_offset)?)?;
            }
            launch_multi_controlled(
                client,
                re_handle,
                im_handle,
                len,
                controls_mask,
                offset_qubit(*target, target_offset)?,
                *matrix,
            )
        }
        Gate::PauliRotation {
            targets,
            paulis,
            angle,
        } => launch_pauli_rotation(
            client,
            re_handle,
            im_handle,
            len,
            targets,
            paulis,
            *angle,
            target_offset,
        ),
        Gate::UnitaryMatrix(unitary) => launch_unitary_with_offset(
            client,
            re_handle,
            im_handle,
            len,
            unitary,
            target_offset,
            unitary_scratch,
        ),
        _ => Err(CoreError::BackendExecutionFailed(
            "metal gate lowering produced an unsupported gate".to_owned(),
        )),
    }
}

pub(super) fn cost_bounded_fused_dispatch_count(target_count: usize) -> usize {
    target_count.div_ceil(MAX_FUSED_TARGETS_PER_DISPATCH)
}

pub(super) fn launch_cost_bounded_single_qubit_run(
    client: &Client,
    re_handle: &mut cubecl::server::Handle,
    im_handle: &mut cubecl::server::Handle,
    len: usize,
    run: &AssembledSingleQubitRun,
    scratch: &mut Option<(cubecl::server::Handle, cubecl::server::Handle)>,
) -> Result<usize, CoreError> {
    let target_matrices = run.target_matrices();
    if target_matrices.is_empty() {
        return Ok(0);
    }
    for chunk in target_matrices.chunks(MAX_FUSED_TARGETS_PER_DISPATCH) {
        if let [target_matrix] = chunk {
            launch_single_qubit(
                client,
                re_handle,
                im_handle,
                len,
                target_matrix.target,
                target_matrix.matrix,
            )?;
        } else {
            let Some((scratch_re, scratch_im)) = scratch.as_mut() else {
                return Err(CoreError::BackendExecutionFailed(
                    "metal fused single-qubit scratch allocation was not preallocated".to_owned(),
                ));
            };
            launch_fused_single_qubit_chunk(
                client, re_handle, im_handle, scratch_re, scratch_im, len, chunk,
            )?;
            std::mem::swap(re_handle, scratch_re);
            std::mem::swap(im_handle, scratch_im);
        }
    }
    Ok(cost_bounded_fused_dispatch_count(target_matrices.len()))
}

fn launch_fused_single_qubit_chunk(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    output_re_handle: &cubecl::server::Handle,
    output_im_handle: &cubecl::server::Handle,
    len: usize,
    target_matrices: &[FusedTargetMatrix],
) -> Result<(), CoreError> {
    if target_matrices.len() < 2 || target_matrices.len() > MAX_FUSED_TARGETS_PER_DISPATCH {
        return Err(CoreError::BackendExecutionFailed(
            "metal fused single-qubit chunk exceeded its cost bound".to_owned(),
        ));
    }
    let mut target_lanes = [LogicalIndexLanes { low: 0, high: 0 }; MAX_FUSED_TARGETS_PER_DISPATCH];
    let mut matrix_entries = [[0.0f32; 8]; MAX_FUSED_TARGETS_PER_DISPATCH];
    for (index, target_matrix) in target_matrices.iter().enumerate() {
        target_lanes[index] = logical_usize_lanes(target_matrix.target);
        matrix_entries[index] = [
            target_matrix.matrix.re[0],
            target_matrix.matrix.im[0],
            target_matrix.matrix.re[1],
            target_matrix.matrix.im[1],
            target_matrix.matrix.re[2],
            target_matrix.matrix.im[2],
            target_matrix.matrix.re[3],
            target_matrix.matrix.im[3],
        ];
    }
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let target_count = target_matrices.len();
    let combination_count = 1usize << target_count;
    let address_type = required_address_type(len, &target_lanes[..target_count]);
    validate_address_type(client, address_type)?;

    // SAFETY: Input and output buffers are distinct and sized for `len`
    // amplitudes. Target masks and matrices are padded to the fixed maximum
    // arity accepted by the kernel.
    launch_kernel("metal fused single-qubit kernel launch failed", || unsafe {
        apply_fused_single_qubit_run_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(output_re_handle.clone(), len),
            BufferArg::from_raw_parts(output_im_handle.clone(), len),
            target_lanes[0].low,
            target_lanes[0].high,
            target_lanes[1].low,
            target_lanes[1].high,
            target_lanes[2].low,
            target_lanes[2].high,
            target_lanes[3].low,
            target_lanes[3].high,
            matrix_entries[0][0],
            matrix_entries[0][1],
            matrix_entries[0][2],
            matrix_entries[0][3],
            matrix_entries[0][4],
            matrix_entries[0][5],
            matrix_entries[0][6],
            matrix_entries[0][7],
            matrix_entries[1][0],
            matrix_entries[1][1],
            matrix_entries[1][2],
            matrix_entries[1][3],
            matrix_entries[1][4],
            matrix_entries[1][5],
            matrix_entries[1][6],
            matrix_entries[1][7],
            matrix_entries[2][0],
            matrix_entries[2][1],
            matrix_entries[2][2],
            matrix_entries[2][3],
            matrix_entries[2][4],
            matrix_entries[2][5],
            matrix_entries[2][6],
            matrix_entries[2][7],
            matrix_entries[3][0],
            matrix_entries[3][1],
            matrix_entries[3][2],
            matrix_entries[3][3],
            matrix_entries[3][4],
            matrix_entries[3][5],
            matrix_entries[3][6],
            matrix_entries[3][7],
            len,
            target_count,
            combination_count,
        );
    })
}

pub(super) fn launch_single_qubit(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    target: usize,
    matrix: SingleQubitMatrix,
) -> Result<(), CoreError> {
    let pair_count = len / 2;
    let stride = logical_qubit_mask(target)?;
    let stride_lanes = logical_lanes(stride);
    let cube_dim = CubeDim::new(client, pair_count);
    let cube_count = calculate_cube_count_elemwise(client, pair_count, cube_dim);
    let address_type = required_address_type(len, &[stride_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and `pair_count`
    // covers exactly one disjoint pair per logical work item.
    launch_kernel("metal single-qubit kernel launch failed", || unsafe {
        apply_single_qubit_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            stride_lanes.low,
            stride_lanes.high,
            pair_count,
            matrix.re[0],
            matrix.im[0],
            matrix.re[1],
            matrix.im[1],
            matrix.re[2],
            matrix.im[2],
            matrix.re[3],
            matrix.im[3],
        );
    })
}

fn launch_cnot(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    control: usize,
    target: usize,
) -> Result<(), CoreError> {
    let control_lanes = logical_usize_lanes(control);
    let target_lanes = logical_usize_lanes(target);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[control_lanes, target_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and the launch
    // dimensions cover exactly the `len` amplitudes consumed by the kernel.
    launch_kernel("metal CNOT kernel launch failed", || unsafe {
        apply_cnot_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            control_lanes.low,
            control_lanes.high,
            target_lanes.low,
            target_lanes.high,
            len,
        );
    })
}

fn launch_cz(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    control: usize,
    target: usize,
) -> Result<(), CoreError> {
    let control_lanes = logical_usize_lanes(control);
    let target_lanes = logical_usize_lanes(target);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[control_lanes, target_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and the launch
    // dimensions cover exactly the `len` amplitudes consumed by the kernel.
    launch_kernel("metal CZ kernel launch failed", || unsafe {
        apply_cz_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            control_lanes.low,
            control_lanes.high,
            target_lanes.low,
            target_lanes.high,
            len,
        );
    })
}

fn launch_swap(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    target1: usize,
    target2: usize,
) -> Result<(), CoreError> {
    let target1_lanes = logical_usize_lanes(target1);
    let target2_lanes = logical_usize_lanes(target2);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[target1_lanes, target2_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and the launch
    // dimensions cover exactly the `len` amplitudes consumed by the kernel.
    launch_kernel("metal SWAP kernel launch failed", || unsafe {
        apply_swap_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            target1_lanes.low,
            target1_lanes.high,
            target2_lanes.low,
            target2_lanes.high,
            len,
        );
    })
}

fn launch_toffoli(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    control1: usize,
    control2: usize,
    target: usize,
) -> Result<(), CoreError> {
    let control1_lanes = logical_usize_lanes(control1);
    let control2_lanes = logical_usize_lanes(control2);
    let target_lanes = logical_usize_lanes(target);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[control1_lanes, control2_lanes, target_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and the launch
    // dimensions cover exactly the `len` amplitudes consumed by the kernel.
    launch_kernel("metal TOFFOLI kernel launch failed", || unsafe {
        apply_toffoli_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            control1_lanes.low,
            control1_lanes.high,
            control2_lanes.low,
            control2_lanes.high,
            target_lanes.low,
            target_lanes.high,
            len,
        );
    })
}

fn launch_multi_controlled(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    controls: u64,
    target: usize,
    matrix: crate::gate::SingleQubitMatrixF64,
) -> Result<(), CoreError> {
    let controls_lanes = logical_lanes(controls);
    let target_lanes = logical_usize_lanes(target);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[controls_lanes, target_lanes]);
    validate_address_type(client, address_type)?;
    // SAFETY: The cloned handles remain live for the launch and each denotes a
    // properly aligned f32 buffer with at least `len` elements. The validated
    // address type and cube dimensions cover exactly those elements; the real
    // and imaginary handles are distinct, so the kernel's mutable accesses do
    // not alias.
    launch_kernel("metal multi-controlled kernel launch failed", || unsafe {
        apply_multi_controlled_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            controls_lanes.low,
            controls_lanes.high,
            target_lanes.low,
            target_lanes.high,
            len,
            matrix.re[0] as f32,
            matrix.im[0] as f32,
            matrix.re[1] as f32,
            matrix.im[1] as f32,
            matrix.re[2] as f32,
            matrix.im[2] as f32,
            matrix.re[3] as f32,
            matrix.im[3] as f32,
        );
    })
}

fn f64_payload_to_f32(values: &[f64]) -> Result<Vec<f32>, CoreError> {
    let mut converted = try_reserve_vec::<f32>(values.len())?;
    for &value in values {
        let value = value as f32;
        if !value.is_finite() {
            return Err(CoreError::InvalidInput(
                "unitary_matrix f64 payload is outside f32 range",
            ));
        }
        converted.push(value);
    }
    Ok(converted)
}

fn copy_f32_payload(values: &[f32]) -> Result<Vec<f32>, CoreError> {
    let mut copied = try_reserve_vec::<f32>(values.len())?;
    copied.extend_from_slice(values);
    Ok(copied)
}

// The launcher passes both state planes and the circuit operation's targets, angle, and offset.
#[allow(clippy::too_many_arguments)]
fn launch_pauli_rotation(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    targets: &[usize],
    paulis: &[Pauli],
    angle: f64,
    target_offset: usize,
) -> Result<(), CoreError> {
    let mut flip_mask = 0u64;
    let mut y_mask = 0u64;
    let mut z_mask = 0u64;
    let mut y_count_mod_four = 0u32;
    for (&target, &pauli) in targets.iter().zip(paulis) {
        let mask = logical_qubit_mask(offset_qubit(target, target_offset)?)?;
        match pauli {
            Pauli::X => {
                flip_mask |= mask;
            }
            Pauli::Y => {
                flip_mask |= mask;
                y_mask |= mask;
                y_count_mod_four = (y_count_mod_four + 1) % 4;
            }
            Pauli::Z => {
                z_mask |= mask;
            }
        }
    }
    let mut target_lanes = try_reserve_vec::<LogicalIndexLanes>(targets.len())?;
    for &target in targets {
        target_lanes.push(logical_usize_lanes(offset_qubit(target, target_offset)?));
    }
    let address_type = required_address_type(len, &target_lanes);
    validate_address_type(client, address_type)?;
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let (sine, cosine) = ((angle as f32) * 0.5).sin_cos();
    // SAFETY: All handles are validated buffers sized for the state and the
    // scalar masks are checked against the device address capability above.
    launch_kernel("metal PauliRotation kernel launch failed", || unsafe {
        apply_pauli_rotation_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            len,
            targets.len(),
            flip_mask as u32,
            (flip_mask >> 32) as u32,
            y_mask as u32,
            (y_mask >> 32) as u32,
            z_mask as u32,
            (z_mask >> 32) as u32,
            y_count_mod_four,
            cosine,
            sine,
        );
    })
}

pub(super) fn launch_unitary(
    client: &Client,
    re_handle: &mut cubecl::server::Handle,
    im_handle: &mut cubecl::server::Handle,
    len: usize,
    unitary: &crate::gate::ValidatedUnitary,
    scratch: &mut Option<UnitaryScratch>,
) -> Result<(), CoreError> {
    launch_unitary_with_offset(client, re_handle, im_handle, len, unitary, 0, scratch)
}

fn launch_unitary_with_offset(
    client: &Client,
    re_handle: &mut cubecl::server::Handle,
    im_handle: &mut cubecl::server::Handle,
    len: usize,
    unitary: &crate::gate::ValidatedUnitary,
    target_offset: usize,
    scratch: &mut Option<UnitaryScratch>,
) -> Result<(), CoreError> {
    let targets = unitary.targets();
    let arity = targets.len();
    let dim = 1usize
        .checked_shl(arity as u32)
        .ok_or(CoreError::InvalidInput(
            "unitary_matrix target arity is too large",
        ))?;
    let (matrix_re, matrix_im) = if let Some((re, im)) = unitary.f32_parts() {
        (copy_f32_payload(re)?, copy_f32_payload(im)?)
    } else if let Some((re, im)) = unitary.f64_parts() {
        (f64_payload_to_f32(re)?, f64_payload_to_f32(im)?)
    } else {
        return Err(CoreError::BackendExecutionFailed(
            "unitary matrix payload is unavailable".to_owned(),
        ));
    };
    let mut masks_low = try_reserve_vec::<u32>(arity)?;
    let mut masks_high = try_reserve_vec::<u32>(arity)?;
    let mut lanes = try_reserve_vec::<LogicalIndexLanes>(arity)?;
    for &target in targets {
        let target = offset_qubit(target, target_offset)?;
        let mask = logical_qubit_mask(target)?;
        masks_low.push(mask as u32);
        masks_high.push((mask >> 32) as u32);
        lanes.push(logical_usize_lanes(target));
    }
    let matrix_bytes = checked_allocation_bytes(
        matrix_re.len(),
        std::mem::size_of::<f32>(),
        "unitary matrix upload bytes",
    )?;
    let target_bytes = checked_allocation_bytes(
        arity,
        std::mem::size_of::<u32>(),
        "unitary target mask upload bytes",
    )?;
    let limits = resource_limits(client)?;
    preflight_allocation(matrix_bytes, limits)?;
    preflight_allocation(target_bytes, limits)?;
    let matrix_re_handle = create_buffer(client, f32::as_bytes(&matrix_re))?;
    let matrix_im_handle = create_buffer(client, f32::as_bytes(&matrix_im))?;
    let masks_low_handle = create_buffer(client, u32::as_bytes(&masks_low))?;
    let masks_high_handle = create_buffer(client, u32::as_bytes(&masks_high))?;
    let Some(scratch) = scratch.as_mut() else {
        return Err(CoreError::BackendExecutionFailed(
            "unitary scratch buffers were not allocated".to_owned(),
        ));
    };
    let address_type = required_address_type(len, &lanes);
    validate_address_type(client, address_type)?;
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    launch_kernel(
        "metal arbitrary-arity unitary kernel launch failed",
        // SAFETY: Input/output scratch and uploaded matrix/mask handles are
        // distinct, validated allocations covering every state element.
        || unsafe {
            apply_unitary_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(re_handle.clone(), len),
                BufferArg::from_raw_parts(im_handle.clone(), len),
                BufferArg::from_raw_parts(scratch.re.clone(), len),
                BufferArg::from_raw_parts(scratch.im.clone(), len),
                BufferArg::from_raw_parts(matrix_re_handle, matrix_re.len()),
                BufferArg::from_raw_parts(matrix_im_handle, matrix_im.len()),
                BufferArg::from_raw_parts(masks_low_handle, arity),
                BufferArg::from_raw_parts(masks_high_handle, arity),
                len,
                arity,
                dim,
            );
        },
    )?;
    std::mem::swap(re_handle, &mut scratch.re);
    std::mem::swap(im_handle, &mut scratch.im);
    Ok(())
}

fn launch_two_qubit(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    targets: [usize; 2],
    matrix: TwoQubitMatrix,
) -> Result<(), CoreError> {
    let target0_lanes = logical_usize_lanes(targets[0]);
    let target1_lanes = logical_usize_lanes(targets[1]);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[target0_lanes, target1_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and only one
    // work item per local basis block mutates each quartet.
    launch_kernel("metal two-qubit kernel launch failed", || unsafe {
        apply_two_qubit_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            target0_lanes.low,
            target0_lanes.high,
            target1_lanes.low,
            target1_lanes.high,
            len,
            matrix.re[0],
            matrix.im[0],
            matrix.re[1],
            matrix.im[1],
            matrix.re[2],
            matrix.im[2],
            matrix.re[3],
            matrix.im[3],
            matrix.re[4],
            matrix.im[4],
            matrix.re[5],
            matrix.im[5],
            matrix.re[6],
            matrix.im[6],
            matrix.re[7],
            matrix.im[7],
            matrix.re[8],
            matrix.im[8],
            matrix.re[9],
            matrix.im[9],
            matrix.re[10],
            matrix.im[10],
            matrix.re[11],
            matrix.im[11],
            matrix.re[12],
            matrix.im[12],
            matrix.re[13],
            matrix.im[13],
            matrix.re[14],
            matrix.im[14],
            matrix.re[15],
            matrix.im[15],
        );
    })
}
