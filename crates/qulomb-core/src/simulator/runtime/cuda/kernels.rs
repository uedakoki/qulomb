use cubecl::{
    calculate_cube_count_elemwise,
    prelude::{AddressType, BufferArg, CubeDim},
};

use crate::{
    gate::{Gate, SingleQubitMatrix},
    kernels::{
        controlled::{apply_cnot_kernel, apply_cz_kernel, apply_toffoli_kernel},
        density::{
            conjugate_density_imaginary_kernel, density_diagonal_kernel,
            density_pauli_contributions_kernel, initialize_density_kernel, kraus_density_kernel,
            pure_state_density_kernel,
        },
        measurement::{
            initialize_shots_kernel, measurement_collapse_kernel, measurement_probabilities_kernel,
            measurement_sample_write_kernel,
        },
        pauli_expectation::{
            copy_expectation_scalar_kernel, general_pauli_expectation_contributions_kernel,
            pairwise_sum_kernel, z_expectation_contributions_kernel,
        },
        probability::probabilities_kernel,
        single_qubit::apply_single_qubit_kernel,
        swap::apply_swap_kernel,
        trajectory::{
            apply_kraus_statevector_kernel, normalize_trajectory_state_kernel,
            restore_trajectory_state_kernel, sample_trajectory_outcome_kernel,
            trajectory_probability_tree_leaves_kernel, trajectory_probability_tree_level_kernel,
        },
        unitary::apply_unitary_kernel,
    },
    statevector::{logical_qubit_mask, try_reserve_vec},
};

use super::resource::{
    catch_resource_stage, unitary_resource_bytes, CudaStateBuffers, CudaUnitaryResources,
};
use super::{catch_stage, CudaContext, LifecycleStage, H_AMPLITUDE, TWO_QUBIT_STATE_LEN};

pub(super) fn execute_prepared_gate(
    context: &CudaContext,
    buffers: &mut CudaStateBuffers,
    len: usize,
    gate: &Gate,
    scratch: &mut Option<CudaStateBuffers>,
) -> Result<(), crate::error::CoreError> {
    execute_prepared_gate_with_offset(context, buffers, len, gate, 0, scratch)
}

pub(super) fn execute_prepared_gate_with_offset(
    context: &CudaContext,
    buffers: &mut CudaStateBuffers,
    len: usize,
    gate: &Gate,
    target_offset: usize,
    scratch: &mut Option<CudaStateBuffers>,
) -> Result<(), crate::error::CoreError> {
    let resources = if let Gate::UnitaryMatrix(unitary) = gate {
        if unitary.targets().len() < 2 {
            None
        } else {
            let Some((matrix_re, matrix_im)) = unitary.f32_parts() else {
                return Err(crate::error::CoreError::UnsupportedPrecision(
                    "cuda does not support f64 unitary_matrix payloads".to_owned(),
                ));
            };
            let shifted_targets = if target_offset == 0 {
                None
            } else {
                let mut shifted = try_reserve_vec::<usize>(unitary.targets().len())?;
                for &target in unitary.targets() {
                    let target = target.checked_add(target_offset).ok_or(
                        crate::error::CoreError::ResourceSizeOverflow {
                            operation: "CUDA density unitary target offset",
                        },
                    )?;
                    logical_qubit_mask(target)?;
                    shifted.push(target);
                }
                Some(shifted)
            };
            let targets = shifted_targets
                .as_deref()
                .unwrap_or_else(|| unitary.targets());
            Some(catch_resource_stage(
                unitary_resource_bytes(unitary.targets().len())?,
                || CudaUnitaryResources::upload(context, targets, matrix_re, matrix_im),
            )?)
        }
    } else {
        None
    };
    catch_stage("cuda", LifecycleStage::Launch, || {
        launch_gate(
            context,
            buffers,
            len,
            gate,
            target_offset,
            scratch,
            resources.as_ref(),
        )
    })
}

pub(super) fn launch_probabilities(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    probabilities: &cubecl::server::Handle,
    len: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, len, &[])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);

    // SAFETY: each logical work item reads one amplitude pair and writes one
    // distinct probability in buffers sized for exactly `len` f32 values.
    unsafe {
        probabilities_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            BufferArg::from_raw_parts(probabilities.clone(), len),
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_restore_trajectory_state(
    context: &CudaContext,
    initial: &CudaStateBuffers,
    state: &CudaStateBuffers,
    len: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, len, &[len.saturating_sub(1)])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);

    // SAFETY: the immutable initial planes and mutable state planes each hold
    // `len` f32 values. They are distinct allocations, and each work item
    // copies one amplitude pair to its matching state index.
    unsafe {
        restore_trajectory_state_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(initial.real.clone(), len),
            BufferArg::from_raw_parts(initial.imag.clone(), len),
            BufferArg::from_raw_parts(state.real.clone(), len),
            BufferArg::from_raw_parts(state.imag.clone(), len),
            len,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_apply_kraus_statevector(
    context: &CudaContext,
    state: &CudaStateBuffers,
    output: &CudaStateBuffers,
    matrix_re: &cubecl::server::Handle,
    matrix_im: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    len: usize,
    dimension: usize,
    target_count: usize,
) -> Result<(), String> {
    let matrix_len = dimension
        .checked_mul(dimension)
        .ok_or_else(|| "CUDA trajectory Kraus matrix element count overflow".to_owned())?;
    let address_type = cuda_address_type(
        context,
        len.max(matrix_len),
        &[
            len.saturating_sub(1),
            matrix_len.saturating_sub(1),
            target_count.saturating_sub(1),
        ],
    )?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);

    // SAFETY: source and output planes each hold `len` f32 values and are
    // distinct allocations. Matrix planes hold `dimension * dimension` values,
    // targets hold `target_count` entries, and the launch covers every output.
    unsafe {
        apply_kraus_statevector_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state.real.clone(), len),
            BufferArg::from_raw_parts(state.imag.clone(), len),
            BufferArg::from_raw_parts(output.real.clone(), len),
            BufferArg::from_raw_parts(output.imag.clone(), len),
            BufferArg::from_raw_parts(matrix_re.clone(), matrix_len),
            BufferArg::from_raw_parts(matrix_im.clone(), matrix_len),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            len,
            dimension,
            target_count,
        );
    }
    Ok(())
}

pub(super) fn launch_normalize_trajectory_state(
    context: &CudaContext,
    state: &CudaStateBuffers,
    len: usize,
    inverse_norm: f32,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, len, &[len.saturating_sub(1)])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);

    // SAFETY: each in-place state plane holds `len` f32 values and each
    // work item updates a distinct amplitude index.
    unsafe {
        normalize_trajectory_state_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state.real.clone(), len),
            BufferArg::from_raw_parts(state.imag.clone(), len),
            len,
            inverse_norm,
        );
    }
    Ok(())
}

pub(super) fn launch_trajectory_probability_tree_leaves(
    context: &CudaContext,
    state: &CudaStateBuffers,
    probability_tree: &cubecl::server::Handle,
    len: usize,
) -> Result<(), String> {
    let tree_len = len
        .checked_mul(2)
        .ok_or_else(|| "CUDA trajectory probability tree element count overflow".to_owned())?;
    let address_type = cuda_address_type(context, tree_len, &[tree_len.saturating_sub(1)])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);

    // SAFETY: state planes each hold `len` amplitudes, the distinct tree holds
    // `2 * len` values, and each work item writes one in-range leaf.
    unsafe {
        trajectory_probability_tree_leaves_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state.real.clone(), len),
            BufferArg::from_raw_parts(state.imag.clone(), len),
            BufferArg::from_raw_parts(probability_tree.clone(), tree_len),
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_trajectory_probability_tree_level(
    context: &CudaContext,
    probability_tree: &cubecl::server::Handle,
    len: usize,
    node_start: usize,
    node_count: usize,
) -> Result<(), String> {
    if node_count == 0 {
        return Ok(());
    }
    let node_end = node_start
        .checked_add(node_count)
        .ok_or_else(|| "CUDA trajectory probability tree node range overflow".to_owned())?;
    if node_start == 0 || node_end > len {
        return Err("CUDA trajectory probability tree node range is out of bounds".to_owned());
    }
    let tree_len = len
        .checked_mul(2)
        .ok_or_else(|| "CUDA trajectory probability tree element count overflow".to_owned())?;
    let address_type = cuda_address_type(
        context,
        tree_len,
        &[tree_len.saturating_sub(1), node_end.saturating_sub(1)],
    )?;
    let cube_dim = CubeDim::new(context.client(), node_count);
    let cube_count = calculate_cube_count_elemwise(context.client(), node_count, cube_dim);

    // SAFETY: the tree holds `2 * len` values. The checked range is a non-root
    // level below `len`; every node's two children therefore stay in the tree.
    unsafe {
        trajectory_probability_tree_level_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(probability_tree.clone(), tree_len),
            node_start,
            node_count,
        );
    }
    Ok(())
}

pub(super) fn launch_sample_trajectory_outcome(
    context: &CudaContext,
    probability_tree: &cubecl::server::Handle,
    outcome: &cubecl::server::Handle,
    len: usize,
    threshold: f32,
) -> Result<(), String> {
    let tree_len = len
        .checked_mul(2)
        .ok_or_else(|| "CUDA trajectory probability tree element count overflow".to_owned())?;
    let address_type = cuda_address_type(context, tree_len, &[tree_len.saturating_sub(1)])?;
    let cube_dim = CubeDim::new(context.client(), 1);
    let cube_count = calculate_cube_count_elemwise(context.client(), 1, cube_dim);

    // SAFETY: the one-item kernel reads the `2 * len` tree and writes the
    // single-element outcome buffer; all tree indices fit the checked extent.
    unsafe {
        sample_trajectory_outcome_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(probability_tree.clone(), tree_len),
            BufferArg::from_raw_parts(outcome.clone(), 1),
            len,
            threshold,
        );
    }
    Ok(())
}

pub(super) fn launch_density_initialize(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    matrix_len: usize,
    len: usize,
    basis_index: usize,
    initialize_basis: bool,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[len, basis_index])?;
    let cube_dim = CubeDim::new(context.client(), matrix_len);
    let cube_count = calculate_cube_count_elemwise(context.client(), matrix_len, cube_dim);
    // SAFETY: the two distinct output planes contain exactly `matrix_len`
    // values, and each work item initializes one row-major density element.
    unsafe {
        initialize_density_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), matrix_len),
            BufferArg::from_raw_parts(buffers.imag.clone(), matrix_len),
            len,
            basis_index,
            u32::from(initialize_basis),
        );
    }
    Ok(())
}

pub(super) fn launch_pure_state_density(
    context: &CudaContext,
    state: &CudaStateBuffers,
    density: &CudaStateBuffers,
    len: usize,
    matrix_len: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[len])?;
    let cube_dim = CubeDim::new(context.client(), matrix_len);
    let cube_count = calculate_cube_count_elemwise(context.client(), matrix_len, cube_dim);
    // SAFETY: source planes contain `len` amplitudes and the distinct output
    // planes contain `matrix_len` elements, all checked before allocation.
    unsafe {
        pure_state_density_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state.real.clone(), len),
            BufferArg::from_raw_parts(state.imag.clone(), len),
            BufferArg::from_raw_parts(density.real.clone(), matrix_len),
            BufferArg::from_raw_parts(density.imag.clone(), matrix_len),
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_conjugate_density_imaginary(
    context: &CudaContext,
    imaginary: &cubecl::server::Handle,
    matrix_len: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[])?;
    let cube_dim = CubeDim::new(context.client(), matrix_len);
    let cube_count = calculate_cube_count_elemwise(context.client(), matrix_len, cube_dim);
    // SAFETY: the in-place kernel negates only the checked imaginary plane.
    unsafe {
        conjugate_density_imaginary_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(imaginary.clone(), matrix_len),
            matrix_len,
        );
    }
    Ok(())
}

// Keep channel buffers and launch dimensions explicit at this kernel boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_density_kraus(
    context: &CudaContext,
    state: &CudaStateBuffers,
    workspace: &CudaStateBuffers,
    targets: &cubecl::server::Handle,
    kraus_re: &cubecl::server::Handle,
    kraus_im: &cubecl::server::Handle,
    matrix_len: usize,
    len: usize,
    arity: usize,
    dimension: usize,
    operator_count: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[len, arity, dimension])?;
    let cube_dim = CubeDim::new(context.client(), matrix_len);
    let cube_count = calculate_cube_count_elemwise(context.client(), matrix_len, cube_dim);
    let matrix_elements = dimension
        .checked_mul(dimension)
        .and_then(|elements| elements.checked_mul(operator_count))
        .ok_or_else(|| "CUDA density Kraus matrix element count overflow".to_owned())?;
    // SAFETY: state and workspace are distinct `matrix_len` planes; all Kraus
    // matrix and target inputs match the validated channel dimensions.
    unsafe {
        kraus_density_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state.real.clone(), matrix_len),
            BufferArg::from_raw_parts(state.imag.clone(), matrix_len),
            BufferArg::from_raw_parts(workspace.real.clone(), matrix_len),
            BufferArg::from_raw_parts(workspace.imag.clone(), matrix_len),
            BufferArg::from_raw_parts(targets.clone(), arity),
            BufferArg::from_raw_parts(kraus_re.clone(), matrix_elements),
            BufferArg::from_raw_parts(kraus_im.clone(), matrix_elements),
            len,
            arity,
            dimension,
            operator_count,
        );
    }
    Ok(())
}

pub(super) fn launch_density_diagonal(
    context: &CudaContext,
    rho_re: &cubecl::server::Handle,
    diagonal: &cubecl::server::Handle,
    len: usize,
    matrix_len: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[len])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: each output work item reads a checked diagonal cell and writes
    // one value to the `len`-element probability buffer.
    unsafe {
        density_diagonal_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
            BufferArg::from_raw_parts(diagonal.clone(), len),
            len,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_density_pauli_contributions(
    context: &CudaContext,
    rho_re: &cubecl::server::Handle,
    rho_im: &cubecl::server::Handle,
    contributions: &cubecl::server::Handle,
    len: usize,
    matrix_len: usize,
    flip_mask: u64,
    parity_mask: u64,
    y_count_mod_four: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, matrix_len, &[len])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: both density planes hold `matrix_len` values and every work
    // item writes one distinct contribution in the `len`-element buffer.
    unsafe {
        density_pauli_contributions_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
            BufferArg::from_raw_parts(rho_im.clone(), matrix_len),
            BufferArg::from_raw_parts(contributions.clone(), len),
            flip_mask as u32,
            (flip_mask >> 32) as u32,
            parity_mask as u32,
            (parity_mask >> 32) as u32,
            y_count_mod_four,
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_initialize_shot(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    classical: &cubecl::server::Handle,
    status: &cubecl::server::Handle,
    state_len: usize,
    classical_words: usize,
) -> Result<(), String> {
    let work = state_len.max(classical_words).max(1);
    let address_type = cuda_address_type(context, work, &[])?;
    let cube_dim = CubeDim::new(context.client(), work);
    let cube_count = calculate_cube_count_elemwise(context.client(), work, cube_dim);

    // SAFETY: The one-shot buffers have exactly the state, register, and status
    // lengths described by the launch arguments.
    unsafe {
        initialize_shots_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), state_len),
            BufferArg::from_raw_parts(buffers.imag.clone(), state_len),
            BufferArg::from_raw_parts(classical.clone(), classical_words),
            BufferArg::from_raw_parts(status.clone(), 1),
            1,
            state_len,
            classical_words,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_measurement_probabilities(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    probabilities: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    state_len: usize,
    target_count: usize,
    outcome_count: usize,
) -> Result<(), String> {
    let work = outcome_count;
    let address_type = cuda_address_type(context, work.max(state_len), &[target_count])?;
    let cube_dim = CubeDim::new(context.client(), work);
    let cube_count = calculate_cube_count_elemwise(context.client(), work, cube_dim);

    // SAFETY: This launch describes one state row and one probability value per
    // possible measured outcome.
    unsafe {
        measurement_probabilities_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), state_len),
            BufferArg::from_raw_parts(buffers.imag.clone(), state_len),
            BufferArg::from_raw_parts(probabilities.clone(), outcome_count),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            1,
            state_len,
            state_len,
            target_count,
            outcome_count,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_measurement_sample_write(
    context: &CudaContext,
    probabilities: &cubecl::server::Handle,
    outcomes: &cubecl::server::Handle,
    classical: &cubecl::server::Handle,
    status: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    cbits: &cubecl::server::Handle,
    target_count: usize,
    outcome_count: usize,
    classical_words: usize,
    seed: u64,
    shot_index: usize,
    ordinal: usize,
) -> Result<(), String> {
    let shot_index = u32::try_from(shot_index)
        .map_err(|_| "CUDA shot index exceeds the measurement RNG range".to_owned())?;
    let ordinal = u32::try_from(ordinal)
        .map_err(|_| "CUDA measurement ordinal exceeds the RNG range".to_owned())?;
    let work = 1usize;
    let address_type = cuda_address_type(
        context,
        work.max(outcome_count)
            .max(classical_words)
            .max(target_count),
        &[],
    )?;
    let cube_dim = CubeDim::new(context.client(), work);
    let cube_count = calculate_cube_count_elemwise(context.client(), work, cube_dim);

    // SAFETY: The one-shot input, result, register, status, and descriptor
    // buffers are allocated for the exact lengths supplied here.
    unsafe {
        measurement_sample_write_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(probabilities.clone(), outcome_count),
            BufferArg::from_raw_parts(outcomes.clone(), 1),
            BufferArg::from_raw_parts(classical.clone(), classical_words),
            BufferArg::from_raw_parts(status.clone(), 1),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            BufferArg::from_raw_parts(cbits.clone(), target_count),
            1,
            target_count,
            outcome_count,
            classical_words,
            seed as u32,
            (seed >> 32) as u32,
            shot_index,
            ordinal,
        );
    }
    Ok(())
}

// Keep the kernel inputs and launch dimensions explicit at this launch boundary.
#[allow(clippy::too_many_arguments)]
pub(super) fn launch_measurement_collapse(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    outcomes: &cubecl::server::Handle,
    probabilities: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    state_len: usize,
    target_count: usize,
    outcome_count: usize,
) -> Result<(), String> {
    let address_type = cuda_address_type(context, state_len, &[])?;
    let cube_dim = CubeDim::new(context.client(), state_len);
    let cube_count = calculate_cube_count_elemwise(context.client(), state_len, cube_dim);

    // SAFETY: The launch covers the one allocated state row; outcome and
    // probability buffers hold one result for each shot and possible outcome.
    unsafe {
        measurement_collapse_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), state_len),
            BufferArg::from_raw_parts(buffers.imag.clone(), state_len),
            BufferArg::from_raw_parts(outcomes.clone(), 1),
            BufferArg::from_raw_parts(probabilities.clone(), outcome_count),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            1,
            state_len,
            state_len,
            target_count,
        );
    }
    Ok(())
}

pub(super) fn launch_h(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    len: usize,
) -> Result<(), String> {
    let pair_count = len / 2;
    let cube_dim = CubeDim::new(context.client(), pair_count);
    let cube_count = calculate_cube_count_elemwise(context.client(), pair_count, cube_dim);

    // SAFETY: each logical work item writes one distinct amplitude pair in the
    // two buffers, each of which holds exactly `len` f32 amplitudes.
    unsafe {
        apply_single_qubit_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            AddressType::U32,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            1,
            0,
            pair_count,
            H_AMPLITUDE,
            0.0,
            H_AMPLITUDE,
            0.0,
            H_AMPLITUDE,
            0.0,
            -H_AMPLITUDE,
            0.0,
        );
    }
    Ok(())
}

pub(super) fn launch_cnot(context: &CudaContext, buffers: &CudaStateBuffers) {
    let cube_dim = CubeDim::new(context.client(), TWO_QUBIT_STATE_LEN);
    let cube_count = calculate_cube_count_elemwise(context.client(), TWO_QUBIT_STATE_LEN, cube_dim);

    // SAFETY: the kernel covers the four allocated amplitudes and only swaps
    // the disjoint target pair (1, 3) for control q0 and target q1.
    unsafe {
        apply_cnot_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            AddressType::U32,
            BufferArg::from_raw_parts(buffers.real.clone(), TWO_QUBIT_STATE_LEN),
            BufferArg::from_raw_parts(buffers.imag.clone(), TWO_QUBIT_STATE_LEN),
            0,
            0,
            1,
            0,
            TWO_QUBIT_STATE_LEN,
        );
    }
}

fn logical_lanes(value: usize) -> (u32, u32) {
    logical_lanes_u64(value as u64)
}

fn logical_lanes_u64(value: u64) -> (u32, u32) {
    (value as u32, (value >> 32) as u32)
}

fn required_address_type(len: usize, indices: &[usize]) -> AddressType {
    if len > u32::MAX as usize || indices.iter().any(|index| *index > u32::MAX as usize) {
        AddressType::U64
    } else {
        AddressType::U32
    }
}

fn cuda_address_type(
    context: &CudaContext,
    len: usize,
    indices: &[usize],
) -> Result<AddressType, String> {
    let address_type = required_address_type(len, indices);
    if context.client().properties().supports_address(address_type) {
        Ok(address_type)
    } else {
        Err("CUDA backend does not support the requested logical address width".to_owned())
    }
}

fn launch_gate(
    context: &CudaContext,
    buffers: &mut CudaStateBuffers,
    len: usize,
    gate: &Gate,
    target_offset: usize,
    scratch: &mut Option<CudaStateBuffers>,
    unitary_resources: Option<&CudaUnitaryResources>,
) -> Result<(), String> {
    if let Some((target, matrix)) = gate.single_qubit_matrix() {
        return launch_single_qubit(
            context,
            buffers,
            len,
            offset_qubit(target, target_offset)?,
            matrix,
        );
    }
    if let Gate::UnitaryMatrix(unitary) = gate {
        let Some((matrix_re, matrix_im)) = unitary.f32_parts() else {
            return Err("CUDA unitary matrix payload is not f32".to_owned());
        };
        let targets = unitary.targets();
        if targets.len() == 1 {
            if matrix_re.len() != 4 || matrix_im.len() != 4 {
                return Err("CUDA one-qubit unitary matrix has an unexpected shape".to_owned());
            }
            let re: [f32; 4] = matrix_re
                .try_into()
                .map_err(|_| "CUDA one-qubit unitary real matrix has an unexpected shape")?;
            let im: [f32; 4] = matrix_im
                .try_into()
                .map_err(|_| "CUDA one-qubit unitary imaginary matrix has an unexpected shape")?;
            return launch_single_qubit(
                context,
                buffers,
                len,
                offset_qubit(targets[0], target_offset)?,
                SingleQubitMatrix { re, im },
            );
        }
        if targets.is_empty() {
            return Err("CUDA unitary_matrix arity is invalid".to_owned());
        }
        let Some(resources) = unitary_resources else {
            return Err("CUDA unitary resources were not preallocated".to_owned());
        };
        if resources.arity != targets.len()
            || resources.matrix_elements != matrix_re.len()
            || matrix_im.len() != matrix_re.len()
        {
            return Err("CUDA unitary resources do not match the matrix payload".to_owned());
        }
        return launch_unitary(context, buffers, len, scratch, resources);
    }
    match gate {
        Gate::Cnot { control, target } => launch_controlled(
            context,
            buffers,
            len,
            offset_qubit(*control, target_offset)?,
            offset_qubit(*target, target_offset)?,
            false,
        ),
        Gate::Cz { control, target } => launch_controlled(
            context,
            buffers,
            len,
            offset_qubit(*control, target_offset)?,
            offset_qubit(*target, target_offset)?,
            true,
        ),
        Gate::Swap { target1, target2 } => launch_swap(
            context,
            buffers,
            len,
            offset_qubit(*target1, target_offset)?,
            offset_qubit(*target2, target_offset)?,
        ),
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => launch_toffoli(
            context,
            buffers,
            len,
            offset_qubit(*control1, target_offset)?,
            offset_qubit(*control2, target_offset)?,
            offset_qubit(*target, target_offset)?,
        ),
        Gate::UnitaryMatrix(_) => unreachable!("unitary matrices return above"),
        _ => Err("CUDA gate is outside the f32 core parity contract".to_owned()),
    }
}

fn offset_qubit(target: usize, offset: usize) -> Result<usize, String> {
    let target = target
        .checked_add(offset)
        .ok_or_else(|| "CUDA density gate target offset overflow".to_owned())?;
    logical_qubit_mask(target).map_err(|error| error.to_string())?;
    Ok(target)
}

pub(super) fn launch_single_qubit(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    len: usize,
    target: usize,
    matrix: SingleQubitMatrix,
) -> Result<(), String> {
    let pair_count = len / 2;
    let stride = 1usize << target;
    let (stride_low, stride_high) = logical_lanes(stride);
    let address_type = cuda_address_type(context, len, &[stride])?;
    let cube_dim = CubeDim::new(context.client(), pair_count);
    let cube_count = calculate_cube_count_elemwise(context.client(), pair_count, cube_dim);
    // SAFETY: every logical work item owns one disjoint amplitude pair.
    unsafe {
        apply_single_qubit_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            stride_low,
            stride_high,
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
    }
    Ok(())
}

fn launch_controlled(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    len: usize,
    control: usize,
    target: usize,
    cz: bool,
) -> Result<(), String> {
    let (control_low, control_high) = logical_lanes(control);
    let (target_low, target_high) = logical_lanes(target);
    let address_type = cuda_address_type(context, len, &[control, target])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: CNOT swaps only the unique target-zero half of each pair; CZ
    // changes each selected amplitude independently.
    unsafe {
        if cz {
            apply_cz_kernel::launch_unchecked(
                context.client(),
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(buffers.real.clone(), len),
                BufferArg::from_raw_parts(buffers.imag.clone(), len),
                control_low,
                control_high,
                target_low,
                target_high,
                len,
            );
        } else {
            apply_cnot_kernel::launch_unchecked(
                context.client(),
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(buffers.real.clone(), len),
                BufferArg::from_raw_parts(buffers.imag.clone(), len),
                control_low,
                control_high,
                target_low,
                target_high,
                len,
            );
        }
    }
    Ok(())
}

fn launch_swap(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    len: usize,
    target1: usize,
    target2: usize,
) -> Result<(), String> {
    let (target1_low, target1_high) = logical_lanes(target1);
    let (target2_low, target2_high) = logical_lanes(target2);
    let address_type = cuda_address_type(context, len, &[target1, target2])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: SWAP mutates each unequal-bit pair once.
    unsafe {
        apply_swap_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            target1_low,
            target1_high,
            target2_low,
            target2_high,
            len,
        );
    }
    Ok(())
}

fn launch_toffoli(
    context: &CudaContext,
    buffers: &CudaStateBuffers,
    len: usize,
    control1: usize,
    control2: usize,
    target: usize,
) -> Result<(), String> {
    let (control1_low, control1_high) = logical_lanes(control1);
    let (control2_low, control2_high) = logical_lanes(control2);
    let (target_low, target_high) = logical_lanes(target);
    let address_type = cuda_address_type(context, len, &[control1, control2, target])?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: TOFFOLI swaps each selected target-zero pair exactly once.
    unsafe {
        apply_toffoli_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            control1_low,
            control1_high,
            control2_low,
            control2_high,
            target_low,
            target_high,
            len,
        );
    }
    Ok(())
}

fn launch_unitary(
    context: &CudaContext,
    buffers: &mut CudaStateBuffers,
    len: usize,
    scratch: &mut Option<CudaStateBuffers>,
    resources: &CudaUnitaryResources,
) -> Result<(), String> {
    let Some(scratch) = scratch.as_mut() else {
        return Err("CUDA unitary scratch buffers were not preallocated".to_owned());
    };
    let address_type = cuda_address_type(context, len, &resources.target_masks)?;
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    // SAFETY: the unitary kernel reads source buffers and writes distinct
    // scratch buffers covering every amplitude before the handles are swapped.
    unsafe {
        apply_unitary_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(buffers.real.clone(), len),
            BufferArg::from_raw_parts(buffers.imag.clone(), len),
            BufferArg::from_raw_parts(scratch.real.clone(), len),
            BufferArg::from_raw_parts(scratch.imag.clone(), len),
            BufferArg::from_raw_parts(resources.matrix_re.clone(), resources.matrix_elements),
            BufferArg::from_raw_parts(resources.matrix_im.clone(), resources.matrix_elements),
            BufferArg::from_raw_parts(resources.masks_low.clone(), resources.arity),
            BufferArg::from_raw_parts(resources.masks_high.clone(), resources.arity),
            len,
            resources.arity,
            resources.dim,
        );
    }
    std::mem::swap(&mut buffers.real, &mut scratch.real);
    std::mem::swap(&mut buffers.imag, &mut scratch.imag);
    Ok(())
}

pub(super) fn launch_z_expectation_contributions(
    context: &CudaContext,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    contributions_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
) -> Result<(), String> {
    let (parity_mask_low, parity_mask_high) = logical_lanes_u64(parity_mask);
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    let address_type = cuda_address_type(context, len, &[])?;

    // SAFETY: all three handles contain `len` f32 values, and each work item
    // writes one distinct contribution slot.
    unsafe {
        z_expectation_contributions_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            parity_mask_low,
            parity_mask_high,
            len,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn launch_general_pauli_expectation_contributions(
    context: &CudaContext,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    contributions_handle: &cubecl::server::Handle,
    flip_mask: u64,
    parity_mask: u64,
    y_count_mod_four: usize,
    len: usize,
) -> Result<(), String> {
    let (flip_mask_low, flip_mask_high) = logical_lanes_u64(flip_mask);
    let (parity_mask_low, parity_mask_high) = logical_lanes_u64(parity_mask);
    let cube_dim = CubeDim::new(context.client(), len);
    let cube_count = calculate_cube_count_elemwise(context.client(), len, cube_dim);
    let address_type = cuda_address_type(context, len, &[])?;

    // SAFETY: input state handles contain `len` f32 values, the contribution
    // handle contains `len` f32 values, and each work item writes one slot.
    unsafe {
        general_pauli_expectation_contributions_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            flip_mask_low,
            flip_mask_high,
            parity_mask_low,
            parity_mask_high,
            y_count_mod_four,
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_pairwise_sum(
    context: &CudaContext,
    contributions_handle: &cubecl::server::Handle,
    stride: usize,
    len: usize,
) -> Result<(), String> {
    let cube_dim = CubeDim::new(context.client(), stride);
    let cube_count = calculate_cube_count_elemwise(context.client(), stride, cube_dim);
    let address_type = cuda_address_type(context, len, &[stride])?;

    // SAFETY: each work item mutates one left-side contribution slot and reads
    // at most one right-side slot within the same `len`-element allocation.
    unsafe {
        pairwise_sum_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            stride,
            len,
        );
    }
    Ok(())
}

pub(super) fn launch_copy_expectation_scalar(
    context: &CudaContext,
    contributions_handle: &cubecl::server::Handle,
    expectations_handle: &cubecl::server::Handle,
    output_index: usize,
) -> Result<(), String> {
    let cube_dim = CubeDim::new(context.client(), 1);
    let cube_count = calculate_cube_count_elemwise(context.client(), 1, cube_dim);
    let address_type = cuda_address_type(context, 1, &[output_index])?;

    // SAFETY: the source has at least one value and the destination is sized
    // for the validated output index.
    unsafe {
        copy_expectation_scalar_kernel::launch_unchecked(
            context.client(),
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(contributions_handle.clone(), 1),
            BufferArg::from_raw_parts(expectations_handle.clone(), output_index + 1),
            output_index,
        );
    }
    Ok(())
}
