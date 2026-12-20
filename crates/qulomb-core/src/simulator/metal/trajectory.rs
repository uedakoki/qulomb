//! Metal execution for QURI-independent stochastic trajectories.

use super::{
    device::{metal_client, sync_client},
    dispatch::{launch_gate, UnitaryScratch},
    readback::checked_readback,
    reduction::launch_pairwise_sum,
    resource::{
        checked_allocation_bytes, create_buffer, create_empty_buffer, logical_usize_lanes,
        preflight_allocation, read_buffer, required_address_type, resource_limits,
        validate_address_type,
    },
    runtime::launch_kernel,
};
use crate::{
    error::CoreError,
    kernels::{
        pauli_expectation::copy_expectation_scalar_kernel,
        probability::probabilities_kernel,
        trajectory::{
            apply_kraus_statevector_kernel, normalize_trajectory_state_kernel,
            sample_trajectory_outcome_kernel, trajectory_probability_tree_leaves_kernel,
            trajectory_probability_tree_level_kernel,
        },
    },
    simulator::{
        cpu::{initialize_rng, next_random},
        trajectory::{validate_request, StochasticRequest, StochasticResult},
        InitialState, PlanBackendKind,
    },
    statevector::try_reserve_vec,
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

struct PreparedOperator {
    real: cubecl::server::Handle,
    imaginary: cubecl::server::Handle,
}

struct PreparedChannel {
    targets: cubecl::server::Handle,
    dimension: usize,
    target_count: usize,
    operators: Vec<PreparedOperator>,
}

/// Execute independent f32 trajectories on Metal and return sparse counts.
///
/// Kraus branch state updates, norm reductions, and terminal outcome selection
/// run on the selected Metal device. Only branch norms and sampled indices are
/// read back; the statevector remains on the device.
///
/// # Errors
///
/// Returns an error for invalid request data, unsupported precision or gates,
/// checked-size overflow, resource allocation failure, unavailable Metal, or
/// backend execution failure. The function never falls back to the CPU.
pub fn run_trajectory(request: StochasticRequest<'_>) -> Result<StochasticResult, CoreError> {
    if request.shots == 0 {
        return Ok(StochasticResult::from_counts(Vec::new()));
    }
    let shots = usize::try_from(request.shots).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "trajectory shot count conversion",
    })?;
    let len = validate_request(&request, PlanBackendKind::MetalShots)?;
    let state_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<f32>(),
        "Metal trajectory state plane bytes",
    )?;
    let tree_elements = len.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
        operation: "Metal trajectory probability tree element count",
    })?;
    let tree_bytes = checked_allocation_bytes(
        tree_elements,
        std::mem::size_of::<f32>(),
        "Metal trajectory probability tree bytes",
    )?;
    let count_capacity = shots.min(len);
    let count_bytes = checked_allocation_bytes(
        count_capacity,
        std::mem::size_of::<(u64, u64)>(),
        "Metal trajectory result count bytes",
    )?;
    let mut counts = Vec::new();
    counts.try_reserve_exact(count_capacity).map_err(|error| {
        CoreError::ResourceAllocationFailed {
            requested_bytes: count_bytes,
            message: error.to_string(),
        }
    })?;

    let (initial_re, initial_im) = initial_state_parts(request.options.initial_state, len)?;
    let client = metal_client()?;
    let limits = resource_limits(&client)?;
    for bytes in [
        state_bytes,
        state_bytes,
        state_bytes,
        state_bytes,
        state_bytes,
        state_bytes,
        state_bytes,
        tree_bytes,
        std::mem::size_of::<f32>(),
        std::mem::size_of::<u64>(),
    ] {
        preflight_allocation(bytes, limits)?;
    }
    let needs_unitary_scratch = request.circuit.gates().iter().any(
        |gate| matches!(gate, crate::gate::Gate::UnitaryMatrix(matrix) if matrix.targets().len() >= 3),
    );
    if needs_unitary_scratch {
        preflight_allocation(state_bytes, limits)?;
        preflight_allocation(state_bytes, limits)?;
    }
    let initial_re_handle = create_buffer(&client, f32::as_bytes(&initial_re))?;
    let initial_im_handle = create_buffer(&client, f32::as_bytes(&initial_im))?;
    let mut state_re = create_empty_buffer(&client, state_bytes)?;
    let mut state_im = create_empty_buffer(&client, state_bytes)?;
    let mut scratch_re = create_empty_buffer(&client, state_bytes)?;
    let mut scratch_im = create_empty_buffer(&client, state_bytes)?;
    let contributions = create_empty_buffer(&client, state_bytes)?;
    let probability_tree = create_empty_buffer(&client, tree_bytes)?;
    let scalar = create_empty_buffer(&client, std::mem::size_of::<f32>())?;
    let outcome = create_empty_buffer(&client, std::mem::size_of::<u64>())?;
    let channels = prepare_channels(&client, &request, limits)?;
    let mut rng = initialize_rng(request.seed)?;
    let mut unitary_scratch = if needs_unitary_scratch {
        Some(UnitaryScratch {
            re: create_empty_buffer(&client, state_bytes)?,
            im: create_empty_buffer(&client, state_bytes)?,
        })
    } else {
        None
    };

    for _ in 0..shots {
        launch_copy_state(
            &client,
            &initial_re_handle,
            &initial_im_handle,
            &mut state_re,
            &mut state_im,
            len,
        )?;
        let mut application_index = 0usize;
        for boundary in 0..=request.circuit.gates().len() {
            while let Some(application) = request.applications.get(application_index) {
                if application.after_gate() != boundary {
                    break;
                }
                let channel = channels.get(application_index).ok_or_else(|| {
                    CoreError::BackendExecutionFailed(
                        "Metal trajectory channel preparation is incomplete".to_owned(),
                    )
                })?;
                apply_channel(
                    &client,
                    &mut state_re,
                    &mut state_im,
                    &mut scratch_re,
                    &mut scratch_im,
                    &contributions,
                    &scalar,
                    channel,
                    len,
                    &mut rng,
                )?;
                application_index += 1;
            }
            if let Some(gate) = request.circuit.gates().get(boundary) {
                launch_gate(
                    &client,
                    &mut state_re,
                    &mut state_im,
                    len,
                    gate,
                    &mut unitary_scratch,
                )?;
            }
        }
        let threshold = next_random(&mut rng) as f32;
        launch_terminal_sample(
            &client,
            &state_re,
            &state_im,
            &probability_tree,
            &outcome,
            len,
            tree_elements,
            threshold,
        )?;
        sync_client(&client, &[&outcome])?;
        let encoded = read_buffer(&client, outcome.clone())?;
        let selected = checked_readback::<u64>(&encoded, 1, "Metal trajectory outcome")?[0];
        let selected_index = usize::try_from(selected).map_err(|_| {
            CoreError::BackendExecutionFailed(
                "Metal trajectory terminal sampler returned an invalid outcome".to_owned(),
            )
        })?;
        if selected_index >= len {
            return Err(CoreError::BackendExecutionFailed(
                "Metal trajectory terminal sampler found no nonzero outcome".to_owned(),
            ));
        }
        increment_count(&mut counts, selected)?;
    }

    Ok(StochasticResult::from_counts(counts))
}

fn initial_state_parts(
    initial: InitialState<'_>,
    len: usize,
) -> Result<(Vec<f32>, Vec<f32>), CoreError> {
    let mut real = try_reserve_vec::<f32>(len)?;
    let mut imaginary = try_reserve_vec::<f32>(len)?;
    real.resize(len, 0.0);
    imaginary.resize(len, 0.0);
    match initial {
        InitialState::Zero => real[0] = 1.0,
        InitialState::Basis(index) => real[index] = 1.0,
        InitialState::F32StateVector { re, im } => {
            real.copy_from_slice(re);
            imaginary.copy_from_slice(im);
        }
        InitialState::F64StateVector { .. } => {
            return Err(CoreError::BackendExecutionFailed(
                "validated Metal trajectory has f64 initial state".to_owned(),
            ));
        }
    }
    Ok((real, imaginary))
}

fn prepare_channels(
    client: &Client,
    request: &StochasticRequest<'_>,
    limits: super::resource::MetalResourceLimits,
) -> Result<Vec<PreparedChannel>, CoreError> {
    let mut channels = try_reserve_vec::<PreparedChannel>(request.applications.len())?;
    for application in request.applications {
        let channel = application.channel();
        let target_bytes = checked_allocation_bytes(
            channel.targets().len(),
            std::mem::size_of::<u32>(),
            "Metal trajectory target descriptor bytes",
        )?;
        preflight_allocation(target_bytes.max(std::mem::size_of::<u32>()), limits)?;
        let mut targets = try_reserve_vec::<u32>(channel.targets().len())?;
        for &target in channel.targets() {
            targets.push(
                u32::try_from(target).map_err(|_| CoreError::ResourceSizeOverflow {
                    operation: "Metal trajectory target descriptor conversion",
                })?,
            );
        }
        let target_handle = create_buffer(client, u32::as_bytes(&targets))?;
        let matrix_len = channel.dimension().checked_mul(channel.dimension()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "Metal trajectory Kraus matrix element count",
            },
        )?;
        let matrix_bytes = checked_allocation_bytes(
            matrix_len,
            std::mem::size_of::<f32>(),
            "Metal trajectory Kraus matrix plane bytes",
        )?;
        preflight_allocation(matrix_bytes, limits)?;
        let mut operators = try_reserve_vec::<PreparedOperator>(channel.operators().len())?;
        for operator in channel.operators() {
            let mut real = try_reserve_vec::<f32>(matrix_len)?;
            let mut imaginary = try_reserve_vec::<f32>(matrix_len)?;
            real.extend(operator.real().iter().map(|value| *value as f32));
            imaginary.extend(operator.imaginary().iter().map(|value| *value as f32));
            operators.push(PreparedOperator {
                real: create_buffer(client, f32::as_bytes(&real))?,
                imaginary: create_buffer(client, f32::as_bytes(&imaginary))?,
            });
        }
        channels.push(PreparedChannel {
            targets: target_handle,
            dimension: channel.dimension(),
            target_count: channel.targets().len(),
            operators,
        });
    }
    Ok(channels)
}

#[allow(clippy::too_many_arguments)]
fn apply_channel(
    client: &Client,
    state_re: &mut cubecl::server::Handle,
    state_im: &mut cubecl::server::Handle,
    scratch_re: &mut cubecl::server::Handle,
    scratch_im: &mut cubecl::server::Handle,
    contributions: &cubecl::server::Handle,
    scalar: &cubecl::server::Handle,
    prepared: &PreparedChannel,
    len: usize,
    rng: &mut u64,
) -> Result<(), CoreError> {
    let mut probabilities = try_reserve_vec::<f64>(prepared.operators.len())?;
    let mut total = 0.0f64;
    for operator in &prepared.operators {
        launch_kraus(
            client,
            state_re,
            state_im,
            scratch_re,
            scratch_im,
            operator,
            &prepared.targets,
            len,
            prepared.dimension,
            prepared.target_count,
        )?;
        let probability = f64::from(device_norm(
            client,
            scratch_re,
            scratch_im,
            contributions,
            scalar,
            len,
        )?);
        if !probability.is_finite() || probability < 0.0 {
            return Err(CoreError::BackendExecutionFailed(
                "Metal trajectory produced an invalid Kraus branch probability".to_owned(),
            ));
        }
        total += probability;
        probabilities.push(probability);
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "Metal trajectory channel produced no nonzero Kraus branch".to_owned(),
        ));
    }
    let threshold = next_random(rng) * total;
    let mut cumulative = 0.0;
    let mut selected = None;
    for (index, probability) in probabilities.iter().enumerate() {
        cumulative += probability;
        if *probability > 0.0 && threshold < cumulative {
            selected = Some(index);
            break;
        }
    }
    let selected = selected
        .or_else(|| probabilities.iter().rposition(|value| *value > 0.0))
        .ok_or_else(|| {
            CoreError::BackendExecutionFailed(
                "Metal trajectory failed to select a nonzero Kraus branch".to_owned(),
            )
        })?;
    let operator = prepared.operators.get(selected).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "Metal trajectory selected an invalid Kraus branch".to_owned(),
        )
    })?;
    launch_kraus(
        client,
        state_re,
        state_im,
        scratch_re,
        scratch_im,
        operator,
        &prepared.targets,
        len,
        prepared.dimension,
        prepared.target_count,
    )?;
    let measured_probability = f64::from(device_norm(
        client,
        scratch_re,
        scratch_im,
        contributions,
        scalar,
        len,
    )?);
    if !measured_probability.is_finite() || measured_probability <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "Metal trajectory selected a zero-norm Kraus branch".to_owned(),
        ));
    }
    let inverse_norm = (1.0 / measured_probability.sqrt()) as f32;
    launch_normalize(client, scratch_re, scratch_im, len, inverse_norm)?;
    std::mem::swap(state_re, scratch_re);
    std::mem::swap(state_im, scratch_im);
    Ok(())
}

fn launch_copy_state(
    client: &Client,
    initial_re: &cubecl::server::Handle,
    initial_im: &cubecl::server::Handle,
    state_re: &mut cubecl::server::Handle,
    state_im: &mut cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    // A zero-target identity matrix would add needless runtime work; use two
    // same-length device copies through a tiny inline CubeCL kernel below.
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(len.saturating_sub(1))]);
    validate_address_type(client, address_type)?;
    // SAFETY: All four buffers are distinct allocations sized for `len` f32
    // values, and the validated launch covers each state index exactly once.
    launch_kernel("metal trajectory state reset launch failed", || unsafe {
        copy_trajectory_state_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(initial_re.clone(), len),
            BufferArg::from_raw_parts(initial_im.clone(), len),
            BufferArg::from_raw_parts(state_re.clone(), len),
            BufferArg::from_raw_parts(state_im.clone(), len),
            len,
        );
    })
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn copy_trajectory_state_kernel(
    initial_re: &[f32],
    initial_im: &[f32],
    state_re: &mut [f32],
    state_im: &mut [f32],
    len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }
    state_re[index] = initial_re[index];
    state_im[index] = initial_im[index];
}

// Keep each checked device buffer and launch dimension explicit at this
// CubeCL boundary; these arguments match the kernel's distinct inputs.
#[allow(clippy::too_many_arguments)]
fn launch_kraus(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    output_re: &cubecl::server::Handle,
    output_im: &cubecl::server::Handle,
    operator: &PreparedOperator,
    targets: &cubecl::server::Handle,
    len: usize,
    dimension: usize,
    target_count: usize,
) -> Result<(), CoreError> {
    let matrix_len = dimension
        .checked_mul(dimension)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal trajectory Kraus matrix element count",
        })?;
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    // The kernel's guard also consumes len as a scalar, not len - 1.
    let address_type = required_address_type(len.max(matrix_len), &[]);
    validate_address_type(client, address_type)?;
    // SAFETY: State planes and output planes each contain `len` f32 values;
    // operator planes contain `matrix_len` values and targets contain
    // `target_count` entries. Inputs and outputs are separate allocations,
    // dimensions derive from the prepared channel, and the address type is
    // validated for every indexed array.
    launch_kernel("metal trajectory Kraus kernel launch failed", || unsafe {
        apply_kraus_statevector_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), len),
            BufferArg::from_raw_parts(state_im.clone(), len),
            BufferArg::from_raw_parts(output_re.clone(), len),
            BufferArg::from_raw_parts(output_im.clone(), len),
            BufferArg::from_raw_parts(operator.real.clone(), matrix_len),
            BufferArg::from_raw_parts(operator.imaginary.clone(), matrix_len),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            len,
            dimension,
            target_count,
        );
    })
}

fn device_norm(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    contributions: &cubecl::server::Handle,
    scalar: &cubecl::server::Handle,
    len: usize,
) -> Result<f32, CoreError> {
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(len.saturating_sub(1))]);
    validate_address_type(client, address_type)?;
    // SAFETY: The two state planes and the distinct contribution buffer each
    // contain `len` f32 values; the validated launch covers every index once.
    launch_kernel("metal trajectory norm kernel launch failed", || unsafe {
        probabilities_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), len),
            BufferArg::from_raw_parts(state_im.clone(), len),
            BufferArg::from_raw_parts(contributions.clone(), len),
            len,
        );
    })?;
    let mut stride = len / 2;
    while stride > 0 {
        launch_pairwise_sum(client, contributions, stride, len)?;
        stride /= 2;
    }
    launch_copy_norm(client, contributions, scalar, len)?;
    sync_client(client, &[scalar])?;
    let encoded = read_buffer(client, scalar.clone())?;
    Ok(checked_readback::<f32>(&encoded, 1, "Metal trajectory branch norm")?[0])
}

fn launch_copy_norm(
    client: &Client,
    contributions: &cubecl::server::Handle,
    scalar: &cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, 1);
    let cube_count = calculate_cube_count_elemwise(client, 1, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(0)]);
    validate_address_type(client, address_type)?;
    // SAFETY: The source has `len` values, the destination has one value, and
    // the one-item launch reads source index zero and writes destination zero.
    launch_kernel("metal trajectory norm scalar launch failed", || unsafe {
        copy_expectation_scalar_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(contributions.clone(), len),
            BufferArg::from_raw_parts(scalar.clone(), 1),
            0usize,
        );
    })
}

fn launch_normalize(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    len: usize,
    inverse_norm: f32,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(len.saturating_sub(1))]);
    validate_address_type(client, address_type)?;
    // SAFETY: The distinct real and imaginary state planes each contain `len`
    // values, and each validated work item updates its own amplitude index.
    launch_kernel("metal trajectory normalization launch failed", || unsafe {
        normalize_trajectory_state_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), len),
            BufferArg::from_raw_parts(state_im.clone(), len),
            len,
            inverse_norm,
        );
    })
}

// Keep the separately sized buffers and stage dimensions explicit at this
// CubeCL launch boundary.
#[allow(clippy::too_many_arguments)]
fn launch_terminal_sample(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    probability_tree: &cubecl::server::Handle,
    outcome: &cubecl::server::Handle,
    len: usize,
    tree_elements: usize,
    threshold: f32,
) -> Result<(), CoreError> {
    let leaves_cube_dim = CubeDim::new(client, len);
    let leaves_cube_count = calculate_cube_count_elemwise(client, len, leaves_cube_dim);
    let address_type = required_address_type(
        tree_elements,
        &[logical_usize_lanes(tree_elements.saturating_sub(1))],
    );
    validate_address_type(client, address_type)?;
    launch_kernel(
        "metal trajectory probability leaves launch failed",
        // SAFETY: The state planes contain `len` values and the distinct tree
        // contains `tree_elements == 2 * len`; each leaf work item writes one
        // in-range leaf at `len + index`.
        || unsafe {
            trajectory_probability_tree_leaves_kernel::launch_unchecked(
                client,
                leaves_cube_count,
                leaves_cube_dim,
                address_type,
                BufferArg::from_raw_parts(state_re.clone(), len),
                BufferArg::from_raw_parts(state_im.clone(), len),
                BufferArg::from_raw_parts(probability_tree.clone(), tree_elements),
                len,
            );
        },
    )?;
    let mut node_count = len / 2;
    while node_count > 0 {
        let cube_dim = CubeDim::new(client, node_count);
        let cube_count = calculate_cube_count_elemwise(client, node_count, cube_dim);
        let address_type = required_address_type(
            tree_elements,
            &[logical_usize_lanes(tree_elements.saturating_sub(1))],
        );
        validate_address_type(client, address_type)?;
        let node_start = node_count;
        launch_kernel(
            "metal trajectory probability tree reduction launch failed",
            // SAFETY: The tree has `2 * len` elements. Here `node_start` equals
            // `node_count`, so each work item writes a unique parent while reading
            // its two in-range children; the address type covers the whole tree.
            || unsafe {
                trajectory_probability_tree_level_kernel::launch_unchecked(
                    client,
                    cube_count,
                    cube_dim,
                    address_type,
                    BufferArg::from_raw_parts(probability_tree.clone(), tree_elements),
                    node_start,
                    node_count,
                );
            },
        )?;
        node_count /= 2;
    }

    let cube_dim = CubeDim::new(client, 1);
    let cube_count = calculate_cube_count_elemwise(client, 1, cube_dim);
    let address_type = required_address_type(
        tree_elements,
        &[logical_usize_lanes(tree_elements.saturating_sub(1))],
    );
    validate_address_type(client, address_type)?;
    launch_kernel(
        "metal trajectory terminal sampling launch failed",
        // SAFETY: The one-item kernel reads within the `2 * len` tree and writes
        // the single-element outcome buffer; the address type covers the tree.
        || unsafe {
            sample_trajectory_outcome_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(probability_tree.clone(), tree_elements),
                BufferArg::from_raw_parts(outcome.clone(), 1),
                len,
                threshold,
            );
        },
    )
}

fn increment_count(counts: &mut Vec<(u64, u64)>, outcome: u64) -> Result<(), CoreError> {
    match counts.binary_search_by_key(&outcome, |(index, _)| *index) {
        Ok(index) => {
            counts[index].1 =
                counts[index]
                    .1
                    .checked_add(1)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "Metal trajectory outcome count",
                    })?;
        }
        Err(index) => counts.insert(index, (outcome, 1)),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_trajectory_rejects_f64_before_device_lookup() -> Result<(), Box<dyn std::error::Error>>
    {
        let circuit = crate::circuit::CircuitBuilder::new(1)?.build()?;
        let request = StochasticRequest {
            circuit: &circuit,
            options: crate::simulator::RunOptions {
                precision: crate::statevector::Precision::F64,
                initial_state: InitialState::Zero,
            },
            applications: &[],
            shots: 1,
            seed: Some(1),
        };
        assert!(matches!(
            run_trajectory(request),
            Err(CoreError::UnsupportedCapability(
                "unsupported precision for device: metal does not support f64"
            ))
        ));
        Ok(())
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal runtime"]
    fn metal_trajectory_terminal_sampling_retains_small_probability_tail(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let len = 1usize << 20;
        let tail_amplitude = (0.01_f64 / (len - 1) as f64).sqrt() as f32;
        let mut real = vec![tail_amplitude; len];
        real[0] = 0.99_f64.sqrt() as f32;
        let norm = real
            .iter()
            .map(|amplitude| f64::from(*amplitude * *amplitude))
            .sum::<f64>();
        let scale = (1.0 / norm.sqrt()) as f32;
        real.iter_mut().for_each(|amplitude| *amplitude *= scale);
        let imaginary = vec![0.0; len];
        let threshold = 0.995_f32;

        let total = real
            .iter()
            .map(|amplitude| f64::from(*amplitude * *amplitude))
            .sum::<f64>();
        let target = f64::from(threshold) * total;
        let mut cumulative = 0.0;
        let expected = real
            .iter()
            .position(|amplitude| {
                cumulative += f64::from(*amplitude * *amplitude);
                target < cumulative
            })
            .ok_or_else(|| std::io::Error::other("CPU f64 oracle selects a positive outcome"))?;
        assert!(expected > 0, "oracle threshold must land in the tail");

        let client = metal_client()?;
        let real_handle = create_buffer(&client, f32::as_bytes(&real))?;
        let imaginary_handle = create_buffer(&client, f32::as_bytes(&imaginary))?;
        let tree_elements = len * 2;
        let probability_tree =
            create_empty_buffer(&client, tree_elements * std::mem::size_of::<f32>())?;
        let outcome = create_empty_buffer(&client, std::mem::size_of::<u64>())?;
        launch_terminal_sample(
            &client,
            &real_handle,
            &imaginary_handle,
            &probability_tree,
            &outcome,
            len,
            tree_elements,
            threshold,
        )?;
        sync_client(&client, &[&outcome])?;
        let encoded = read_buffer(&client, outcome)?;
        let actual = checked_readback::<u64>(&encoded, 1, "Metal trajectory outcome")?
            .first()
            .copied()
            .ok_or_else(|| std::io::Error::other("one outcome"))?;
        assert_eq!(actual, expected as u64);
        Ok(())
    }
}
