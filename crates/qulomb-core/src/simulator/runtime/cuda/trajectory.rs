//! Native CUDA execution for QURI-independent stochastic trajectories.

use crate::{
    error::CoreError,
    simulator::{
        cpu::{initialize_rng, next_random},
        trajectory::{select_branch, validate_request, StochasticRequest, StochasticResult},
        InitialState, PlanBackendKind,
    },
    statevector::try_reserve_vec,
};
use cubecl::server::Handle;

use super::super::{catch_stage, LifecycleStage};
use super::{
    execution::{self, sync_client},
    kernels, resource, CudaContext, CudaDispatch,
};

struct ChannelLayout {
    targets: Vec<u32>,
    dimension: usize,
    matrix_len: usize,
    operator_count: usize,
    target_bytes: usize,
    matrix_bytes: usize,
}

struct PreparedOperator {
    real: Handle,
    imaginary: Handle,
}

struct PreparedChannel {
    targets: Handle,
    dimension: usize,
    target_count: usize,
    operators: Vec<PreparedOperator>,
}

struct TrajectorySizing {
    len: usize,
    state_plane_bytes: usize,
    tree_bytes: usize,
    scalar_bytes: usize,
    outcome_bytes: usize,
    count_capacity: usize,
    count_bytes: usize,
    max_operator_count: usize,
    needs_unitary_scratch: bool,
}

impl CudaDispatch {
    pub(in crate::simulator::runtime) fn run_trajectory(
        self,
        request: StochasticRequest<'_>,
    ) -> Result<StochasticResult, CoreError> {
        run_cuda_trajectory(self, request)
    }
}

fn run_cuda_trajectory(
    dispatch: CudaDispatch,
    request: StochasticRequest<'_>,
) -> Result<StochasticResult, CoreError> {
    if request.shots == 0 {
        return Ok(StochasticResult::from_counts(Vec::new()));
    }
    let shots = usize::try_from(request.shots).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "trajectory shot count conversion",
    })?;
    let len = validate_request(&request, PlanBackendKind::CudaDirect)?;
    execution::validate_f32_gates(request.circuit.n_qubits(), request.circuit.gates())?;

    let channel_layouts = prepare_channel_layouts(&request)?;
    let sizing = checked_sizing(&request, len, shots, &channel_layouts)?;
    let (initial_re, initial_im) = initial_state_parts(request.options.initial_state, len)?;
    let mut counts = Vec::new();
    counts
        .try_reserve_exact(sizing.count_capacity)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: sizing.count_bytes,
            message: error.to_string(),
        })?;
    let mut probabilities = try_reserve_vec::<f64>(sizing.max_operator_count)?;
    probabilities.resize(sizing.max_operator_count, 0.0);

    let context = dispatch.initialize_client()?;
    preflight_device_allocations(&context, &request, &sizing, &channel_layouts)?;

    let state_bytes = resource::state_buffers_bytes(len)?;
    let initial = resource::catch_resource_stage(state_bytes, || {
        resource::CudaStateBuffers::initialize_from_parts(&context, &initial_re, &initial_im)
    })?;
    drop((initial_re, initial_im));
    let mut state = allocate_state(&context, len, state_bytes)?;
    let mut scratch = allocate_state(&context, len, state_bytes)?;
    let contributions = allocate_buffer(&context, sizing.state_plane_bytes)?;
    let probability_tree = allocate_buffer(&context, sizing.tree_bytes)?;
    let scalar = allocate_buffer(&context, sizing.scalar_bytes)?;
    let outcome = allocate_buffer(&context, sizing.outcome_bytes)?;
    let mut unitary_scratch = if sizing.needs_unitary_scratch {
        Some(allocate_state(&context, len, state_bytes)?)
    } else {
        None
    };
    let channels = upload_channels(&context, &request, &channel_layouts)?;
    let mut rng = initialize_rng(request.seed)?;

    for _ in 0..shots {
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_restore_trajectory_state(&context, &initial, &state, len)
        })?;
        let mut application_index = 0usize;
        for boundary in 0..=request.circuit.gates().len() {
            while let Some(application) = request.applications.get(application_index) {
                if application.after_gate() != boundary {
                    break;
                }
                let channel = channels.get(application_index).ok_or_else(|| {
                    CoreError::BackendExecutionFailed(
                        "CUDA trajectory channel preparation is incomplete".to_owned(),
                    )
                })?;
                apply_channel(
                    &context,
                    &mut state,
                    &mut scratch,
                    &contributions,
                    &scalar,
                    channel,
                    len,
                    &mut probabilities,
                    &mut rng,
                )?;
                application_index += 1;
            }
            if let Some(gate) = request.circuit.gates().get(boundary) {
                kernels::execute_prepared_gate(
                    &context,
                    &mut state,
                    len,
                    gate,
                    &mut unitary_scratch,
                )?;
            }
        }

        let threshold = next_random(&mut rng) as f32;
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_trajectory_probability_tree_leaves(
                &context,
                &state,
                &probability_tree,
                len,
            )?;
            let mut node_count = len / 2;
            while node_count > 0 {
                kernels::launch_trajectory_probability_tree_level(
                    &context,
                    &probability_tree,
                    len,
                    node_count,
                    node_count,
                )?;
                node_count /= 2;
            }
            kernels::launch_sample_trajectory_outcome(
                &context,
                &probability_tree,
                &outcome,
                len,
                threshold,
            )
        })?;
        sync_client(&context, &[&outcome])?;
        let selected = read_u64_scalar(&context, &outcome, "CUDA trajectory outcome")?;
        let selected_index = usize::try_from(selected).map_err(|_| {
            CoreError::BackendExecutionFailed(
                "CUDA trajectory sampler returned an invalid outcome".to_owned(),
            )
        })?;
        if selected_index >= len {
            return Err(CoreError::BackendExecutionFailed(
                "CUDA trajectory sampler found no positive finite outcome".to_owned(),
            ));
        }
        increment_count(&mut counts, selected)?;
    }

    Ok(StochasticResult::from_counts(counts))
}

fn checked_sizing(
    request: &StochasticRequest<'_>,
    len: usize,
    shots: usize,
    channels: &[ChannelLayout],
) -> Result<TrajectorySizing, CoreError> {
    let state_plane_bytes = resource::state_component_bytes(len)?;
    let tree_elements = len.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
        operation: "CUDA trajectory probability tree element count",
    })?;
    let tree_bytes = checked_bytes::<f32>(tree_elements, "CUDA trajectory probability tree bytes")?;
    let count_capacity = shots.min(len);
    let count_bytes =
        checked_bytes::<(u64, u64)>(count_capacity, "CUDA trajectory result count bytes")?;
    let max_operator_count = request
        .applications
        .iter()
        .map(|application| application.channel().operators().len())
        .max()
        .unwrap_or(0);
    let branch_bytes = checked_bytes::<f64>(
        max_operator_count,
        "CUDA trajectory branch probability bytes",
    )?;
    let initial_host_bytes =
        state_plane_bytes
            .checked_mul(2)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA trajectory initial host planes",
            })?;
    let needs_unitary_scratch = request.circuit.gates().iter().any(
        |gate| matches!(gate, crate::gate::Gate::UnitaryMatrix(matrix) if matrix.targets().len() >= 2),
    );

    // Check aggregate arithmetic while keeping the device limit per allocation;
    // CubeCL exposes max_page_size, not a reliable total free-memory estimate.
    let mut device_bytes = 0usize;
    for bytes in [
        state_plane_bytes,
        state_plane_bytes,
        state_plane_bytes,
        state_plane_bytes,
        state_plane_bytes,
        state_plane_bytes,
        state_plane_bytes,
        if needs_unitary_scratch {
            state_plane_bytes
        } else {
            0
        },
        if needs_unitary_scratch {
            state_plane_bytes
        } else {
            0
        },
        tree_bytes,
        std::mem::size_of::<f32>(),
        std::mem::size_of::<u64>(),
    ] {
        device_bytes = checked_add(
            device_bytes,
            bytes,
            "CUDA trajectory device allocation total",
        )?;
    }
    let mut matrix_host_bytes = 0usize;
    let mut target_host_bytes = 0usize;
    let mut target_upload_bytes = 0usize;
    for channel in channels {
        target_host_bytes = checked_add(
            target_host_bytes,
            channel.target_bytes,
            "CUDA trajectory target descriptor host bytes",
        )?;
        target_upload_bytes = target_upload_bytes.max(channel.target_bytes);
        device_bytes = checked_add(
            device_bytes,
            channel.target_bytes,
            "CUDA trajectory device allocation total",
        )?;
        let operator_device_bytes = channel
            .matrix_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_mul(channel.operator_count))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA trajectory channel device allocation total",
            })?;
        device_bytes = checked_add(
            device_bytes,
            operator_device_bytes,
            "CUDA trajectory device allocation total",
        )?;
        matrix_host_bytes = matrix_host_bytes.max(channel.matrix_bytes.checked_mul(3).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "CUDA trajectory matrix conversion host bytes",
            },
        )?);
    }
    let mut max_unitary_resources = 0usize;
    for gate in request.circuit.gates() {
        if let crate::gate::Gate::UnitaryMatrix(matrix) = gate {
            if matrix.targets().len() >= 2 {
                let mut gate_bytes = 0usize;
                for bytes in resource::unitary_resource_allocation_bytes(matrix.targets().len())? {
                    gate_bytes =
                        checked_add(gate_bytes, bytes, "CUDA trajectory gate allocation total")?;
                }
                max_unitary_resources = max_unitary_resources.max(gate_bytes);
            }
        }
    }
    device_bytes = checked_add(
        device_bytes,
        max_unitary_resources,
        "CUDA trajectory peak device allocation total",
    )?;
    let retained_host_bytes = count_bytes
        .checked_add(branch_bytes)
        .and_then(|bytes| bytes.checked_add(target_host_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA trajectory host allocation total",
        })?;
    let initialization_host_bytes = retained_host_bytes.checked_add(initial_host_bytes).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "CUDA trajectory initialization host allocation total",
        },
    )?;
    let channel_upload_host_bytes = retained_host_bytes
        .checked_add(target_upload_bytes)
        .and_then(|bytes| bytes.checked_add(matrix_host_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA trajectory upload host allocation total",
        })?;
    let host_bytes = initialization_host_bytes.max(channel_upload_host_bytes);
    let _checked_peak_bytes =
        device_bytes
            .checked_add(host_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA trajectory peak allocation total",
            })?;

    Ok(TrajectorySizing {
        len,
        state_plane_bytes,
        tree_bytes,
        scalar_bytes: std::mem::size_of::<f32>(),
        outcome_bytes: std::mem::size_of::<u64>(),
        count_capacity,
        count_bytes,
        max_operator_count,
        needs_unitary_scratch,
    })
}

fn prepare_channel_layouts(
    request: &StochasticRequest<'_>,
) -> Result<Vec<ChannelLayout>, CoreError> {
    let mut layouts = try_reserve_vec::<ChannelLayout>(request.applications.len())?;
    for application in request.applications {
        let channel = application.channel();
        let target_bytes = checked_bytes::<u32>(
            channel.targets().len(),
            "CUDA trajectory target descriptor bytes",
        )?;
        let mut targets = try_reserve_vec::<u32>(channel.targets().len())?;
        for &target in channel.targets() {
            targets.push(u32::try_from(target).map_err(|_| {
                CoreError::UnsupportedCapability("CUDA trajectory target indices must fit in u32")
            })?);
        }
        let matrix_len = channel.dimension().checked_mul(channel.dimension()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "CUDA trajectory Kraus matrix element count",
            },
        )?;
        let matrix_bytes =
            checked_bytes::<f32>(matrix_len, "CUDA trajectory Kraus matrix plane bytes")?;
        for operator in channel.operators() {
            if operator.real().len() != matrix_len || operator.imaginary().len() != matrix_len {
                return Err(CoreError::BackendExecutionFailed(
                    "validated CUDA trajectory Kraus matrix has an unexpected shape".to_owned(),
                ));
            }
        }
        layouts.push(ChannelLayout {
            targets,
            dimension: channel.dimension(),
            matrix_len,
            operator_count: channel.operators().len(),
            target_bytes,
            matrix_bytes,
        });
    }
    Ok(layouts)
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
                "validated CUDA trajectory has f64 initial state".to_owned(),
            ));
        }
    }
    Ok((real, imaginary))
}

fn preflight_device_allocations(
    context: &CudaContext,
    request: &StochasticRequest<'_>,
    sizing: &TrajectorySizing,
    channels: &[ChannelLayout],
) -> Result<(), CoreError> {
    execution::preflight_device_allocations(context, sizing.len, request.circuit.gates())?;
    let limit_bytes = resource::max_allocation_bytes(context)?;
    for bytes in [
        sizing.state_plane_bytes,
        sizing.tree_bytes,
        sizing.scalar_bytes,
        sizing.outcome_bytes,
    ] {
        resource::preflight_allocation(bytes, limit_bytes)?;
    }
    for channel in channels {
        resource::preflight_allocation(channel.target_bytes, limit_bytes)?;
        if channel.operator_count > 0 {
            resource::preflight_allocation(channel.matrix_bytes, limit_bytes)?;
        }
    }
    Ok(())
}

fn allocate_state(
    context: &CudaContext,
    len: usize,
    bytes: usize,
) -> Result<resource::CudaStateBuffers, CoreError> {
    resource::catch_resource_stage(bytes, || {
        resource::CudaStateBuffers::allocate_empty(context, len)
    })
}

fn allocate_buffer(context: &CudaContext, bytes: usize) -> Result<Handle, CoreError> {
    resource::catch_resource_stage(bytes, || resource::allocate_empty(context, bytes))
}

fn upload_channels(
    context: &CudaContext,
    request: &StochasticRequest<'_>,
    layouts: &[ChannelLayout],
) -> Result<Vec<PreparedChannel>, CoreError> {
    let mut channels = try_reserve_vec::<PreparedChannel>(layouts.len())?;
    for (application, layout) in request.applications.iter().zip(layouts) {
        let channel = application.channel();
        let targets = resource::catch_resource_stage(layout.target_bytes, || {
            resource::upload_u32(context, &layout.targets)
        })?;
        let mut operators = try_reserve_vec::<PreparedOperator>(channel.operators().len())?;
        for operator in channel.operators() {
            let mut real = try_reserve_vec::<f32>(layout.matrix_len)?;
            let mut imaginary = try_reserve_vec::<f32>(layout.matrix_len)?;
            real.extend(operator.real().iter().map(|value| *value as f32));
            imaginary.extend(operator.imaginary().iter().map(|value| *value as f32));
            let real_handle = resource::catch_resource_stage(layout.matrix_bytes, || {
                resource::upload_f32(context, &real)
            })?;
            let imaginary_handle = resource::catch_resource_stage(layout.matrix_bytes, || {
                resource::upload_f32(context, &imaginary)
            })?;
            operators.push(PreparedOperator {
                real: real_handle,
                imaginary: imaginary_handle,
            });
        }
        channels.push(PreparedChannel {
            targets,
            dimension: layout.dimension,
            target_count: layout.targets.len(),
            operators,
        });
    }
    Ok(channels)
}

#[allow(clippy::too_many_arguments)]
fn apply_channel(
    context: &CudaContext,
    state: &mut resource::CudaStateBuffers,
    scratch: &mut resource::CudaStateBuffers,
    contributions: &Handle,
    scalar: &Handle,
    channel: &PreparedChannel,
    len: usize,
    probabilities: &mut [f64],
    rng: &mut u64,
) -> Result<(), CoreError> {
    let probabilities = probabilities
        .get_mut(..channel.operators.len())
        .ok_or_else(|| {
            CoreError::BackendExecutionFailed(
                "CUDA trajectory branch probability scratch is smaller than planned".to_owned(),
            )
        })?;
    for (operator, probability) in channel.operators.iter().zip(probabilities.iter_mut()) {
        launch_kraus(context, state, scratch, operator, channel, len)?;
        *probability = f64::from(device_norm(context, scratch, contributions, scalar, len)?);
    }
    let selected = select_branch(probabilities, rng)?;
    let operator = channel.operators.get(selected).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "CUDA trajectory selected an invalid Kraus branch".to_owned(),
        )
    })?;
    launch_kraus(context, state, scratch, operator, channel, len)?;
    let measured_probability = probabilities[selected];
    let inverse_norm = (1.0 / measured_probability.sqrt()) as f32;
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_normalize_trajectory_state(context, scratch, len, inverse_norm)
    })?;
    std::mem::swap(state, scratch);
    Ok(())
}

fn launch_kraus(
    context: &CudaContext,
    state: &resource::CudaStateBuffers,
    output: &resource::CudaStateBuffers,
    operator: &PreparedOperator,
    channel: &PreparedChannel,
    len: usize,
) -> Result<(), CoreError> {
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_apply_kraus_statevector(
            context,
            state,
            output,
            &operator.real,
            &operator.imaginary,
            &channel.targets,
            len,
            channel.dimension,
            channel.target_count,
        )
    })
}

fn device_norm(
    context: &CudaContext,
    state: &resource::CudaStateBuffers,
    contributions: &Handle,
    scalar: &Handle,
    len: usize,
) -> Result<f32, CoreError> {
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_probabilities(context, state, contributions, len)?;
        let mut stride = len / 2;
        while stride > 0 {
            kernels::launch_pairwise_sum(context, contributions, stride, len)?;
            stride /= 2;
        }
        kernels::launch_copy_expectation_scalar(context, contributions, scalar, 0)
    })?;
    sync_client(context, &[scalar])?;
    read_f32_scalar(context, scalar, "CUDA trajectory branch probability")
}

fn read_f32_scalar(
    context: &CudaContext,
    handle: &Handle,
    name: &'static str,
) -> Result<f32, CoreError> {
    let bytes = catch_stage("cuda", LifecycleStage::Readback, || {
        context
            .client()
            .read_one(handle.clone())
            .map_err(|error| error.to_string())
    })?;
    let bytes: &[u8] = bytes.as_ref();
    let raw: [u8; 4] = bytes.try_into().map_err(|_| {
        CoreError::BackendExecutionFailed(format!("{name} returned an inconsistent byte length"))
    })?;
    Ok(f32::from_le_bytes(raw))
}

fn read_u64_scalar(
    context: &CudaContext,
    handle: &Handle,
    name: &'static str,
) -> Result<u64, CoreError> {
    let bytes = catch_stage("cuda", LifecycleStage::Readback, || {
        context
            .client()
            .read_one(handle.clone())
            .map_err(|error| error.to_string())
    })?;
    let bytes: &[u8] = bytes.as_ref();
    let raw: [u8; 8] = bytes.try_into().map_err(|_| {
        CoreError::BackendExecutionFailed(format!("{name} returned an inconsistent byte length"))
    })?;
    Ok(u64::from_le_bytes(raw))
}

fn increment_count(counts: &mut Vec<(u64, u64)>, outcome: u64) -> Result<(), CoreError> {
    match counts.binary_search_by_key(&outcome, |(index, _)| *index) {
        Ok(position) => {
            counts[position].1 = counts[position].1.checked_add(1).ok_or_else(|| {
                CoreError::BackendExecutionFailed("CUDA trajectory count overflowed u64".to_owned())
            })?;
        }
        Err(position) => {
            counts.insert(position, (outcome, 1));
        }
    }
    Ok(())
}

fn checked_bytes<T>(count: usize, operation: &'static str) -> Result<usize, CoreError> {
    count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

fn checked_add(left: usize, right: usize, operation: &'static str) -> Result<usize, CoreError> {
    left.checked_add(right)
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}
