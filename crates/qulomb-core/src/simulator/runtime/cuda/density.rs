//! Native CUDA execution for exact f32 density requests.

use crate::{
    error::CoreError,
    gate::{Gate, Pauli},
    simulator::{
        density::{
            estimate_cuda_density_peak_bytes, DensityChannelApplication, DensityOutputRequest,
            DensityRequest, DensityResult, KrausChannel,
        },
        InitialState,
    },
    statevector::{logical_qubit_mask, state_len, try_reserve_vec, Precision},
};

use super::{catch_stage, execution, kernels, resource, CudaContext, CudaDispatch, LifecycleStage};

impl CudaDispatch {
    pub(in crate::simulator::runtime) fn run_density(
        self,
        request: DensityRequest<'_>,
    ) -> Result<DensityResult, CoreError> {
        run_cuda_density(self, request)
    }
}

fn run_cuda_density(
    dispatch: CudaDispatch,
    request: DensityRequest<'_>,
) -> Result<DensityResult, CoreError> {
    if request.options.precision != Precision::F32 {
        return Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: cuda does not support f64",
        ));
    }
    execution::validate_f32_density_gates(request.circuit.n_qubits(), request.circuit.gates())?;

    let len = state_len(request.circuit.n_qubits())?;
    let matrix_len = len
        .checked_mul(len)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density matrix element count",
        })?;
    let channel_shapes = channel_shapes(&request)?;
    let (probability_count, expectation_terms) = match request.output {
        DensityOutputRequest::DiagonalProbabilities => (len, None),
        DensityOutputRequest::PauliExpectations(terms) => (0, Some(terms)),
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => (len, Some(terms)),
    };
    let expectation_count = expectation_terms.map_or(0, <[Vec<(Pauli, usize)>]>::len);
    let has_initial_state_vector = matches!(
        request.options.initial_state,
        InitialState::F32StateVector { .. } | InitialState::F64StateVector { .. }
    );
    let estimated_peak_bytes = estimate_cuda_density_peak_bytes(
        request.circuit,
        &channel_shapes,
        has_initial_state_vector,
        probability_count,
        expectation_count,
    )?;
    drop(channel_shapes);
    if let Some(limit_bytes) = request.max_memory_bytes {
        if estimated_peak_bytes > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: estimated_peak_bytes,
                limit_bytes,
            });
        }
    }

    let context = dispatch.initialize_client()?;
    preflight_device_allocations(
        &context,
        &request,
        len,
        matrix_len,
        probability_count,
        expectation_count,
    )?;

    let mut state = allocate_state(&context, matrix_len)?;
    let mut workspace = Some(allocate_state(&context, matrix_len)?);
    initialize_density(
        &context,
        &state,
        len,
        matrix_len,
        request.options.initial_state,
    )?;
    apply_density_operations(
        &context,
        &mut state,
        &mut workspace,
        matrix_len,
        len,
        request.circuit.n_qubits(),
        request.circuit.gates(),
        request.channel_applications,
    )?;
    drop(workspace);

    let contribution = allocate_f32_buffer(&context, len, "CUDA density contribution bytes")?;
    let scalar_count = expectation_count
        .checked_add(1)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density scalar output length",
        })?;
    let scalar_output =
        allocate_f32_buffer(&context, scalar_count, "CUDA density scalar output bytes")?;
    let diagonal_output = if probability_count > 0 {
        Some(allocate_f32_buffer(
            &context,
            probability_count,
            "CUDA density diagonal output bytes",
        )?)
    } else {
        None
    };

    if let Some(diagonal) = diagonal_output.as_ref() {
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_density_diagonal(&context, &state.real, diagonal, len, matrix_len)
        })?;
    }
    launch_pauli_reduction(
        &context,
        &state,
        &contribution,
        len,
        matrix_len,
        &scalar_output,
        0,
        0,
        0,
        0,
    )?;
    if let Some(terms) = expectation_terms {
        for (index, term) in terms.iter().enumerate() {
            let (flip_mask, parity_mask, y_count_mod_four) = pauli_masks(term)?;
            launch_pauli_reduction(
                &context,
                &state,
                &contribution,
                len,
                matrix_len,
                &scalar_output,
                index + 1,
                flip_mask,
                parity_mask,
                y_count_mod_four,
            )?;
        }
    }
    execution::sync_client(&context, &[&scalar_output])?;
    drop(contribution);

    let mut scalar_values = read_f32_as_f64(
        &context,
        &scalar_output,
        scalar_count,
        "CUDA density scalar outputs",
    )?;
    let trace = scalar_values.remove(0);
    if !trace.is_finite() {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA density trace is not finite".to_owned(),
        ));
    }
    if scalar_values.iter().any(|value| !value.is_finite()) {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA density Pauli expectation is not finite".to_owned(),
        ));
    }
    let probabilities = match diagonal_output {
        Some(diagonal) => Some(read_f32_as_f64(
            &context,
            &diagonal,
            probability_count,
            "CUDA density diagonal probabilities",
        )?),
        None => None,
    };
    if probabilities
        .as_ref()
        .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
    {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA density probability is not finite".to_owned(),
        ));
    }

    Ok(DensityResult::from_parts(
        trace,
        probabilities,
        scalar_values,
    ))
}

fn channel_shapes(request: &DensityRequest<'_>) -> Result<Vec<(usize, usize)>, CoreError> {
    let mut shapes = try_reserve_vec(request.channel_applications.len())?;
    shapes.extend(request.channel_applications.iter().map(|application| {
        (
            application.channel().targets().len(),
            application.channel().operators().len(),
        )
    }));
    Ok(shapes)
}

fn preflight_device_allocations(
    context: &CudaContext,
    request: &DensityRequest<'_>,
    len: usize,
    matrix_len: usize,
    probability_count: usize,
    expectation_count: usize,
) -> Result<(), CoreError> {
    let limit_bytes = resource::max_allocation_bytes(context)?;
    let check_f32 = |elements: usize, operation: &'static str| {
        let bytes = elements
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(CoreError::ResourceSizeOverflow { operation })?;
        resource::preflight_allocation(bytes, limit_bytes)
    };
    // All four matrix/workspace planes are independent device allocations.
    check_f32(matrix_len, "CUDA density matrix plane bytes")?;
    if has_initial_state_vector(request.options.initial_state) {
        check_f32(len, "CUDA density initial-state plane bytes")?;
    }
    for gate in request.circuit.gates() {
        let Gate::UnitaryMatrix(unitary) = gate else {
            continue;
        };
        if unitary.targets().len() < 2 {
            continue;
        }
        let dimension = state_len(unitary.targets().len())?;
        let elements = dimension
            .checked_mul(dimension)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density unitary matrix element count",
            })?;
        check_f32(elements, "CUDA density unitary matrix bytes")?;
        let mask_bytes = unitary
            .targets()
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density unitary mask bytes",
            })?;
        resource::preflight_allocation(mask_bytes, limit_bytes)?;
    }
    for application in request.channel_applications {
        let channel = application.channel();
        let elements = channel
            .dimension()
            .checked_mul(channel.dimension())
            .and_then(|values| values.checked_mul(channel.operators().len()))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density Kraus matrix element count",
            })?;
        check_f32(elements, "CUDA density Kraus matrix bytes")?;
        let target_bytes = channel
            .targets()
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density channel target bytes",
            })?;
        resource::preflight_allocation(target_bytes, limit_bytes)?;
    }
    check_f32(len, "CUDA density reduction buffer bytes")?;
    check_f32(
        expectation_count
            .checked_add(1)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density scalar output length",
            })?,
        "CUDA density scalar output bytes",
    )?;
    if probability_count > 0 {
        check_f32(probability_count, "CUDA density probability output bytes")?;
    }
    Ok(())
}

fn has_initial_state_vector(initial_state: InitialState<'_>) -> bool {
    matches!(
        initial_state,
        InitialState::F32StateVector { .. } | InitialState::F64StateVector { .. }
    )
}

fn allocate_state(
    context: &CudaContext,
    len: usize,
) -> Result<resource::CudaStateBuffers, CoreError> {
    resource::catch_resource_stage(resource::state_buffers_bytes(len)?, || {
        resource::CudaStateBuffers::allocate_empty(context, len)
    })
}

fn allocate_f32_buffer(
    context: &CudaContext,
    len: usize,
    operation: &'static str,
) -> Result<cubecl::server::Handle, CoreError> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })?;
    resource::catch_resource_stage(bytes, || resource::allocate_empty(context, bytes))
}

fn initialize_density(
    context: &CudaContext,
    density: &resource::CudaStateBuffers,
    len: usize,
    matrix_len: usize,
    initial_state: InitialState<'_>,
) -> Result<(), CoreError> {
    match initial_state {
        InitialState::Zero | InitialState::Basis(_) => {
            let (basis_index, initialize_basis) = match initial_state {
                InitialState::Basis(index) => (index, true),
                InitialState::Zero => (0, false),
                InitialState::F32StateVector { .. } | InitialState::F64StateVector { .. } => {
                    unreachable!("initial state variant changed after matching")
                }
            };
            catch_stage("cuda", LifecycleStage::Launch, || {
                kernels::launch_density_initialize(
                    context,
                    density,
                    matrix_len,
                    len,
                    basis_index,
                    initialize_basis,
                )
            })
        }
        InitialState::F32StateVector { re, im } => {
            let state =
                resource::catch_resource_stage(resource::state_buffers_bytes(len)?, || {
                    resource::CudaStateBuffers::initialize_from_parts(context, re, im)
                })?;
            catch_stage("cuda", LifecycleStage::Launch, || {
                kernels::launch_pure_state_density(context, &state, density, len, matrix_len)
            })
        }
        InitialState::F64StateVector { .. } => {
            unreachable!("density request validation rejects f64 initial states on CUDA f32")
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_density_operations(
    context: &CudaContext,
    state: &mut resource::CudaStateBuffers,
    workspace: &mut Option<resource::CudaStateBuffers>,
    matrix_len: usize,
    len: usize,
    qubit_count: usize,
    gates: &[Gate],
    channel_applications: &[DensityChannelApplication<'_>],
) -> Result<(), CoreError> {
    let mut application_index = 0;
    for boundary in 0..=gates.len() {
        while application_index < channel_applications.len()
            && channel_applications[application_index].after_gate() == boundary
        {
            apply_kraus_channel(
                context,
                state,
                workspace,
                matrix_len,
                len,
                channel_applications[application_index].channel(),
            )?;
            application_index += 1;
        }
        if let Some(gate) = gates.get(boundary) {
            if matches!(gate, Gate::GlobalPhase { .. }) {
                continue;
            }
            kernels::execute_prepared_gate_with_offset(
                context,
                state,
                matrix_len,
                gate,
                qubit_count,
                workspace,
            )?;
            catch_stage("cuda", LifecycleStage::Launch, || {
                kernels::launch_conjugate_density_imaginary(context, &state.imag, matrix_len)
            })?;
            kernels::execute_prepared_gate_with_offset(
                context, state, matrix_len, gate, 0, workspace,
            )?;
            catch_stage("cuda", LifecycleStage::Launch, || {
                kernels::launch_conjugate_density_imaginary(context, &state.imag, matrix_len)
            })?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_kraus_channel(
    context: &CudaContext,
    state: &mut resource::CudaStateBuffers,
    workspace: &mut Option<resource::CudaStateBuffers>,
    matrix_len: usize,
    len: usize,
    channel: &KrausChannel,
) -> Result<(), CoreError> {
    let arity = channel.targets().len();
    let dimension = channel.dimension();
    let operator_count = channel.operators().len();
    let matrix_elements = dimension
        .checked_mul(dimension)
        .and_then(|values| values.checked_mul(operator_count))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density Kraus matrix element count",
        })?;
    let matrix_bytes = resource::state_component_bytes(matrix_elements)?;
    let target_bytes =
        arity
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density channel target bytes",
            })?;
    let upload_bytes = matrix_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(target_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA density channel upload bytes",
        })?;
    let (targets, kraus_re, kraus_im) = resource::catch_resource_stage(upload_bytes, || {
        let mut target_values = Vec::new();
        target_values
            .try_reserve_exact(arity)
            .map_err(|error| format!("CUDA density target allocation failed: {error}"))?;
        for &target in channel.targets() {
            target_values.push(
                u32::try_from(target)
                    .map_err(|_| "CUDA density target exceeds u32 range".to_owned())?,
            );
        }
        let targets = resource::upload_u32(context, &target_values)?;
        drop(target_values);
        let kraus_re = upload_kraus_plane(context, channel, false, matrix_elements)?;
        let kraus_im = upload_kraus_plane(context, channel, true, matrix_elements)?;
        Ok((targets, kraus_re, kraus_im))
    })?;

    let workspace = workspace.as_mut().ok_or_else(|| {
        CoreError::BackendExecutionFailed("CUDA density workspace is missing".to_owned())
    })?;
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_density_kraus(
            context,
            state,
            workspace,
            &targets,
            &kraus_re,
            &kraus_im,
            matrix_len,
            len,
            arity,
            dimension,
            operator_count,
        )
    })?;
    std::mem::swap(&mut state.real, &mut workspace.real);
    std::mem::swap(&mut state.imag, &mut workspace.imag);
    Ok(())
}

fn upload_kraus_plane(
    context: &CudaContext,
    channel: &KrausChannel,
    imaginary: bool,
    elements: usize,
) -> Result<cubecl::server::Handle, String> {
    let byte_len = elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "CUDA density Kraus upload byte count overflow".to_owned())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|error| format!("CUDA density Kraus upload allocation failed: {error}"))?;
    for operator in channel.operators() {
        let values = if imaginary {
            operator.imaginary()
        } else {
            operator.real()
        };
        for &value in values {
            bytes.extend_from_slice(&(value as f32).to_le_bytes());
        }
    }
    let handle = context.client().create_from_slice(&bytes);
    resource::ensure_buffer_registered(context, handle.clone())?;
    Ok(handle)
}

#[allow(clippy::too_many_arguments)]
fn launch_pauli_reduction(
    context: &CudaContext,
    state: &resource::CudaStateBuffers,
    contribution: &cubecl::server::Handle,
    len: usize,
    matrix_len: usize,
    scalar_output: &cubecl::server::Handle,
    output_index: usize,
    flip_mask: u64,
    parity_mask: u64,
    y_count_mod_four: usize,
) -> Result<(), CoreError> {
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_density_pauli_contributions(
            context,
            &state.real,
            &state.imag,
            contribution,
            len,
            matrix_len,
            flip_mask,
            parity_mask,
            y_count_mod_four,
        )
    })?;
    let mut stride = len / 2;
    while stride > 0 {
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_pairwise_sum(context, contribution, stride, len)
        })?;
        stride /= 2;
    }
    catch_stage("cuda", LifecycleStage::Launch, || {
        kernels::launch_copy_expectation_scalar(context, contribution, scalar_output, output_index)
    })
}

fn pauli_masks(term: &[(Pauli, usize)]) -> Result<(u64, u64, usize), CoreError> {
    let mut flip_mask = 0u64;
    let mut parity_mask = 0u64;
    let mut y_count = 0usize;
    for &(pauli, qubit) in term {
        let mask = logical_qubit_mask(qubit)?;
        match pauli {
            Pauli::X => flip_mask |= mask,
            Pauli::Y => {
                flip_mask |= mask;
                parity_mask |= mask;
                y_count += 1;
            }
            Pauli::Z => parity_mask |= mask,
        }
    }
    Ok((flip_mask, parity_mask, y_count % 4))
}

fn read_f32_as_f64(
    context: &CudaContext,
    handle: &cubecl::server::Handle,
    count: usize,
    description: &'static str,
) -> Result<Vec<f64>, CoreError> {
    let expected_bytes =
        count
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA density readback byte length",
            })?;
    let bytes = catch_stage("cuda", LifecycleStage::Readback, || {
        context
            .client()
            .read_one(handle.clone())
            .map_err(|error| error.to_string())
    })?;
    if bytes.len() != expected_bytes {
        return Err(CoreError::BackendExecutionFailed(format!(
            "{description} readback returned {} bytes; expected {expected_bytes}",
            bytes.len()
        )));
    }
    let mut values = try_reserve_vec::<f64>(count)?;
    for chunk in bytes.chunks_exact(std::mem::size_of::<f32>()) {
        let bytes: [u8; 4] = chunk.try_into().map_err(|_| {
            CoreError::BackendExecutionFailed(format!("{description} readback decoding failed"))
        })?;
        values.push(f64::from(f32::from_le_bytes(bytes)));
    }
    Ok(values)
}
