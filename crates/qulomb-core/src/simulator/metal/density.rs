//! Native Metal density execution and its nonallocating resource estimate.

use super::{
    device::{metal_client, sync_client},
    dispatch::{self, UnitaryScratch},
    readback::{checked_readback, try_copy_f32_as_f64},
    resource::{
        checked_allocation_bytes, create_buffer, create_empty_buffer, logical_usize_lanes,
        preflight_allocation, read_buffer, required_address_type, resource_limits,
        validate_address_type,
    },
    runtime::launch_kernel,
};
use crate::{
    error::CoreError,
    gate::{Gate, Pauli},
    kernels::{
        density::{
            conjugate_density_imaginary_kernel, density_diagonal_kernel,
            density_pauli_contributions_kernel, initialize_density_kernel, kraus_density_kernel,
            pure_state_density_kernel,
        },
        pauli_expectation::copy_expectation_scalar_kernel,
    },
    simulator::{
        density::{validate_density_request, DensityOutputRequest, DensityRequest, DensityResult},
        InitialState,
    },
    statevector::{logical_qubit_mask, state_len, try_reserve_vec, Precision},
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};

pub use crate::simulator::density::estimate_metal_density_peak_bytes as estimate_density_peak_bytes;

/// Execute an exact density request on the Metal device.
///
/// The full density matrix remains on the device. This initial native path
/// supports basis-state initialization and requested diagonal/Pauli reductions.
///
/// # Errors
///
/// Returns a core error for malformed input, unsupported precision or gates,
/// a caller memory limit, device resource limits, or backend execution failure.
pub fn run_density(request: DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    validate_density_request(&request)?;
    if request.options.precision != Precision::F32 {
        return Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        ));
    }
    if request
        .circuit
        .gates()
        .iter()
        .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Err(CoreError::UnsupportedCapability(
            "density execution does not support mid-circuit measurement",
        ));
    }
    for gate in request.circuit.gates() {
        if let Gate::UnitaryMatrix(unitary) = gate {
            unitary.validate_f32_execution_coefficients()?;
        }
    }
    let len = state_len(request.circuit.n_qubits())?;
    let matrix_len = checked_allocation_elements(len, len, "Metal density matrix element count")?;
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
    let estimated_peak_bytes = estimate_density_peak_bytes(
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

    let client = metal_client()?;
    let limits = resource_limits(&client)?;
    preflight_initial_and_output_buffers(
        &request,
        len,
        matrix_len,
        probability_count,
        expectation_count,
        limits,
    )?;

    let expectation_buffer_len =
        expectation_count
            .checked_add(1)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal density scalar output length",
            })?;
    let mut host_expectations = try_reserve_vec::<f64>(expectation_count)?;
    let mut state_re = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            matrix_len,
            std::mem::size_of::<f32>(),
            "Metal density matrix plane bytes",
        )?,
    )?;
    let mut state_im = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            matrix_len,
            std::mem::size_of::<f32>(),
            "Metal density matrix plane bytes",
        )?,
    )?;
    let work_re = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            matrix_len,
            std::mem::size_of::<f32>(),
            "Metal density workspace plane bytes",
        )?,
    )?;
    let work_im = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            matrix_len,
            std::mem::size_of::<f32>(),
            "Metal density workspace plane bytes",
        )?,
    )?;
    let mut workspace = Some(UnitaryScratch {
        re: work_re,
        im: work_im,
    });
    initialize_density(
        &client,
        &state_re,
        &state_im,
        len,
        request.options.initial_state,
    )?;

    apply_density_operations(
        &client,
        &mut state_re,
        &mut state_im,
        &mut workspace,
        matrix_len,
        len,
        request.circuit.n_qubits(),
        request.circuit,
        request.channel_applications,
        limits,
    )?;
    drop(workspace.take());

    let contribution_buffer = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            len,
            std::mem::size_of::<f32>(),
            "Metal density contribution bytes",
        )?,
    )?;
    let scalar_output = create_empty_buffer(
        &client,
        checked_allocation_bytes(
            expectation_buffer_len,
            std::mem::size_of::<f32>(),
            "Metal density scalar output bytes",
        )?,
    )?;
    let diagonal_output = if probability_count > 0 {
        Some(create_empty_buffer(
            &client,
            checked_allocation_bytes(
                probability_count,
                std::mem::size_of::<f32>(),
                "Metal density diagonal output bytes",
            )?,
        )?)
    } else {
        None
    };
    if let Some(diagonal_output) = diagonal_output.as_ref() {
        launch_diagonal(&client, &state_re, diagonal_output, len)?;
    }

    launch_pauli_contributions(
        &client,
        &state_re,
        &state_im,
        &contribution_buffer,
        len,
        0,
        0,
        0,
        0,
        0,
    )?;
    reduce_pairwise(&client, &contribution_buffer, len)?;
    launch_copy_scalar(
        &client,
        &contribution_buffer,
        &scalar_output,
        0,
        expectation_buffer_len,
    )?;

    if let Some(terms) = expectation_terms {
        for (index, term) in terms.iter().enumerate() {
            let (flip_mask, parity_mask, y_count_mod_four) = pauli_masks(term)?;
            launch_pauli_contributions(
                &client,
                &state_re,
                &state_im,
                &contribution_buffer,
                len,
                flip_mask as u32,
                (flip_mask >> 32) as u32,
                parity_mask as u32,
                (parity_mask >> 32) as u32,
                y_count_mod_four,
            )?;
            reduce_pairwise(&client, &contribution_buffer, len)?;
            launch_copy_scalar(
                &client,
                &contribution_buffer,
                &scalar_output,
                index + 1,
                expectation_buffer_len,
            )?;
        }
    }
    sync_client(&client, &[&scalar_output])?;

    let scalar_bytes = read_buffer(&client, scalar_output)?;
    let scalar_values = checked_readback::<f32>(
        &scalar_bytes,
        expectation_buffer_len,
        "Metal density scalar outputs",
    )?;
    let trace = f64::from(scalar_values[0]);
    for &value in &scalar_values[1..] {
        host_expectations.push(f64::from(value));
    }
    let probabilities = match diagonal_output {
        Some(output) => {
            let diagonal_bytes = read_buffer(&client, output)?;
            Some(try_copy_f32_as_f64(checked_readback::<f32>(
                &diagonal_bytes,
                probability_count,
                "Metal density diagonal probabilities",
            )?)?)
        }
        None => None,
    };
    Ok(DensityResult::from_parts(
        trace,
        probabilities,
        host_expectations,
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

fn preflight_initial_and_output_buffers(
    request: &DensityRequest<'_>,
    len: usize,
    matrix_len: usize,
    probability_count: usize,
    expectation_count: usize,
    limits: super::resource::MetalResourceLimits,
) -> Result<(), CoreError> {
    let matrix_plane_bytes = checked_allocation_bytes(
        matrix_len,
        std::mem::size_of::<f32>(),
        "Metal density matrix plane bytes",
    )?;
    preflight_allocation(matrix_plane_bytes, limits)?;
    for gate in request.circuit.gates() {
        let Gate::UnitaryMatrix(unitary) = gate else {
            continue;
        };
        let dimension = state_len(unitary.targets().len())?;
        let matrix_elements = checked_allocation_elements(
            dimension,
            dimension,
            "Metal density unitary matrix element count",
        )?;
        let matrix_bytes = checked_allocation_bytes(
            matrix_elements,
            std::mem::size_of::<f32>(),
            "Metal density unitary matrix bytes",
        )?;
        let target_bytes = checked_allocation_bytes(
            unitary.targets().len(),
            std::mem::size_of::<u32>(),
            "Metal density unitary target bytes",
        )?;
        preflight_allocation(matrix_bytes, limits)?;
        preflight_allocation(target_bytes, limits)?;
    }
    for application in request.channel_applications {
        let channel = application.channel();
        let matrix_elements = checked_allocation_elements(
            channel.dimension(),
            channel.dimension(),
            "Metal density Kraus matrix element count",
        )?
        .checked_mul(channel.operators().len())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal density Kraus matrix element count",
        })?;
        let matrix_bytes = checked_allocation_bytes(
            matrix_elements,
            std::mem::size_of::<f32>(),
            "Metal density Kraus matrix bytes",
        )?;
        let target_bytes = checked_allocation_bytes(
            channel.targets().len(),
            std::mem::size_of::<u32>(),
            "Metal density channel target bytes",
        )?;
        preflight_allocation(matrix_bytes, limits)?;
        preflight_allocation(target_bytes, limits)?;
    }
    if matches!(
        request.options.initial_state,
        InitialState::F32StateVector { .. } | InitialState::F64StateVector { .. }
    ) {
        let initial_plane_bytes = checked_allocation_bytes(
            len,
            std::mem::size_of::<f32>(),
            "Metal density initial-state plane bytes",
        )?;
        preflight_allocation(initial_plane_bytes, limits)?;
    }
    let contribution_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<f32>(),
        "Metal density contribution bytes",
    )?;
    preflight_allocation(contribution_bytes, limits)?;
    let scalar_count = expectation_count
        .checked_add(1)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Metal density scalar output length",
        })?;
    let scalar_bytes = checked_allocation_bytes(
        scalar_count,
        std::mem::size_of::<f32>(),
        "Metal density scalar output bytes",
    )?;
    preflight_allocation(scalar_bytes, limits)?;
    if probability_count > 0 {
        let diagonal_bytes = checked_allocation_bytes(
            probability_count,
            std::mem::size_of::<f32>(),
            "Metal density diagonal output bytes",
        )?;
        preflight_allocation(diagonal_bytes, limits)?;
    }
    Ok(())
}

// This coordinator needs the two state planes, scratch ownership, checked dimensions, and the
// circuit schedule; no existing type owns that execution state.
#[allow(clippy::too_many_arguments)]
fn apply_density_operations(
    client: &Client,
    state_re: &mut cubecl::server::Handle,
    state_im: &mut cubecl::server::Handle,
    workspace: &mut Option<UnitaryScratch>,
    matrix_len: usize,
    len: usize,
    qubit_count: usize,
    circuit: &crate::circuit::Circuit,
    channel_applications: &[crate::simulator::density::DensityChannelApplication<'_>],
    limits: super::resource::MetalResourceLimits,
) -> Result<(), CoreError> {
    let gates = circuit.gates();
    let mut application_index = 0;
    for boundary in 0..=gates.len() {
        while application_index < channel_applications.len()
            && channel_applications[application_index].after_gate() == boundary
        {
            launch_kraus_channel(
                client,
                state_re,
                state_im,
                workspace,
                matrix_len,
                len,
                channel_applications[application_index].channel(),
                limits,
            )?;
            application_index += 1;
        }

        if let Some(gate) = gates.get(boundary) {
            if !matches!(gate, Gate::GlobalPhase { .. }) {
                dispatch::launch_gate_with_offset(
                    client,
                    state_re,
                    state_im,
                    matrix_len,
                    gate,
                    qubit_count,
                    workspace,
                )?;
                launch_conjugate_density_imaginary(client, state_im, matrix_len)?;
                dispatch::launch_gate_with_offset(
                    client, state_re, state_im, matrix_len, gate, 0, workspace,
                )?;
                launch_conjugate_density_imaginary(client, state_im, matrix_len)?;
            }
        }
    }
    Ok(())
}

fn launch_conjugate_density_imaginary(
    client: &Client,
    imaginary: &cubecl::server::Handle,
    matrix_len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, matrix_len);
    let cube_count = calculate_cube_count_elemwise(client, matrix_len, cube_dim);
    let address_type = required_address_type(matrix_len, &[]);
    validate_address_type(client, address_type)?;
    // SAFETY: The in-place kernel touches only the checked `matrix_len` values.
    launch_kernel(
        "metal density conjugation kernel launch failed",
        || unsafe {
            conjugate_density_imaginary_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(imaginary.clone(), matrix_len),
                matrix_len,
            );
        },
    )
}

// Keep the distinct plane sizes, buffers, validated channel, and device limits explicit here.
#[allow(clippy::too_many_arguments)]
fn launch_kraus_channel(
    client: &Client,
    state_re: &mut cubecl::server::Handle,
    state_im: &mut cubecl::server::Handle,
    workspace: &mut Option<UnitaryScratch>,
    matrix_len: usize,
    len: usize,
    channel: &crate::simulator::density::KrausChannel,
    limits: super::resource::MetalResourceLimits,
) -> Result<(), CoreError> {
    let arity = channel.targets().len();
    let dimension = channel.dimension();
    let operator_count = channel.operators().len();
    let matrix_elements = checked_allocation_elements(
        dimension,
        dimension,
        "Metal density Kraus matrix element count",
    )?
    .checked_mul(operator_count)
    .ok_or(CoreError::ResourceSizeOverflow {
        operation: "Metal density Kraus matrix element count",
    })?;
    let mut kraus_re = try_reserve_vec::<f32>(matrix_elements)?;
    let mut kraus_im = try_reserve_vec::<f32>(matrix_elements)?;
    for operator in channel.operators() {
        kraus_re.extend(operator.real().iter().map(|&value| value as f32));
        kraus_im.extend(operator.imaginary().iter().map(|&value| value as f32));
    }
    let mut targets = try_reserve_vec::<u32>(arity)?;
    for &target in channel.targets() {
        targets.push(
            u32::try_from(target).map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "Metal density channel target conversion",
            })?,
        );
    }

    let matrix_bytes = checked_allocation_bytes(
        matrix_elements,
        std::mem::size_of::<f32>(),
        "Metal density Kraus matrix bytes",
    )?;
    let target_bytes = checked_allocation_bytes(
        arity,
        std::mem::size_of::<u32>(),
        "Metal density channel target bytes",
    )?;
    preflight_allocation(matrix_bytes, limits)?;
    preflight_allocation(matrix_bytes, limits)?;
    preflight_allocation(target_bytes, limits)?;
    let kraus_re_handle = create_buffer(client, f32::as_bytes(&kraus_re))?;
    let kraus_im_handle = create_buffer(client, f32::as_bytes(&kraus_im))?;
    let targets_handle = create_buffer(client, u32::as_bytes(&targets))?;
    let scratch = workspace.as_mut().ok_or_else(|| {
        CoreError::BackendExecutionFailed("metal density channel workspace is missing".to_owned())
    })?;

    let cube_dim = CubeDim::new(client, matrix_len);
    let cube_count = calculate_cube_count_elemwise(client, matrix_len, cube_dim);
    let address_type =
        required_address_type(matrix_len.max(matrix_elements), &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;
    // SAFETY: Input and output planes are distinct, preflighted `matrix_len` buffers.
    // The uploads contain all checked operator elements and target indices.
    launch_kernel("metal density Kraus kernel launch failed", || unsafe {
        kraus_density_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), matrix_len),
            BufferArg::from_raw_parts(state_im.clone(), matrix_len),
            BufferArg::from_raw_parts(scratch.re.clone(), matrix_len),
            BufferArg::from_raw_parts(scratch.im.clone(), matrix_len),
            BufferArg::from_raw_parts(targets_handle, arity),
            BufferArg::from_raw_parts(kraus_re_handle, matrix_elements),
            BufferArg::from_raw_parts(kraus_im_handle, matrix_elements),
            len,
            arity,
            dimension,
            operator_count,
        );
    })?;
    std::mem::swap(state_re, &mut scratch.re);
    std::mem::swap(state_im, &mut scratch.im);
    Ok(())
}

fn initialize_density(
    client: &Client,
    rho_re: &cubecl::server::Handle,
    rho_im: &cubecl::server::Handle,
    len: usize,
    initial_state: InitialState<'_>,
) -> Result<(), CoreError> {
    let matrix_len = checked_allocation_elements(len, len, "Metal density matrix element count")?;
    let cube_dim = CubeDim::new(client, matrix_len);
    let cube_count = calculate_cube_count_elemwise(client, matrix_len, cube_dim);
    let address_type = required_address_type(matrix_len, &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;
    match initial_state {
        InitialState::Zero | InitialState::Basis(_) => {
            let (basis_index, initialize_basis) = match initial_state {
                InitialState::Basis(index) => (index, 1u32),
                InitialState::Zero => (0, 0u32),
                InitialState::F32StateVector { .. } | InitialState::F64StateVector { .. } => {
                    unreachable!("initial state variant changed after matching")
                }
            };
            // SAFETY: The output handles are two distinct, preflighted `matrix_len` f32 planes.
            // Every position below `len * len` is written by one kernel work item.
            launch_kernel(
                "metal density initialization kernel launch failed",
                || unsafe {
                    initialize_density_kernel::launch_unchecked(
                        client,
                        cube_count,
                        cube_dim,
                        address_type,
                        BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
                        BufferArg::from_raw_parts(rho_im.clone(), matrix_len),
                        len,
                        basis_index,
                        initialize_basis,
                    );
                },
            )
        }
        InitialState::F32StateVector { re, im } => {
            let state_re = create_buffer(client, f32::as_bytes(re))?;
            let state_im = create_buffer(client, f32::as_bytes(im))?;
            launch_pure_state_density(client, &state_re, &state_im, rho_re, rho_im, len)
        }
        InitialState::F64StateVector { re, im } => {
            let mut state_re = try_reserve_vec::<f32>(len)?;
            for &value in re {
                state_re.push(value as f32);
            }
            let state_re_handle = create_buffer(client, f32::as_bytes(&state_re))?;
            let mut state_im = try_reserve_vec::<f32>(len)?;
            for &value in im {
                state_im.push(value as f32);
            }
            let state_im_handle = create_buffer(client, f32::as_bytes(&state_im))?;
            launch_pure_state_density(
                client,
                &state_re_handle,
                &state_im_handle,
                rho_re,
                rho_im,
                len,
            )
        }
    }
}

fn launch_pure_state_density(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    rho_re: &cubecl::server::Handle,
    rho_im: &cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    let matrix_len = checked_allocation_elements(len, len, "Metal density matrix element count")?;
    let cube_dim = CubeDim::new(client, matrix_len);
    let cube_count = calculate_cube_count_elemwise(client, matrix_len, cube_dim);
    let address_type = required_address_type(matrix_len, &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;
    // SAFETY: Input state planes each contain `len` f32 values. The distinct,
    // preflighted output planes contain `len * len` values and are fully written.
    launch_kernel("metal pure density kernel launch failed", || unsafe {
        pure_state_density_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), len),
            BufferArg::from_raw_parts(state_im.clone(), len),
            BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
            BufferArg::from_raw_parts(rho_im.clone(), matrix_len),
            len,
        );
    })
}

fn launch_diagonal(
    client: &Client,
    rho_re: &cubecl::server::Handle,
    diagonal: &cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    let matrix_len = checked_allocation_elements(len, len, "Metal density matrix element count")?;
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(matrix_len, &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;
    // SAFETY: Each output work item reads the matching diagonal cell from the
    // `matrix_len` density plane and writes one of `len` output elements.
    launch_kernel("metal density diagonal kernel launch failed", || unsafe {
        density_diagonal_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
            BufferArg::from_raw_parts(diagonal.clone(), len),
            len,
        );
    })
}

// The kernel launch takes three planes plus the split masks and phase count required by CubeCL.
#[allow(clippy::too_many_arguments)]
fn launch_pauli_contributions(
    client: &Client,
    rho_re: &cubecl::server::Handle,
    rho_im: &cubecl::server::Handle,
    contributions: &cubecl::server::Handle,
    len: usize,
    flip_mask_low: u32,
    flip_mask_high: u32,
    parity_mask_low: u32,
    parity_mask_high: u32,
    y_count_mod_four: usize,
) -> Result<(), CoreError> {
    let matrix_len = checked_allocation_elements(len, len, "Metal density matrix element count")?;
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(matrix_len, &[logical_usize_lanes(len)]);
    validate_address_type(client, address_type)?;
    // SAFETY: The two input planes each contain `matrix_len` values and the
    // output contribution plane contains `len` values, all checked before allocation.
    launch_kernel("metal density Pauli kernel launch failed", || unsafe {
        density_pauli_contributions_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(rho_re.clone(), matrix_len),
            BufferArg::from_raw_parts(rho_im.clone(), matrix_len),
            BufferArg::from_raw_parts(contributions.clone(), len),
            flip_mask_low,
            flip_mask_high,
            parity_mask_low,
            parity_mask_high,
            y_count_mod_four,
            len,
        );
    })
}

fn reduce_pairwise(
    client: &Client,
    contributions: &cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    let mut stride = len / 2;
    while stride > 0 {
        super::reduction::launch_pairwise_sum(client, contributions, stride, len)?;
        stride /= 2;
    }
    Ok(())
}

fn launch_copy_scalar(
    client: &Client,
    input: &cubecl::server::Handle,
    output: &cubecl::server::Handle,
    output_index: usize,
    output_len: usize,
) -> Result<(), CoreError> {
    let address_type = required_address_type(output_len, &[logical_usize_lanes(output_index)]);
    validate_address_type(client, address_type)?;
    // SAFETY: One work item reads the reduced scalar at index zero and writes
    // one checked output slot. The output handle contains `output_len` f32 values.
    launch_kernel("metal density scalar copy launch failed", || unsafe {
        copy_expectation_scalar_kernel::launch_unchecked(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            address_type,
            BufferArg::from_raw_parts(input.clone(), 1),
            BufferArg::from_raw_parts(output.clone(), output_len),
            output_index,
        );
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

fn checked_allocation_elements(
    left: usize,
    right: usize,
    operation: &'static str,
) -> Result<usize, CoreError> {
    left.checked_mul(right)
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}
