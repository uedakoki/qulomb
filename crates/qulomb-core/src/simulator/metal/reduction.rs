use super::{
    device::sync_client,
    execution::execute_to_device_with_fusion_and_extra,
    metrics::{MetalExpectationResult, MetalMultiExpectationResult, MetalProbabilityResult},
    prepared::PreparedMetalState,
    readback::{checked_readback, try_copy_f32_as_f64, try_copy_readback},
    resource::{
        checked_allocation_bytes, create_buffer, create_empty_buffer, logical_lanes,
        logical_usize_lanes, preflight_allocation, read_buffer, required_address_type,
        resource_limits, validate_address_type,
    },
    runtime::launch_kernel,
};

use crate::{
    circuit::Circuit,
    error::CoreError,
    kernels::{
        pauli_expectation::{
            block_sum_kernel, copy_expectation_scalar_kernel, fused_z_expectation_block_sum_kernel,
            general_pauli_expectation_contributions_kernel, pairwise_sum_kernel,
            z_expectation_contributions_kernel,
        },
        probability::{marginal_probabilities_kernel, probabilities_kernel},
    },
    simulator::{
        DeviceAllocationMember, InitialState, Pauli, PlanReadback, PreparedReductionResult,
        RunOptions,
    },
    statevector::{logical_qubit_mask, state_len, try_reserve_vec, Precision},
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};
use std::time::Instant;

pub(super) const BLOCK_SIZE: usize = 256;
/// Internal Metal expectation-reduction strategy.
///
/// [`MetalReductionStrategy::Pairwise`] is the canonical production reduction
/// order. The block strategies remain available only for the existing
/// benchmark comparison contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MetalReductionStrategy {
    /// Materialize contributions and reduce them with one dispatch per pairwise pass.
    Pairwise,
    /// Materialize contributions, then reduce fixed-size blocks through shared memory.
    Block,
    /// Fuse contribution generation with the first shared-memory block reduction.
    FusedBlock,
}

struct ReductionResult {
    scalar_handle: cubecl::server::Handle,
    dispatch_count: usize,
    temporary_buffer_bytes: usize,
}

impl PreparedMetalState {
    pub(crate) fn single_term_z_expectation(
        &self,
        n_qubits: usize,
        z_qubits: &[usize],
    ) -> Result<PreparedReductionResult, CoreError> {
        let mut masks = try_reserve_vec::<u64>(1)?;
        masks.push(z_qubit_parity_mask(n_qubits, z_qubits, true)?);
        prepared_pairwise_expectations(self, &masks, "prepared expectation scalar", |mask| {
            reduce_z_expectation_pairwise(
                &self.client,
                &self.re_handle,
                &self.im_handle,
                *mask,
                self.len,
            )
        })
    }

    pub(crate) fn multi_term_z_expectations(
        &self,
        n_qubits: usize,
        z_qubit_terms: &[Vec<usize>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let mut masks = try_reserve_vec::<u64>(z_qubit_terms.len())?;
        for z_qubits in z_qubit_terms {
            masks.push(z_qubit_parity_mask(n_qubits, z_qubits, true)?);
        }
        prepared_pairwise_expectations(self, &masks, "prepared Z expectations", |mask| {
            reduce_z_expectation_pairwise(
                &self.client,
                &self.re_handle,
                &self.im_handle,
                *mask,
                self.len,
            )
        })
    }

    pub(crate) fn general_pauli_expectations(
        &self,
        n_qubits: usize,
        terms: &[Vec<(Pauli, usize)>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let mut masks = try_reserve_vec::<(u64, u64, usize)>(terms.len())?;
        for term in terms {
            let mut flip_mask = 0u64;
            let mut parity_mask = 0u64;
            let mut y_count = 0usize;
            for &(pauli, qubit) in term {
                let bit = logical_qubit_mask(qubit)?;
                debug_assert!(qubit < n_qubits);
                match pauli {
                    Pauli::X => flip_mask |= bit,
                    Pauli::Y => {
                        flip_mask |= bit;
                        parity_mask |= bit;
                        y_count += 1;
                    }
                    Pauli::Z => parity_mask |= bit,
                }
            }
            masks.push((flip_mask, parity_mask, y_count % 4));
        }
        prepared_pairwise_expectations(
            self,
            &masks,
            "prepared General Pauli expectations",
            |&(flip_mask, parity_mask, y_count_mod_four)| {
                reduce_general_pauli_expectation_pairwise(
                    &self.client,
                    &self.re_handle,
                    &self.im_handle,
                    flip_mask,
                    parity_mask,
                    y_count_mod_four,
                    self.len,
                )
            },
        )
    }

    pub(crate) fn marginal_probabilities(
        &self,
        output_len: usize,
        subset: &[usize],
    ) -> Result<PreparedReductionResult, CoreError> {
        let output_bytes = checked_allocation_bytes(
            output_len,
            std::mem::size_of::<f32>(),
            "prepared marginal output length * scalar bytes",
        )?;
        let descriptor_bytes = checked_allocation_bytes(
            subset.len(),
            std::mem::size_of::<u32>(),
            "prepared marginal subset length * descriptor bytes",
        )?;
        let descriptor_allocation_bytes = descriptor_bytes.max(std::mem::size_of::<u32>());
        let mut descriptors = try_reserve_vec::<u32>(subset.len().max(1))?;
        for &qubit in subset {
            descriptors.push(u32::try_from(qubit).map_err(|_| {
                CoreError::ResourceSizeOverflow {
                    operation: "prepared marginal subset descriptor conversion",
                }
            })?);
        }
        if descriptors.is_empty() {
            descriptors.push(0);
        }

        let limits = resource_limits(&self.client)?;
        preflight_allocation(output_bytes, limits)?;
        preflight_allocation(descriptor_allocation_bytes, limits)?;
        let output_handle = create_empty_buffer(&self.client, output_bytes)?;
        let descriptor_handle = create_buffer(&self.client, u32::as_bytes(&descriptors))?;
        launch_marginal_probabilities(MarginalProbabilityLaunch {
            client: &self.client,
            re_handle: &self.re_handle,
            im_handle: &self.im_handle,
            probability_handle: &output_handle,
            subset_handle: &descriptor_handle,
            state_len: self.len,
            subset_len: subset.len(),
            output_len,
        })?;

        sync_client(&self.client, &[&output_handle])?;
        let transfer_started = Instant::now();
        let readback = read_buffer(&self.client, output_handle)?;
        let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
        let host_device_transfer_bytes = readback.len();
        let readback =
            checked_readback::<f32>(&readback, output_len, "prepared marginal probabilities")?;
        let values = try_copy_f32_as_f64(readback)?;
        Ok(PreparedReductionResult {
            values,
            host_device_transfer_seconds,
            host_device_transfer_bytes,
            reduction_dispatch_count: 1,
            temporary_buffer_bytes: descriptor_allocation_bytes,
        })
    }
}

struct MarginalProbabilityLaunch<'a> {
    client: &'a Client,
    re_handle: &'a cubecl::server::Handle,
    im_handle: &'a cubecl::server::Handle,
    probability_handle: &'a cubecl::server::Handle,
    subset_handle: &'a cubecl::server::Handle,
    state_len: usize,
    subset_len: usize,
    output_len: usize,
}

/// Execute `circuit` with the Metal backend.
///
/// # Errors
/// Returns an error when the backend cannot complete execution.
pub fn probabilities_with_metrics(
    circuit: &Circuit,
    options: RunOptions<'_>,
) -> Result<MetalProbabilityResult, CoreError> {
    let probability_bytes = checked_allocation_bytes(
        state_len(circuit.n_qubits())?,
        std::mem::size_of::<f32>(),
        "probability length * scalar bytes",
    )?;
    let probability_readback = PlanReadback::buffer(
        state_len(circuit.n_qubits())?,
        std::mem::size_of::<f32>(),
        state_len(circuit.n_qubits())?,
        std::mem::size_of::<f32>(),
    )?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        options,
        true,
        &[DeviceAllocationMember::Output(probability_bytes)],
        probability_readback,
    )?;
    let probability_handle = create_empty_buffer(&execution.client, probability_bytes)?;
    launch_probabilities(
        &execution.client,
        &execution.re_handle,
        &execution.im_handle,
        &probability_handle,
        execution.len,
    )?;

    sync_client(&execution.client, &[&probability_handle])?;
    let transfer_started = Instant::now();
    let probabilities = read_buffer(&execution.client, probability_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let probabilities =
        checked_readback::<f32>(&probabilities, execution.len, "probability vector")?;
    Ok(MetalProbabilityResult {
        probabilities: try_copy_readback(probabilities)?,
        host_device_transfer_seconds,
    })
}

/// Execute `circuit` with Metal and read back one Z-only expectation scalar.
///
/// # Errors
///
/// Returns an error when the term shape is invalid or the backend cannot
/// complete execution.
pub fn single_term_z_expectation(circuit: &Circuit, z_qubits: &[usize]) -> Result<f64, CoreError> {
    Ok(single_term_z_expectation_with_metrics(circuit, z_qubits)?.expectation)
}

/// Execute `circuit` with Metal and expose scalar readback timing.
///
/// # Errors
///
/// Returns an error when the term shape is invalid or the backend cannot
/// complete execution.
pub fn single_term_z_expectation_with_metrics(
    circuit: &Circuit,
    z_qubits: &[usize],
) -> Result<MetalExpectationResult, CoreError> {
    single_term_z_expectation_with_strategy_and_metrics(
        circuit,
        z_qubits,
        MetalReductionStrategy::Pairwise,
    )
}

/// Execute `circuit` with Metal using an explicit internal reduction strategy.
///
/// # Errors
///
/// Returns an error when the term shape is invalid or the backend cannot
/// complete execution.
pub fn single_term_z_expectation_with_strategy_and_metrics(
    circuit: &Circuit,
    z_qubits: &[usize],
    strategy: MetalReductionStrategy,
) -> Result<MetalExpectationResult, CoreError> {
    let parity_mask = z_qubit_parity_mask(circuit.n_qubits(), z_qubits, false)?;
    let len = state_len(circuit.n_qubits())?;
    let scalar_bytes = std::mem::size_of::<f32>();
    let scalar_readback = PlanReadback::buffer(1, scalar_bytes, 0, std::mem::size_of::<f64>())?;
    let extra_allocations = reduction_device_allocations_with_output(len, strategy, scalar_bytes)?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
        &extra_allocations,
        scalar_readback,
    )?;
    let scalar_handle = create_empty_buffer(&execution.client, scalar_bytes)?;
    let reduction = reduce_z_expectation(
        &execution.client,
        &execution.re_handle,
        &execution.im_handle,
        parity_mask,
        execution.len,
        strategy,
    )?;
    launch_copy_expectation_scalar(
        &execution.client,
        &reduction.scalar_handle,
        &scalar_handle,
        0,
        1,
    )?;

    sync_client(&execution.client, &[&scalar_handle])?;
    let transfer_started = Instant::now();
    let expectation = read_buffer(&execution.client, scalar_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = expectation.len();
    let expectation = checked_readback::<f32>(&expectation, 1, "expectation scalar")?
        .first()
        .copied()
        .ok_or_else(|| {
            CoreError::BackendExecutionFailed(
                "metal expectation scalar readback returned no value".to_owned(),
            )
        })?;
    Ok(MetalExpectationResult {
        expectation: f64::from(expectation),
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        reduction_dispatch_count: reduction.dispatch_count,
        temporary_buffer_bytes: reduction.temporary_buffer_bytes,
    })
}

/// Execute `circuit` once with Metal and read back multiple Z-only expectations.
///
/// # Errors
///
/// Returns an error when the term list or any term shape is invalid, or the
/// backend cannot complete execution.
pub fn multi_term_z_expectations_with_metrics(
    circuit: &Circuit,
    z_qubit_terms: &[Vec<usize>],
) -> Result<MetalMultiExpectationResult, CoreError> {
    multi_term_z_expectations_with_strategy_and_metrics(
        circuit,
        z_qubit_terms,
        MetalReductionStrategy::Pairwise,
    )
}

/// Execute `circuit` once with Metal using an explicit internal reduction strategy.
///
/// # Errors
///
/// Returns an error when the term list or any term shape is invalid, or the
/// backend cannot complete execution.
pub fn multi_term_z_expectations_with_strategy_and_metrics(
    circuit: &Circuit,
    z_qubit_terms: &[Vec<usize>],
    strategy: MetalReductionStrategy,
) -> Result<MetalMultiExpectationResult, CoreError> {
    if z_qubit_terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term",
        ));
    }
    let parity_masks = z_qubit_terms
        .iter()
        .map(|z_qubits| z_qubit_parity_mask(circuit.n_qubits(), z_qubits, false))
        .collect::<Result<Vec<_>, _>>()?;
    let expectation_count = parity_masks.len();
    let expectations_bytes = checked_allocation_bytes(
        expectation_count,
        std::mem::size_of::<f32>(),
        "multi-term expectation count * scalar bytes",
    )?;
    let expectations_readback = PlanReadback::buffer(
        expectation_count,
        std::mem::size_of::<f32>(),
        expectation_count,
        std::mem::size_of::<f64>(),
    )?;
    let extra_allocations = reduction_device_allocations_with_output(
        state_len(circuit.n_qubits())?,
        strategy,
        expectations_bytes,
    )?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
        &extra_allocations,
        expectations_readback,
    )?;
    let expectations_handle = create_empty_buffer(&execution.client, expectations_bytes)?;
    let mut reduction_dispatch_count = 0;
    let mut temporary_buffer_bytes = 0;

    for (output_index, parity_mask) in parity_masks.into_iter().enumerate() {
        let reduction = reduce_z_expectation(
            &execution.client,
            &execution.re_handle,
            &execution.im_handle,
            parity_mask,
            execution.len,
            strategy,
        )?;
        reduction_dispatch_count += reduction.dispatch_count;
        temporary_buffer_bytes = temporary_buffer_bytes.max(reduction.temporary_buffer_bytes);
        launch_copy_expectation_scalar(
            &execution.client,
            &reduction.scalar_handle,
            &expectations_handle,
            output_index,
            expectation_count,
        )?;
    }

    sync_client(&execution.client, &[&expectations_handle])?;
    let transfer_started = Instant::now();
    let expectations = read_buffer(&execution.client, expectations_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = expectations.len();
    let expectations = try_copy_f32_as_f64(checked_readback::<f32>(
        &expectations,
        expectation_count,
        "multi-term expectations",
    )?)?;
    Ok(MetalMultiExpectationResult {
        expectations,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        reduction_dispatch_count,
        temporary_buffer_bytes,
    })
}

/// Execute `circuit` once with Metal and read back General Pauli expectations.
///
/// # Errors
///
/// Returns an error when the term list or any term shape is invalid, or the
/// backend cannot complete execution.
pub fn general_pauli_expectations_with_metrics(
    circuit: &Circuit,
    terms: &[Vec<(Pauli, usize)>],
) -> Result<MetalMultiExpectationResult, CoreError> {
    let masks = general_pauli_masks(circuit.n_qubits(), terms)?;
    let expectation_count = masks.len();
    let expectations_bytes = checked_allocation_bytes(
        expectation_count,
        std::mem::size_of::<f32>(),
        "general Pauli expectation count * scalar bytes",
    )?;
    let expectations_readback = PlanReadback::buffer(
        expectation_count,
        std::mem::size_of::<f32>(),
        expectation_count,
        std::mem::size_of::<f64>(),
    )?;
    let extra_allocations = reduction_device_allocations_with_output(
        state_len(circuit.n_qubits())?,
        MetalReductionStrategy::Pairwise,
        expectations_bytes,
    )?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
        &extra_allocations,
        expectations_readback,
    )?;
    let expectations_handle = create_empty_buffer(&execution.client, expectations_bytes)?;
    let mut reduction_dispatch_count = 0;
    let mut temporary_buffer_bytes = 0;

    for (output_index, (flip_mask, parity_mask, y_count_mod_four)) in masks.into_iter().enumerate()
    {
        let reduction = reduce_general_pauli_expectation_pairwise(
            &execution.client,
            &execution.re_handle,
            &execution.im_handle,
            flip_mask,
            parity_mask,
            y_count_mod_four,
            execution.len,
        )?;
        reduction_dispatch_count += reduction.dispatch_count;
        temporary_buffer_bytes = temporary_buffer_bytes.max(reduction.temporary_buffer_bytes);
        launch_copy_expectation_scalar(
            &execution.client,
            &reduction.scalar_handle,
            &expectations_handle,
            output_index,
            expectation_count,
        )?;
    }

    sync_client(&execution.client, &[&expectations_handle])?;
    let transfer_started = Instant::now();
    let expectations = read_buffer(&execution.client, expectations_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = expectations.len();
    let expectations = try_copy_f32_as_f64(checked_readback::<f32>(
        &expectations,
        expectation_count,
        "general Pauli expectations",
    )?)?;
    Ok(MetalMultiExpectationResult {
        expectations,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        reduction_dispatch_count,
        temporary_buffer_bytes,
    })
}

fn reduce_z_expectation(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
    strategy: MetalReductionStrategy,
) -> Result<ReductionResult, CoreError> {
    match strategy {
        MetalReductionStrategy::Pairwise => {
            reduce_z_expectation_pairwise(client, re_handle, im_handle, parity_mask, len)
        }
        MetalReductionStrategy::Block => {
            reduce_z_expectation_block(client, re_handle, im_handle, parity_mask, len, false)
        }
        MetalReductionStrategy::FusedBlock => {
            reduce_z_expectation_block(client, re_handle, im_handle, parity_mask, len, true)
        }
    }
}

#[cfg(test)]
pub(super) fn reduction_max_allocation_bytes(
    len: usize,
    strategy: MetalReductionStrategy,
) -> Result<usize, CoreError> {
    let scalar_bytes = std::mem::size_of::<f32>();
    let partial_count = len.div_ceil(BLOCK_SIZE);
    let partial_bytes = checked_allocation_bytes(
        partial_count,
        scalar_bytes,
        "reduction partial length * scalar bytes",
    )?;
    let contribution_bytes = checked_allocation_bytes(
        len,
        scalar_bytes,
        "reduction contribution length * scalar bytes",
    )?;
    if strategy == MetalReductionStrategy::Pairwise {
        return Ok(contribution_bytes);
    }
    let mut current_count = partial_count;
    let mut partial_peak = partial_bytes;
    while current_count > 1 {
        let next_count = current_count.div_ceil(BLOCK_SIZE);
        let current_bytes = checked_allocation_bytes(
            current_count,
            scalar_bytes,
            "reduction current partial length * scalar bytes",
        )?;
        let next_bytes = checked_allocation_bytes(
            next_count,
            scalar_bytes,
            "reduction next partial length * scalar bytes",
        )?;
        partial_peak = partial_peak.max(current_bytes.checked_add(next_bytes).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "reduction partial peak sum",
            },
        )?);
        current_count = next_count;
    }
    Ok(match strategy {
        MetalReductionStrategy::Block => contribution_bytes
            .checked_add(partial_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "reduction contribution and partial peak sum",
            })?
            .max(partial_peak),
        MetalReductionStrategy::FusedBlock => partial_peak,
        MetalReductionStrategy::Pairwise => unreachable!(),
    })
}

/// Enumerate the actual reduction buffers.  This is used by the execution
/// plan's preflight; it must not collapse a concurrently-live block pair into
/// one synthetic allocation because Metal limits are per buffer.
#[cfg(test)]
pub(super) fn reduction_device_allocations(
    len: usize,
    strategy: MetalReductionStrategy,
) -> Result<Vec<DeviceAllocationMember>, CoreError> {
    reduction_device_allocations_impl(len, strategy, None)
}

fn reduction_device_allocations_with_output(
    len: usize,
    strategy: MetalReductionStrategy,
    output_bytes: usize,
) -> Result<Vec<DeviceAllocationMember>, CoreError> {
    reduction_device_allocations_impl(len, strategy, Some(output_bytes))
}

fn reduction_device_allocations_impl(
    len: usize,
    strategy: MetalReductionStrategy,
    output_bytes: Option<usize>,
) -> Result<Vec<DeviceAllocationMember>, CoreError> {
    let scalar_bytes = std::mem::size_of::<f32>();
    let contribution_bytes = checked_allocation_bytes(
        len,
        scalar_bytes,
        "reduction contribution length * scalar bytes",
    )?;
    let has_next = len.div_ceil(BLOCK_SIZE) > 1;
    let reduction_member_count = match strategy {
        MetalReductionStrategy::Pairwise => 1,
        MetalReductionStrategy::Block => 2 + usize::from(has_next),
        MetalReductionStrategy::FusedBlock => 1 + usize::from(has_next),
    };
    let member_count = reduction_member_count
        .checked_add(usize::from(output_bytes.is_some()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "reduction device allocation count",
        })?;
    let mut members = crate::statevector::try_reserve_vec::<DeviceAllocationMember>(member_count)?;
    if strategy == MetalReductionStrategy::Pairwise {
        members.push(DeviceAllocationMember::Contribution(contribution_bytes));
        if let Some(bytes) = output_bytes {
            members.push(DeviceAllocationMember::Output(bytes));
        }
        return Ok(members);
    }
    if strategy == MetalReductionStrategy::Block {
        members.push(DeviceAllocationMember::Contribution(contribution_bytes));
    }
    let mut current_count = len.div_ceil(BLOCK_SIZE);
    members.push(DeviceAllocationMember::PartialCurrent(
        checked_allocation_bytes(
            current_count,
            scalar_bytes,
            "first reduction partial length * scalar bytes",
        )?,
    ));
    let mut largest_next = 0usize;
    while current_count > 1 {
        let next_count = current_count.div_ceil(BLOCK_SIZE);
        largest_next = largest_next.max(checked_allocation_bytes(
            next_count,
            scalar_bytes,
            "next reduction partial length * scalar bytes",
        )?);
        current_count = next_count;
    }
    if largest_next != 0 {
        members.push(DeviceAllocationMember::PartialNext(largest_next));
    }
    if let Some(bytes) = output_bytes {
        members.push(DeviceAllocationMember::Output(bytes));
    }
    Ok(members)
}

fn prepared_pairwise_expectations<T, F>(
    state: &PreparedMetalState,
    terms: &[T],
    readback_context: &'static str,
    mut reduce: F,
) -> Result<PreparedReductionResult, CoreError>
where
    F: FnMut(&T) -> Result<ReductionResult, CoreError>,
{
    let expectation_count = terms.len();
    let scalar_bytes = std::mem::size_of::<f32>();
    let output_bytes = checked_allocation_bytes(
        expectation_count,
        scalar_bytes,
        "prepared expectation count * scalar bytes",
    )?;
    let contribution_bytes = checked_allocation_bytes(
        state.len,
        scalar_bytes,
        "prepared reduction contribution length * scalar bytes",
    )?;
    let (dispatches_per_term, reduction_dispatch_count) =
        checked_prepared_pairwise_dispatch_count(state.len, expectation_count)?;
    let mut values = try_reserve_vec::<f64>(expectation_count)?;
    let limits = resource_limits(&state.client)?;
    preflight_allocation(output_bytes, limits)?;
    preflight_allocation(contribution_bytes, limits)?;

    let output_handle = create_empty_buffer(&state.client, output_bytes)?;
    let mut temporary_buffer_bytes = 0usize;
    for (output_index, term) in terms.iter().enumerate() {
        let reduction = reduce(term)?;
        if reduction.dispatch_count != dispatches_per_term {
            return Err(CoreError::BackendExecutionFailed(
                "prepared pairwise reduction dispatch count violated its preflight".to_owned(),
            ));
        }
        temporary_buffer_bytes = temporary_buffer_bytes.max(reduction.temporary_buffer_bytes);
        launch_copy_expectation_scalar(
            &state.client,
            &reduction.scalar_handle,
            &output_handle,
            output_index,
            expectation_count,
        )?;
    }

    sync_client(&state.client, &[&output_handle])?;
    let transfer_started = Instant::now();
    let readback = read_buffer(&state.client, output_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = readback.len();
    let readback = checked_readback::<f32>(&readback, expectation_count, readback_context)?;
    values.extend(readback.iter().copied().map(f64::from));
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        reduction_dispatch_count,
        temporary_buffer_bytes,
    })
}

pub(super) fn checked_prepared_pairwise_dispatch_count(
    state_len: usize,
    term_count: usize,
) -> Result<(usize, usize), CoreError> {
    let mut stride =
        state_len
            .checked_next_power_of_two()
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared pairwise padded reduction length",
            })?
            / 2;
    let mut dispatches_per_term = 0usize;
    while stride > 0 {
        dispatches_per_term =
            dispatches_per_term
                .checked_add(1)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "prepared pairwise dispatches per term",
                })?;
        stride /= 2;
    }
    let total_dispatches =
        term_count
            .checked_mul(dispatches_per_term)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared reduction dispatch count",
            })?;
    Ok((dispatches_per_term, total_dispatches))
}

fn reduce_z_expectation_pairwise(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
) -> Result<ReductionResult, CoreError> {
    let contributions_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<f32>(),
        "pairwise contribution length * scalar bytes",
    )?;
    let limits = resource_limits(client)?;
    preflight_allocation(contributions_bytes, limits)?;
    let contributions_handle = create_empty_buffer(client, contributions_bytes)?;
    launch_z_expectation_contributions(
        client,
        re_handle,
        im_handle,
        &contributions_handle,
        parity_mask,
        len,
    )?;
    let mut dispatch_count = 0;
    let mut stride = len.next_power_of_two() / 2;
    while stride > 0 {
        launch_pairwise_sum(client, &contributions_handle, stride, len)?;
        dispatch_count += 1;
        stride /= 2;
    }
    Ok(ReductionResult {
        scalar_handle: contributions_handle,
        dispatch_count,
        temporary_buffer_bytes: contributions_bytes,
    })
}

fn reduce_general_pauli_expectation_pairwise(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    flip_mask: u64,
    parity_mask: u64,
    y_count_mod_four: usize,
    len: usize,
) -> Result<ReductionResult, CoreError> {
    let contributions_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<f32>(),
        "general Pauli contribution length * scalar bytes",
    )?;
    let limits = resource_limits(client)?;
    preflight_allocation(contributions_bytes, limits)?;
    let contributions_handle = create_empty_buffer(client, contributions_bytes)?;
    launch_general_pauli_expectation_contributions(
        client,
        re_handle,
        im_handle,
        &contributions_handle,
        flip_mask,
        parity_mask,
        y_count_mod_four,
        len,
    )?;
    let mut dispatch_count = 0;
    let mut stride = len.next_power_of_two() / 2;
    while stride > 0 {
        launch_pairwise_sum(client, &contributions_handle, stride, len)?;
        dispatch_count += 1;
        stride /= 2;
    }
    Ok(ReductionResult {
        scalar_handle: contributions_handle,
        dispatch_count,
        temporary_buffer_bytes: contributions_bytes,
    })
}

fn reduce_z_expectation_block(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
    fused: bool,
) -> Result<ReductionResult, CoreError> {
    let first_partial_count = len.div_ceil(BLOCK_SIZE);
    let scalar_bytes = std::mem::size_of::<f32>();
    let first_partial_bytes = checked_allocation_bytes(
        first_partial_count,
        scalar_bytes,
        "first reduction partial length * scalar bytes",
    )?;
    let limits = resource_limits(client)?;
    preflight_allocation(first_partial_bytes, limits)?;
    let first_partial_handle = create_empty_buffer(client, first_partial_bytes)?;
    let contribution_bytes = if fused {
        launch_fused_z_expectation_block_sum(
            client,
            re_handle,
            im_handle,
            &first_partial_handle,
            parity_mask,
            len,
        )?;
        0
    } else {
        let contributions_bytes = checked_allocation_bytes(
            len,
            scalar_bytes,
            "block contribution length * scalar bytes",
        )?;
        preflight_allocation(contributions_bytes, limits)?;
        let contributions_handle = create_empty_buffer(client, contributions_bytes)?;
        launch_z_expectation_contributions(
            client,
            re_handle,
            im_handle,
            &contributions_handle,
            parity_mask,
            len,
        )?;
        launch_block_sum(
            client,
            &contributions_handle,
            &first_partial_handle,
            len,
            first_partial_count,
        )?;
        contributions_bytes
    };

    let mut dispatch_count = 1;
    let mut current_handle = first_partial_handle;
    let mut current_len = first_partial_count;
    let mut temporary_buffer_bytes = contribution_bytes.checked_add(first_partial_bytes).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "reduction temporary peak sum",
        },
    )?;
    while current_len > 1 {
        let next_len = current_len.div_ceil(BLOCK_SIZE);
        let next_bytes = checked_allocation_bytes(
            next_len,
            scalar_bytes,
            "next reduction partial length * scalar bytes",
        )?;
        preflight_allocation(next_bytes, limits)?;
        let next_handle = create_empty_buffer(client, next_bytes)?;
        launch_block_sum(client, &current_handle, &next_handle, current_len, next_len)?;
        dispatch_count += 1;
        let partial_peak_bytes = checked_allocation_bytes(
            current_len
                .checked_add(next_len)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "reduction partial length sum",
                })?,
            scalar_bytes,
            "reduction partial peak bytes",
        )?;
        temporary_buffer_bytes = temporary_buffer_bytes.max(partial_peak_bytes);
        current_handle = next_handle;
        current_len = next_len;
    }

    Ok(ReductionResult {
        scalar_handle: current_handle,
        dispatch_count,
        temporary_buffer_bytes,
    })
}

fn z_qubit_parity_mask(
    n_qubits: usize,
    z_qubits: &[usize],
    allow_identity: bool,
) -> Result<u64, CoreError> {
    if z_qubits.is_empty() && !allow_identity {
        return Err(CoreError::UnsupportedCapability(
            "single_term_z_expectation requires at least one Z qubit",
        ));
    }
    let mut mask = 0u64;
    for &qubit in z_qubits {
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let bit = logical_qubit_mask(qubit)?;
        if (mask & bit) != 0 {
            return Err(CoreError::UnsupportedCapability(
                "single_term_z_expectation requires unique Z qubits",
            ));
        }
        mask |= bit;
    }
    Ok(mask)
}

fn general_pauli_masks(
    n_qubits: usize,
    terms: &[Vec<(Pauli, usize)>],
) -> Result<Vec<(u64, u64, usize)>, CoreError> {
    if terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires at least one term",
        ));
    }
    terms
        .iter()
        .map(|term| {
            if term.is_empty() {
                return Err(CoreError::UnsupportedCapability(
                    "general_pauli_expectations requires non-identity terms",
                ));
            }
            let mut seen = 0u64;
            let mut flip_mask = 0u64;
            let mut parity_mask = 0u64;
            let mut y_count = 0usize;
            for &(pauli, qubit) in term {
                if qubit >= n_qubits {
                    return Err(CoreError::QubitOutOfRange(qubit));
                }
                let bit = logical_qubit_mask(qubit)?;
                if (seen & bit) != 0 {
                    return Err(CoreError::UnsupportedCapability(
                        "general_pauli_expectations requires unique qubits within each term",
                    ));
                }
                seen |= bit;
                match pauli {
                    Pauli::X => flip_mask |= bit,
                    Pauli::Y => {
                        flip_mask |= bit;
                        parity_mask |= bit;
                        y_count += 1;
                    }
                    Pauli::Z => parity_mask |= bit,
                }
            }
            Ok((flip_mask, parity_mask, y_count % 4))
        })
        .collect()
}

fn launch_probabilities(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    probability_handle: &cubecl::server::Handle,
    len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values above, and the launch
    // dimensions cover exactly the `len` amplitudes consumed by the kernel.
    launch_kernel("metal probability kernel launch failed", || unsafe {
        probabilities_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(probability_handle.clone(), len),
            len,
        );
    })
}

fn launch_marginal_probabilities(launch: MarginalProbabilityLaunch<'_>) -> Result<(), CoreError> {
    let MarginalProbabilityLaunch {
        client,
        re_handle,
        im_handle,
        probability_handle,
        subset_handle,
        state_len,
        subset_len,
        output_len,
    } = launch;
    let cube_dim = CubeDim::new(client, output_len);
    let cube_count = calculate_cube_count_elemwise(client, output_len, cube_dim);
    let address_type = required_address_type(
        state_len.max(output_len),
        &[
            logical_usize_lanes(state_len),
            logical_usize_lanes(output_len),
        ],
    );
    validate_address_type(client, address_type)?;

    // SAFETY: State handles cover `state_len` values, the output handle covers
    // `output_len` values, and the descriptor allocation contains at least one
    // element while the kernel receives the validated logical `subset_len`.
    launch_kernel(
        "metal marginal probability kernel launch failed",
        || unsafe {
            marginal_probabilities_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(re_handle.clone(), state_len),
                BufferArg::from_raw_parts(im_handle.clone(), state_len),
                BufferArg::from_raw_parts(probability_handle.clone(), output_len),
                BufferArg::from_raw_parts(subset_handle.clone(), subset_len),
                state_len,
                subset_len,
                output_len,
            );
        },
    )
}

fn launch_z_expectation_contributions(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    contributions_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
) -> Result<(), CoreError> {
    let parity_lanes = logical_lanes(parity_mask);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[parity_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values, and each work item
    // writes one disjoint contribution slot.
    launch_kernel("metal Z-expectation kernel launch failed", || unsafe {
        z_expectation_contributions_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            parity_lanes.low,
            parity_lanes.high,
            len,
        );
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_general_pauli_expectation_contributions(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    contributions_handle: &cubecl::server::Handle,
    flip_mask: u64,
    parity_mask: u64,
    y_count_mod_four: usize,
    len: usize,
) -> Result<(), CoreError> {
    let flip_lanes = logical_lanes(flip_mask);
    let parity_lanes = logical_lanes(parity_mask);
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[flip_lanes, parity_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` f32 values, and each work item
    // writes one disjoint contribution slot while reading valid amplitudes.
    launch_kernel("metal general-Pauli kernel launch failed", || unsafe {
        general_pauli_expectation_contributions_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            flip_lanes.low,
            flip_lanes.high,
            parity_lanes.low,
            parity_lanes.high,
            y_count_mod_four,
            len,
        );
    })
}

pub(super) fn launch_pairwise_sum(
    client: &Client,
    contributions_handle: &cubecl::server::Handle,
    stride: usize,
    len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, stride);
    let cube_count = calculate_cube_count_elemwise(client, stride, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(stride)]);
    validate_address_type(client, address_type)?;

    // SAFETY: Each work item mutates exactly one left-side contribution slot,
    // reading at most one right-side slot inside the same allocation.
    launch_kernel("metal pairwise reduction kernel launch failed", || unsafe {
        pairwise_sum_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(contributions_handle.clone(), len),
            stride,
            len,
        );
    })
}

fn launch_block_sum(
    client: &Client,
    input_handle: &cubecl::server::Handle,
    output_handle: &cubecl::server::Handle,
    input_len: usize,
    output_len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new_1d(BLOCK_SIZE as u32);
    let cube_count = CubeCount::Static(output_len as u32, 1, 1);
    let address_type = required_address_type(
        input_len,
        &[
            logical_usize_lanes(input_len.saturating_sub(1)),
            logical_usize_lanes(output_len),
        ],
    );
    validate_address_type(client, address_type)?;

    // SAFETY: Each cube reads one zero-padded block and writes one disjoint
    // partial sum. Shared memory is sized exactly to the fixed cube dimension.
    launch_kernel("metal block-reduction kernel launch failed", || unsafe {
        block_sum_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(input_handle.clone(), input_len),
            BufferArg::from_raw_parts(output_handle.clone(), output_len),
            input_len,
            BLOCK_SIZE,
        );
    })
}

fn launch_fused_z_expectation_block_sum(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    output_handle: &cubecl::server::Handle,
    parity_mask: u64,
    len: usize,
) -> Result<(), CoreError> {
    let parity_lanes = logical_lanes(parity_mask);
    let output_len = len.div_ceil(BLOCK_SIZE);
    let cube_dim = CubeDim::new_1d(BLOCK_SIZE as u32);
    let cube_count = CubeCount::Static(output_len as u32, 1, 1);
    let address_type = required_address_type(len, &[parity_lanes]);
    validate_address_type(client, address_type)?;

    // SAFETY: Amplitude handles contain `len` values, and each cube writes one
    // disjoint partial sum after zero-padding its final incomplete block.
    launch_kernel("metal fused Z-reduction kernel launch failed", || unsafe {
        fused_z_expectation_block_sum_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(output_handle.clone(), output_len),
            parity_lanes.low,
            parity_lanes.high,
            len,
            BLOCK_SIZE,
        );
    })
}

fn launch_copy_expectation_scalar(
    client: &Client,
    contributions_handle: &cubecl::server::Handle,
    expectations_handle: &cubecl::server::Handle,
    output_index: usize,
    expectation_count: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, 1);
    let cube_count = calculate_cube_count_elemwise(client, 1, cube_dim);
    let address_type =
        required_address_type(expectation_count, &[logical_usize_lanes(output_index)]);
    validate_address_type(client, address_type)?;

    // SAFETY: `contributions_handle` contains at least one f32 value and
    // `expectations_handle` is allocated for `expectation_count` f32 values.
    launch_kernel("metal expectation-copy kernel launch failed", || unsafe {
        copy_expectation_scalar_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(contributions_handle.clone(), 1),
            BufferArg::from_raw_parts(expectations_handle.clone(), expectation_count),
            output_index,
        );
    })
}
