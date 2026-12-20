use super::{
    device::{metal_client, sync_client},
    dispatch::{launch_gate, launch_unitary, UnitaryScratch},
    execution::{
        execute_plan_to_device_with_lifecycle_and_allocation,
        execute_to_device_with_fusion_and_extra,
    },
    metrics::{MetalCompactSampleCountsResult, MetalIdealCountsResult, MetalSampleCountsResult},
    readback::{
        checked_ideal_counts_len, checked_readback, decode_compact_sample_metadata,
        decode_compact_sample_rows, decode_shot_metadata, decode_sparse_shot_counts,
        try_copy_readback, validate_sample_counts_readback,
    },
    resource::{
        checked_allocation_bytes, checked_compact_sample_rows_bytes,
        checked_compact_sample_rows_readback, checked_sample_counts_len,
        checked_shot_device_layout, checked_shot_readback_layout, checked_shot_view,
        compact_sample_payload_upper_bound, compact_sample_row_capacity, create_buffer,
        create_empty_buffer, create_zero_buffer, logical_usize_lanes, preflight_allocation,
        read_buffer, required_address_type, resource_limits, validate_address_type,
        COMPACT_SAMPLE_METADATA_WORDS, COMPACT_SAMPLE_ROW_WORDS,
    },
    runtime::{launch_kernel, MetalExecutionPhase, MetalExecutionPhaseRecord},
};

use super::super::compact_counts::encode_compact_sample_entries;
use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    kernels::{
        measurement::{
            measurement_collapse_kernel, measurement_probabilities_kernel,
            measurement_sample_write_kernel,
        },
        sampler::{
            aggregate_sparse_counts_kernel, compact_sample_counts_kernel, ideal_counts_kernel,
            sample_counts_kernel,
        },
    },
    simulator::{
        resource::{
            checked_metal_shot_elements, measurement_outcome_words, MetalShotGrid, MetalShotLayout,
        },
        wide_measurement::{WideShot, WideTree},
        DeviceAllocationMember, ExecutionPlan, InitialState, PlanBackendKind, PlanReadback,
        RunOptions,
    },
    statevector::{try_reserve_vec, Precision},
};
use cubecl::{calculate_cube_count_elemwise, prelude::*};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

static SHOT_RNG_NONCE: AtomicU64 = AtomicU64::new(0);

/// Execute Metal shot semantics and return sparse classical counts.
///
/// The shot path is deliberately kept separate from the terminal dense
/// sampler. With `f32`, measurement-bearing circuits sample and collapse each
/// trajectory on the device, then return final classical-register counts.
/// Later gates observe the collapsed state; repeated classical writes keep the
/// last value. This path never silently falls back to the CPU implementation.
///
/// # Errors
///
/// Returns an error when validation, resource planning, Metal availability,
/// allocation, kernel execution, synchronization, or final readback fails.
pub fn run_shots(
    circuit: &Circuit,
    shots: usize,
    precision: Precision,
    seed: Option<u64>,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    Ok(run_shots_with_metrics(circuit, shots, precision, seed)?.counts)
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct MetalShotCountsResult {
    pub(super) counts: crate::simulator::cpu::ShotCounts,
    pub(super) trajectory_readbacks: usize,
    pub(super) final_readbacks: usize,
    pub(super) host_device_transfer_bytes: usize,
}

pub(super) fn run_shots_with_metrics(
    circuit: &Circuit,
    shots: usize,
    precision: Precision,
    seed: Option<u64>,
) -> Result<MetalShotCountsResult, CoreError> {
    let plan = ExecutionPlan::new_metal_shots(circuit, shots, precision)?;
    if shots == 0 {
        return Ok(MetalShotCountsResult {
            counts: Vec::new(),
            trajectory_readbacks: 0,
            final_readbacks: 0,
            host_device_transfer_bytes: 0,
        });
    }
    if !circuit
        .gates()
        .iter()
        .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Ok(MetalShotCountsResult {
            counts: vec![(Vec::new(), shots)],
            trajectory_readbacks: 0,
            final_readbacks: 0,
            host_device_transfer_bytes: 0,
        });
    }

    let client = metal_client()?;
    let limits = resource_limits(&client)?;
    let max_targets = circuit
        .gates()
        .iter()
        .filter_map(|gate| match gate {
            Gate::Measurement { targets, .. } => Some(targets.len()),
            _ => None,
        })
        .max()
        .unwrap_or(1);
    let layout = checked_shot_device_layout(
        circuit.n_qubits(),
        circuit.n_clbits(),
        shots,
        max_targets,
        limits.alignment_bytes,
    )?;
    for bytes in [
        layout.state_bytes,
        layout.classical_bytes,
        layout.probability_bytes,
        layout.row_bytes,
        layout.shot_u32_bytes,
        layout.outcome_bytes,
        16,
    ] {
        preflight_allocation(bytes, limits)?;
    }
    // The largest active shot grid and all backing operands are checked after
    // byte/resource preflight, before creating buffers. Individual launches
    // also check their actual rounded grid and bound independently.
    let max_work = (layout.state_bytes / size_of::<f32>())
        .max(layout.classical_bytes / size_of::<u32>())
        .max(layout.probability_bytes / size_of::<f32>())
        .max(shots);
    let max_operand = max_work
        .max(layout.row_bytes / size_of::<u32>())
        .max(layout.outcome_bytes / size_of::<u32>());
    shot_launch_geometry(&client, max_work, max_operand)?;
    let max_outcomes = layout.probability_bytes / size_of::<f32>() / shots;
    let largest_wide = WideTree::checked(shots, max_outcomes)?;
    if let Some(tree) = &largest_wide {
        preflight_allocation(tree.bytes(), limits)?;
        tree.check_launch_sizes(|work, operands| {
            shot_launch_geometry(&client, work, operands.max(max_operand)).map(|_| ())
        })?;
    }
    let wide_storage = largest_wide
        .as_ref()
        .map(|tree| create_empty_buffer(&client, tree.bytes()))
        .transpose()?;
    let mut state_re = create_zero_buffer(&client, layout.state_bytes)?;
    let mut state_im = create_zero_buffer(&client, layout.state_bytes)?;
    let classical = create_zero_buffer(&client, layout.classical_bytes.max(4))?;
    let status = create_zero_buffer(&client, layout.shot_u32_bytes)?;
    let outcomes_handle = create_zero_buffer(&client, layout.outcome_bytes)?;
    let probabilities = create_empty_buffer(&client, layout.probability_bytes.max(4))?;
    let rows = create_empty_buffer(&client, layout.row_bytes.max(4))?;
    let metadata = create_zero_buffer(&client, 16)?;
    launch_initialize_shots(
        &client,
        &state_re,
        &state_im,
        &classical,
        &status,
        shots,
        layout.stride_elems,
        layout.classical_words.max(1),
    )?;
    let actual_seed = seed.unwrap_or_else(|| {
        let clock = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos() as u64);
        clock
            ^ (u64::from(std::process::id()) << 32)
            ^ SHOT_RNG_NONCE.fetch_add(1, Ordering::Relaxed)
    });
    let mut measurement_ordinal = 0usize;
    let mut unitary_backing: Option<(cubecl::server::Handle, cubecl::server::Handle)> = None;
    for gate in plan.circuit().gates() {
        if let Gate::Measurement { targets, cbits } = gate {
            let target_values: Vec<u32> = targets.iter().map(|v| *v as u32).collect();
            let cbit_values = cbits
                .iter()
                .copied()
                .map(MetalShotLayout::classical_descriptor)
                .collect::<Result<Vec<_>, _>>()?;
            let descriptor_bytes =
                targets
                    .len()
                    .checked_mul(4)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "measurement descriptor bytes",
                    })?;
            preflight_allocation(descriptor_bytes, limits)?;
            let target_handle = create_buffer(&client, u32::as_bytes(&target_values))?;
            let cbit_handle = create_buffer(&client, u32::as_bytes(&cbit_values))?;
            let outcome_count = 1usize.checked_shl(targets.len() as u32).ok_or(
                CoreError::ResourceSizeOverflow {
                    operation: "measurement outcome count",
                },
            )?;
            if let Some(tree) = WideTree::checked(shots, outcome_count)? {
                let ordinal = u32::try_from(measurement_ordinal).map_err(|_| {
                    CoreError::ResourceSizeOverflow {
                        operation: "measurement ordinal conversion",
                    }
                })?;
                let tree_handle = wide_storage.as_ref().ok_or_else(|| {
                    CoreError::BackendExecutionFailed("Metal wide shot storage missing".to_owned())
                })?;
                WideShot {
                    real: &state_re,
                    imaginary: &state_im,
                    bins: &probabilities,
                    tree_handle,
                    selected: &outcomes_handle,
                    classical: &classical,
                    status: &status,
                    targets: &target_handle,
                    cbits: &cbit_handle,
                    row_stride: layout.stride_elems,
                    state_len: layout.state_len,
                    target_count: targets.len(),
                    outcomes: outcome_count,
                    classical_words: layout.classical_words.max(1),
                    seed: actual_seed,
                    shot_offset: 0,
                    ordinal,
                }
                .enqueue(&client, &tree, |work, operands| {
                    shot_launch_geometry(&client, work, operands)
                })?;
            } else {
                launch_measurement_probabilities(
                    &client,
                    &state_re,
                    &state_im,
                    &probabilities,
                    &target_handle,
                    shots,
                    layout.stride_elems,
                    layout.state_len,
                    targets.len(),
                    outcome_count,
                )?;
                launch_measurement_sample_write(
                    &client,
                    &probabilities,
                    &outcomes_handle,
                    &classical,
                    &status,
                    &target_handle,
                    &cbit_handle,
                    shots,
                    targets.len(),
                    outcome_count,
                    layout.classical_words.max(1),
                    actual_seed,
                    measurement_ordinal,
                )?;
            }
            launch_measurement_collapse(
                &client,
                &state_re,
                &state_im,
                &outcomes_handle,
                &probabilities,
                &target_handle,
                shots,
                layout.stride_elems,
                layout.state_len,
                targets.len(),
                outcome_count,
            )?;
            measurement_ordinal =
                measurement_ordinal
                    .checked_add(1)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "measurement ordinal",
                    })?;
        } else if let Gate::UnitaryMatrix(unitary) = gate {
            if unitary_backing.is_none() {
                unitary_backing = Some((
                    create_empty_buffer(&client, layout.state_bytes)?,
                    create_empty_buffer(&client, layout.state_bytes)?,
                ));
            }
            let Some((scratch_re_backing, scratch_im_backing)) = unitary_backing.as_ref() else {
                return Err(CoreError::BackendExecutionFailed(
                    "metal shot unitary scratch buffers were not retained".to_owned(),
                ));
            };
            for shot in 0..shots {
                let mut re_view = checked_shot_view(
                    &state_re,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                let mut im_view = checked_shot_view(
                    &state_im,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                let scratch_re = checked_shot_view(
                    scratch_re_backing,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                let scratch_im = checked_shot_view(
                    scratch_im_backing,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                let mut scratch = Some(UnitaryScratch {
                    re: scratch_re,
                    im: scratch_im,
                });
                // Force the scratch-output path even for one- and two-qubit
                // matrices. `launch_gate` lowers those arities in place,
                // which would leave the padded scratch row unwritten before
                // the required whole-backing swap.
                launch_unitary(
                    &client,
                    &mut re_view,
                    &mut im_view,
                    layout.state_len,
                    unitary,
                    &mut scratch,
                )?;
            }
            let Some((scratch_re, scratch_im)) = unitary_backing.as_mut() else {
                return Err(CoreError::BackendExecutionFailed(
                    "metal shot unitary scratch buffers were not retained".to_owned(),
                ));
            };
            // Swap the whole padded backings exactly once and retain the old
            // input backing as scratch. Besides enabling a later unitary, this
            // keeps queued row-view input bindings alive until synchronization.
            std::mem::swap(&mut state_re, scratch_re);
            std::mem::swap(&mut state_im, scratch_im);
        } else {
            for shot in 0..shots {
                let mut re_view = checked_shot_view(
                    &state_re,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                let mut im_view = checked_shot_view(
                    &state_im,
                    shot,
                    layout.stride_bytes,
                    layout.logical_state_bytes,
                    layout.state_bytes,
                )?;
                launch_gate(
                    &client,
                    &mut re_view,
                    &mut im_view,
                    layout.state_len,
                    gate,
                    &mut None,
                )?;
            }
        }
    }
    launch_sparse_aggregation(
        &client,
        &classical,
        &status,
        &rows,
        &metadata,
        shots,
        layout.classical_words.max(1),
        layout.row_words,
    )?;
    sync_client(&client, &[&metadata, &rows, &state_re, &state_im])?;
    let metadata_bytes = read_buffer(&client, metadata)?;
    let metadata_values = checked_readback::<u32>(&metadata_bytes, 4, "shot metadata")?;
    let row_count = decode_shot_metadata(metadata_values, shots)?;
    let readback = checked_shot_readback_layout(row_count, layout.row_words, layout.row_bytes)?;
    let raw = read_buffer(
        &client,
        rows.clone()
            .offset_end(u64::try_from(readback.trim_bytes).map_err(|_| {
                CoreError::ResourceSizeOverflow {
                    operation: "shot aggregation prefix offset",
                }
            })?),
    )?;
    let values = checked_readback::<u32>(&raw, readback.prefix_elements, "shot aggregation rows")?;
    let counts = decode_sparse_shot_counts(
        values,
        row_count,
        layout.row_words,
        layout.classical_limbs,
        circuit.n_clbits(),
        shots,
    )?;
    Ok(MetalShotCountsResult {
        counts,
        trajectory_readbacks: 0,
        final_readbacks: 2,
        host_device_transfer_bytes: readback.transfer_bytes,
    })
}

/// Execute `circuit` with Metal and read back dense native sample counts.
///
/// # Errors
///
/// Returns an error when validation, resource planning, Metal availability,
/// allocation, kernel execution, synchronization, or readback fails.
pub fn sample_counts_with_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
) -> Result<MetalSampleCountsResult, CoreError> {
    // State-length representability is an invalid-input check and therefore
    // precedes the native counter and RNG-width capability checks below.  In
    // particular, removing the historical 24-qubit admission gate must not
    // change the established invalid -> unsupported precedence.
    let len = checked_sample_counts_len(circuit.n_qubits(), shots)?;
    if shots == 0 {
        let mut counts = try_reserve_vec::<u32>(len)?;
        counts.resize(len, 0);
        return Ok(MetalSampleCountsResult {
            counts,
            host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
        });
    }

    let counts_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<u32>(),
        "native counts length * scalar bytes",
    )?;
    let counts_readback = PlanReadback::buffer(
        len,
        std::mem::size_of::<u32>(),
        len,
        std::mem::size_of::<u32>(),
    )?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
        &[DeviceAllocationMember::Output(counts_bytes)],
        counts_readback,
    )?;
    let counts_handle = create_zero_buffer(&execution.client, counts_bytes)?;
    launch_sample_counts(
        &execution.client,
        &execution.re_handle,
        &execution.im_handle,
        &counts_handle,
        shots,
        seed,
        execution.len,
    )?;

    sync_client(&execution.client, &[&counts_handle])?;
    let transfer_started = Instant::now();
    let count_bytes = read_buffer(&execution.client, counts_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = count_bytes.len();
    let counts = checked_readback::<u32>(&count_bytes, len, "sample counts")?;
    validate_sample_counts_readback(counts, shots)?;
    Ok(MetalSampleCountsResult {
        counts: try_copy_readback(counts)?,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
    })
}

/// Execute the Metal terminal sampler and return a compact C1 payload.
///
/// The stochastic kernel still uses a dense device counter for atomic shot
/// aggregation, but a second device-side pass converts its nonzero support to
/// ordered rows before any host readback. The host receives only bounded rows
/// plus metadata and builds the canonical C1 envelope from them. The
/// independently callable dense producer remains available for a selector's
/// pre-dispatch dense choice; no compact execution failure can select it.
#[doc(hidden)]
pub fn sample_compact_counts_with_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
) -> Result<MetalCompactSampleCountsResult, CoreError> {
    sample_compact_counts_with_options_and_metrics(
        circuit,
        shots,
        seed,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
}

/// Execute the Metal terminal sampler from a run-scoped initial state.
#[doc(hidden)]
pub fn sample_compact_counts_with_options_and_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
    options: RunOptions<'_>,
) -> Result<MetalCompactSampleCountsResult, CoreError> {
    let mut lifecycle = MetalExecutionPhaseRecord::new();
    let len = checked_sample_counts_len(circuit.n_qubits(), shots)?;
    if shots == 0 {
        let encode_started = Instant::now();
        let payload =
            encode_compact_sample_entries(circuit.n_qubits(), Precision::F32, shots, Vec::new())?;
        return Ok(MetalCompactSampleCountsResult {
            payload,
            payload_entry_count: 0,
            encode_seconds: encode_started.elapsed().as_secs_f64(),
            host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
        });
    }

    let row_capacity = compact_sample_row_capacity(len, shots)?;
    let counts_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<u32>(),
        "native counts length * scalar bytes",
    )?;
    let rows_bytes = checked_compact_sample_rows_bytes(row_capacity)?;
    let metadata_bytes = checked_allocation_bytes(
        COMPACT_SAMPLE_METADATA_WORDS,
        std::mem::size_of::<u32>(),
        "compact native counts metadata bytes",
    )?;
    let readback_elements = row_capacity
        .checked_mul(COMPACT_SAMPLE_ROW_WORDS)
        .and_then(|elements| elements.checked_add(COMPACT_SAMPLE_METADATA_WORDS))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "compact native counts readback elements",
        })?;
    let readback = PlanReadback::buffer(
        readback_elements,
        std::mem::size_of::<u32>(),
        compact_sample_payload_upper_bound(row_capacity)?,
        std::mem::size_of::<u8>(),
    )?;
    lifecycle.enter(MetalExecutionPhase::Allocation);
    let plan = lifecycle.map_result(ExecutionPlan::new_with_readback_and_pre_dispatch_outputs(
        circuit,
        options,
        PlanBackendKind::MetalFused,
        &[
            DeviceAllocationMember::Output(counts_bytes),
            DeviceAllocationMember::Output(rows_bytes),
            DeviceAllocationMember::Output(metadata_bytes),
        ],
        readback,
    ))?;
    let (execution, (counts_handle, rows_handle, metadata_handle)) =
        execute_plan_to_device_with_lifecycle_and_allocation(
            &plan,
            Some(&mut lifecycle),
            |client| {
                let counts_handle = create_zero_buffer(client, counts_bytes)?;
                let rows_handle = create_empty_buffer(client, rows_bytes)?;
                let metadata_handle = create_empty_buffer(client, metadata_bytes)?;
                Ok((counts_handle, rows_handle, metadata_handle))
            },
        )?;
    lifecycle.map_result(launch_sample_counts(
        &execution.client,
        &execution.re_handle,
        &execution.im_handle,
        &counts_handle,
        shots,
        seed,
        execution.len,
    ))?;
    lifecycle.map_result(launch_compact_sample_counts(
        &execution.client,
        &counts_handle,
        &rows_handle,
        &metadata_handle,
        execution.len,
        row_capacity,
    ))?;

    lifecycle.enter(MetalExecutionPhase::Synchronization);
    lifecycle.map_result(sync_client(
        &execution.client,
        &[&metadata_handle, &rows_handle],
    ))?;
    lifecycle.enter(MetalExecutionPhase::Readback);
    let transfer_started = Instant::now();
    let metadata = lifecycle.map_result(read_buffer(&execution.client, metadata_handle))?;
    let metadata_values = lifecycle.map_result(checked_readback::<u32>(
        &metadata,
        COMPACT_SAMPLE_METADATA_WORDS,
        "compact sample metadata",
    ))?;
    lifecycle.enter(MetalExecutionPhase::Validation);
    let row_count = lifecycle.map_result(decode_compact_sample_metadata(
        metadata_values,
        row_capacity,
        shots,
    ))?;
    let row_readback = lifecycle.map_result(checked_compact_sample_rows_readback(
        row_count,
        row_capacity,
    ))?;
    lifecycle.enter(MetalExecutionPhase::Readback);
    let rows = lifecycle.map_result(read_buffer(
        &execution.client,
        rows_handle
            .clone()
            .offset_end(u64::try_from(row_readback.trim_bytes).map_err(|_| {
                CoreError::ResourceSizeOverflow {
                    operation: "compact sample row prefix offset",
                }
            })?),
    ))?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes =
        metadata
            .len()
            .checked_add(rows.len())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "compact sample readback byte total",
            })?;
    let row_values = lifecycle.map_result(checked_readback::<u32>(
        &rows,
        row_readback.prefix_elements,
        "compact sample rows",
    ))?;
    let encode_started = Instant::now();
    lifecycle.enter(MetalExecutionPhase::Validation);
    let entries = lifecycle.map_result(decode_compact_sample_rows(row_values, row_count))?;
    let payload = lifecycle.map_result(encode_compact_sample_entries(
        circuit.n_qubits(),
        Precision::F32,
        shots,
        entries,
    ))?;
    Ok(MetalCompactSampleCountsResult {
        payload,
        payload_entry_count: row_count,
        encode_seconds: encode_started.elapsed().as_secs_f64(),
        host_device_transfer_seconds,
        host_device_transfer_bytes,
    })
}

/// Execute `circuit` with Metal and read back dense deterministic ideal counts.
///
/// # Errors
///
/// Returns an error when the backend cannot complete execution.
pub fn ideal_counts_with_metrics(
    circuit: &Circuit,
    shots: usize,
) -> Result<MetalIdealCountsResult, CoreError> {
    ideal_counts_with_options_and_metrics(
        circuit,
        shots,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
}

/// Execute Metal ideal sampling from a run-scoped initial state.
///
/// # Errors
///
/// Returns an error when precision, validation, allocation, Metal execution,
/// synchronization, or readback fails.
#[doc(hidden)]
pub fn ideal_counts_with_options_and_metrics(
    circuit: &Circuit,
    shots: usize,
    options: RunOptions<'_>,
) -> Result<MetalIdealCountsResult, CoreError> {
    if options.precision != Precision::F32 {
        return Err(CoreError::UnsupportedPrecision(
            "Metal ideal counts require f32".to_owned(),
        ));
    }
    let len = checked_ideal_counts_len(circuit.n_qubits(), shots)?;
    let weighted_counts_bytes = checked_allocation_bytes(
        len,
        std::mem::size_of::<f32>(),
        "native ideal counts length * scalar bytes",
    )?;
    let ideal_counts_readback = PlanReadback::buffer(
        len,
        std::mem::size_of::<f32>(),
        len,
        std::mem::size_of::<f32>(),
    )?;
    let execution = execute_to_device_with_fusion_and_extra(
        circuit,
        options,
        true,
        &[DeviceAllocationMember::Output(weighted_counts_bytes)],
        ideal_counts_readback,
    )?;
    let weighted_counts_handle = create_empty_buffer(&execution.client, weighted_counts_bytes)?;
    launch_ideal_counts(
        &execution.client,
        &execution.re_handle,
        &execution.im_handle,
        &weighted_counts_handle,
        shots,
        execution.len,
    )?;

    sync_client(&execution.client, &[&weighted_counts_handle])?;
    let transfer_started = Instant::now();
    let weighted_count_bytes = read_buffer(&execution.client, weighted_counts_handle)?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = weighted_count_bytes.len();
    let weighted_counts =
        checked_readback::<f32>(&weighted_count_bytes, execution.len, "ideal counts")?;
    Ok(MetalIdealCountsResult {
        weighted_counts: try_copy_readback(weighted_counts)?,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
    })
}

/// Execute `circuit` with Metal and read back only a Z-only Pauli expectation.
///
/// # Errors
///
/// Returns an error when the term shape is invalid or the backend cannot
#[allow(clippy::too_many_arguments)]
fn launch_sample_counts(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    counts_handle: &cubecl::server::Handle,
    shots: usize,
    seed: u32,
    len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, shots);
    let cube_count = calculate_cube_count_elemwise(client, shots, cube_dim);
    let address_type = required_address_type(
        len,
        &[
            logical_usize_lanes(len.saturating_sub(1)),
            logical_usize_lanes(shots),
        ],
    );
    validate_address_type(client, address_type)?;

    // SAFETY: Amplitude handles contain `len` f32 values, `counts_handle` is
    // allocated for `len` u32 values, and each shot atomically increments one
    // valid dense count slot selected by the exponential-race scan.
    launch_kernel("metal sample-count kernel launch failed", || unsafe {
        sample_counts_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(counts_handle.clone(), len),
            shots,
            seed,
            len,
        );
    })
}

fn launch_compact_sample_counts(
    client: &Client,
    counts_handle: &cubecl::server::Handle,
    rows_handle: &cubecl::server::Handle,
    metadata_handle: &cubecl::server::Handle,
    len: usize,
    row_capacity: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, 1);
    let cube_count = calculate_cube_count_elemwise(client, 1, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(len.saturating_sub(1))]);
    validate_address_type(client, address_type)?;
    let row_elements = row_capacity.checked_mul(COMPACT_SAMPLE_ROW_WORDS).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "compact native counts row launch elements",
        },
    )?;

    // SAFETY: dense counts cover `len` u32 values; the compact kernel writes
    // at most `row_capacity` ordered two-word rows and all four metadata lanes.
    launch_kernel(
        "metal compact sample-count kernel launch failed",
        || unsafe {
            compact_sample_counts_kernel::launch_unchecked(
                client,
                cube_count,
                cube_dim,
                address_type,
                BufferArg::from_raw_parts(counts_handle.clone(), len),
                BufferArg::from_raw_parts(rows_handle.clone(), row_elements),
                BufferArg::from_raw_parts(metadata_handle.clone(), COMPACT_SAMPLE_METADATA_WORDS),
                len,
                row_capacity,
            );
        },
    )
}

fn launch_ideal_counts(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    weighted_counts_handle: &cubecl::server::Handle,
    shots: usize,
    len: usize,
) -> Result<(), CoreError> {
    let cube_dim = CubeDim::new(client, len);
    let cube_count = calculate_cube_count_elemwise(client, len, cube_dim);
    let address_type = required_address_type(len, &[logical_usize_lanes(len.saturating_sub(1))]);
    validate_address_type(client, address_type)?;

    // SAFETY: Handles are allocated for `len` values, and each work item writes
    // one deterministic weighted-count slot from one amplitude pair.
    launch_kernel("metal ideal-count kernel launch failed", || unsafe {
        ideal_counts_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            BufferArg::from_raw_parts(weighted_counts_handle.clone(), len),
            shots as f32,
            len,
        );
    })
}
// CubeCL's generic elementwise helper narrows ceil(work / cube units) to u32.
// This path uses one grid axis, so use the validated x extent without that cast.
// The width also represents the padding invocations and every bound passed
// to the pointer/index metadata, not just the launch's active invocation count.
fn shot_launch_geometry(
    client: &Client,
    work: usize,
    operand_len: usize,
) -> Result<(CubeCount, CubeDim, AddressType), CoreError> {
    let cube_dim = CubeDim::new(client, work.min(u32::MAX as usize));
    let grid = MetalShotGrid::checked(
        work,
        cube_dim.num_elems(),
        client.properties().hardware.max_cube_count.0,
    )?;
    let address_type = shot_address_type(work, operand_len, grid.last_index);
    validate_address_type(client, address_type)?;
    Ok((CubeCount::new_1d(grid.cubes), cube_dim, address_type))
}

fn shot_address_type(work: usize, operand_len: usize, last_index: usize) -> AddressType {
    required_address_type(work.max(operand_len).max(last_index), &[])
}

#[allow(dead_code, clippy::too_many_arguments)]
fn launch_initialize_shots(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    classical: &cubecl::server::Handle,
    status: &cubecl::server::Handle,
    shots: usize,
    row_stride: usize,
    classical_words: usize,
) -> Result<(), CoreError> {
    let state_elements =
        checked_metal_shot_elements(shots, row_stride, "shot initialization state elements")?;
    let classical_elements = checked_metal_shot_elements(
        shots,
        classical_words,
        "shot initialization classical elements",
    )?;
    let work = state_elements.max(classical_elements).max(shots);
    let (cube_count, cube_dim, address_type) = shot_launch_geometry(client, work, work)?;
    // SAFETY: Every handle is allocated for the element count supplied below;
    // the checked dispatch size covers only those state, classical, and status buffers.
    launch_kernel("metal shot initialization launch failed", || unsafe {
        crate::kernels::measurement::initialize_shots_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), state_elements),
            BufferArg::from_raw_parts(state_im.clone(), state_elements),
            BufferArg::from_raw_parts(classical.clone(), classical_elements),
            BufferArg::from_raw_parts(status.clone(), shots),
            shots,
            row_stride,
            classical_words,
        );
    })
}

#[allow(dead_code, clippy::too_many_arguments)]
fn launch_measurement_probabilities(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    probabilities: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    shots: usize,
    row_stride: usize,
    state_len: usize,
    target_count: usize,
    outcome_count: usize,
) -> Result<(), CoreError> {
    let work = checked_metal_shot_elements(
        shots,
        outcome_count,
        "measurement probability dispatch size",
    )?;
    let state_elements =
        checked_metal_shot_elements(shots, row_stride, "measurement probability state elements")?;
    let (cube_count, cube_dim, address_type) = shot_launch_geometry(
        client,
        work,
        state_elements
            .max(target_count)
            .max(row_stride)
            .max(state_len)
            .max(shots),
    )?;
    // SAFETY: State rows, probability output, and target descriptors are
    // allocated for the exact checked lengths passed to the launch.
    launch_kernel("metal measurement probability launch failed", || unsafe {
        measurement_probabilities_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), state_elements),
            BufferArg::from_raw_parts(state_im.clone(), state_elements),
            BufferArg::from_raw_parts(probabilities.clone(), work),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            shots,
            row_stride,
            state_len,
            target_count,
            outcome_count,
        );
    })
}

#[allow(dead_code, clippy::too_many_arguments)]
fn launch_measurement_sample_write(
    client: &Client,
    probabilities: &cubecl::server::Handle,
    outcomes: &cubecl::server::Handle,
    classical: &cubecl::server::Handle,
    status: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    cbits: &cubecl::server::Handle,
    shots: usize,
    target_count: usize,
    outcome_count: usize,
    classical_words: usize,
    seed: u64,
    ordinal: usize,
) -> Result<(), CoreError> {
    let probability_elements = checked_metal_shot_elements(
        shots,
        outcome_count,
        "measurement sample probability elements",
    )?;
    let classical_elements = checked_metal_shot_elements(
        shots,
        classical_words,
        "measurement sample classical elements",
    )?;
    let outcome_words = measurement_outcome_words(outcome_count);
    let outcome_elements =
        checked_metal_shot_elements(shots, outcome_words, "measurement sample outcome elements")?;
    let (cube_count, cube_dim, address_type) = shot_launch_geometry(
        client,
        shots,
        probability_elements
            .max(classical_elements)
            .max(outcome_elements)
            .max(target_count)
            .max(classical_words)
            .max(outcome_count),
    )?;
    let seed_low = seed as u32;
    let seed_high = (seed >> 32) as u32;
    let ordinal = u32::try_from(ordinal).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "measurement ordinal conversion",
    })?;
    // SAFETY: All handles are sized for the checked shot, outcome, classical,
    // status, and target/cbit lengths supplied to the generated launcher.
    launch_kernel("metal measurement sample launch failed", || unsafe {
        measurement_sample_write_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(probabilities.clone(), probability_elements),
            BufferArg::from_raw_parts(outcomes.clone(), outcome_elements),
            BufferArg::from_raw_parts(classical.clone(), classical_elements),
            BufferArg::from_raw_parts(status.clone(), shots),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            BufferArg::from_raw_parts(cbits.clone(), target_count),
            shots,
            target_count,
            outcome_count,
            classical_words,
            seed_low,
            seed_high,
            0,
            ordinal,
            outcome_words == 2,
        );
    })
}

#[allow(dead_code, clippy::too_many_arguments)]
fn launch_measurement_collapse(
    client: &Client,
    state_re: &cubecl::server::Handle,
    state_im: &cubecl::server::Handle,
    outcomes: &cubecl::server::Handle,
    probabilities: &cubecl::server::Handle,
    targets: &cubecl::server::Handle,
    shots: usize,
    row_stride: usize,
    state_len: usize,
    target_count: usize,
    outcome_count: usize,
) -> Result<(), CoreError> {
    let work = checked_metal_shot_elements(shots, state_len, "measurement collapse dispatch size")?;
    let state_elements =
        checked_metal_shot_elements(shots, row_stride, "measurement collapse state elements")?;
    let probability_elements = checked_metal_shot_elements(
        shots,
        outcome_count,
        "measurement collapse probability elements",
    )?;
    let outcome_words = measurement_outcome_words(outcome_count);
    let outcome_elements = checked_metal_shot_elements(
        shots,
        outcome_words,
        "measurement collapse outcome elements",
    )?;
    let (cube_count, cube_dim, address_type) = shot_launch_geometry(
        client,
        work,
        state_elements
            .max(probability_elements)
            .max(outcome_elements)
            .max(target_count)
            .max(state_len)
            .max(row_stride)
            .max(shots),
    )?;
    // SAFETY: The checked launch covers exactly the allocated shot state rows;
    // outcomes, probabilities, and target descriptors use their planned lengths.
    launch_kernel("metal measurement collapse launch failed", || unsafe {
        measurement_collapse_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(state_re.clone(), state_elements),
            BufferArg::from_raw_parts(state_im.clone(), state_elements),
            BufferArg::from_raw_parts(outcomes.clone(), outcome_elements),
            BufferArg::from_raw_parts(probabilities.clone(), probability_elements),
            BufferArg::from_raw_parts(targets.clone(), target_count),
            shots,
            row_stride,
            state_len,
            target_count,
            outcome_words == 2,
        );
    })
}

#[allow(dead_code, clippy::too_many_arguments)]
fn launch_sparse_aggregation(
    client: &Client,
    classical: &cubecl::server::Handle,
    status: &cubecl::server::Handle,
    rows: &cubecl::server::Handle,
    metadata: &cubecl::server::Handle,
    shots: usize,
    classical_words: usize,
    row_words: usize,
) -> Result<(), CoreError> {
    let classical_elements = checked_metal_shot_elements(
        shots,
        classical_words,
        "shot aggregation classical elements",
    )?;
    let row_elements =
        checked_metal_shot_elements(shots, row_words, "shot aggregation row elements")?;
    let (cube_count, cube_dim, address_type) = shot_launch_geometry(
        client,
        1,
        classical_elements
            .max(row_elements)
            .max(shots)
            .max(classical_words)
            .max(row_words)
            .max(4),
    )?;
    // SAFETY: Classical/status inputs and sparse row/metadata outputs are
    // allocated for the exact checked lengths passed to the launcher.
    launch_kernel("metal sparse aggregation launch failed", || unsafe {
        aggregate_sparse_counts_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(classical.clone(), classical_elements),
            BufferArg::from_raw_parts(status.clone(), shots),
            BufferArg::from_raw_parts(rows.clone(), row_elements),
            BufferArg::from_raw_parts(metadata.clone(), 4),
            shots,
            classical_words,
            row_words,
        );
    })
}

#[test]
#[cfg(target_pointer_width = "64")]
fn metal_shot_address_uses_both_operand_extent_and_idle_grid_index() {
    let u32_max = u32::MAX as usize;
    assert_eq!(shot_address_type(u32_max, 8, u32_max), AddressType::U32);
    assert_eq!(shot_address_type(1, u32_max + 1, 31), AddressType::U64);
    assert_eq!(
        shot_address_type(u32_max, 8, u32_max + 32),
        AddressType::U64
    );
    assert_eq!(shot_address_type(u32_max + 1, 8, u32_max), AddressType::U64);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_shot_shader_widths_preserve_projection_writes_and_errors() -> Result<(), CoreError> {
    let client = metal_client()?;
    let shots = 4usize;
    let classical_words = 4usize;
    let row_words = classical_words + 2;
    let probabilities = [0.0f32, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let initial = [0x1234_5678u32, 1, 2, 0];
    let clear = [0x1234_5678u32, 1, 0, 0];
    let targets = create_buffer(&client, u32::as_bytes(&[0u32]))?;
    let cbits = create_buffer(&client, u32::as_bytes(&[65u32]))?;
    let probability = create_buffer(&client, f32::as_bytes(&probabilities))?;
    let (grid, dim, _) = shot_launch_geometry(&client, shots, shots * classical_words)?;

    for address_type in [AddressType::U32, AddressType::U64] {
        // Force each address representation on a *small* fixture. This does
        // not request a large allocation or a wide grid.
        validate_address_type(&client, address_type)?;
        let classical = create_buffer(&client, u32::as_bytes(&initial.repeat(shots)))?;
        let status = create_buffer(&client, u32::as_bytes(&[0u32, 0, 0, 7]))?;
        let outcomes = create_zero_buffer(&client, shots * size_of::<u32>())?;
        // SAFETY: The descriptor has one target at bit 0 and destination 65;
        // the buffers cover four shots, two outcomes and four words per shot.
        launch_kernel("metal measurement sample test launch failed", || unsafe {
            measurement_sample_write_kernel::launch_unchecked(
                &client,
                grid.clone(),
                dim,
                address_type,
                BufferArg::from_raw_parts(probability.clone(), probabilities.len()),
                BufferArg::from_raw_parts(outcomes.clone(), shots),
                BufferArg::from_raw_parts(classical.clone(), shots * classical_words),
                BufferArg::from_raw_parts(status.clone(), shots),
                BufferArg::from_raw_parts(targets.clone(), 1),
                BufferArg::from_raw_parts(cbits.clone(), 1),
                shots,
                1,
                2,
                classical_words,
                u32::MAX,
                u32::MAX,
                0,
                0,
                false,
            );
        })?;
        sync_client(&client, &[&outcomes, &classical, &status])?;
        let outcome_bytes = read_buffer(&client, outcomes.clone())?;
        let classical_bytes = read_buffer(&client, classical.clone())?;
        let status_bytes = read_buffer(&client, status.clone())?;
        assert_eq!(
            checked_readback::<u32>(&outcome_bytes, shots, "test outcomes")?,
            [1, 0, 0, 0]
        );
        assert_eq!(
            checked_readback::<u32>(&status_bytes, shots, "test statuses")?,
            [0, 0, 5, 7]
        );
        assert_eq!(
            checked_readback::<u32>(&classical_bytes, shots * classical_words, "test classical")?,
            [initial, clear, clear, clear].as_flattened(),
        );

        let state_len = 2;
        let row_stride = 4;
        let copy = |lanes: &[f32]| create_buffer(&client, f32::as_bytes(lanes));
        // Exercise the collapse leaf independently: selected amplitudes have
        // exact norm 1, and the discarded finite sentinels and padding differ.
        let re = copy(&[
            3., -1., 9., 8., 0., 3., 9., 8., 5., 7., 9., 8., 5., 7., 9., 8.,
        ])?;
        let im = copy(&[
            0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
        ])?;
        let state_elements = shots * row_stride;
        let (grid, dim, _) = shot_launch_geometry(&client, shots * state_len, state_elements)?;
        // SAFETY: State rows have two active plus two padding lanes; all
        // provided results and descriptors are in range for the same four shots.
        launch_kernel("metal measurement collapse test launch failed", || unsafe {
            measurement_collapse_kernel::launch_unchecked(
                &client,
                grid,
                dim,
                address_type,
                BufferArg::from_raw_parts(re.clone(), state_elements),
                BufferArg::from_raw_parts(im.clone(), state_elements),
                BufferArg::from_raw_parts(outcomes.clone(), shots),
                BufferArg::from_raw_parts(probability.clone(), probabilities.len()),
                BufferArg::from_raw_parts(targets.clone(), 1),
                shots,
                row_stride,
                state_len,
                1,
                false,
            );
        })?;
        sync_client(&client, &[&re, &im])?;
        let re = read_buffer(&client, re)?;
        let im = read_buffer(&client, im)?;
        assert_eq!(
            checked_readback::<f32>(&re, state_elements, "test real projection")?,
            [0., -1., 9., 8., 0., 0., 9., 8., 0., 0., 9., 8., 0., 0., 9., 8.]
        );
        assert_eq!(
            checked_readback::<f32>(&im, state_elements, "test imaginary projection")?,
            [0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]
        );

        let row_elements = shots * row_words;
        let rows = create_zero_buffer(&client, row_elements * size_of::<u32>())?;
        let metadata = create_zero_buffer(&client, 4 * size_of::<u32>())?;
        let (grid, dim, _) = shot_launch_geometry(&client, 1, row_elements)?;
        launch_kernel(
            "metal measurement aggregate test launch failed",
            // SAFETY: The allocation holds one possible row per shot, plus fixed
            // aggregate metadata. Its two count lanes follow the four key lanes.
            || unsafe {
                aggregate_sparse_counts_kernel::launch_unchecked(
                    &client,
                    grid,
                    dim,
                    address_type,
                    BufferArg::from_raw_parts(classical.clone(), shots * classical_words),
                    BufferArg::from_raw_parts(status.clone(), shots),
                    BufferArg::from_raw_parts(rows.clone(), row_elements),
                    BufferArg::from_raw_parts(metadata.clone(), 4),
                    shots,
                    classical_words,
                    row_words,
                );
            },
        )?;
        sync_client(&client, &[&rows, &metadata])?;
        let row_bytes = read_buffer(&client, rows)?;
        let words = checked_readback::<u32>(&row_bytes, row_elements, "test aggregate rows")?;
        assert_eq!(
            words[..2 * row_words],
            [initial[0], 1, 2, 0, 1, 0, clear[0], 1, 0, 0, 3, 0]
        );
        let metadata_bytes = read_buffer(&client, metadata)?;
        let meta = checked_readback::<u32>(&metadata_bytes, 4, "test metadata")?;
        assert_eq!(meta, [5, 2, 0, 0]);
        assert!(matches!(
            decode_shot_metadata(meta, shots),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_compact_sample_counts_capacity() -> Result<(), CoreError> {
    let client = metal_client()?;
    let counts = [0u32, 3, 0, 1, 0, 4, 0, 0];
    let dense = create_buffer(&client, u32::as_bytes(&counts))?;

    // Check device output both at capacity and with one row truncated.
    let ordered = [1u32, 3, 3, 1, 5, 4];
    for (capacity, expected_metadata) in [(3, [0u32, 3, 0, 0]), (2, [1, 2, 0, 0])] {
        let expected_rows = &ordered[..2 * capacity];
        let rows = create_zero_buffer(&client, std::mem::size_of_val(expected_rows))?;
        let metadata = create_buffer(&client, u32::as_bytes(&[u32::MAX; 4]))?;
        launch_compact_sample_counts(&client, &dense, &rows, &metadata, counts.len(), capacity)?;
        sync_client(&client, &[&metadata, &rows])?;

        let metadata = read_buffer(&client, metadata)?;
        assert_eq!(
            checked_readback::<u32>(&metadata, 4, "compact sample metadata")?,
            expected_metadata,
            "capacity {capacity}"
        );
        let rows = read_buffer(&client, rows)?;
        assert_eq!(
            checked_readback::<u32>(&rows, expected_rows.len(), "compact sample rows")?,
            expected_rows,
            "capacity {capacity}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_sparse_counts_compare_high_limb() -> Result<(), CoreError> {
    let client = metal_client()?;
    // M-008: 66 classical bits, identical low 64 bits, different high limbs.
    let a = [1u32, 0, 2, 0];
    let b = [1u32, 0, 1, 0];
    let keys = [a, b, a, b, a];
    let shots = keys.len();
    let row_words = a.len() + 2;
    let classical = create_buffer(&client, u32::as_bytes(keys.as_flattened()))?;
    let status = create_zero_buffer(&client, shots * size_of::<u32>())?;
    let rows = create_zero_buffer(&client, shots * row_words * size_of::<u32>())?;
    let metadata = create_buffer(&client, u32::as_bytes(&[u32::MAX; 4]))?;
    launch_sparse_aggregation(
        &client,
        &classical,
        &status,
        &rows,
        &metadata,
        shots,
        a.len(),
        row_words,
    )?;
    sync_client(&client, &[&metadata, &rows])?;

    // Check first-seen keys and counts in low-word-first order.
    let metadata = read_buffer(&client, metadata)?;
    let metadata = checked_readback::<u32>(&metadata, 4, "shot metadata")?;
    let rows = read_buffer(&client, rows)?;
    let rows = checked_readback::<u32>(&rows, shots * row_words, "shot aggregation rows")?;
    assert_eq!(
        &rows[..2 * row_words],
        [1, 0, 2, 0, 3, 0, 1, 0, 1, 0, 2, 0],
        "metadata {metadata:?}"
    );
    assert_eq!(metadata, [0, 2, 0, 0]);
    Ok(())
}
