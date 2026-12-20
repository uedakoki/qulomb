//! Metal resource, allocation, and readback boundary.
//!
//! This module owns checked layout arithmetic, device allocation preflight,
//! buffer creation, and host readback validation. Execution and kernel modules
//! consume these helpers without rebuilding resource semantics.

use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::prelude::*;

use crate::{
    compact_counts::MAX_COMPACT_NATIVE_COUNT_ENTRIES,
    error::CoreError,
    simulator::{resource::measurement_outcome_words, ExecutionPlan},
    statevector::{state_len, LogicalIndexLanes},
};

use super::runtime::backend_panic_error;

/// Device allocation limits exposed by `CubeCL`/Metal.
///
/// `max_page_size` is the only allocation limit that `CubeCL` exposes for the
/// Metal device.  We intentionally do not infer a total free-memory budget.
#[derive(Clone, Copy, Debug)]
pub(super) struct MetalResourceLimits {
    pub(super) max_allocation_bytes: usize,
    pub(super) alignment_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MetalShotDeviceLayout {
    pub(super) state_len: usize,
    pub(super) classical_limbs: usize,
    pub(super) classical_words: usize,
    pub(super) logical_state_bytes: usize,
    pub(super) stride_bytes: usize,
    pub(super) stride_elems: usize,
    pub(super) state_bytes: usize,
    pub(super) classical_bytes: usize,
    pub(super) probability_bytes: usize,
    pub(super) row_words: usize,
    pub(super) row_bytes: usize,
    pub(super) shot_u32_bytes: usize,
    pub(super) outcome_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShotReadbackLayout {
    pub(super) prefix_elements: usize,
    pub(super) prefix_bytes: usize,
    pub(super) trim_bytes: usize,
    pub(super) transfer_bytes: usize,
}

pub(super) const MAX_NATIVE_SAMPLE_SHOTS: usize = u32::MAX as usize;
pub(super) const MAX_NATIVE_IDEAL_SHOTS: usize = 1 << 24;
pub(super) const COMPACT_SAMPLE_ROW_WORDS: usize = 2;
pub(super) const COMPACT_SAMPLE_METADATA_WORDS: usize = 4;
pub(super) const COMPACT_SAMPLE_HEADER_AND_CHECKSUM_BYTES: usize = 36;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CompactSampleRowsReadback {
    pub(super) prefix_elements: usize,
    pub(super) trim_bytes: usize,
}

pub(super) fn checked_shot_device_layout(
    n_qubits: usize,
    n_clbits: usize,
    shots: usize,
    max_targets: usize,
    alignment_bytes: usize,
) -> Result<MetalShotDeviceLayout, CoreError> {
    if alignment_bytes == 0 || alignment_bytes % std::mem::size_of::<f32>() != 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal shot alignment is not compatible with f32 state rows".to_owned(),
        ));
    }
    let state_len = state_len(n_qubits)?;
    let classical_limbs = n_clbits
        .checked_add(63)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot classical limb count",
        })?
        / 64;
    let classical_words =
        classical_limbs
            .checked_mul(2)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot classical words",
            })?;
    let max_outcomes =
        1usize
            .checked_shl(max_targets as u32)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot outcome count",
            })?;
    let logical_state_bytes = state_len.checked_mul(std::mem::size_of::<f32>()).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "shot state row bytes",
        },
    )?;
    let stride_bytes =
        checked_aligned_bytes(logical_state_bytes, alignment_bytes, "shot state stride")?;
    let stride_elems = stride_bytes / std::mem::size_of::<f32>();
    let state_bytes = shots
        .checked_mul(stride_bytes)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot state backing",
        })?;
    let classical_bytes = shots
        .checked_mul(classical_words)
        .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot classical backing",
        })?;
    let probability_bytes = shots
        .checked_mul(max_outcomes)
        .and_then(|value| value.checked_mul(std::mem::size_of::<f32>()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot probability backing",
        })?;
    let row_words = classical_words
        .checked_add(2)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot aggregation row words",
        })?;
    let row_bytes = shots
        .checked_mul(row_words)
        .and_then(|value| value.checked_mul(std::mem::size_of::<u32>()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot aggregation backing",
        })?;
    let shot_u32_bytes =
        shots
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot u32 buffer bytes",
            })?;
    let outcome_bytes = checked_allocation_bytes(
        shots,
        measurement_outcome_words(max_outcomes) * std::mem::size_of::<u32>(),
        "shot selected outcome bytes",
    )?;
    Ok(MetalShotDeviceLayout {
        state_len,
        classical_limbs,
        classical_words,
        logical_state_bytes,
        stride_bytes,
        stride_elems,
        state_bytes,
        classical_bytes,
        probability_bytes,
        row_words,
        row_bytes,
        shot_u32_bytes,
        outcome_bytes,
    })
}

pub(super) fn checked_shot_readback_layout(
    row_count: usize,
    row_words: usize,
    total_row_bytes: usize,
) -> Result<ShotReadbackLayout, CoreError> {
    let prefix_elements =
        row_count
            .checked_mul(row_words)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot aggregation prefix elements",
            })?;
    let prefix_bytes = prefix_elements
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot aggregation prefix bytes",
        })?;
    let trim_bytes =
        total_row_bytes
            .checked_sub(prefix_bytes)
            .ok_or(CoreError::BackendExecutionFailed(
                "metal aggregation prefix exceeds row allocation".to_owned(),
            ))?;
    let transfer_bytes = 4usize
        .checked_mul(std::mem::size_of::<u32>())
        .and_then(|metadata_bytes| metadata_bytes.checked_add(prefix_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "shot final readback transfer bytes",
        })?;
    Ok(ShotReadbackLayout {
        prefix_elements,
        prefix_bytes,
        trim_bytes,
        transfer_bytes,
    })
}

pub(super) fn compact_sample_row_capacity(len: usize, shots: usize) -> Result<usize, CoreError> {
    let capacity = len.min(shots).min(MAX_COMPACT_NATIVE_COUNT_ENTRIES);
    if capacity == 0 {
        return Err(CoreError::BackendExecutionFailed(
            "positive-shot compact native counts have zero row capacity".to_owned(),
        ));
    }
    Ok(capacity)
}

pub(super) fn checked_compact_sample_rows_bytes(row_capacity: usize) -> Result<usize, CoreError> {
    checked_allocation_bytes(
        row_capacity,
        COMPACT_SAMPLE_ROW_WORDS
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "compact native counts row width bytes",
            })?,
        "compact native counts row allocation bytes",
    )
}

pub(super) fn compact_sample_payload_upper_bound(row_capacity: usize) -> Result<usize, CoreError> {
    let row_bytes = COMPACT_SAMPLE_ROW_WORDS
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "compact native counts canonical row bytes",
        })?;
    row_capacity
        .checked_mul(row_bytes)
        .and_then(|bytes| bytes.checked_add(COMPACT_SAMPLE_HEADER_AND_CHECKSUM_BYTES))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "compact native counts canonical payload bytes",
        })
}

pub(super) fn checked_compact_sample_rows_readback(
    row_count: usize,
    row_capacity: usize,
) -> Result<CompactSampleRowsReadback, CoreError> {
    if row_count > row_capacity {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample row count exceeds its allocated capacity".to_owned(),
        ));
    }
    let prefix_elements =
        row_count
            .checked_mul(COMPACT_SAMPLE_ROW_WORDS)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "compact native counts row prefix elements",
            })?;
    let trimmed_rows =
        row_capacity
            .checked_sub(row_count)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "compact native counts row trim count",
            })?;
    let trim_bytes = checked_compact_sample_rows_bytes(trimmed_rows)?;
    Ok(CompactSampleRowsReadback {
        prefix_elements,
        trim_bytes,
    })
}

pub(super) fn checked_sample_counts_len(n_qubits: usize, shots: usize) -> Result<usize, CoreError> {
    let len = state_len(n_qubits)?;
    if shots > MAX_NATIVE_SAMPLE_SHOTS {
        return Err(CoreError::UnsupportedCapability(
            "native sampler counts require shots <= u32::MAX",
        ));
    }

    // The current sampler kernel hashes the basis index as a u32. A U64
    // address type is still sound at the 32-qubit boundary because its largest
    // basis index is exactly u32::MAX, but any non-zero high lane would alias a
    // lower basis state in the random stream. Reject that true kernel
    // capability before client lookup, resource planning, or allocation.
    let max_basis_index = len - 1;
    if logical_usize_lanes(max_basis_index).high != 0 {
        return Err(CoreError::UnsupportedCapability(
            "metal native sampler counts require basis indices <= u32::MAX",
        ));
    }

    Ok(len)
}

/// Validate the terminal dense native-counts readback before it crosses the
/// backend boundary.
pub(super) fn resource_limits(client: &Client) -> Result<MetalResourceLimits, CoreError> {
    let properties = client.properties();
    let max_allocation_bytes = usize::try_from(properties.memory.max_page_size).map_err(|_| {
        CoreError::ResourceSizeOverflow {
            operation: "device max_page_size conversion",
        }
    })?;
    let alignment_bytes = usize::try_from(properties.memory.alignment).map_err(|_| {
        CoreError::ResourceSizeOverflow {
            operation: "device allocation alignment conversion",
        }
    })?;
    if alignment_bytes == 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal reported zero allocation alignment".to_owned(),
        ));
    }
    Ok(MetalResourceLimits {
        max_allocation_bytes,
        alignment_bytes,
    })
}

pub(super) fn checked_allocation_bytes(
    element_count: usize,
    element_bytes: usize,
    operation: &'static str,
) -> Result<usize, CoreError> {
    element_count
        .checked_mul(element_bytes)
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

pub(super) fn checked_shot_view(
    backing: &cubecl::server::Handle,
    shot: usize,
    stride_bytes: usize,
    logical_bytes: usize,
    backing_bytes: usize,
) -> Result<cubecl::server::Handle, CoreError> {
    let start = shot
        .checked_mul(stride_bytes)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "metal shot row offset",
        })?;
    let end = backing_bytes
        .checked_sub(start)
        .and_then(|remaining| remaining.checked_sub(logical_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "metal shot row bounds",
        })?;
    let start = u64::try_from(start).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "metal shot row offset conversion",
    })?;
    let end = u64::try_from(end).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "metal shot row end conversion",
    })?;
    let view = backing.clone().offset_start(start).offset_end(end);
    let expected_bytes =
        u64::try_from(logical_bytes).map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "metal shot row size conversion",
        })?;
    if view.size_in_used() != expected_bytes {
        return Err(CoreError::BackendExecutionFailed(
            "metal shot row view has an unexpected size".to_owned(),
        ));
    }
    Ok(view)
}

pub(super) fn logical_lanes(value: u64) -> LogicalIndexLanes {
    LogicalIndexLanes::from_u64(value)
}

pub(super) fn logical_usize_lanes(value: usize) -> LogicalIndexLanes {
    logical_lanes(value as u64)
}

pub(super) fn required_address_type(array_len: usize, lanes: &[LogicalIndexLanes]) -> AddressType {
    if array_len > u32::MAX as usize || lanes.iter().any(|lane| lane.high != 0) {
        AddressType::U64
    } else {
        AddressType::U32
    }
}

pub(super) fn validate_address_type(
    client: &Client,
    address_type: AddressType,
) -> Result<(), CoreError> {
    if client.properties().supports_address(address_type) {
        Ok(())
    } else {
        Err(CoreError::UnsupportedCapability(
            "metal backend does not support the requested logical address width",
        ))
    }
}

pub(super) fn checked_aligned_bytes(
    bytes: usize,
    alignment: usize,
    operation: &'static str,
) -> Result<usize, CoreError> {
    if alignment <= 1 {
        return Ok(bytes);
    }
    let remainder = bytes % alignment;
    if remainder == 0 {
        return Ok(bytes);
    }
    bytes
        .checked_add(alignment - remainder)
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

pub(super) fn preflight_allocation(
    bytes: usize,
    limits: MetalResourceLimits,
) -> Result<(), CoreError> {
    if limits.alignment_bytes == 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal reported zero allocation alignment".to_owned(),
        ));
    }
    let aligned_bytes = checked_aligned_bytes(
        bytes,
        limits.alignment_bytes,
        "allocation alignment rounding",
    )?;
    if aligned_bytes > limits.max_allocation_bytes {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: aligned_bytes,
            limit_bytes: limits.max_allocation_bytes,
        });
    }
    Ok(())
}

pub(super) fn preflight_then_work<T, F>(
    limits: MetalResourceLimits,
    allocations: &[usize],
    work: F,
) -> Result<T, CoreError>
where
    F: FnOnce() -> Result<T, CoreError>,
{
    for &bytes in allocations {
        preflight_allocation(bytes, limits)?;
    }
    work()
}

pub(super) fn preflight_execution_buffers(
    plan: &ExecutionPlan<'_>,
    _len: usize,
    limits: MetalResourceLimits,
) -> Result<(), CoreError> {
    // `max_page_size` is a per-allocation device limit, not a total-memory
    // budget. Peak accounting remains metadata; only real buffers are checked.
    let estimate = plan.resource_estimate();
    let peak = estimate.estimated_peak_bytes();
    debug_assert!(peak >= estimate.persistent_bytes() + estimate.temporary_bytes());
    debug_assert_eq!(
        estimate.required_bytes(),
        estimate.single_allocation_bytes()
    );
    debug_assert!(estimate.single_allocation_bytes() <= estimate.estimated_peak_bytes());
    // Every concrete device member is checked before materializing host state,
    // creating a buffer, or dispatching a circuit kernel. In particular this
    // includes output and reduction buffers, which are allocated later.
    for member in plan.device_allocations() {
        preflight_allocation(member.bytes(), limits)?;
    }
    Ok(())
}

pub(super) fn try_zero_bytes(bytes: usize) -> Result<Vec<u8>, CoreError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(bytes)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: bytes,
            message: error.to_string(),
        })?;
    values.resize(bytes, 0);
    Ok(values)
}

/// Copy a checked readback payload into its returned vector through the same
/// fallible allocation boundary used by execution-plan host bookkeeping.
pub(super) fn create_buffer(
    client: &Client,
    bytes: &[u8],
) -> Result<cubecl::server::Handle, CoreError> {
    // CubeCL enqueues initialization on its device runner and records deferred
    // failures on the buffer. Readback reports those failures; this boundary
    // only observes caller-thread panics, which remain backend failures.
    match catch_unwind(AssertUnwindSafe(|| client.create_from_slice(bytes))) {
        Ok(handle) => Ok(handle),
        Err(_) => Err(backend_panic_error("metal buffer creation failed")),
    }
}

pub(super) fn create_zero_buffer(
    client: &Client,
    bytes: usize,
) -> Result<cubecl::server::Handle, CoreError> {
    let values = try_zero_bytes(bytes)?;
    create_buffer(client, &values)
}

pub(super) fn create_empty_buffer(
    client: &Client,
    bytes: usize,
) -> Result<cubecl::server::Handle, CoreError> {
    // `empty` avoids allocating and uploading a host-side zero buffer. The
    // caller must guarantee that a kernel overwrites every element before read.
    catch_unwind(AssertUnwindSafe(|| client.empty(bytes)))
        .map_err(|_| backend_panic_error("metal empty buffer creation failed"))
}

pub(super) fn read_buffer(
    client: &Client,
    handle: cubecl::server::Handle,
) -> Result<cubecl_common::bytes::Bytes, CoreError> {
    match catch_unwind(AssertUnwindSafe(|| client.read_one(handle))) {
        Ok(Ok(bytes)) => Ok(bytes),
        Ok(Err(error)) => Err(CoreError::BackendExecutionFailed(format!(
            "metal readback failed: {error}"
        ))),
        Err(_) => Err(backend_panic_error("metal readback failed")),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::super::readback::{
        checked_ideal_counts_len, checked_readback, checked_sample_count_total,
        decode_shot_metadata, decode_sparse_shot_counts, try_copy_readback_with_capacity,
        validate_sample_counts_readback,
    };
    use super::*;
    use cubecl::prelude::{AddressType, CubeElement};
    use std::cell::Cell;

    use crate::{
        circuit::CircuitBuilder,
        error::CoreError,
        simulator::{
            DeviceAllocationMember, ExecutionPlan, InitialState, PlanBackendKind, RunOptions,
        },
        statevector::{logical_qubit_mask, Precision},
    };

    #[test]
    fn shot_layout_checks_padded_rows_and_all_concrete_buffer_sizes() {
        let layout = checked_shot_device_layout(1, 65, 3, 1, 256).unwrap();
        assert_eq!(layout.state_len, 2);
        assert_eq!(layout.logical_state_bytes, 8);
        assert_eq!(layout.stride_bytes, 256);
        assert_eq!(layout.stride_elems, 64);
        assert_eq!(layout.state_bytes, 768);
        assert_eq!(layout.classical_limbs, 2);
        assert_eq!(layout.classical_words, 4);
        assert_eq!(layout.classical_bytes, 48);
        assert_eq!(layout.probability_bytes, 24);
        assert_eq!(layout.row_words, 6);
        assert_eq!(layout.row_bytes, 72);
        assert_eq!(layout.shot_u32_bytes, 12);
        assert_eq!(layout.outcome_bytes, 12);
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn shot_device_layout_wide_results_use_two_words_without_allocating_state() {
        let narrow = checked_shot_device_layout(33, 66, 2, 32, 256).unwrap();
        let wide = checked_shot_device_layout(33, 66, 2, 33, 256).unwrap();
        assert_eq!((narrow.shot_u32_bytes, narrow.outcome_bytes), (8, 8));
        assert_eq!((wide.shot_u32_bytes, wide.outcome_bytes), (8, 16));
        assert_eq!(
            (wide.state_bytes, wide.probability_bytes),
            (1 << 36, 1 << 36)
        );
        assert_eq!(
            preflight_allocation(
                wide.state_bytes,
                MetalResourceLimits {
                    max_allocation_bytes: 1 << 30,
                    alignment_bytes: 256,
                },
            ),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 1 << 36,
                limit_bytes: 1 << 30,
            })
        );
    }

    #[test]
    fn shot_layout_rejects_non_f32_alignment_and_checked_size_overflow() {
        assert_eq!(
            checked_shot_device_layout(1, 1, 1, 1, 2),
            Err(CoreError::BackendExecutionFailed(
                "metal shot alignment is not compatible with f32 state rows".to_owned(),
            ))
        );
        assert_eq!(
            checked_shot_device_layout(1, 1, usize::MAX, 1, 4),
            Err(CoreError::ResourceSizeOverflow {
                operation: "shot state backing",
            })
        );
    }

    #[test]
    fn shot_resource_preflight_applies_the_explicit_limit_to_padded_backings() {
        let layout = checked_shot_device_layout(1, 1, 3, 1, 256).unwrap();
        let limits = MetalResourceLimits {
            max_allocation_bytes: 512,
            alignment_bytes: 256,
        };
        assert_eq!(
            preflight_allocation(layout.state_bytes, limits),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 768,
                limit_bytes: 512,
            })
        );
    }

    #[test]
    fn shot_readback_layout_is_metadata_plus_compact_final_prefix_only() {
        let layout = checked_shot_readback_layout(2, 6, 5 * 6 * 4).unwrap();
        assert_eq!(layout.prefix_elements, 12);
        assert_eq!(layout.prefix_bytes, 48);
        assert_eq!(layout.trim_bytes, 72);
        assert_eq!(layout.transfer_bytes, 16 + 48);
        assert!(matches!(
            checked_shot_readback_layout(6, 6, 5 * 6 * 4),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }

    #[test]
    fn allocation_preflight_boundary_table() {
        let cases = [
            (
                "equal boundary",
                32,
                MetalResourceLimits {
                    max_allocation_bytes: 32,
                    alignment_bytes: 16,
                },
                None,
            ),
            (
                "rounding exceeds limit",
                33,
                MetalResourceLimits {
                    max_allocation_bytes: 32,
                    alignment_bytes: 16,
                },
                Some(CoreError::ResourceLimitExceeded {
                    requested_bytes: 48,
                    limit_bytes: 32,
                }),
            ),
            (
                "zero-sized allocation with zero limit",
                0,
                MetalResourceLimits {
                    max_allocation_bytes: 0,
                    alignment_bytes: 1,
                },
                None,
            ),
            (
                "zero alignment is invalid",
                0,
                MetalResourceLimits {
                    max_allocation_bytes: 0,
                    alignment_bytes: 0,
                },
                Some(CoreError::BackendExecutionFailed(
                    "metal reported zero allocation alignment".to_owned(),
                )),
            ),
        ];
        for (_, bytes, limits, expected) in cases {
            assert_eq!(preflight_allocation(bytes, limits).err(), expected);
        }
    }

    #[test]
    fn allocation_preflight_detects_rounding_overflow() {
        let limits = MetalResourceLimits {
            max_allocation_bytes: usize::MAX,
            alignment_bytes: 2,
        };
        assert_eq!(
            preflight_allocation(usize::MAX, limits),
            Err(CoreError::ResourceSizeOverflow {
                operation: "allocation alignment rounding",
            })
        );
    }

    #[test]
    fn preflight_work_seam_skips_allocation_and_dispatch_work_on_limit_failure() {
        let work_calls = Cell::new(0usize);
        let limits = MetalResourceLimits {
            max_allocation_bytes: 8,
            alignment_bytes: 4,
        };
        let result = preflight_then_work(limits, &[9], || {
            work_calls.set(work_calls.get() + 1);
            Ok::<_, CoreError>(())
        });
        assert_eq!(
            result,
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 12,
                limit_bytes: 8,
            })
        );
        assert_eq!(work_calls.get(), 0);
    }

    #[test]
    fn execution_preflight_rejects_before_any_device_work() {
        let circuit = CircuitBuilder::new(3)
            .expect("valid circuit builder")
            .build()
            .expect("valid circuit");
        let plan = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalFused,
            &[],
        )
        .expect("plan must be valid");
        let limits = MetalResourceLimits {
            max_allocation_bytes: 8,
            alignment_bytes: 4,
        };
        let error = preflight_execution_buffers(&plan, 1 << 3, limits)
            .expect_err("state allocation must exceed limit");
        assert_eq!(
            error.code(),
            crate::error::CoreErrorCode::ResourceLimitExceeded
        );
    }

    #[test]
    fn execution_preflight_checks_reduction_output_before_circuit_dispatch() {
        let circuit = CircuitBuilder::new(1)
            .expect("valid circuit builder")
            .build()
            .expect("valid circuit");
        let plan = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalFused,
            &[DeviceAllocationMember::Output(9)],
        )
        .expect("plan must be valid");
        let limits = MetalResourceLimits {
            max_allocation_bytes: 8,
            alignment_bytes: 4,
        };
        let circuit_dispatches = Cell::new(0usize);
        let result = preflight_execution_buffers(&plan, 2, limits).map(|()| {
            circuit_dispatches.set(circuit_dispatches.get() + 1);
        });
        assert_eq!(
            result,
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 12,
                limit_bytes: 8,
            })
        );
        assert_eq!(circuit_dispatches.get(), 0);
    }

    #[test]
    fn execution_preflight_checks_reduction_partial_before_circuit_dispatch() {
        let circuit = CircuitBuilder::new(1)
            .expect("valid circuit builder")
            .build()
            .expect("valid circuit");
        let plan = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalFused,
            &[DeviceAllocationMember::PartialNext(9)],
        )
        .expect("plan must be valid");
        let limits = MetalResourceLimits {
            max_allocation_bytes: 8,
            alignment_bytes: 4,
        };
        let circuit_dispatches = Cell::new(0usize);
        let result = preflight_execution_buffers(&plan, 2, limits).map(|()| {
            circuit_dispatches.set(circuit_dispatches.get() + 1);
        });
        assert_eq!(
            result,
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 12,
                limit_bytes: 8
            })
        );
        assert_eq!(circuit_dispatches.get(), 0);
    }

    #[test]
    fn checked_readback_rejects_shape_and_alignment_mismatches() {
        let values = [1.25f32, -3.5];
        let bytes = f32::as_bytes(&values);
        assert_eq!(
            checked_readback::<f32>(bytes, values.len(), "test").unwrap(),
            values
        );

        let extra_values = [1.0f32, 2.0, 3.0];
        for invalid in [&bytes[..4], f32::as_bytes(&extra_values)] {
            let error = checked_readback::<f32>(invalid, 2, "test").unwrap_err();
            assert_eq!(
                error.code(),
                crate::error::CoreErrorCode::BackendExecutionFailed
            );
        }

        let aligned_words = [0u32; 2];
        let word_bytes = u32::as_bytes(&aligned_words);
        let misaligned = &word_bytes[1..5];
        let error = checked_readback::<u32>(misaligned, 1, "test").unwrap_err();
        assert_eq!(
            error.code(),
            crate::error::CoreErrorCode::BackendExecutionFailed
        );
    }

    #[test]
    fn returned_vec_materialization_maps_reservation_failure() {
        let error = try_copy_readback_with_capacity(&[1u8], usize::MAX).unwrap_err();
        assert!(matches!(error, CoreError::ResourceAllocationFailed { .. }));
    }

    #[test]
    fn logical_lane_helpers_preserve_31_32_and_63_boundaries() {
        for value in [
            (1u64 << 31) - 1,
            1u64 << 31,
            (1u64 << 32) - 1,
            1u64 << 32,
            (1u64 << 63) - 1,
        ] {
            let lanes = logical_lanes(value);
            assert_eq!(lanes.as_u64(), value);
        }
    }

    #[test]
    fn pauli_high_lane_masks_preserve_targets_above_u32() {
        for target in [32usize, 40, 62] {
            let mask = logical_qubit_mask(target).unwrap();
            let low = mask as u32;
            let high = (mask >> 32) as u32;
            assert_eq!(low, 0);
            assert_eq!(high, 1u32 << (target - 32));
            let index = mask as usize;
            let index_low = index & 0xffff_ffffusize;
            let index_high = index >> 32;
            assert_eq!(index_low & low as usize, 0);
            assert_eq!(index_high & high as usize, 1usize << (target - 32));
        }
    }

    #[test]
    fn address_type_selection_preserves_high_lane_requirement() {
        assert_eq!(required_address_type(1, &[]), AddressType::U32);
        assert_eq!(
            required_address_type(u32::MAX as usize, &[]),
            AddressType::U32
        );
        assert_eq!(
            required_address_type(1, &[LogicalIndexLanes { low: 0, high: 1 }]),
            AddressType::U64
        );
        assert_eq!(
            required_address_type((u32::MAX as usize) + 1, &[]),
            AddressType::U64
        );
    }

    #[test]
    fn representable_wide_state_reaches_resource_preflight() {
        let circuit = CircuitBuilder::new(33)
            .expect("valid circuit builder")
            .build()
            .expect("valid circuit");
        let plan = ExecutionPlan::new(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalDirect,
            &[],
        )
        .expect("plan must be valid");
        let limits = MetalResourceLimits {
            max_allocation_bytes: 1,
            alignment_bytes: 1,
        };
        let error = preflight_execution_buffers(&plan, 1usize << 33, limits)
            .expect_err("wide state must fail resource preflight, not capability width");
        assert_eq!(
            error,
            CoreError::ResourceLimitExceeded {
                requested_bytes: (1usize << 33) * std::mem::size_of::<f32>(),
                limit_bytes: 1,
            }
        );
    }

    #[test]
    fn ideal_counts_preflight_reports_unrepresentable_width_before_shot_cap() {
        let unrepresentable_qubits = usize::BITS as usize;
        assert_eq!(
            checked_ideal_counts_len(unrepresentable_qubits, (1 << 24) + 1),
            Err(CoreError::QubitCountTooLarge(unrepresentable_qubits))
        );
        assert_eq!(
            checked_ideal_counts_len(1, (1 << 24) + 1),
            Err(CoreError::UnsupportedCapability(
                "native ideal counts require shots <= 16777216",
            ))
        );
    }

    #[test]
    fn shot_metadata_decodes_both_row_count_lanes_and_rejects_status() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            decode_shot_metadata(&[0, 0, 1, 0], (u32::MAX as usize) + 2).unwrap(),
            1usize << 32
        );
        for status in 1..=7 {
            assert!(matches!(
                decode_shot_metadata(&[status, 1, 0, 0], 1),
                Err(CoreError::BackendExecutionFailed(_))
            ));
        }
        assert!(matches!(
            decode_shot_metadata(&[0, 1, 0, 1], 1),
            Err(CoreError::BackendExecutionFailed(_))
        ));
        assert!(matches!(
            decode_shot_metadata(&[0, 2, 0, 0], 1),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }

    #[test]
    fn sparse_shot_decode_checks_two_lane_counts_and_device_inconsistency() {
        #[cfg(target_pointer_width = "64")]
        assert_eq!(
            decode_sparse_shot_counts(&[7, 0, 0, 1], 1, 4, 1, 64, 1usize << 32).unwrap(),
            vec![(vec![7], 1usize << 32)]
        );

        for values in [
            vec![1, 0, 1, 0, 1, 0, 1, 0],
            vec![1, 0, 1, 0, 2, 0, 1, 0],
            vec![1, 0, 0, 0, 2, 0, 2, 0],
        ] {
            assert!(matches!(
                decode_sparse_shot_counts(&values, 2, 4, 1, 64, 3),
                Err(CoreError::BackendExecutionFailed(_))
            ));
        }
        assert!(matches!(
            decode_sparse_shot_counts(&[0, 2, 1, 0], 1, 4, 1, 33, 1),
            Err(CoreError::BackendExecutionFailed(_))
        ));
        assert!(matches!(
            decode_sparse_shot_counts(&[0, 0, 1], 1, 4, 1, 64, 1),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }

    #[test]
    fn sample_count_readback_requires_an_exact_nonzero_shot_total() {
        assert_eq!(validate_sample_counts_readback(&[1, 3], 4), Ok(()));

        for counts in [&[][..], &[0, 0][..], &[1, 1][..], &[5, 0][..]] {
            let error = validate_sample_counts_readback(counts, 4).unwrap_err();
            assert_eq!(
                error,
                CoreError::BackendExecutionFailed(
                    "metal sample counts readback total does not match requested shots".to_owned()
                )
            );
            assert_eq!(
                error.code(),
                crate::error::CoreErrorCode::BackendExecutionFailed
            );
        }
    }

    #[test]
    fn sample_count_readback_total_does_not_wrap() {
        assert_eq!(
            checked_sample_count_total([u64::MAX, 1]),
            Err(CoreError::BackendExecutionFailed(
                "metal sample counts readback total overflowed".to_owned()
            ))
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn sample_counts_rng_index_admission_separates_low_and_high_lanes() {
        let largest_low_lane_len = (u32::MAX as usize) + 1;
        assert_eq!(
            logical_usize_lanes(largest_low_lane_len - 1),
            LogicalIndexLanes {
                low: u32::MAX,
                high: 0,
            }
        );
        assert_eq!(checked_sample_counts_len(32, 1), Ok(largest_low_lane_len));

        assert_eq!(
            logical_usize_lanes(largest_low_lane_len),
            LogicalIndexLanes { low: 0, high: 1 }
        );
        assert_eq!(
            checked_sample_counts_len(33, 1),
            Err(CoreError::UnsupportedCapability(
                "metal native sampler counts require basis indices <= u32::MAX"
            ))
        );
    }

    #[test]
    #[cfg(target_pointer_width = "64")]
    fn sample_counts_admission_preserves_invalid_unsupported_resource_precedence() {
        assert_eq!(
            checked_sample_counts_len(crate::statevector::LOGICAL_INDEX_BITS, usize::MAX),
            Err(CoreError::QubitCountTooLarge(
                crate::statevector::LOGICAL_INDEX_BITS
            ))
        );
        assert_eq!(
            checked_sample_counts_len(1, (u32::MAX as usize) + 1),
            Err(CoreError::UnsupportedCapability(
                "native sampler counts require shots <= u32::MAX"
            ))
        );

        // At 63 qubits, dense-count byte sizing would overflow after
        // multiplying by sizeof(u32). The RNG-width capability must reject the
        // request before that later resource calculation is attempted.
        assert!(checked_allocation_bytes(
            1usize << 63,
            std::mem::size_of::<u32>(),
            "native counts length * scalar bytes"
        )
        .is_err());
        assert_eq!(
            checked_sample_counts_len(63, 1),
            Err(CoreError::UnsupportedCapability(
                "metal native sampler counts require basis indices <= u32::MAX"
            ))
        );
    }
}
