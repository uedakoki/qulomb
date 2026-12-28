//! Batched general Pauli reductions for retained GPU states.

use crate::{
    error::CoreError,
    kernels::pauli_expectation::folded::{finish, finish_serial, first, next},
    simulator::PreparedReductionResult,
    statevector::try_reserve_vec,
};
use cubecl::{calculate_cube_count_elemwise, prelude::*, server::Handle};

pub(crate) const BLOCK_SIZE: usize = 256;

#[derive(Clone, Copy)]
pub(crate) struct Planes<'a> {
    pub client: &'a Client,
    pub re_handle: &'a Handle,
    pub im_handle: &'a Handle,
    pub len: usize,
}

pub(crate) struct Buffers {
    pub address: AddressType,
    pub scratch: Handle,
    pub output: Handle,
}

/// Backend-specific resource limits, failure containment and scalar decoding.
pub(crate) trait Backend<F: Float = f32> {
    fn serial_finish(&self) -> bool {
        false
    }
    fn planes(&self) -> Planes<'_>;
    fn allocate(
        &self,
        output_bytes: usize,
        scratch_bytes: usize,
        extent: usize,
    ) -> Result<Buffers, CoreError>;
    fn launch(&self, message: &'static str, run: impl FnOnce()) -> Result<(), CoreError>;
    fn read_expectations(
        &self,
        output_handle: Handle,
        expectation_count: usize,
        readback_context: &'static str,
        values: Vec<f64>,
        reduction_dispatch_count: usize,
        temporary_buffer_bytes: usize,
    ) -> Result<PreparedReductionResult, CoreError>;
}

pub(crate) fn supports(len: usize) -> bool {
    // One full workgroup after the first fold. Two bits in each mask encode i^Y.
    len.is_power_of_two() && (8 * BLOCK_SIZE..=1 << 30).contains(&len)
}

struct Row {
    flip: usize,
    mask: u32,
    slot: usize,
}

fn batches(mut rows: &[Row]) -> impl Iterator<Item = &[Row]> {
    std::iter::from_fn(move || {
        let flip = rows.first()?.flip;
        let compatible = |width| {
            rows.get(..width)
                .is_some_and(|batch| batch.iter().all(|row| row.flip == flip))
        };
        let width = if compatible(4) {
            4
        } else if compatible(2) {
            2
        } else {
            1
        };
        let (batch, rest) = rows.split_at(width);
        rows = rest;
        Some(batch)
    })
}

fn intermediate_widths(pitch: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(pitch), |&m| (m > BLOCK_SIZE).then_some(m / 8)).skip(1)
}

pub(crate) fn evaluate<F: Float>(
    backend: &impl Backend<F>,
    masks: &[(u64, u64, usize)],
) -> Result<PreparedReductionResult, CoreError> {
    let state = backend.planes();
    let output_len = masks.len();
    let output_bytes =
        output_len
            .checked_mul(size_of::<F>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared expectation count * scalar bytes",
            })?;
    let mut rows = try_reserve_vec::<Row>(output_len)?;
    for (slot, &(flip, parity, phase)) in masks.iter().enumerate() {
        // PreparedState validates the logical indices before this call.
        debug_assert!(flip < state.len as u64 && parity < state.len as u64 && phase < 4);
        rows.push(Row {
            flip: flip as usize,
            mask: parity as u32 | ((phase as u32) << 30),
            slot,
        });
    }
    rows.sort_unstable_by_key(|row| (row.flip, row.slot));
    let pitch = if state.len < 8 {
        state.len
    } else {
        state.len / 8
    };
    let mut max_width = 0;
    let mut batch_count = 0usize;
    for batch in batches(&rows) {
        max_width = max_width.max(batch.len());
        batch_count += 1;
    }
    let reduction_dispatch_count = batch_count
        .checked_mul(2 + intermediate_widths(pitch).count())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "prepared folded reduction dispatch count",
        })?;
    let scratch_len = pitch * max_width;
    let temporary_buffer_bytes =
        scratch_len
            .checked_mul(size_of::<F>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared folded reduction scratch bytes",
            })?;
    let values = try_reserve_vec::<f64>(output_len)?;
    let Buffers {
        address,
        scratch,
        output,
    } = backend.allocate(
        output_bytes,
        temporary_buffer_bytes,
        state.len.max(output_len),
    )?;
    let work = Workspace {
        state,
        address,
        pitch,
        scratch,
        scratch_len,
        output,
        output_len,
    };
    for batch in batches(&rows) {
        work.evaluate_batch(backend, batch)?;
    }
    backend.read_expectations(
        work.output,
        output_len,
        "prepared General Pauli expectations",
        values,
        reduction_dispatch_count,
        temporary_buffer_bytes,
    )
}

// Both states survive the gate and reduction phases, whose workspaces do not overlap.
pub(crate) fn check_overlap_capacity(
    plane: usize,
    output: usize,
    gate_workspace: usize,
    capacity: Option<u64>,
) -> Result<(), CoreError> {
    let requested_bytes = plane
        .checked_mul(4)
        .and_then(|states| states.checked_add(gate_workspace.max(plane.checked_add(output)?)))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "live overlap buffers",
        })?;
    let limit_bytes = capacity
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(usize::MAX);
    if requested_bytes > limit_bytes {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes,
            limit_bytes,
        });
    }
    Ok(())
}

// Consume the preflight plan so its temporary allocations are gone before preparation.
pub(crate) fn check_overlap_plan(
    plan: crate::simulator::ExecutionPlan<'_>,
    client: &Client,
) -> Result<(), CoreError> {
    let (state, workspace, _, _) =
        crate::simulator::resource::device_lifetime_groups(plan.device_allocations())?;
    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    let workspace = if matches!(plan.backend(), crate::simulator::PlanBackend::Gpu(_)) {
        plan.gate_device_storage().1
    } else {
        workspace
    };
    check_overlap_capacity(
        state / 2,
        2 * plan.options().precision.scalar_bytes(),
        workspace,
        client.properties().memory.max_memory(),
    )
}

pub(crate) fn inner_product<F: Float>(
    backend: &impl Backend<F>,
    bra: Planes<'_>,
) -> Result<PreparedReductionResult, CoreError> {
    use crate::kernels::pauli_expectation::folded::inner_product;
    let state = backend.planes();
    let client = state.client;
    let len = state.len;
    if len < 2
        || !len.is_power_of_two()
        || len != bra.len
        || client.service_id() != bra.client.service_id()
    {
        return Err(CoreError::InvalidInput("incompatible overlap states"));
    }
    let scratch_bytes = len
        .checked_mul(size_of::<F>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "overlap scratch",
        })?;
    let output_bytes = 2 * size_of::<F>();
    check_overlap_capacity(
        scratch_bytes,
        output_bytes,
        0,
        client.properties().memory.max_memory(),
    )?;
    let values = try_reserve_vec(2)?;
    let Buffers {
        address,
        scratch,
        output,
    } = backend.allocate(output_bytes, scratch_bytes, len)?;
    let pitch = len / 2;
    let dim = CubeDim::new(client, pitch);
    let grid = calculate_cube_count_elemwise(client, pitch, dim);
    // SAFETY: Equal-length planes share a device. Each lane owns i and i + pitch in scratch.
    backend.launch("overlap contribution fold failed", || unsafe {
        inner_product::launch_unchecked::<F>(
            client,
            grid,
            dim,
            address,
            BufferArg::from_raw_parts(state.re_handle.clone(), len),
            BufferArg::from_raw_parts(state.im_handle.clone(), len),
            BufferArg::from_raw_parts(bra.re_handle.clone(), len),
            BufferArg::from_raw_parts(bra.im_handle.clone(), len),
            BufferArg::from_raw_parts(scratch.clone(), len),
            pitch,
        );
    })?;
    let work = Workspace {
        state,
        address,
        pitch,
        scratch,
        scratch_len: len,
        output,
        output_len: 2,
    };
    work.reduce(backend, 2, [0, 1, 0, 0])?;
    backend.read_expectations(
        work.output,
        2,
        "complex inner product",
        values,
        2 + intermediate_widths(pitch).count(),
        scratch_bytes,
    )
}

struct Workspace<'a> {
    state: Planes<'a>,
    address: AddressType,
    pitch: usize,
    scratch: Handle,
    scratch_len: usize,
    output: Handle,
    output_len: usize,
}

impl Workspace<'_> {
    fn evaluate_batch<F: Float>(
        &self,
        backend: &impl Backend<F>,
        batch: &[Row],
    ) -> Result<(), CoreError> {
        let mut masks = [0; 4];
        let mut slots = [0; 4];
        for (row, term) in batch.iter().enumerate() {
            masks[row] = term.mask;
            slots[row] = term.slot;
        }
        let width = batch.len();
        let state = &self.state;
        let client = state.client;
        let mut dim = CubeDim::new(client, self.pitch);
        dim.y = dim.y.min(2);
        let grid = calculate_cube_count_elemwise(client, self.pitch, dim);
        // SAFETY: Each lane reads one index for tiny states, otherwise eight below 8*pitch. XOR by the
        // common flip stays in the state. Each (row, lane) owns one output.
        backend.launch("metal Pauli contribution fold failed", || unsafe {
            first::launch_unchecked::<F>(
                client,
                grid,
                dim,
                self.address,
                BufferArg::from_raw_parts(state.re_handle.clone(), state.len),
                BufferArg::from_raw_parts(state.im_handle.clone(), state.len),
                BufferArg::from_raw_parts(self.scratch.clone(), self.scratch_len),
                batch[0].flip,
                masks[0],
                masks[1],
                masks[2],
                masks[3],
                self.pitch,
                width,
                state.len < 8,
            );
        })?;
        self.reduce(backend, width, slots)
    }

    fn reduce<F: Float>(
        &self,
        backend: &impl Backend<F>,
        width: usize,
        slots: [usize; 4],
    ) -> Result<(), CoreError> {
        let client = self.state.client;
        let mut remaining = self.pitch;
        for m in intermediate_widths(self.pitch) {
            let count = m * width;
            let dim = CubeDim::new(client, count);
            let grid = calculate_cube_count_elemwise(client, count, dim);
            // SAFETY: Within each fixed-pitch row, the m lanes partition
            // its active 8*m inputs. Only their respective first slots change.
            backend.launch("metal Pauli partial fold failed", || unsafe {
                next::launch_unchecked::<F>(
                    client,
                    grid,
                    dim,
                    self.address,
                    BufferArg::from_raw_parts(self.scratch.clone(), self.scratch_len),
                    m,
                    self.pitch,
                    count,
                );
            })?;
            remaining = m;
        }
        if backend.serial_finish() {
            // SAFETY: One invocation owns each disjoint scratch row and its original slot.
            return backend.launch("Pauli final reduction failed", || unsafe {
                finish_serial::launch_unchecked::<F>(
                    client,
                    CubeCount::Static(width as u32, 1, 1),
                    CubeDim::new_1d(1),
                    self.address,
                    BufferArg::from_raw_parts(self.scratch.clone(), self.scratch_len),
                    BufferArg::from_raw_parts(self.output.clone(), self.output_len),
                    self.pitch,
                    remaining,
                    slots[0],
                    slots[1],
                    slots[2],
                    slots[3],
                );
            });
        }
        // SAFETY: Each cube reads one row's active prefix of at most BLOCK_SIZE
        // elements. The sorted input retained distinct, in-range output slots.
        backend.launch("metal Pauli final reduction failed", || unsafe {
            finish::launch_unchecked::<F>(
                client,
                CubeCount::Static(width as u32, 1, 1),
                CubeDim::new_1d(BLOCK_SIZE as u32),
                self.address,
                BufferArg::from_raw_parts(self.scratch.clone(), self.scratch_len),
                BufferArg::from_raw_parts(self.output.clone(), self.output_len),
                self.pitch,
                remaining,
                slots[0],
                slots[1],
                slots[2],
                slots[3],
                BLOCK_SIZE,
            );
        })
    }
}

#[cfg(test)]
mod overlap_tests {
    use super::*;

    #[test]
    fn capacity_covers_both_states_and_the_larger_phase() {
        for (workspace, peak) in [(0, 88), (24, 88), (32, 96)] {
            assert_eq!(check_overlap_capacity(16, 8, workspace, Some(peak)), Ok(()));
            for limit in [48, peak - 1] {
                assert_eq!(
                    check_overlap_capacity(16, 8, workspace, Some(limit)),
                    Err(CoreError::ResourceLimitExceeded {
                        requested_bytes: peak as usize,
                        limit_bytes: limit as usize,
                    })
                );
            }
        }
    }

    #[test]
    fn overlap_overflow_is_rejected_even_without_a_reported_limit() {
        for (plane, output, workspace) in [
            (usize::MAX / 4, 8, 0),
            (16, usize::MAX, 0),
            (16, 8, usize::MAX),
        ] {
            assert!(matches!(
                check_overlap_capacity(plane, output, workspace, None),
                Err(CoreError::ResourceSizeOverflow { .. })
            ));
        }
    }
}
