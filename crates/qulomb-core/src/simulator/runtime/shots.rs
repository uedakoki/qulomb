//! Packed independent shot trajectories for the GPU adapters.

use cubecl::{prelude::*, server::Handle};

use crate::{
    error::CoreError,
    gate::Gate,
    kernels::measurement::{
        measurement_collapse_kernel, measurement_probabilities_kernel,
        measurement_sample_write_kernel,
    },
    simulator::{
        cpu::ShotCounts,
        resource::{checked_metal_shot_elements, measurement_outcome_words, unitary_plane_bytes},
        wide_measurement::{WideShot, WideTree},
    },
};

use super::shot_memory;

// Bound the serial sparse histogram and the time between device fences.
const MAX_BATCH_SHOTS: usize = 4096;

pub(crate) struct State {
    pub real: Handle,
    pub imag: Handle,
}

pub(crate) struct Measurement {
    pub targets: Handle,
    pub cbits: Handle,
    pub target_count: usize,
    pub outcome_count: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct Layout {
    pub state_len: usize,
    pub classical_words: usize,
    pub scratch: bool,
    pub sparse: bool,
}

pub(crate) trait Backend {
    fn client(&self) -> &Client;
    fn preflight(&self, bytes: usize) -> Result<(), CoreError>;
    fn allocate(&self, bytes: usize) -> Result<Handle, CoreError>;
    fn geometry(
        &self,
        work: usize,
        operands: usize,
    ) -> Result<(CubeCount, CubeDim, AddressType), CoreError>;
    fn launch(&self, message: &'static str, run: impl FnOnce()) -> Result<(), CoreError>;
    fn gate(
        &self,
        state: &mut State,
        scratch: &mut Option<State>,
        len: usize,
        gate: &Gate,
    ) -> Result<(), CoreError>;
    fn finish(
        &mut self,
        state: &State,
        status: &Handle,
        classical: &Handle,
        shots: usize,
    ) -> Result<ShotCounts, CoreError>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Footprint {
    fixed: usize,
    per_row: usize,
    member: usize,
}

fn size_error() -> CoreError {
    CoreError::ResourceSizeOverflow {
        operation: "GPU shot batch storage",
    }
}

fn batch_capacity(
    shots: usize,
    budget: usize,
    allocation: usize,
    footprint: Footprint,
) -> Result<usize, CoreError> {
    let Footprint {
        fixed,
        per_row,
        member,
    } = footprint;
    let capacity = shots
        .min(MAX_BATCH_SHOTS)
        .min(budget.saturating_sub(fixed) / per_row)
        .min(allocation / member);
    if capacity == 0 {
        let (requested_bytes, limit_bytes) = if member > allocation {
            (member, allocation)
        } else {
            (fixed.checked_add(per_row).ok_or_else(size_error)?, budget)
        };
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes,
            limit_bytes,
        });
    }
    Ok(capacity)
}

struct Row {
    state: usize,
    classical: usize,
    probability: usize,
    outcome: usize,
    tree: usize,
    sparse: usize,
}

impl Row {
    fn new(layout: Layout, outcomes: usize) -> Result<Self, CoreError> {
        let bytes = |words: usize| words.checked_mul(size_of::<u32>()).ok_or_else(size_error);
        Ok(Self {
            state: bytes(layout.state_len)?,
            classical: bytes(layout.classical_words)?,
            probability: bytes(outcomes)?,
            outcome: bytes(measurement_outcome_words(outcomes))?,
            tree: WideTree::checked(1, outcomes)?
                .as_ref()
                .map_or(0, WideTree::bytes),
            sparse: if layout.sparse {
                bytes(
                    layout
                        .classical_words
                        .checked_add(2)
                        .ok_or_else(size_error)?,
                )?
            } else {
                0
            },
        })
    }

    fn preflight(&self, backend: &impl Backend) -> Result<(), CoreError> {
        for bytes in [
            self.state,
            self.classical,
            self.probability,
            self.sparse,
            size_of::<u32>(),
            self.outcome,
            if self.sparse != 0 { 16 } else { 0 },
            self.tree,
        ] {
            if bytes != 0 {
                backend.preflight(bytes)?;
            }
        }
        Ok(())
    }

    fn footprint(
        &self,
        scratch: bool,
        alignment: usize,
        gates: &[Gate],
    ) -> Result<Footprint, CoreError> {
        let extra = if scratch { self.state } else { 0 };
        let mut per_row = 0usize;
        let mut member = 0usize;
        let mut fixed = 0usize;
        // Descriptors are already resident when the free-memory sample is taken.
        // Charge worst-case final padding once per allocation, not once per shot.
        for bytes in [
            self.state,
            self.state,
            extra,
            extra,
            self.classical,
            self.probability,
            self.outcome,
            size_of::<u32>(),
            self.tree,
            self.sparse,
        ] {
            if bytes != 0 {
                per_row = per_row.checked_add(bytes).ok_or_else(size_error)?;
                member = member.max(bytes);
                fixed = fixed.checked_add(alignment - 1).ok_or_else(size_error)?;
            }
        }
        if self.sparse != 0 {
            fixed = fixed
                .checked_add(16)
                .and_then(|bytes| bytes.checked_add(alignment - 1))
                .ok_or_else(size_error)?;
        }
        if scratch {
            let mut peak = 0;
            for gate in gates {
                if let Gate::UnitaryMatrix(matrix) = gate {
                    let arity = matrix.targets().len();
                    let plane = unitary_plane_bytes(arity)?;
                    let masks = arity.checked_mul(size_of::<u32>()).ok_or_else(size_error)?;
                    let upload = plane
                        .checked_add(masks)
                        .ok_or_else(size_error)?
                        .checked_add((alignment - 1).checked_mul(2).ok_or_else(size_error)?)
                        .and_then(|bytes| bytes.checked_mul(2))
                        .ok_or_else(size_error)?;
                    peak = peak.max(upload);
                }
            }
            fixed = fixed.checked_add(peak).ok_or_else(size_error)?;
        }
        Ok(Footprint {
            fixed,
            per_row,
            member,
        })
    }
}

struct Buffers {
    state: State,
    scratch: Option<State>,
    classical: Handle,
    status: Handle,
    outcomes: Handle,
    probabilities: Handle,
    wide: Option<Handle>,
}

impl Buffers {
    fn allocate(
        backend: &impl Backend,
        row: &Row,
        capacity: usize,
        scratch: bool,
    ) -> Result<Self, CoreError> {
        let buffer =
            |bytes: usize| backend.allocate(bytes.checked_mul(capacity).ok_or_else(size_error)?);
        let pair = || -> Result<State, CoreError> {
            Ok(State {
                real: buffer(row.state)?,
                imag: buffer(row.state)?,
            })
        };
        Ok(Self {
            state: pair()?,
            scratch: scratch.then(pair).transpose()?,
            classical: buffer(row.classical)?,
            status: buffer(size_of::<u32>())?,
            outcomes: buffer(row.outcome)?,
            probabilities: buffer(row.probability)?,
            wide: (row.tree != 0).then(|| buffer(row.tree)).transpose()?,
        })
    }
}

pub(crate) fn run(
    backend: &mut impl Backend,
    gates: &[Gate],
    shots: usize,
    seed: u64,
    measurements: &[Measurement],
    layout: Layout,
) -> Result<ShotCounts, CoreError> {
    let max_outcomes = measurements
        .iter()
        .map(|m| m.outcome_count)
        .max()
        .ok_or_else(size_error)?;
    let row = Row::new(layout, max_outcomes)?;
    row.preflight(backend)?;
    let properties = backend.client().properties();
    let alignment = usize::try_from(properties.memory.alignment).map_err(|_| size_error())?;
    let limit = usize::try_from(properties.memory.max_page_size).map_err(|_| size_error())?;
    if alignment == 0 || alignment % size_of::<f32>() != 0 {
        return Err(CoreError::BackendExecutionFailed(
            "invalid GPU shot allocation alignment".to_owned(),
        ));
    }
    let footprint = row.footprint(layout.scratch, alignment, gates)?;
    let minimum = footprint
        .fixed
        .checked_add(footprint.per_row)
        .ok_or_else(size_error)?;
    let budget = match shot_memory::available_bytes(backend.client())? {
        Some(free) => (free / 2).max(minimum).min(free),
        None => minimum,
    };
    let capacity = batch_capacity(shots, budget, limit - limit % alignment, footprint)?;
    let extent = footprint.member / size_of::<u32>() * capacity;
    backend.geometry(extent, extent)?;
    if let Some(tree) = WideTree::checked(capacity, max_outcomes)? {
        tree.check_launch_sizes(|work, operands| {
            backend.geometry(work, operands.max(extent)).map(|_| ())
        })?;
    }
    let mut buffers = Buffers::allocate(backend, &row, capacity, layout.scratch)?;
    let mut counts = Vec::new();
    let mut start = 0;
    while start < shots {
        let count = capacity.min(shots - start);
        let shot_offset = u32::try_from(start).map_err(|_| size_error())?;
        execute_batch(
            backend,
            &mut buffers,
            gates,
            measurements,
            layout,
            count,
            seed,
            shot_offset,
        )?;
        let partial = backend.finish(&buffers.state, &buffers.status, &buffers.classical, count)?;
        merge_counts(&mut counts, partial)?;
        start += count;
    }
    Ok(counts)
}

fn merge_counts(counts: &mut ShotCounts, partial: ShotCounts) -> Result<(), CoreError> {
    if counts.is_empty() {
        *counts = partial;
        return Ok(());
    }
    for (key, add) in partial {
        if let Some((_, value)) = counts.iter_mut().find(|(seen, _)| seen == &key) {
            *value = value.checked_add(add).ok_or_else(size_error)?;
        } else {
            counts
                .try_reserve(1)
                .map_err(|error| CoreError::ResourceAllocationFailed {
                    requested_bytes: counts.len().saturating_add(1).saturating_mul(size_of::<(
                        Vec<u64>,
                        usize,
                    )>(
                    )),
                    message: error.to_string(),
                })?;
            counts.push((key, add));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn execute_batch(
    backend: &impl Backend,
    buffers: &mut Buffers,
    gates: &[Gate],
    measurements: &[Measurement],
    layout: Layout,
    shots: usize,
    seed: u64,
    shot_offset: u32,
) -> Result<(), CoreError> {
    let state_len = layout.state_len;
    let classical_words = layout.classical_words;
    let len = shots.checked_mul(state_len).ok_or_else(size_error)?;
    launch_initialize_shots(
        backend,
        &buffers.state.real,
        &buffers.state.imag,
        &buffers.classical,
        &buffers.status,
        shots,
        state_len,
        classical_words,
    )?;
    let mut measurement_ordinal = 0usize;
    for gate in gates {
        if let Gate::Measurement { .. } = gate {
            let measurement = measurements
                .get(measurement_ordinal)
                .ok_or_else(size_error)?;
            let target_count = measurement.target_count;
            let outcome_count = measurement.outcome_count;
            let state_re = &buffers.state.real;
            let state_im = &buffers.state.imag;
            if let Some(tree) = WideTree::checked(shots, outcome_count)? {
                let ordinal = u32::try_from(measurement_ordinal).map_err(|_| size_error())?;
                let tree_handle = buffers.wide.as_ref().ok_or_else(size_error)?;
                WideShot {
                    real: state_re,
                    imaginary: state_im,
                    bins: &buffers.probabilities,
                    tree_handle,
                    selected: &buffers.outcomes,
                    classical: &buffers.classical,
                    status: &buffers.status,
                    targets: &measurement.targets,
                    cbits: &measurement.cbits,
                    row_stride: state_len,
                    state_len,
                    target_count,
                    outcomes: outcome_count,
                    classical_words,
                    seed,
                    shot_offset,
                    ordinal,
                }
                .enqueue(backend.client(), &tree, |work, operands| {
                    backend.geometry(work, operands)
                })?;
            } else {
                launch_measurement_probabilities(
                    backend,
                    state_re,
                    state_im,
                    &buffers.probabilities,
                    &measurement.targets,
                    shots,
                    state_len,
                    state_len,
                    target_count,
                    outcome_count,
                )?;
                launch_measurement_sample_write(
                    backend,
                    &buffers.probabilities,
                    &buffers.outcomes,
                    &buffers.classical,
                    &buffers.status,
                    &measurement.targets,
                    &measurement.cbits,
                    shots,
                    target_count,
                    outcome_count,
                    classical_words,
                    seed,
                    shot_offset,
                    measurement_ordinal,
                )?;
            }
            launch_measurement_collapse(
                backend,
                state_re,
                state_im,
                &buffers.outcomes,
                &buffers.probabilities,
                &measurement.targets,
                shots,
                state_len,
                state_len,
                target_count,
                outcome_count,
            )?;
            measurement_ordinal += 1;
        } else {
            // Gate targets occupy only the low log2(state_len) bits. The upper
            // bits select a shot and are unchanged even for a partial batch.
            backend.gate(&mut buffers.state, &mut buffers.scratch, len, gate)?;
        }
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn launch_initialize_shots(
    backend: &impl Backend,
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
    let (cube_count, cube_dim, address_type) = backend.geometry(work, work)?;
    // SAFETY: Every handle is allocated for the element count supplied below;
    // the checked dispatch size covers only those state, classical, and status buffers.
    backend.launch("GPU shot initialization launch failed", || unsafe {
        crate::kernels::measurement::initialize_shots_kernel::launch_unchecked(
            backend.client(),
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

#[allow(clippy::too_many_arguments)]
fn launch_measurement_probabilities(
    backend: &impl Backend,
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
    let (cube_count, cube_dim, address_type) = backend.geometry(
        work,
        state_elements
            .max(target_count)
            .max(row_stride)
            .max(state_len)
            .max(shots),
    )?;
    // SAFETY: State rows, probability output, and target descriptors are
    // allocated for the exact checked lengths passed to the launch.
    backend.launch("GPU measurement probability launch failed", || unsafe {
        measurement_probabilities_kernel::launch_unchecked(
            backend.client(),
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

#[allow(clippy::too_many_arguments)]
fn launch_measurement_sample_write(
    backend: &impl Backend,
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
    shot_offset: u32,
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
    let (cube_count, cube_dim, address_type) = backend.geometry(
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
    backend.launch("GPU measurement sample launch failed", || unsafe {
        measurement_sample_write_kernel::launch_unchecked(
            backend.client(),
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
            shot_offset,
            ordinal,
            outcome_words == 2,
        );
    })
}

#[allow(clippy::too_many_arguments)]
fn launch_measurement_collapse(
    backend: &impl Backend,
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
    let (cube_count, cube_dim, address_type) = backend.geometry(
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
    backend.launch("GPU measurement collapse launch failed", || unsafe {
        measurement_collapse_kernel::launch_unchecked(
            backend.client(),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capacity_obeys_total_and_individual_limits() -> Result<(), CoreError> {
        let f = Footprint {
            fixed: 48,
            per_row: 120,
            member: 32,
        };
        for budget in [0, 48, 167, 168, 287, 288, 900, usize::MAX] {
            for allocation in [0, 31, 32, 63, 64, 512, usize::MAX] {
                let expected = (1..=17)
                    .rev()
                    .find(|&count| 48 + 120 * count <= budget && 32 * count <= allocation);
                let actual = batch_capacity(17, budget, allocation, f);
                assert_eq!(actual.ok(), expected);
            }
        }
        assert_eq!(
            batch_capacity(usize::MAX, usize::MAX, usize::MAX, f)?,
            MAX_BATCH_SHOTS
        );
        Ok(())
    }

    #[test]
    fn workspace_charges_all_live_buffers_and_padding_once() -> Result<(), CoreError> {
        let layout = Layout {
            state_len: 8,
            classical_words: 4,
            scratch: true,
            sparse: true,
        };
        let row = Row::new(layout, 4)?;
        let f = row.footprint(layout.scratch, 256, &[])?;
        assert_eq!(f.fixed, 16 + 10 * 255);
        assert_eq!(f.per_row, 4 * 32 + 16 + 16 + 4 + 4 + 24);
        assert_eq!(f.member, 32);
        assert_eq!(batch_capacity(100, f.fixed + 2 * f.per_row, 512, f)?, 2);
        assert!(row.footprint(true, usize::MAX, &[]).is_err());
        assert!(Row::new(
            Layout {
                state_len: usize::MAX,
                ..layout
            },
            4
        )
        .is_err());
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn wide_measurements_budget_both_words_and_tree() -> Result<(), CoreError> {
        let layout = Layout {
            state_len: 1 << 33,
            classical_words: 4,
            scratch: false,
            sparse: false,
        };
        let narrow = Row::new(layout, 1 << 32)?;
        let wide = Row::new(layout, 1 << 33)?;
        assert_eq!((narrow.outcome, narrow.tree), (4, 0));
        assert_eq!(wide.outcome, 8);
        assert!(wide.tree > 0);
        let f = wide.footprint(false, 4, &[])?;
        assert_eq!(f.per_row, 3 * (1usize << 35) + 16 + 8 + 4 + wide.tree);
        assert_eq!(f.member, 1 << 35);
        Ok(())
    }

    #[test]
    fn merging_preserves_first_seen_order_and_lower_zero_limbs() -> Result<(), CoreError> {
        let mut counts = vec![(vec![0, 2], 4), (vec![0, 1], 3)];
        merge_counts(&mut counts, vec![(vec![0, 1], 2), (vec![1, 0], 1)])?;
        assert_eq!(
            counts,
            vec![(vec![0, 2], 4), (vec![0, 1], 5), (vec![1, 0], 1)]
        );
        assert!(merge_counts(&mut counts, vec![(vec![0, 1], usize::MAX)]).is_err());
        Ok(())
    }
}
