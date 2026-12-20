//! Checked storage and common launch order for a full-width shot measurement.
use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::{prelude::*, server::Handle};

use crate::{error::CoreError, kernels::measurement_wide as device};

const MAX_LEVELS: usize = 6; // ceil(usize::BITS / log2(TILE)) on supported hosts

#[derive(Clone, Copy, Default)]
struct Level {
    start: usize,
    count: usize,
}

pub(super) struct WideTree {
    levels: [Level; MAX_LEVELS],
    depth: usize,
    per_row: usize,
    rows: usize,
    words: usize,
    bytes: usize,
}

fn size_error() -> CoreError {
    CoreError::ResourceSizeOverflow {
        operation: "wide measurement tree size",
    }
}

impl WideTree {
    /// Zero or narrow callers do not allocate a tree.
    pub(super) fn checked(rows: usize, outcomes: usize) -> Result<Option<Self>, CoreError> {
        if rows == 0 || super::resource::measurement_outcome_words(outcomes) == 1 {
            return Ok(None);
        }
        Self::layout(rows, outcomes).map(Some)
    }

    fn layout(rows: usize, outcomes: usize) -> Result<Self, CoreError> {
        if !outcomes.is_power_of_two() {
            return Err(CoreError::InvalidInput(
                "wide measurement outcome count is not a power of two",
            ));
        }
        let mut levels = [Level::default(); MAX_LEVELS];
        let mut len = outcomes;
        let mut depth = 0;
        let mut per_row = 0usize;
        loop {
            len = len.div_ceil(device::TILE);
            *levels.get_mut(depth).ok_or_else(size_error)? = Level {
                start: per_row,
                count: len,
            };
            depth += 1;
            per_row = per_row.checked_add(len).ok_or_else(size_error)?;
            if len == 1 {
                break;
            }
        }
        let words = rows
            .checked_mul(per_row)
            .and_then(|records| records.checked_mul(device::RECORD))
            .ok_or_else(size_error)?;
        let bytes = words.checked_mul(size_of::<u32>()).ok_or_else(size_error)?;
        Ok(Self {
            levels,
            depth,
            per_row,
            rows,
            words,
            bytes,
        })
    }

    pub(super) fn bytes(&self) -> usize {
        self.bytes
    }

    pub(super) fn check_launch_sizes(
        &self,
        mut checked: impl FnMut(usize, usize) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        for l in &self.levels[..self.depth] {
            // Each level's work is included in the checked allocation.
            checked(self.rows * l.count, self.words)?;
        }
        Ok(())
    }
}

pub(super) struct WideShot<'a> {
    pub(super) real: &'a Handle,
    pub(super) imaginary: &'a Handle,
    pub(super) bins: &'a Handle,
    pub(super) tree_handle: &'a Handle,
    pub(super) selected: &'a Handle,
    pub(super) classical: &'a Handle,
    pub(super) status: &'a Handle,
    pub(super) targets: &'a Handle,
    pub(super) cbits: &'a Handle,
    pub(super) row_stride: usize,
    pub(super) state_len: usize,
    pub(super) target_count: usize,
    pub(super) outcomes: usize,
    pub(super) classical_words: usize,
    pub(super) seed: u64,
    pub(super) shot_offset: u32,
    pub(super) ordinal: u32,
}

impl WideShot<'_> {
    /// The owning launcher provisions each handle before dispatch and runs the
    /// existing collapse and final fence only after wide dispatch succeeds.
    pub(super) fn enqueue(
        &self,
        client: &Client,
        tree: &WideTree,
        geometry: impl Fn(usize, usize) -> Result<(CubeCount, CubeDim, AddressType), CoreError>,
    ) -> Result<(), CoreError> {
        let rows = tree.rows;
        let product = |extent: usize| rows.checked_mul(extent).ok_or_else(size_error);
        let state = product(self.row_stride)?;
        let bins = product(self.outcomes)?;
        let classical = product(self.classical_words)?;
        let selected = product(2)?;
        let extent = tree
            .words
            .max(state)
            .max(bins)
            .max(classical)
            .max(selected)
            .max(rows)
            .max(self.target_count)
            .max(self.outcomes);
        let probability_geo = geometry(bins, extent)?;
        let select_geo = geometry(rows, extent)?;
        let mut tree_geo: [Option<(CubeCount, CubeDim, AddressType)>; MAX_LEVELS] =
            std::array::from_fn(|_| None);
        for (g, l) in tree_geo.iter_mut().zip(&tree.levels[..tree.depth]) {
            *g = Some(geometry(product(l.count)?, extent)?);
        }
        let first = tree_geo[0].take().ok_or_else(size_error)?;
        let [seed_low, seed_high] = [self.seed as u32, (self.seed >> 32) as u32];
        let arg = |h: &Handle, len| {
            // SAFETY: The owning launcher provisioned these handles before
            // dispatch; the length is its checked active subrange.
            unsafe { BufferArg::from_raw_parts(h.clone(), len) }
        };
        // SAFETY: Disjoint output bins, tree records per level, and selected
        // state/classical data are preflighted. Single-stream execution
        // connects the successive levels and the existing collapse.
        catch_unwind(AssertUnwindSafe(|| unsafe {
            let (g, d, a) = probability_geo;
            device::probabilities_kernel::launch_unchecked(
                client,
                g,
                d,
                a,
                arg(self.real, state),
                arg(self.imaginary, state),
                arg(self.bins, bins),
                arg(self.targets, self.target_count),
                rows,
                self.row_stride,
                self.state_len,
                self.target_count,
                self.outcomes,
            );
            let (g, d, a) = first;
            device::leaf_kernel::launch_unchecked(
                client,
                g,
                d,
                a,
                arg(self.bins, bins),
                arg(self.tree_handle, tree.words),
                rows,
                self.outcomes,
                tree.per_row,
                tree.levels[0].count,
            );
            for (levels, launch) in tree.levels[..tree.depth]
                .windows(2)
                .zip(tree_geo.into_iter().skip(1))
            {
                let [previous, next] = [levels[0], levels[1]];
                let (g, d, a) = launch.ok_or_else(size_error)?;
                device::parent_kernel::launch_unchecked(
                    client,
                    g,
                    d,
                    a,
                    arg(self.tree_handle, tree.words),
                    rows,
                    tree.per_row,
                    previous.start,
                    previous.count,
                    next.start,
                    next.count,
                );
            }
            let (g, d, a) = select_geo;
            device::select_write_kernel::launch_unchecked(
                client,
                g,
                d,
                a,
                arg(self.bins, bins),
                arg(self.tree_handle, tree.words),
                arg(self.selected, selected),
                arg(self.classical, classical),
                arg(self.status, rows),
                arg(self.cbits, self.target_count),
                rows,
                self.target_count,
                self.outcomes,
                self.classical_words,
                tree.per_row,
                tree.depth,
                seed_low,
                seed_high,
                self.shot_offset,
                self.ordinal,
            );
            Ok(())
        }))
        .map_err(|_| {
            CoreError::BackendExecutionFailed("wide measurement launch failed".to_owned())
        })?
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn wide_tree_shapes_without_device_allocation() {
        assert!(WideTree::checked(0, 1 << 33).unwrap().is_none());
        assert!(WideTree::checked(1, 1 << 32).unwrap().is_none());
        assert!(matches!(
            WideTree::checked(1, (1 << 33) - 1),
            Err(CoreError::InvalidInput(_))
        ));
        let tree = WideTree::checked(1, 1 << 33).unwrap().unwrap();
        let mut all_work = Vec::new();
        tree.check_launch_sizes(|work, words| {
            assert_eq!(words, ((1 << 21) + 512 + 1) * 12);
            all_work.push(work);
            Ok(())
        })
        .unwrap();
        assert_eq!(all_work, [1 << 21, 512, 1]);
        assert_eq!(tree.bytes(), ((1 << 21) + 512 + 1) * 48);
        assert!(matches!(
            WideTree::checked(usize::MAX, 1 << 33),
            Err(CoreError::ResourceSizeOverflow { .. })
        ));
    }

    // Calls the actual four-stage solution and existing collapse at U64, but
    // uses a small descriptor below the product dispatch threshold.
    fn check_device_selector(client: Client) {
        assert!(client.properties().supports_address(AddressType::U64));
        const SHOTS: usize = 4;
        const TARGETS: usize = 13;
        const N: usize = 1 << TARGETS;
        const CHOSEN: usize = 1 << 12;

        let tree = WideTree::layout(SHOTS, N).unwrap();
        let mut re = vec![0.0f32; SHOTS * N];
        let mut im = vec![0.0f32; SHOTS * N];
        re[0] = 1.0;
        im[CHOSEN] = f32::from_bits(77 << 23); // 2^-50; mass 2^-100.
        re[N - 1] = -1.0;
        re[N * 2] = f32::NAN;
        re[N * 3] = f32::NAN;
        let real = client.create_from_slice(f32::as_bytes(&re));
        let imaginary = client.create_from_slice(f32::as_bytes(&im));
        let bins = client.empty(SHOTS * N * size_of::<f32>());
        let tree_handle = client.empty(tree.bytes());
        let selected = client.empty(SHOTS * 2 * size_of::<u32>());
        let classical = client.create_from_slice(u32::as_bytes(&[0; SHOTS * 2]));
        let status = client.create_from_slice(u32::as_bytes(&[0, 0, 0, 6]));
        let targets =
            client.create_from_slice(u32::as_bytes(&std::array::from_fn::<_, TARGETS, _>(|i| {
                i as u32
            })));
        let cbits =
            client.create_from_slice(u32::as_bytes(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 35]));
        let geometry = |work: usize, _| {
            Ok((
                CubeCount::new_1d(u32::try_from(work.div_ceil(32)).unwrap()),
                CubeDim::new_1d(32),
                AddressType::U64,
            ))
        };
        WideShot {
            real: &real,
            imaginary: &imaginary,
            bins: &bins,
            tree_handle: &tree_handle,
            selected: &selected,
            classical: &classical,
            status: &status,
            targets: &targets,
            cbits: &cbits,
            row_stride: N,
            state_len: N,
            target_count: TARGETS,
            outcomes: N,
            classical_words: 2,
            // Inverse-mix input for raw 2^63 at (shot,ordinal)=(31,7).
            seed: 0xf769646222d0c8a5,
            shot_offset: 31,
            ordinal: 7,
        }
        .enqueue(&client, &tree, geometry)
        .unwrap();
        let (grid, dim, address) = geometry(SHOTS * N, SHOTS * N).unwrap();
        // SAFETY: Four exact padded-free rows, with a two-word selected key
        // for each row. The active state and bin slices have the same length.
        unsafe {
            crate::kernels::measurement::measurement_collapse_kernel::launch_unchecked(
                &client,
                grid,
                dim,
                address,
                BufferArg::from_raw_parts(real.clone(), SHOTS * N),
                BufferArg::from_raw_parts(imaginary.clone(), SHOTS * N),
                BufferArg::from_raw_parts(selected.clone(), SHOTS * 2),
                BufferArg::from_raw_parts(bins, SHOTS * N),
                BufferArg::from_raw_parts(targets, TARGETS),
                SHOTS,
                N,
                N,
                TARGETS,
                true,
            );
        }
        cubecl::future::block_on(
            client.sync_buffers([&real, &imaginary, &selected, &classical, &status]),
        )
        .unwrap();
        let read_words = |h| {
            client
                .read_one(h)
                .unwrap()
                .chunks_exact(4)
                .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        assert_eq!(read_words(status), [0, 5, 1, 6]);
        assert_eq!(&read_words(selected)[..2], &[CHOSEN as u32, 0]);
        assert_eq!(&read_words(classical)[..2], &[0, 8]);
        assert!(read_words(real)[..N].iter().all(|&i| i << 1 == 0));
        let collapsed_im = read_words(imaginary);
        assert!((f32::from_bits(collapsed_im[CHOSEN]) - 1.0).abs() < 2.0e-6);
        assert!(collapsed_im[..N]
            .iter()
            .enumerate()
            .all(|(i, &x)| i == CHOSEN || x << 1 == 0));
    }

    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "requires Apple Silicon Metal runtime; 4 rows of 8192 amplitudes"]
    fn wide_measurement_small_native_metal() {
        check_device_selector(cubecl::Device::Metal(Default::default()).client());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires native CUDA ordinal 0; 4 rows of 8192 amplitudes"]
    fn wide_measurement_small_native_cuda() {
        check_device_selector(cubecl::Device::Cuda(cubecl::cuda::CudaDevice::new(0)).client());
    }
}
