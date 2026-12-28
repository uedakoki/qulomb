// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel module.
#![allow(missing_docs)]
// CubeCL kernel syntax intentionally uses explicit assignments and arithmetic
// NaN checks that its code generator supports across backends.
#![allow(
    clippy::assign_op_pattern,
    clippy::eq_op,
    clippy::manual_is_multiple_of,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::unnecessary_cast
)]

use super::pauli_expectation::compensated_add;
use cubecl::prelude::Cast;
use cubecl::prelude::*;

/// Ordered little-endian projection for both device and host shot kernels.
#[cube]
pub(crate) fn projected_outcome(basis: usize, targets: &[u32], target_count: usize) -> usize {
    let mut projected = 0usize;
    let mut target_index = 0usize;
    while target_index < target_count {
        let bit = (basis >> (targets[target_index] as usize)) & 1usize;
        projected = projected | (bit << target_index);
        target_index = target_index + 1usize;
    }
    projected
}

#[cube]
pub(crate) fn amplitude_weight<F: Float>(re: F, im: F) -> F {
    re * re + im * im
}

#[cube]
pub(crate) fn initialize_amplitude<F: Float>(
    re: &mut [F],
    im: &mut [F],
    index: usize,
    stride: usize,
) {
    re[index] = F::new(0.0f32);
    im[index] = F::new(0.0f32);
    if index % stride == 0usize {
        re[index] = F::new(1.0f32);
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn cpu_initialize_shot_kernel<F: Float>(re: &mut [F], im: &mut [F], len: usize) {
    let index = ABSOLUTE_POS;
    if index < len {
        initialize_amplitude::<F>(re, im, index, len);
    }
}

/// The CPU sampler uses the ordinary sum for sampling and a separate
/// compensated norm, in basis order, for renormalizing the selected branch.
#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn cpu_measurement_norm_kernel<F: Float>(
    re: &[F],
    im: &[F],
    targets: &[u32],
    norm: &mut [f64],
    len: usize,
    target_count: usize,
    outcome: usize,
) {
    let mut sum = 0.0f64;
    let mut correction = 0.0f64;
    let mut basis = 0usize;
    while basis < len {
        if projected_outcome(basis, targets, target_count) == outcome {
            let weight =
                amplitude_weight::<f64>(f64::cast_from(re[basis]), f64::cast_from(im[basis]));
            let (next, corrected) = compensated_add(sum, correction, weight);
            sum = next;
            correction = corrected;
        }
        basis += 1usize;
    }
    norm[0] = sum + correction;
}

#[cube]
pub(crate) fn collapsed_component(value: f64, scale: f64, keep: bool) -> f64 {
    if keep {
        value * scale
    } else {
        0.0f64
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn cpu_measurement_collapse_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    targets: &[u32],
    len: usize,
    target_count: usize,
    outcome: usize,
    scale: f64,
) {
    let basis = ABSOLUTE_POS;
    if basis < len {
        let keep = projected_outcome(basis, targets, target_count) == outcome;
        re[basis] = F::cast_from(collapsed_component(f64::cast_from(re[basis]), scale, keep));
        im[basis] = F::cast_from(collapsed_component(f64::cast_from(im[basis]), scale, keep));
    }
}

/// Initialize a padded collection of shot state rows and classical/status buffers.
#[cube(launch_unchecked, address_type = "dynamic")]
pub fn initialize_shots_kernel(
    state_re: &mut [f32],
    state_im: &mut [f32],
    classical: &mut [u32],
    status: &mut [u32],
    shots: usize,
    row_stride: usize,
    classical_words: usize,
) {
    let index = ABSOLUTE_POS as usize;
    let total = shots * row_stride;
    if index < total {
        initialize_amplitude::<f32>(state_re, state_im, index, row_stride);
    }
    if index < shots * classical_words {
        classical[index] = 0u32;
    }
    if index < shots {
        status[index] = 0u32;
    }
}

/// Compute per-shot Born probabilities for a measured target subset.
#[cube(launch_unchecked, address_type = "dynamic")]
pub fn measurement_probabilities_kernel(
    state_re: &[f32],
    state_im: &[f32],
    probabilities: &mut [f32],
    targets: &[u32],
    shots: usize,
    row_stride: usize,
    state_len: usize,
    target_count: usize,
    outcome_count: usize,
) {
    let index = ABSOLUTE_POS as usize;
    let total = shots * outcome_count;
    if index >= total {
        terminate!();
    }
    let shot = index / outcome_count;
    let outcome = index % outcome_count;
    let row = shot * row_stride;
    let mut basis = 0usize;
    let mut sum = 0.0;
    while basis < state_len {
        let projected = projected_outcome(basis, targets, target_count);
        if projected == outcome {
            let re = state_re[row + basis];
            let im = state_im[row + basis];
            sum = sum + re * re + im * im;
        }
        basis = basis + 1usize;
    }
    probabilities[index] = sum;
}

#[cube]
pub(super) fn measurement_mix(value: u32) -> u32 {
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 16u32)) * 0x7feb_352du32;
    mixed = (mixed ^ (mixed >> 15u32)) * 0x846c_a68bu32;
    mixed ^ (mixed >> 16u32)
}

#[cube]
pub(crate) fn measurement_hash(seed_low: u32, seed_high: u32, shot: u32, ordinal: u32) -> u32 {
    // Mix every tuple lane in a separate domain-separated round. In
    // particular, do not shift either seed lane before mixing: doing so would
    // discard seed bits and make distinct supplied u64 seeds deterministically
    // equivalent for every shot and measurement.
    let mut random = measurement_mix(seed_low ^ 0xa511_e9b3u32);
    random = measurement_mix(random ^ seed_high ^ 0x63d8_35a9u32);
    random = measurement_mix(random ^ shot ^ 0x9e37_79b9u32);
    measurement_mix(random ^ ordinal ^ 0x85eb_ca6bu32)
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub fn measurement_sample_write_kernel(
    probabilities: &[f32],
    outcomes: &mut [u32],
    classical: &mut [u32],
    status: &mut [u32],
    _targets: &[u32],
    cbits: &[u32],
    shots: usize,
    target_count: usize,
    outcome_count: usize,
    classical_words: usize,
    seed_low: u32,
    seed_high: u32,
    global_shot_offset: u32,
    measurement_ordinal: u32,
    #[comptime] wide_outcome: bool,
) {
    let shot = ABSOLUTE_POS;
    if shot >= shots {
        terminate!();
    }
    let base = shot * outcome_count;
    let mut total = 0.0;
    let mut i = 0usize;
    while i < outcome_count {
        let p = probabilities[base + i];
        if (p < 0.0 || p - p != 0.0) && status[shot] == 0u32 {
            status[shot] = 1u32;
        }
        total = total + p;
        i = i + 1usize;
    }
    let total_valid = total > 0.0 && total - total == 0.0;
    if !total_valid && status[shot] == 0u32 {
        status[shot] = 5u32;
    }
    let random = measurement_hash(
        seed_low,
        seed_high,
        global_shot_offset + shot as u32,
        measurement_ordinal,
    );
    let mut uniform = (random >> 8u32) as f32 * 0.000_000_059_604_645
        + (random & 0xffu32) as f32 * 0.000_000_000_232_830_64;
    if uniform >= 1.0 {
        uniform = 0.999_999_94;
    }
    let mut threshold = 0.0;
    if total_valid {
        threshold = uniform * total;
    }
    let mut cumulative = 0.0;
    let mut selected = 0usize;
    let mut found = false;
    let mut j = 0usize;
    while j < outcome_count {
        let probability = probabilities[base + j];
        if probability > 0.0 && probability - probability == 0.0 {
            cumulative = cumulative + probability;
            if !found && threshold < cumulative {
                selected = j;
                found = true;
            }
        }
        if found {
            j = outcome_count;
        } else {
            j = j + 1usize;
        }
    }
    if !found && status[shot] == 0u32 {
        status[shot] = 6u32;
    }
    let selected_norm = probabilities[base + selected];
    if (!(selected_norm > 0.0) || selected_norm - selected_norm != 0.0) && status[shot] == 0u32 {
        status[shot] = 7u32;
    }
    if wide_outcome {
        let wide = u64::cast_from(selected);
        outcomes[shot * 2usize] = u32::cast_from(wide);
        outcomes[shot * 2usize + 1usize] = u32::cast_from(wide >> 32u64);
    } else {
        outcomes[shot] = u32::cast_from(selected);
    }
    let class_base = shot * classical_words;
    let mut t = 0usize;
    while t < target_count {
        let cbit = cbits[t] as usize;
        let word = class_base + cbit / 32usize;
        let bit = cbit % 32usize;
        let mask = 1u32 << u32::cast_from(bit);
        classical[word] = classical[word] & (0xffffffffu32 ^ mask);
        if ((selected >> t) & 1usize) != 0usize {
            classical[word] = classical[word] | mask;
        }
        t = t + 1usize;
    }
}

/// Collapse each shot onto a selected computational-basis outcome.
#[cube(launch_unchecked, address_type = "dynamic")]
pub fn measurement_collapse_kernel(
    state_re: &mut [f32],
    state_im: &mut [f32],
    outcomes: &[u32],
    probabilities: &[f32],
    targets: &[u32],
    shots: usize,
    row_stride: usize,
    state_len: usize,
    target_count: usize,
    #[comptime] wide_outcome: bool,
) {
    let index = ABSOLUTE_POS as usize;
    let total = shots * state_len;
    if index >= total {
        terminate!();
    }
    let shot = index / state_len;
    let basis = index % state_len;
    let row = shot * row_stride;
    let selected = if wide_outcome {
        let low = u64::cast_from(outcomes[shot * 2usize]);
        let high = u64::cast_from(outcomes[shot * 2usize + 1usize]);
        usize::cast_from(low | (high << 32u64))
    } else {
        outcomes[shot] as usize
    };
    let projected = projected_outcome(basis, targets, target_count);
    if projected != selected {
        state_re[row + basis] = 0.0;
        state_im[row + basis] = 0.0;
    } else {
        let norm = probabilities[shot * (1usize << target_count) + selected];
        if norm > 0.0 && norm - norm == 0.0 {
            let scale = 1.0 / norm.sqrt();
            state_re[row + basis] = state_re[row + basis] * scale;
            state_im[row + basis] = state_im[row + basis] * scale;
        } else {
            state_re[row + basis] = 0.0;
            state_im[row + basis] = 0.0;
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    // These opt-in tests use tiny buffers, deliberately exercise the wide
    // specialization, and do not claim a public 33-target execution.
    #[cfg(all(
        target_pointer_width = "64",
        any(
            all(feature = "metal", target_os = "macos"),
            all(feature = "cuda", target_os = "linux"),
        ),
    ))]
    #[allow(clippy::expect_used)]
    pub(crate) fn wide_outcome_wire(client: &super::Client) {
        use super::*;

        assert!(client.properties().supports_address(AddressType::U64));
        let grid = CubeCount::new_single();
        let dim = CubeDim::new_1d(32);

        let real = client.create_from_slice(f32::as_bytes(&[0.0, 1.0, 0.0, -1.0]));
        let imag = client.create_from_slice(f32::as_bytes(&[0.0; 4]));
        let outcomes = client.create_from_slice(u32::as_bytes(&[1, 1, 1, 0]));
        let probabilities = client.create_from_slice(f32::as_bytes(&[0.0, 1.0, 0.0, 1.0]));
        let targets = client.create_from_slice(u32::as_bytes(&[0]));
        // SAFETY: Four live threads cover the two two-element rows. The
        // injected 2^32+1 cannot match a one-bit projection; the kernel
        // never reads its norm. Only the second row's outcome 1 matches.
        unsafe {
            measurement_collapse_kernel::launch_unchecked(
                client,
                grid.clone(),
                dim,
                AddressType::U64,
                BufferArg::from_raw_parts(real.clone(), 4),
                BufferArg::from_raw_parts(imag.clone(), 4),
                BufferArg::from_raw_parts(outcomes.clone(), 4),
                BufferArg::from_raw_parts(probabilities.clone(), 4),
                BufferArg::from_raw_parts(targets.clone(), 1),
                2,
                2,
                2,
                1,
                true,
            );
        }
        assert_eq!(
            &client.read_one(real).expect("wide real projection")[..],
            f32::as_bytes(&[0.0, 0.0, 0.0, -1.0]),
        );
        assert_eq!(
            &client.read_one(imag).expect("wide imaginary projection")[..],
            f32::as_bytes(&[0.0; 4]),
        );

        let classical = client.create_from_slice(u32::as_bytes(&[0; 2]));
        let status = client.create_from_slice(u32::as_bytes(&[0; 2]));
        // SAFETY: Two valid rows, a one-element descriptor, and four
        // result words. Wide result 1 must overwrite the stale high word.
        unsafe {
            measurement_sample_write_kernel::launch_unchecked(
                client,
                grid,
                dim,
                AddressType::U64,
                BufferArg::from_raw_parts(probabilities, 4),
                BufferArg::from_raw_parts(outcomes.clone(), 4),
                BufferArg::from_raw_parts(classical.clone(), 2),
                BufferArg::from_raw_parts(status.clone(), 2),
                BufferArg::from_raw_parts(targets.clone(), 1),
                BufferArg::from_raw_parts(targets, 1),
                2,
                1,
                2,
                1,
                7,
                0,
                0,
                0,
                true,
            );
        }
        assert_eq!(
            &client.read_one(outcomes).expect("wide outcome words")[..],
            u32::as_bytes(&[1, 0, 1, 0]),
        );
        assert_eq!(
            &client
                .read_one(classical)
                .expect("wide outcome classical words")[..],
            u32::as_bytes(&[1, 1]),
        );
        assert_eq!(
            &client.read_one(status).expect("wide outcome status")[..],
            u32::as_bytes(&[0, 0]),
        );
    }

    #[cfg(all(feature = "metal", target_os = "macos", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires native Metal; runs two tiny device rows"]
    fn metal_wide_outcome_wire() {
        wide_outcome_wire(&cubecl::Device::Metal(Default::default()).client());
    }

    fn measurement_mix_host(value: u32) -> u32 {
        let mut mixed = value;
        mixed = (mixed ^ (mixed >> 16)).wrapping_mul(0x7feb_352d);
        mixed = (mixed ^ (mixed >> 15)).wrapping_mul(0x846c_a68b);
        mixed ^ (mixed >> 16)
    }

    fn measurement_hash_host(seed: u64, shot: u32, ordinal: u32) -> u32 {
        let mut random = measurement_mix_host(seed as u32 ^ 0xa511_e9b3);
        random = measurement_mix_host(random ^ (seed >> 32) as u32 ^ 0x63d8_35a9);
        random = measurement_mix_host(random ^ shot ^ 0x9e37_79b9);
        measurement_mix_host(random ^ ordinal ^ 0x85eb_ca6b)
    }

    #[test]
    fn supplied_seed_high_lane_top_bits_are_not_discarded() {
        let baseline = measurement_hash_host(0x0123_4567_89ab_cdef, 17, 3);
        for bit in 57..64 {
            assert_ne!(
                baseline,
                measurement_hash_host(0x0123_4567_89ab_cdef ^ (1u64 << bit), 17, 3),
                "supplied seed bit {bit} was discarded"
            );
        }
    }

    #[test]
    fn measurement_hash_separates_shot_and_measurement_domains() {
        let seed = 0x89ab_cdef_0123_4567;
        let baseline = measurement_hash_host(seed, 17, 3);
        assert_eq!(baseline, measurement_hash_host(seed, 17, 3));
        assert_ne!(baseline, measurement_hash_host(seed, 18, 3));
        assert_ne!(baseline, measurement_hash_host(seed, 17, 4));
    }
}
