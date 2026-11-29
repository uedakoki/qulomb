// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel module.
#![allow(missing_docs)]
// CubeCL kernel syntax intentionally uses explicit assignments and arithmetic
// NaN checks that its code generator supports across backends.
#![allow(
    clippy::assign_op_pattern,
    clippy::eq_op,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::unnecessary_cast
)]

use cubecl::prelude::Cast;
use cubecl::prelude::*;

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
        state_re[index] = 0.0;
        state_im[index] = 0.0;
        let basis = index % row_stride;
        if basis == 0usize {
            state_re[index] = 1.0;
        }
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
        let mut projected = 0usize;
        let mut target_index = 0usize;
        while target_index < target_count {
            let bit = (basis >> (targets[target_index] as usize)) & 1usize;
            projected = projected | (bit << target_index);
            target_index = target_index + 1usize;
        }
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
fn measurement_mix(value: u32) -> u32 {
    let mut mixed = value;
    mixed = (mixed ^ (mixed >> 16u32)) * 0x7feb_352du32;
    mixed = (mixed ^ (mixed >> 15u32)) * 0x846c_a68bu32;
    mixed ^ (mixed >> 16u32)
}

#[cube]
fn measurement_hash(seed_low: u32, seed_high: u32, shot: u32, ordinal: u32) -> u32 {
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
    outcomes[shot] = u32::cast_from(selected);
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
) {
    let index = ABSOLUTE_POS as usize;
    let total = shots * state_len;
    if index >= total {
        terminate!();
    }
    let shot = index / state_len;
    let basis = index % state_len;
    let row = shot * row_stride;
    let selected = outcomes[shot] as usize;
    let mut projected = 0usize;
    let mut target_index = 0usize;
    while target_index < target_count {
        let bit = (basis >> (targets[target_index] as usize)) & 1usize;
        projected = projected | (bit << target_index);
        target_index = target_index + 1usize;
    }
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
mod tests {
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
