// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn mix_u32(value: u32) -> u32 {
    let mut x = value;
    x = (x ^ (x >> 16)) * 0x7feb352du32;
    x = (x ^ (x >> 15)) * 0x846ca68bu32;
    x ^ (x >> 16)
}

#[cube]
fn uniform_from_u32(random: u32) -> f32 {
    // Adding the low byte separately preserves all 32 bits of entropy near
    // zero, where f32 has enough precision for them. Clamp values which round
    // to 1.0 back into [0, 1).
    let mut uniform = (random >> 8) as f32 * 0.000_000_059_604_645
        + (random & 0xff) as f32 * 0.000_000_000_232_830_64;
    if uniform >= 1.0 {
        uniform = 0.999_999_94;
    }
    uniform
}

#[cube]
fn exponential_from_uniform(uniform: f32) -> f32 {
    // CubeCL 0.10 does not lower `ln_1p` for native scalar values.  Evaluate
    // its series where subtracting from one would lose low random bits, then
    // use the ordinary logarithm away from zero.  Six terms keep the branch
    // error below f32 rounding at the 1/16 boundary.
    if uniform < 0.0625 {
        let square = uniform * uniform;
        uniform
            + square
                * (0.5
                    + uniform
                        * (0.333_333_34
                            + uniform * (0.25 + uniform * (0.2 + uniform * 0.166_666_67))))
    } else {
        -(1.0 - uniform).ln()
    }
}

#[cube]
fn pair_random(seed: u32, shot: u32, index: u32) -> u32 {
    // Hash the tuple in separate rounds.  Combining independently hashed lanes
    // with XOR lets equal lanes cancel exactly, making e.g. (0, 0, 0) produce
    // the zero hash endpoint.  Domain-separated rounds avoid that structural
    // cancellation while retaining deterministic, per-(seed, shot, index)
    // random values.
    let mut random = mix_u32(seed ^ 0x9e37_79b9u32);
    random = mix_u32(random ^ shot ^ 0x243f_6a88u32);
    random = mix_u32(random ^ index ^ 0x85eb_ca6bu32);

    // Exponential clocks require an open interval at zero. A 32-bit hash can
    // still produce zero for one tuple; mapping it to the smallest positive
    // code keeps every endpoint finite while preserving all non-zero codes.
    if random == 0 {
        random = 1;
    }
    random
}

#[cfg(test)]
mod tests {
    fn pair_random_host(seed: u32, shot: u32, index: u32) -> u32 {
        fn mix(value: u32) -> u32 {
            let mut x = value;
            x = (x ^ (x >> 16)).wrapping_mul(0x7feb_352d);
            x = (x ^ (x >> 15)).wrapping_mul(0x846c_a68b);
            x ^ (x >> 16)
        }

        let mut random = mix(seed ^ 0x9e37_79b9);
        random = mix(random ^ shot ^ 0x243f_6a88);
        random = mix(random ^ index ^ 0x85eb_ca6b);
        if random == 0 {
            random = 1;
        }
        random
    }

    #[test]
    fn pair_random_avoids_zero_seed_shot_index_endpoint() {
        for &(seed, shot, index) in &[(0, 0, 0), (1, 0, 1), (0, 1, 1)] {
            let endpoint = pair_random_host(seed, shot, index);

            assert_ne!(endpoint, 0);
            assert_ne!(endpoint, 1);
        }
    }

    #[test]
    fn pair_random_is_deterministic_and_index_separated() {
        let endpoint = pair_random_host(0x1234_5678, 7, 3);

        assert_eq!(endpoint, pair_random_host(0x1234_5678, 7, 3));
        assert_ne!(endpoint, pair_random_host(0x1234_5678, 7, 4));
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Draw computational-basis samples and aggregate dense counts on device.
pub fn sample_counts_kernel(
    re: &[f32],
    im: &[f32],
    counts: &mut [Atomic<u32>],
    shots: usize,
    seed: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= shots {
        terminate!();
    }

    let mut best_score = 0.0;
    let mut selected = len - 1;
    let found_support = RuntimeCell::<bool>::new(false);
    let cursor = RuntimeCell::<usize>::new(0);
    while cursor.read() < len {
        let index = cursor.read();
        let real = re[index];
        let imag = im[index];
        let probability = real * real + imag * imag;
        if probability > 0.0 {
            // An exponential race samples categorical weights without ever
            // accumulating them.  `ln_1p(-u)` is essential here: unlike
            // `ln(1 - u)`, it retains all 32 random bits when `u` is close to
            // zero, so a low-probability support point is not inflated to a
            // single arbitrary random code.
            let random = pair_random(seed, ABSOLUTE_POS as u32, index as u32);
            let uniform = uniform_from_u32(random);
            let score = exponential_from_uniform(uniform) / probability;
            if !found_support.read() || score < best_score {
                best_score = score;
                selected = index;
                found_support.store(true);
            }
        }
        cursor.store(index + 1);
    }

    counts[selected].fetch_add(1u32);
}

/// Compact the nonzero dense terminal counters into ordered `(index, count)`
/// rows on device.
///
/// Terminal sampling first uses atomics to aggregate every shot into the
/// dense counter buffer.  This one-work-item pass is deliberately sequential:
/// scanning state indices in ascending order makes the device-produced row
/// table canonical before it crosses the backend/host boundary.  The host
/// therefore never needs a dense counts readback merely to discover support.
///
/// `metadata` is `[status, entry_count_low, entry_count_high, reserved]`.
/// Status `1` denotes a row-capacity overflow; the other lanes are retained
/// for the same checked two-lane decoding discipline as shot aggregation.
#[allow(clippy::assign_op_pattern)]
#[cube(launch_unchecked, address_type = "dynamic")]
pub fn compact_sample_counts_kernel(
    counts: &[u32],
    rows: &mut [u32],
    metadata: &mut [u32],
    len: usize,
    row_capacity: usize,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }

    let mut status = 0u32;
    let mut entry_count = 0usize;
    let mut index = 0usize;
    while index < len {
        let count = counts[index];
        if count != 0u32 {
            if entry_count >= row_capacity {
                status = 1u32;
                index = len;
            } else {
                let row = entry_count * 2usize;
                rows[row] = index as u32;
                rows[row + 1usize] = count;
                entry_count = entry_count + 1usize;
                index = index + 1usize;
            }
        } else {
            index = index + 1usize;
        }
    }

    metadata[0] = status;
    metadata[1] = entry_count as u32;
    metadata[2] = 0u32;
    metadata[3] = 0u32;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute deterministic ideal weighted counts as a dense distribution payload.
pub fn ideal_counts_kernel(
    re: &[f32],
    im: &[f32],
    weighted_counts: &mut [f32],
    shots: f32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let real = re[ABSOLUTE_POS];
    let imag = im[ABSOLUTE_POS];
    weighted_counts[ABSOLUTE_POS] = (real * real + imag * imag) * shots;
}

/// Compact sparse classical rows on device. The first occurrence of each key
/// is retained; row layout is `[key limbs (lo,hi)*][count lo,hi]`.
#[allow(clippy::assign_op_pattern)]
#[cube(launch_unchecked, address_type = "dynamic")]
pub fn aggregate_sparse_counts_kernel(
    classical: &[u32],
    status: &[u32],
    rows: &mut [u32],
    metadata: &mut [u32],
    shots: usize,
    classical_words: usize,
    row_words: usize,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }
    if row_words < 2usize || row_words - 2usize != classical_words {
        metadata[0] = 2u32;
        metadata[1] = 0u32;
        metadata[2] = 0u32;
        metadata[3] = 0u32;
        terminate!();
    }
    let mut row_count = 0usize;
    let mut row_count_low = 0u32;
    let mut row_count_high = 0u32;
    let mut failed = 0u32;
    let mut shot = 0usize;
    while shot < shots {
        if failed == 0u32 && status[shot] != 0u32 {
            failed = status[shot];
        }
        let mut existing = 0usize;
        let mut found = false;
        while existing < row_count {
            let mut limb = 0usize;
            let mut equal = true;
            while limb < classical_words {
                if rows[existing * row_words + limb] != classical[shot * classical_words + limb] {
                    equal = false;
                }
                limb = limb + 1usize;
            }
            if equal {
                found = true;
                let count_index = existing * row_words + (row_words - 2usize);
                let old = rows[count_index];
                rows[count_index] = old + 1u32;
                if rows[count_index] == 0u32 {
                    let old_high = rows[count_index + 1usize];
                    rows[count_index + 1usize] = rows[count_index + 1usize] + 1u32;
                    if old_high == 0xffff_ffffu32 && failed == 0u32 {
                        failed = 4u32;
                    }
                }
                existing = row_count;
            } else {
                existing = existing + 1usize;
            }
        }
        if !found {
            if row_count >= shots {
                if failed == 0u32 {
                    failed = 3u32;
                }
            } else {
                let destination = row_count * row_words;
                let mut limb = 0usize;
                while limb < classical_words {
                    rows[destination + limb] = classical[shot * classical_words + limb];
                    limb = limb + 1usize;
                }
                rows[destination + (row_words - 2usize)] = 1u32;
                rows[destination + (row_words - 1usize)] = 0u32;
                row_count = row_count + 1usize;
                row_count_low = row_count_low + 1u32;
                if row_count_low == 0u32 {
                    let old_high = row_count_high;
                    row_count_high = row_count_high + 1u32;
                    if old_high == 0xffff_ffffu32 && failed == 0u32 {
                        failed = 3u32;
                    }
                }
            }
        }
        shot = shot + 1usize;
    }
    metadata[0] = failed;
    metadata[1] = row_count_low;
    metadata[2] = row_count_high;
    metadata[3] = 0u32;
}
