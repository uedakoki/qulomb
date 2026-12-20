//! Full-width intermediate measurement. Narrow kernels deliberately stay separate.
#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;

use super::measurement::{measurement_hash, measurement_mix};

pub(crate) const TILE: usize = 4096;
pub(crate) const LIMBS: usize = 11;
pub(crate) const RECORD: usize = LIMBS + 1;

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn probabilities_kernel(
    real: &[f32],
    imaginary: &[f32],
    bins: &mut [f32],
    targets: &[u32],
    shots: usize,
    row_stride: usize,
    state_len: usize,
    target_count: usize,
    outcomes: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= shots * outcomes {
        terminate!();
    }
    let row = (index / outcomes) * row_stride;
    let outcome = index % outcomes;
    let mut measured = 0usize;
    let mut fixed = 0usize;
    let mut q = 0usize;
    while q < target_count {
        let bit = 1usize << (targets[q] as usize);
        measured |= bit;
        if ((outcome >> q) & 1usize) != 0usize {
            fixed |= bit;
        }
        q += 1usize;
    }
    let free = (state_len - 1usize) ^ measured;
    let mut part = 0usize;
    let mut sum = 0.0;
    loop {
        let basis = fixed | part;
        let re = real[row + basis];
        let im = imaginary[row + basis];
        // Match the old increasing-basis contribution order and expression.
        sum = sum + re * re + im * im;
        if part == free {
            break;
        }
        // Unsigned arithmetic skips physical positions not in the complement.
        part = (part - free) & free;
    }
    bins[index] = sum;
}

#[cube]
fn add_word(sum: &mut Array<u32>, start: usize, word: u32) -> bool {
    let mut i = start;
    let mut carry = word;
    while carry != 0u32 && i < LIMBS {
        let next = u64::cast_from(sum[i]) + u64::cast_from(carry);
        sum[i] = u32::cast_from(next);
        carry = u32::cast_from(next >> 32u64);
        i += 1usize;
    }
    carry != 0u32
}

#[cube]
fn zero() -> Array<u32> {
    let mut sum = Array::<u32>::new(LIMBS);
    let mut j = 0usize;
    while j < LIMBS {
        sum[j] = 0u32;
        j += 1usize;
    }
    sum
}

// 0 = valid; 1 = incompatible binary32 bin; 2 = unreachable limb overflow.
#[cube]
fn add_mass(sum: &mut Array<u32>, weight: f32) -> u32 {
    let bits = u32::reinterpret(weight);
    let magnitude = bits & 0x7fff_ffffu32;
    let mut flag = 0u32;
    if magnitude != 0u32 {
        let exponent = (magnitude >> 23u32) as usize;
        if (bits != magnitude) || exponent == 255usize {
            flag = 1u32;
        } else {
            let mut digits = magnitude & 0x7f_ffffu32;
            let mut shift = 0usize;
            if exponent > 0usize {
                digits |= 1u32 << 23u32;
                shift = exponent - 1usize;
            }
            let chunk = u64::cast_from(digits) << u64::cast_from(shift % 32usize);
            let lo = add_word(sum, shift / 32usize, u32::cast_from(chunk));
            let hi = add_word(
                sum,
                shift / 32usize + 1usize,
                u32::cast_from(chunk >> 32u64),
            );
            if lo || hi {
                flag = 2u32;
            }
        }
    }
    flag
}

#[cube]
fn record(tree: &mut [u32], dst: usize, sum: &Array<u32>, flags: u32) {
    let mut j = 0usize;
    while j < LIMBS {
        tree[dst + j] = sum[j];
        j += 1usize;
    }
    tree[dst + LIMBS] = flags;
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn leaf_kernel(
    bins: &[f32],
    tree: &mut [u32],
    shots: usize,
    outcomes: usize,
    per_row: usize,
    blocks: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= shots * blocks {
        terminate!();
    }
    let shot = index / blocks;
    let block = index % blocks;
    let mut x = block * TILE;
    let end = (x + TILE).min(outcomes);
    let row = shot * outcomes;
    let mut sum = zero();
    let mut flags = 0u32;
    while x < end {
        flags |= add_mass(&mut sum, bins[row + x]);
        x += 1usize;
    }
    record(tree, (shot * per_row + block) * RECORD, &sum, flags);
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn parent_kernel(
    tree: &mut [u32],
    shots: usize,
    per_row: usize,
    prev_start: usize,
    prev_count: usize,
    next_start: usize,
    next_count: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= shots * next_count {
        terminate!();
    }
    let shot = index / next_count;
    let block = index % next_count;
    let row = shot * per_row;
    let mut x = block * TILE;
    let end = (x + TILE).min(prev_count);
    let mut sum = zero();
    let mut flags = 0u32;
    while x < end {
        let src = (row + prev_start + x) * RECORD;
        let mut carry = 0u64;
        let mut j = 0usize;
        while j < LIMBS {
            let next = u64::cast_from(sum[j]) + u64::cast_from(tree[src + j]) + carry;
            sum[j] = u32::cast_from(next);
            carry = next >> 32u64;
            j += 1usize;
        }
        flags |= tree[src + LIMBS];
        if carry != 0u64 {
            flags |= 2u32;
        }
        x += 1usize;
    }
    record(tree, (row + next_start + block) * RECORD, &sum, flags);
}

#[cube]
fn draw_grid(seed_low: u32, seed_high: u32, shot: u32, ordinal: u32) -> u64 {
    // For fixed coordinates, either seed word permutes the high stratum.
    // The low word then distinguishes the full pair within that stratum.
    let high = measurement_hash(seed_low, seed_high, shot, ordinal);
    let low = measurement_mix(seed_high ^ ordinal ^ high ^ 0x7769_6465u32);
    (u64::cast_from(high) << 32u64) | u64::cast_from(low)
}

#[cube]
fn threshold(tree: &[u32], root: usize, draw: u64) -> Array<u32> {
    let mut product = Array::<u32>::new(13usize);
    let mut i = 0usize;
    while i < 13usize {
        product[i] = 0u32;
        i += 1usize;
    }
    let mut j = 0usize;
    while j < 2usize {
        let digit = u64::cast_from(u32::cast_from(draw >> u64::cast_from(j * 32usize)));
        let mut carry = 0u64;
        i = 0usize;
        while i < LIMBS {
            let value =
                u64::cast_from(tree[root + i]) * digit + u64::cast_from(product[i + j]) + carry;
            product[i + j] = u32::cast_from(value);
            carry = value >> 32u64;
            i += 1usize;
        }
        product[LIMBS + j] = u32::cast_from(carry);
        j += 1usize;
    }
    let mut result = zero();
    i = 0usize;
    while i < LIMBS {
        result[i] = product[i + 2usize];
        i += 1usize;
    }
    result
}

// Mutate rank only when rank >= weight. The final borrow detects the strict cut.
#[cube]
fn skip(rank: &mut Array<u32>, weight: &Array<u32>) -> bool {
    let mut difference = zero();
    let mut borrow = 0u64;
    let mut j = 0usize;
    while j < LIMBS {
        let left = u64::cast_from(rank[j]);
        let right = u64::cast_from(weight[j]) + borrow;
        difference[j] = u32::cast_from(left - right);
        borrow = if left < right { 1u64 } else { 0u64 };
        j += 1usize;
    }
    if borrow == 0u64 {
        j = 0usize;
        while j < LIMBS {
            rank[j] = difference[j];
            j += 1usize;
        }
    }
    borrow == 0u64
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn select_write_kernel(
    bins: &[f32],
    tree: &[u32],
    outcomes: &mut [u32],
    classical: &mut [u32],
    status: &mut [u32],
    cbits: &[u32],
    shots: usize,
    target_count: usize,
    outcome_count: usize,
    classical_words: usize,
    per_row: usize,
    levels: usize,
    seed_low: u32,
    seed_high: u32,
    shot_offset: u32,
    ordinal: u32,
) {
    let shot = ABSOLUTE_POS;
    if shot >= shots {
        terminate!();
    }
    let row = shot * per_row;
    let root = (row + per_row - 1usize) * RECORD;
    let flags = tree[root + LIMBS];
    if flags != 0u32 && status[shot] == 0u32 {
        status[shot] = if flags & 1u32 != 0u32 { 1u32 } else { 5u32 };
    }
    let mut total_nonzero = false;
    let mut j = 0usize;
    while j < LIMBS {
        total_nonzero = total_nonzero || tree[root + j] != 0u32;
        j += 1usize;
    }
    if !total_nonzero && status[shot] == 0u32 {
        status[shot] = 5u32;
    }
    let raw = draw_grid(seed_low, seed_high, shot_offset + shot as u32, ordinal);
    let mut rank = threshold(tree, root, raw);
    let mut block = 0usize;
    let mut level_start = per_row - 1usize;
    let mut level = levels - 1usize;
    let mut valid = flags == 0u32 && total_nonzero;
    let mut weight = zero();
    while level > 0usize && valid {
        // outcome_count is a power of two, and all levels strictly below root
        // contain exactly outcome_count / TILE^level blocks.
        let child_count = outcome_count >> (12usize * level);
        level_start -= child_count;
        let mut child = block * TILE;
        let end = (child + TILE).min(child_count);
        let mut found = false;
        while child < end {
            let src = (row + level_start + child) * RECORD;
            j = 0usize;
            while j < LIMBS {
                weight[j] = tree[src + j];
                j += 1usize;
            }
            if !skip(&mut rank, &weight) {
                block = child;
                found = true;
                break;
            }
            child += 1usize;
        }
        valid = found;
        level -= 1usize;
    }

    let mut selected = 0usize;
    let mut found = false;
    let base = shot * outcome_count;
    if valid {
        let mut bin = block * TILE;
        let end = (bin + TILE).min(outcome_count);
        while bin < end {
            j = 0usize;
            while j < LIMBS {
                weight[j] = 0u32;
                j += 1usize;
            }
            let bad = add_mass(&mut weight, bins[base + bin]);
            if bad != 0u32 {
                if status[shot] == 0u32 {
                    status[shot] = if bad == 1u32 { 1u32 } else { 5u32 };
                }
                break;
            }
            if !skip(&mut rank, &weight) {
                selected = bin;
                found = true;
                break;
            }
            bin += 1usize;
        }
    }
    if !found && status[shot] == 0u32 {
        status[shot] = 6u32;
    }
    if found && status[shot] == 0u32 {
        let norm_bits = u32::reinterpret(bins[base + selected]);
        if norm_bits == 0u32 || norm_bits >= 0x7f80_0000u32 {
            status[shot] = 7u32;
        }
    }
    // Keep deterministic wire contents even in failed shots; the existing
    // status-first readback never publishes their keys.
    let wide = u64::cast_from(selected);
    outcomes[shot * 2usize] = u32::cast_from(wide);
    outcomes[shot * 2usize + 1usize] = u32::cast_from(wide >> 32u64);
    let class_base = shot * classical_words;
    let mut t = 0usize;
    while t < target_count {
        let cbit = cbits[t] as usize;
        let word = class_base + cbit / 32usize;
        let bit = cbit % 32usize;
        let mask = 1u32 << u32::cast_from(bit);
        classical[word] &= 0xffffffffu32 ^ mask;
        if ((selected >> t) & 1usize) != 0usize {
            classical[word] |= mask;
        }
        t += 1usize;
    }
}
