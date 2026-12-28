// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to this kernel module.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Restore a shot statevector from its immutable initial-state snapshot.
pub fn restore_trajectory_state_kernel<F: Float>(
    initial_re: &[F],
    initial_im: &[F],
    state_re: &mut [F],
    state_im: &mut [F],
    len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }
    state_re[index] = initial_re[index];
    state_im[index] = initial_im[index];
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply one local Kraus matrix to a statevector into separate output planes.
pub fn apply_kraus_statevector_kernel<F: Float>(
    state_re: &[F],
    state_im: &[F],
    output_re: &mut [F],
    output_im: &mut [F],
    matrix_re: &[F],
    matrix_im: &[F],
    targets: &[u32],
    len: usize,
    dimension: usize,
    target_count: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }

    let mut row = 0usize;
    let mut base = index;
    let mut position = 0usize;
    while position < target_count {
        let target = targets[position] as usize;
        let bit = (index >> target) & 1usize;
        row |= bit << position;
        base -= bit << target;
        position += 1usize;
    }

    let mut real = F::new(0.0f32);
    let mut imaginary = F::new(0.0f32);
    let mut column = 0usize;
    while column < dimension {
        let mut input_index = base;
        let mut target_position = 0usize;
        while target_position < target_count {
            let target = targets[target_position] as usize;
            let bit = (column >> target_position) & 1usize;
            input_index += bit << target;
            target_position += 1usize;
        }
        let matrix_index = row * dimension + column;
        let coefficient_re = matrix_re[matrix_index];
        let coefficient_im = matrix_im[matrix_index];
        let amplitude_re = state_re[input_index];
        let amplitude_im = state_im[input_index];
        real += coefficient_re * amplitude_re - coefficient_im * amplitude_im;
        imaginary += coefficient_re * amplitude_im + coefficient_im * amplitude_re;
        column += 1usize;
    }
    output_re[index] = real;
    output_im[index] = imaginary;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Normalize a statevector after a selected Kraus branch.
pub fn normalize_trajectory_state_kernel<F: Float, A: Float + LaunchArg>(
    state_re: &mut [F],
    state_im: &mut [F],
    len: usize,
    inverse_norm: A,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }
    state_re[index] = F::cast_from(A::cast_from(state_re[index]) * inverse_norm);
    state_im[index] = F::cast_from(A::cast_from(state_im[index]) * inverse_norm);
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Write terminal basis probabilities into the leaves of a binary reduction tree.
pub fn trajectory_probability_tree_leaves_kernel(
    state_re: &[f32],
    state_im: &[f32],
    probability_tree: &mut [f32],
    len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }
    let real = state_re[index];
    let imaginary = state_im[index];
    probability_tree[len + index] = real * real + imaginary * imaginary;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Reduce one level of the binary probability tree on the device.
pub fn trajectory_probability_tree_level_kernel(
    probability_tree: &mut [f32],
    node_start: usize,
    node_count: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= node_count {
        terminate!();
    }
    let node = node_start + index;
    probability_tree[node] =
        probability_tree[node * 2usize] + probability_tree[node * 2usize + 1usize];
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Sample one terminal basis state by descending the device probability tree.
pub fn sample_trajectory_outcome_kernel(
    probability_tree: &[f32],
    outcome: &mut [u64],
    len: usize,
    threshold: f32,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }

    let total = probability_tree[1usize];
    if total <= 0.0 || total.is_nan() || total.is_inf() {
        outcome[0] = len as u64;
        terminate!();
    }
    let mut threshold = threshold * total;
    let mut node = 1usize;
    while node < len {
        let left = node * 2usize;
        let left_probability = probability_tree[left];
        let right_probability = probability_tree[left + 1usize];
        if left_probability <= 0.0 {
            node = left + 1usize;
        } else if right_probability <= 0.0 || threshold < left_probability {
            node = left;
        } else {
            threshold -= left_probability;
            node = left + 1usize;
        }
    }
    outcome[0] = (node - len) as u64;
}
