// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel module.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Initialize an `N x N` density matrix to a computational basis state.
pub fn initialize_density_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    len: usize,
    basis_index: usize,
    initialize_basis: u32,
) {
    let index = ABSOLUTE_POS;
    let matrix_len = len * len;
    if index >= matrix_len {
        terminate!();
    }

    let row = index / len;
    let column = index % len;
    let mut basis = 0usize;
    if initialize_basis != 0u32 {
        basis = basis_index;
    }
    re[index] = F::new(0.0_f32);
    im[index] = F::new(0.0_f32);
    if row == basis && column == basis {
        re[index] = F::new(1.0_f32);
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Form the row-major outer product `|state><state|` in separate output planes.
pub fn pure_state_density_kernel<F: Float>(
    state_re: &[F],
    state_im: &[F],
    rho_re: &mut [F],
    rho_im: &mut [F],
    len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len * len {
        terminate!();
    }

    let row = index / len;
    let column = index % len;
    let row_re = state_re[row];
    let row_im = state_im[row];
    let column_re = state_re[column];
    let column_im = state_im[column];
    rho_re[index] = row_re * column_re + row_im * column_im;
    rho_im[index] = row_im * column_re - row_re * column_im;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Conjugate an `N x N` density matrix by negating its imaginary plane.
pub fn conjugate_density_imaginary_kernel<F: Float>(im: &mut [F], matrix_len: usize) {
    let index = ABSOLUTE_POS;
    if index >= matrix_len {
        terminate!();
    }
    im[index] = -im[index];
}

#[cube]
fn replace_density_local_bits(
    output_index: usize,
    local_index: usize,
    targets: &[u32],
    arity: usize,
) -> usize {
    let mut input_index = output_index;
    let mut position = 0usize;
    while position < arity {
        let qubit = targets[position] as usize;
        let mask = 1usize << qubit;
        let output_bit = (output_index >> qubit) & 1usize;
        let input_bit = (local_index >> position) & 1usize;
        if output_bit != input_bit {
            input_index ^= mask;
        }
        position += 1usize;
    }
    input_index
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a Kraus channel to a row-major density matrix into separate output planes.
pub fn kraus_density_kernel<F: Float>(
    input_re: &[F],
    input_im: &[F],
    output_re: &mut [F],
    output_im: &mut [F],
    targets: &[u32],
    kraus_re: &[F],
    kraus_im: &[F],
    len: usize,
    arity: usize,
    dimension: usize,
    operator_count: usize,
    #[comptime] accumulate: bool,
) {
    let index = ABSOLUTE_POS;
    if index >= len * len {
        terminate!();
    }

    let row = index / len;
    let column = index % len;
    let mut local_row = 0usize;
    let mut local_column = 0usize;
    let mut position = 0usize;
    while position < arity {
        let qubit = targets[position] as usize;
        local_row |= ((row >> qubit) & 1usize) << position;
        local_column |= ((column >> qubit) & 1usize) << position;
        position += 1usize;
    }

    let mut sum_re = F::new(0.0_f32);
    let mut sum_im = F::new(0.0_f32);
    let operator_stride = dimension * dimension;
    let mut operator = 0usize;
    while operator < operator_count {
        let operator_offset = operator * operator_stride;
        let mut input_local_row = 0usize;
        while input_local_row < dimension {
            let source_row = replace_density_local_bits(row, input_local_row, targets, arity);
            let left_index = operator_offset + local_row * dimension + input_local_row;
            let left_re = kraus_re[left_index];
            let left_im = kraus_im[left_index];
            let source_row_offset = source_row * len;
            let mut input_local_column = 0usize;
            while input_local_column < dimension {
                let source_column =
                    replace_density_local_bits(column, input_local_column, targets, arity);
                let source_index = source_row_offset + source_column;
                let right_index = operator_offset + local_column * dimension + input_local_column;
                let right_re = kraus_re[right_index];
                let right_im = kraus_im[right_index];

                let product_re =
                    left_re * input_re[source_index] - left_im * input_im[source_index];
                let product_im =
                    left_re * input_im[source_index] + left_im * input_re[source_index];
                sum_re += product_re * right_re + product_im * right_im;
                sum_im += product_im * right_re - product_re * right_im;
                input_local_column += 1usize;
            }
            input_local_row += 1usize;
        }
        operator += 1usize;
    }

    if accumulate {
        output_re[index] += sum_re;
        output_im[index] += sum_im;
    } else {
        output_re[index] = sum_re;
        output_im[index] = sum_im;
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Extract the real diagonal of a row-major density matrix.
pub fn density_diagonal_kernel<F: Float>(rho_re: &[F], diagonal: &mut [F], len: usize) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }
    diagonal[index] = rho_re[index * len + index];
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute one real contribution per basis index for an arbitrary Pauli string.
pub fn density_pauli_contributions_kernel<F: Float>(
    rho_re: &[F],
    rho_im: &[F],
    contributions: &mut [F],
    flip_mask_low: u32,
    flip_mask_high: u32,
    parity_mask_low: u32,
    parity_mask_high: u32,
    y_count_mod_four: usize,
    len: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= len {
        terminate!();
    }

    let index_u64 = index as u64;
    let mut parity =
        (index_u64 as u32 & parity_mask_low) ^ ((index_u64 >> 32) as u32 & parity_mask_high);
    parity = parity ^ (parity >> 16);
    parity = parity ^ (parity >> 8);
    parity = parity ^ (parity >> 4);
    parity = parity ^ (parity >> 2);
    parity = parity ^ (parity >> 1);
    let sign = select((parity & 1u32) == 0u32, F::new(1.0_f32), F::new(-1.0_f32));

    let mut phase_re = F::new(0.0_f32);
    let mut phase_im = F::new(0.0_f32);
    let y_phase = y_count_mod_four % 4usize;
    if y_phase == 0usize {
        phase_re = sign;
    } else if y_phase == 1usize {
        phase_im = sign;
    } else if y_phase == 2usize {
        phase_re = -sign;
    } else {
        phase_im = -sign;
    }

    let flip_mask = (((flip_mask_high as u64) << 32) | flip_mask_low as u64) as usize;
    let column = index ^ flip_mask;
    let matrix_index = index * len + column;
    contributions[index] = phase_re * rho_re[matrix_index] - phase_im * rho_im[matrix_index];
}
