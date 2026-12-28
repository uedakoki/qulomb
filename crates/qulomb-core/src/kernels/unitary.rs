#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a dense arbitrary-arity complex matrix using immutable input and output buffers.
pub fn apply_unitary_kernel<F: Float>(
    input_re: &[F],
    input_im: &[F],
    output_re: &mut [F],
    output_im: &mut [F],
    matrix_re: &[F],
    matrix_im: &[F],
    target_masks_low: &[u32],
    target_masks_high: &[u32],
    len: usize,
    arity: usize,
    dim: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }
    let output_index = ABSOLUTE_POS;
    let mut output_local = 0usize;
    let mut target_index = 0usize;
    while target_index < arity {
        let mask = (target_masks_low[target_index] as u64
            | ((target_masks_high[target_index] as u64) << 32)) as usize;
        if (output_index & mask) != 0 {
            output_local |= 1usize << target_index;
        }
        target_index += 1;
    }
    let mut sum_re = F::new(0.0f32);
    let mut sum_im = F::new(0.0f32);
    let mut source_local = 0usize;
    while source_local < dim {
        let mut source_index = output_index;
        let mut bit_index = 0usize;
        while bit_index < arity {
            let mask = (target_masks_low[bit_index] as u64
                | ((target_masks_high[bit_index] as u64) << 32)) as usize;
            let output_bit = (output_local >> bit_index) & 1usize;
            let source_bit = (source_local >> bit_index) & 1usize;
            if output_bit != source_bit {
                source_index ^= mask;
            }
            bit_index += 1;
        }
        let matrix_index = output_local * dim + source_local;
        let coefficient_re = matrix_re[matrix_index];
        let coefficient_im = matrix_im[matrix_index];
        let value_re = input_re[source_index];
        let value_im = input_im[source_index];
        sum_re += coefficient_re * value_re - coefficient_im * value_im;
        sum_im += coefficient_re * value_im + coefficient_im * value_re;
        source_local += 1;
    }
    output_re[output_index] = sum_re;
    output_im[output_index] = sum_im;
}
