// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

// Round each product before summation. Contracting just one side of a
// cancellation can leave spurious probability on an impossible outcome.
// A negative zero addend also preserves the sign of an exact zero product.
#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply one dense `2x2` complex matrix in place.
pub fn apply_single_qubit_kernel<F: Float + LaunchArg>(
    re: &mut [F],
    im: &mut [F],
    stride_low: u32,
    stride_high: u32,
    pair_count: usize,
    m00_re: F,
    m00_im: F,
    m01_re: F,
    m01_im: F,
    m10_re: F,
    m10_im: F,
    m11_re: F,
    m11_im: F,
) {
    if ABSOLUTE_POS >= pair_count {
        terminate!();
    }

    let stride = restore_logical_index(stride_low, stride_high);
    let pair = ABSOLUTE_POS;
    let block = pair / stride;
    let offset = pair % stride;
    let i0 = block * (stride * 2) + offset;
    let i1 = i0 + stride;
    let a0_re = re[i0];
    let a0_im = im[i0];
    let a1_re = re[i1];
    let a1_im = im[i1];

    re[i0] = fma(m00_re, a0_re, F::new(-0.0f32)) - fma(m00_im, a0_im, F::new(-0.0f32))
        + fma(m01_re, a1_re, F::new(-0.0f32))
        - fma(m01_im, a1_im, F::new(-0.0f32));
    im[i0] = fma(m00_re, a0_im, F::new(-0.0f32))
        + fma(m00_im, a0_re, F::new(-0.0f32))
        + fma(m01_re, a1_im, F::new(-0.0f32))
        + fma(m01_im, a1_re, F::new(-0.0f32));
    re[i1] = fma(m10_re, a0_re, F::new(-0.0f32)) - fma(m10_im, a0_im, F::new(-0.0f32))
        + fma(m11_re, a1_re, F::new(-0.0f32))
        - fma(m11_im, a1_im, F::new(-0.0f32));
    im[i1] = fma(m10_re, a0_im, F::new(-0.0f32))
        + fma(m10_im, a0_re, F::new(-0.0f32))
        + fma(m11_re, a1_im, F::new(-0.0f32))
        + fma(m11_im, a1_re, F::new(-0.0f32));
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a tensor product of target-local `2x2` matrices in one dispatch.
pub fn apply_fused_single_qubit_run_kernel(
    input_re: &[f32],
    input_im: &[f32],
    output_re: &mut [f32],
    output_im: &mut [f32],
    target0_low: u32,
    target0_high: u32,
    target1_low: u32,
    target1_high: u32,
    target2_low: u32,
    target2_high: u32,
    target3_low: u32,
    target3_high: u32,
    m00_re0: f32,
    m00_im0: f32,
    m01_re0: f32,
    m01_im0: f32,
    m10_re0: f32,
    m10_im0: f32,
    m11_re0: f32,
    m11_im0: f32,
    m00_re1: f32,
    m00_im1: f32,
    m01_re1: f32,
    m01_im1: f32,
    m10_re1: f32,
    m10_im1: f32,
    m11_re1: f32,
    m11_im1: f32,
    m00_re2: f32,
    m00_im2: f32,
    m01_re2: f32,
    m01_im2: f32,
    m10_re2: f32,
    m10_im2: f32,
    m11_re2: f32,
    m11_im2: f32,
    m00_re3: f32,
    m00_im3: f32,
    m01_re3: f32,
    m01_im3: f32,
    m10_re3: f32,
    m10_im3: f32,
    m11_re3: f32,
    m11_im3: f32,
    len: usize,
    #[comptime] target_count: usize,
    #[comptime] combination_count: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let output_index = ABSOLUTE_POS;
    let target0 = restore_logical_index(target0_low, target0_high);
    let target1 = restore_logical_index(target1_low, target1_high);
    let target2 = restore_logical_index(target2_low, target2_high);
    let target3 = restore_logical_index(target3_low, target3_high);
    let mut sum_re = 0.0;
    let mut sum_im = 0.0;
    let mut combination = 0usize;
    while combination < combination_count {
        let mut source_index = output_index;
        let mut coefficient_re = 1.0;
        let mut coefficient_im = 0.0;
        if target_count > 0 {
            let output_bit = (output_index >> target0) & 1usize;
            let flip_bit = combination & 1usize;
            let source_bit = output_bit ^ flip_bit;
            if flip_bit == 1 {
                source_index ^= 1usize << target0;
            }
            let mut next_re = m00_re0;
            let mut next_im = m00_im0;
            if output_bit == 0 && source_bit == 1 {
                next_re = m01_re0;
                next_im = m01_im0;
            }
            if output_bit == 1 && source_bit == 0 {
                next_re = m10_re0;
                next_im = m10_im0;
            }
            if output_bit == 1 && source_bit == 1 {
                next_re = m11_re0;
                next_im = m11_im0;
            }
            let product_re = coefficient_re * next_re - coefficient_im * next_im;
            let product_im = coefficient_re * next_im + coefficient_im * next_re;
            coefficient_re = product_re;
            coefficient_im = product_im;
        }
        if target_count > 1 {
            let output_bit = (output_index >> target1) & 1usize;
            let flip_bit = (combination >> 1) & 1usize;
            let source_bit = output_bit ^ flip_bit;
            if flip_bit == 1 {
                source_index ^= 1usize << target1;
            }
            let mut next_re = m00_re1;
            let mut next_im = m00_im1;
            if output_bit == 0 && source_bit == 1 {
                next_re = m01_re1;
                next_im = m01_im1;
            }
            if output_bit == 1 && source_bit == 0 {
                next_re = m10_re1;
                next_im = m10_im1;
            }
            if output_bit == 1 && source_bit == 1 {
                next_re = m11_re1;
                next_im = m11_im1;
            }
            let product_re = coefficient_re * next_re - coefficient_im * next_im;
            let product_im = coefficient_re * next_im + coefficient_im * next_re;
            coefficient_re = product_re;
            coefficient_im = product_im;
        }
        if target_count > 2 {
            let output_bit = (output_index >> target2) & 1usize;
            let flip_bit = (combination >> 2) & 1usize;
            let source_bit = output_bit ^ flip_bit;
            if flip_bit == 1 {
                source_index ^= 1usize << target2;
            }
            let mut next_re = m00_re2;
            let mut next_im = m00_im2;
            if output_bit == 0 && source_bit == 1 {
                next_re = m01_re2;
                next_im = m01_im2;
            }
            if output_bit == 1 && source_bit == 0 {
                next_re = m10_re2;
                next_im = m10_im2;
            }
            if output_bit == 1 && source_bit == 1 {
                next_re = m11_re2;
                next_im = m11_im2;
            }
            let product_re = coefficient_re * next_re - coefficient_im * next_im;
            let product_im = coefficient_re * next_im + coefficient_im * next_re;
            coefficient_re = product_re;
            coefficient_im = product_im;
        }
        if target_count > 3 {
            let output_bit = (output_index >> target3) & 1usize;
            let flip_bit = (combination >> 3) & 1usize;
            let source_bit = output_bit ^ flip_bit;
            if flip_bit == 1 {
                source_index ^= 1usize << target3;
            }
            let mut next_re = m00_re3;
            let mut next_im = m00_im3;
            if output_bit == 0 && source_bit == 1 {
                next_re = m01_re3;
                next_im = m01_im3;
            }
            if output_bit == 1 && source_bit == 0 {
                next_re = m10_re3;
                next_im = m10_im3;
            }
            if output_bit == 1 && source_bit == 1 {
                next_re = m11_re3;
                next_im = m11_im3;
            }
            let product_re = coefficient_re * next_re - coefficient_im * next_im;
            let product_im = coefficient_re * next_im + coefficient_im * next_re;
            coefficient_re = product_re;
            coefficient_im = product_im;
        }
        let source_re = input_re[source_index];
        let source_im = input_im[source_index];
        sum_re += coefficient_re * source_re - coefficient_im * source_im;
        sum_im += coefficient_re * source_im + coefficient_im * source_re;
        combination += 1;
    }

    output_re[output_index] = sum_re;
    output_im[output_index] = sum_im;
}
