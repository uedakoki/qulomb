// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply one dense `4x4` complex matrix in place.
#[allow(clippy::too_many_arguments)]
pub fn apply_two_qubit_kernel(
    re: &mut [f32],
    im: &mut [f32],
    target0_low: u32,
    target0_high: u32,
    target1_low: u32,
    target1_high: u32,
    len: usize,
    m00_re: f32,
    m00_im: f32,
    m01_re: f32,
    m01_im: f32,
    m02_re: f32,
    m02_im: f32,
    m03_re: f32,
    m03_im: f32,
    m10_re: f32,
    m10_im: f32,
    m11_re: f32,
    m11_im: f32,
    m12_re: f32,
    m12_im: f32,
    m13_re: f32,
    m13_im: f32,
    m20_re: f32,
    m20_im: f32,
    m21_re: f32,
    m21_im: f32,
    m22_re: f32,
    m22_im: f32,
    m23_re: f32,
    m23_im: f32,
    m30_re: f32,
    m30_im: f32,
    m31_re: f32,
    m31_im: f32,
    m32_re: f32,
    m32_im: f32,
    m33_re: f32,
    m33_im: f32,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let base = ABSOLUTE_POS;
    let target0 = restore_logical_index(target0_low, target0_high);
    let target1 = restore_logical_index(target1_low, target1_high);
    let mask0 = 1 << target0;
    let mask1 = 1 << target1;
    if (base & mask0) != 0 || (base & mask1) != 0 {
        terminate!();
    }

    let i0 = base;
    let i1 = base | mask0;
    let i2 = base | mask1;
    let i3 = base | mask0 | mask1;

    let a0_re = re[i0];
    let a0_im = im[i0];
    let a1_re = re[i1];
    let a1_im = im[i1];
    let a2_re = re[i2];
    let a2_im = im[i2];
    let a3_re = re[i3];
    let a3_im = im[i3];

    re[i0] = m00_re * a0_re - m00_im * a0_im + m01_re * a1_re - m01_im * a1_im + m02_re * a2_re
        - m02_im * a2_im
        + m03_re * a3_re
        - m03_im * a3_im;
    im[i0] = m00_re * a0_im
        + m00_im * a0_re
        + m01_re * a1_im
        + m01_im * a1_re
        + m02_re * a2_im
        + m02_im * a2_re
        + m03_re * a3_im
        + m03_im * a3_re;

    re[i1] = m10_re * a0_re - m10_im * a0_im + m11_re * a1_re - m11_im * a1_im + m12_re * a2_re
        - m12_im * a2_im
        + m13_re * a3_re
        - m13_im * a3_im;
    im[i1] = m10_re * a0_im
        + m10_im * a0_re
        + m11_re * a1_im
        + m11_im * a1_re
        + m12_re * a2_im
        + m12_im * a2_re
        + m13_re * a3_im
        + m13_im * a3_re;

    re[i2] = m20_re * a0_re - m20_im * a0_im + m21_re * a1_re - m21_im * a1_im + m22_re * a2_re
        - m22_im * a2_im
        + m23_re * a3_re
        - m23_im * a3_im;
    im[i2] = m20_re * a0_im
        + m20_im * a0_re
        + m21_re * a1_im
        + m21_im * a1_re
        + m22_re * a2_im
        + m22_im * a2_re
        + m23_re * a3_im
        + m23_im * a3_re;

    re[i3] = m30_re * a0_re - m30_im * a0_im + m31_re * a1_re - m31_im * a1_im + m32_re * a2_re
        - m32_im * a2_im
        + m33_re * a3_re
        - m33_im * a3_im;
    im[i3] = m30_re * a0_im
        + m30_im * a0_re
        + m31_re * a1_im
        + m31_im * a1_re
        + m32_re * a2_im
        + m32_im * a2_re
        + m33_re * a3_im
        + m33_im * a3_re;
}
