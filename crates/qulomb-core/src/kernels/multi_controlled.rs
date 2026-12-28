// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub fn apply_multi_controlled_kernel<F: Float + LaunchArg>(
    re: &mut [F],
    im: &mut [F],
    controls_low: u32,
    controls_high: u32,
    target_low: u32,
    target_high: u32,
    len: usize,
    m00_re: F,
    m00_im: F,
    m01_re: F,
    m01_im: F,
    m10_re: F,
    m10_im: F,
    m11_re: F,
    m11_im: F,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }
    let index = ABSOLUTE_POS;
    let controls = restore_logical_index(controls_low, controls_high);
    let target = restore_logical_index(target_low, target_high);
    if (index & controls) != controls || ((index >> target) & 1) != 0 {
        terminate!();
    }
    let flipped = index | (1 << target);
    let a0_re = re[index];
    let a0_im = im[index];
    let a1_re = re[flipped];
    let a1_im = im[flipped];
    re[index] = m00_re * a0_re - m00_im * a0_im + m01_re * a1_re - m01_im * a1_im;
    im[index] = m00_re * a0_im + m00_im * a0_re + m01_re * a1_im + m01_im * a1_re;
    re[flipped] = m10_re * a0_re - m10_im * a0_im + m11_re * a1_re - m11_im * a1_im;
    im[flipped] = m10_re * a0_im + m10_im * a0_re + m11_re * a1_im + m11_im * a1_re;
}
