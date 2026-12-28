// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a controlled-NOT gate in place.
pub fn apply_cnot_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    control_low: u32,
    control_high: u32,
    target_low: u32,
    target_high: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    let control = restore_logical_index(control_low, control_high);
    let target = restore_logical_index(target_low, target_high);
    let control_is_one = ((index >> control) & 1) == 1;
    let target_is_zero = ((index >> target) & 1) == 0;

    if control_is_one && target_is_zero {
        let flipped = index | (1 << target);
        let r0 = re[index];
        let i0v = im[index];
        re[index] = re[flipped];
        im[index] = im[flipped];
        re[flipped] = r0;
        im[flipped] = i0v;
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a controlled-Z gate in place.
pub fn apply_cz_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    control_low: u32,
    control_high: u32,
    target_low: u32,
    target_high: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    let control = restore_logical_index(control_low, control_high);
    let target = restore_logical_index(target_low, target_high);
    if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 1 {
        re[index] = -re[index];
        im[index] = -im[index];
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a TOFFOLI gate in place.
pub fn apply_toffoli_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    control1_low: u32,
    control1_high: u32,
    control2_low: u32,
    control2_high: u32,
    target_low: u32,
    target_high: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    let control1 = restore_logical_index(control1_low, control1_high);
    let control2 = restore_logical_index(control2_low, control2_high);
    let target = restore_logical_index(target_low, target_high);
    let controls_are_one = ((index >> control1) & 1) == 1 && ((index >> control2) & 1) == 1;
    let target_is_zero = ((index >> target) & 1) == 0;

    if controls_are_one && target_is_zero {
        let flipped = index | (1 << target);
        let r0 = re[index];
        let i0v = im[index];
        re[index] = re[flipped];
        im[index] = im[flipped];
        re[flipped] = r0;
        im[flipped] = i0v;
    }
}
