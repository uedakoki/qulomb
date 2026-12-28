// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply a SWAP gate in place.
pub fn apply_swap_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    target1_low: u32,
    target1_high: u32,
    target2_low: u32,
    target2_high: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    let target1 = restore_logical_index(target1_low, target1_high);
    let target2 = restore_logical_index(target2_low, target2_high);
    let bit1 = (index >> target1) & 1;
    let bit2 = (index >> target2) & 1;
    if bit1 == 0 && bit2 == 1 {
        let swapped = index ^ ((1 << target1) | (1 << target2));
        let r0 = re[index];
        let i0v = im[index];
        re[index] = re[swapped];
        im[index] = im[swapped];
        re[swapped] = r0;
        im[swapped] = i0v;
    }
}
