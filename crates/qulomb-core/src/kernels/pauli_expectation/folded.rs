//! Fused levels of the same upper-half/lower-half tree as `pairwise_sum_kernel`.

use super::pauli_contribution;
use cubecl::prelude::*;

#[cube]
fn leaf<F: Float>(re: &[F], im: &[F], flip: usize, mask: u32, source: usize) -> F {
    pauli_contribution::<F, F>(re, im, source, flip, mask, 0u32, (mask >> 30u32) as usize)
}

#[cube]
fn sum_eight<F: Float>(a0: F, a1: F, a2: F, a3: F, a4: F, a5: F, a6: F, a7: F) -> F {
    ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7))
}

#[cube]
fn eight<F: Float>(
    re: &[F],
    im: &[F],
    flip: usize,
    mask: u32,
    i: usize,
    m: usize,
    #[comptime] single: bool,
) -> F {
    if comptime!(single) {
        leaf::<F>(re, im, flip, mask, i)
    } else {
        let a0 = leaf::<F>(re, im, flip, mask, i);
        let a4 = leaf::<F>(re, im, flip, mask, i + m * 4);
        let a2 = leaf::<F>(re, im, flip, mask, i + m * 2);
        let a6 = leaf::<F>(re, im, flip, mask, i + m * 6);
        let a1 = leaf::<F>(re, im, flip, mask, i + m);
        let a5 = leaf::<F>(re, im, flip, mask, i + m * 5);
        let a3 = leaf::<F>(re, im, flip, mask, i + m * 3);
        let a7 = leaf::<F>(re, im, flip, mask, i + m * 7);
        sum_eight::<F>(a0, a1, a2, a3, a4, a5, a6, a7)
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn first<F: Float>(
    re: &[F],
    im: &[F],
    data: &mut [F],
    flip: usize,
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    pitch: usize,
    #[comptime] width: usize,
    #[comptime] single: bool,
) {
    let i = ABSOLUTE_POS;
    if i >= pitch {
        terminate!();
    }
    data[i] = eight::<F>(re, im, flip, p0, i, pitch, single);
    if width >= 2 {
        data[pitch + i] = eight::<F>(re, im, flip, p1, i, pitch, single);
    }
    if width == 4 {
        data[2 * pitch + i] = eight::<F>(re, im, flip, p2, i, pitch, single);
        data[3 * pitch + i] = eight::<F>(re, im, flip, p3, i, pitch, single);
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn inner_product<F: Float>(
    kr: &[F],
    ki: &[F],
    br: &[F],
    bi: &[F],
    data: &mut [F],
    pitch: usize,
) {
    let i = ABSOLUTE_POS;
    if i >= pitch {
        terminate!();
    }
    let j = i + pitch;
    data[i] = (br[i] * kr[i] + bi[i] * ki[i]) + (br[j] * kr[j] + bi[j] * ki[j]);
    data[i + pitch] = (br[i] * ki[i] - bi[i] * kr[i]) + (br[j] * ki[j] - bi[j] * kr[j]);
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn next<F: Float>(data: &mut [F], m: usize, pitch: usize, count: usize) {
    let lane = ABSOLUTE_POS;
    if lane >= count {
        terminate!();
    }
    let i = (lane / m) * pitch + lane % m;
    let a0 = data[i];
    let a4 = data[i + m * 4];
    let a2 = data[i + m * 2];
    let a6 = data[i + m * 6];
    let a1 = data[i + m];
    let a5 = data[i + m * 5];
    let a3 = data[i + m * 3];
    let a7 = data[i + m * 7];
    data[i] = sum_eight::<F>(a0, a1, a2, a3, a4, a5, a6, a7);
}

#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn finish<F: Float>(
    data: &[F],
    output: &mut [F],
    pitch: usize,
    len: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
    #[comptime] block_size: usize,
) {
    let i = UNIT_POS as usize;
    let row = CUBE_POS;
    let mut shared = Shared::<[F]>::new_slice(block_size);
    if i < len {
        shared[i] = data[row * pitch + i];
    }
    sync_cube();
    let stride = RuntimeCell::<usize>::new(len / 2);
    while stride.read() > 0 {
        let step = stride.read();
        if i < step {
            let sum = shared[i] + shared[i + step];
            shared[i] = sum;
        }
        sync_cube();
        stride.store(step / 2);
    }
    if i == 0 {
        let slot = select(row == 0, s0, select(row == 1, s1, select(row == 2, s2, s3)));
        output[slot] = shared[0];
    }
}

// CubeCL 0.11 emits invalid SPIR-V for a workgroup array in finish.
// One invocation per row preserves the same tree in the existing scratch buffer.
#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn finish_serial<F: Float>(
    data: &mut [F],
    output: &mut [F],
    pitch: usize,
    len: usize,
    s0: usize,
    s1: usize,
    s2: usize,
    s3: usize,
) {
    let row = CUBE_POS;
    let base = row * pitch;
    let mut step = len / 2;
    while step > 0 {
        let mut i = 0usize;
        while i < step {
            let sum = data[base + i] + data[base + i + step];
            data[base + i] = sum;
            i += 1usize;
        }
        step /= 2usize;
    }
    let slot = select(row == 0, s0, select(row == 1, s1, select(row == 2, s2, s3)));
    output[slot] = data[base];
}
