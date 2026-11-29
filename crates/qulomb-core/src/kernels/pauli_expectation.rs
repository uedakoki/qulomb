// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube]
fn restore_logical_index(low: u32, high: u32) -> usize {
    ((low as u64) | ((high as u64) << 32)) as usize
}

#[cube]
fn parity_sign_lanes(
    index_low: u32,
    index_high: u32,
    parity_mask_low: u32,
    parity_mask_high: u32,
) -> f32 {
    // Fold the high logical lane into the low lane before the 32-bit parity
    // reduction. Keeping the lanes explicit avoids depending on the dynamic
    // address ABI for the logical u64 value.
    let mut bits = (index_low & parity_mask_low) ^ (index_high & parity_mask_high);
    bits = bits ^ (bits >> 16);
    bits = bits ^ (bits >> 8);
    bits = bits ^ (bits >> 4);
    bits = bits ^ (bits >> 2);
    bits = bits ^ (bits >> 1);
    select((bits & 1) == 0, 1.0, -1.0)
}

#[cube]
fn parity_sign(index: usize, parity_mask_low: u32, parity_mask_high: u32) -> f32 {
    let index_u64 = index as u64;
    parity_sign_lanes(
        index_u64 as u32,
        (index_u64 >> 32) as u32,
        parity_mask_low,
        parity_mask_high,
    )
}

#[cfg(all(test, feature = "metal"))]
#[cube(launch_unchecked, address_type = "dynamic")]
fn parity_sign_diagnostic_kernel(
    output: &mut [f32],
    index_low: u32,
    index_high: u32,
    parity_mask_low: u32,
    parity_mask_high: u32,
) {
    output[0] = parity_sign_lanes(index_low, index_high, parity_mask_low, parity_mask_high);
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use cubecl::prelude::*;

    fn parity_sign_on_metal(index: u64, parity_mask: u64) -> f32 {
        let client = cubecl::Device::Metal(Default::default()).client();
        let output = client.create_from_slice(f32::as_bytes(&[0.0]));

        // SAFETY: The one-element output allocation is written by exactly one work item.
        unsafe {
            super::parity_sign_diagnostic_kernel::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                AddressType::U32,
                BufferArg::from_raw_parts(output.clone(), 1),
                index as u32,
                (index >> 32) as u32,
                parity_mask as u32,
                (parity_mask >> 32) as u32,
            );
        }

        f32::from_bytes(&client.read_one_unchecked(output))[0]
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal runtime"]
    fn parity_sign_kernel_includes_low_high_and_top_lanes() {
        for bit in [31, 32, 63] {
            assert_eq!(parity_sign_on_metal(1u64 << bit, 1u64 << bit), -1.0);
            assert_eq!(parity_sign_on_metal(0, 1u64 << bit), 1.0);
        }
        assert_eq!(
            parity_sign_on_metal((1u64 << 31) | (1u64 << 32), u64::MAX),
            1.0
        );
    }
}

#[cube]
fn signed_probability(
    re: f32,
    im: f32,
    index: usize,
    parity_mask_low: u32,
    parity_mask_high: u32,
) -> f32 {
    parity_sign(index, parity_mask_low, parity_mask_high) * (re * re + im * im)
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute signed probability contributions for a Z-only Pauli term.
pub fn z_expectation_contributions_kernel(
    re: &[f32],
    im: &[f32],
    contributions: &mut [f32],
    parity_mask_low: u32,
    parity_mask_high: u32,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    contributions[index] = signed_probability(
        re[index],
        im[index],
        index,
        parity_mask_low,
        parity_mask_high,
    );
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute real expectation contributions for a General Pauli term.
pub fn general_pauli_expectation_contributions_kernel(
    re: &[f32],
    im: &[f32],
    contributions: &mut [f32],
    flip_mask_low: u32,
    flip_mask_high: u32,
    parity_mask_low: u32,
    parity_mask_high: u32,
    y_count_mod_four: usize,
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let source = ABSOLUTE_POS;
    let flip_mask = restore_logical_index(flip_mask_low, flip_mask_high);
    let target = source ^ flip_mask;
    let sign = parity_sign(source, parity_mask_low, parity_mask_high);
    let mut phase_re = 0.0;
    let mut phase_im = 0.0;
    if y_count_mod_four == 0 {
        phase_re = sign;
    } else if y_count_mod_four == 1 {
        phase_im = sign;
    } else if y_count_mod_four == 2 {
        phase_re = -sign;
    } else {
        phase_im = -sign;
    }

    let transformed_re = phase_re * re[source] - phase_im * im[source];
    let transformed_im = phase_re * im[source] + phase_im * re[source];
    contributions[source] = re[target] * transformed_re + im[target] * transformed_im;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Add `stride`-separated pairs in place for iterative scalar reduction.
pub fn pairwise_sum_kernel(contributions: &mut [f32], stride: usize, len: usize) {
    if ABSOLUTE_POS >= stride {
        terminate!();
    }

    let right = ABSOLUTE_POS + stride;
    if right < len {
        let sum = contributions[ABSOLUTE_POS] + contributions[right];
        contributions[ABSOLUTE_POS] = sum;
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Reduce fixed-size input blocks into one partial sum per cube.
pub fn block_sum_kernel(
    input: &[f32],
    output: &mut [f32],
    len: usize,
    #[comptime] block_size: usize,
) {
    let local_index = UNIT_POS as usize;
    let mut shared = Shared::<[f32]>::new_slice(block_size);
    let mut value = 0.0;
    if ABSOLUTE_POS < len {
        value = input[ABSOLUTE_POS];
    }
    shared[local_index] = value;
    sync_cube();

    let stride = RuntimeCell::<usize>::new(block_size / 2);
    while stride.read() > 0 {
        let current_stride = stride.read();
        if local_index < current_stride {
            let sum = shared[local_index] + shared[local_index + current_stride];
            shared[local_index] = sum;
        }
        sync_cube();
        stride.store(current_stride / 2);
    }

    if local_index == 0 {
        output[CUBE_POS] = shared[0];
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute signed probabilities and reduce the first fixed-size blocks.
pub fn fused_z_expectation_block_sum_kernel(
    re: &[f32],
    im: &[f32],
    output: &mut [f32],
    parity_mask_low: u32,
    parity_mask_high: u32,
    len: usize,
    #[comptime] block_size: usize,
) {
    let local_index = UNIT_POS as usize;
    let mut shared = Shared::<[f32]>::new_slice(block_size);
    let mut contribution = 0.0;
    if ABSOLUTE_POS < len {
        contribution = signed_probability(
            re[ABSOLUTE_POS],
            im[ABSOLUTE_POS],
            ABSOLUTE_POS,
            parity_mask_low,
            parity_mask_high,
        );
    }
    shared[local_index] = contribution;
    sync_cube();

    let stride = RuntimeCell::<usize>::new(block_size / 2);
    while stride.read() > 0 {
        let current_stride = stride.read();
        if local_index < current_stride {
            let sum = shared[local_index] + shared[local_index + current_stride];
            shared[local_index] = sum;
        }
        sync_cube();
        stride.store(current_stride / 2);
    }

    if local_index == 0 {
        output[CUBE_POS] = shared[0];
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Copy the reduced expectation scalar into a readback buffer slot.
pub fn copy_expectation_scalar_kernel(
    contributions: &[f32],
    expectations: &mut [f32],
    output_index: usize,
) {
    if ABSOLUTE_POS >= 1 {
        terminate!();
    }

    expectations[output_index] = contributions[0];
}
