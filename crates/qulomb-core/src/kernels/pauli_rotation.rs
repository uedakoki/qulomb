#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply `exp(-i angle P/2)` for an arbitrary tensor-product Pauli operator.
pub fn apply_pauli_rotation_kernel<F: Float + LaunchArg>(
    re: &mut [F],
    im: &mut [F],
    len: usize,
    _arity: usize,
    flip_mask_low: u32,
    flip_mask_high: u32,
    y_mask_low: u32,
    y_mask_high: u32,
    z_mask_low: u32,
    z_mask_high: u32,
    y_count_mod_four: u32,
    cosine: F,
    sine: F,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }
    let index = ABSOLUTE_POS;
    let flip_mask = (flip_mask_low as u64 | ((flip_mask_high as u64) << 32)) as usize;
    if flip_mask != 0 {
        // One thread owns each disjoint pair.  Selecting the least-significant
        // flipped bit as the anchor covers pairs whose other target bits are
        // already set (e.g. indices `1` and `4` for flip mask `0b101`).
        let mut anchor = 1usize;
        while (flip_mask & anchor) == 0 {
            anchor <<= 1;
        }
        if (index & anchor) != 0 {
            terminate!();
        }
    }
    let partner = index ^ flip_mask;
    let mut phase0_re = F::new(1.0f32);
    let mut phase0_im = F::new(0.0f32);
    let mut phase1_re = F::new(1.0f32);
    let mut phase1_im = F::new(0.0f32);
    if y_count_mod_four == 1 {
        phase0_re = F::new(0.0f32);
        phase0_im = F::new(1.0f32);
        phase1_re = F::new(0.0f32);
        phase1_im = F::new(1.0f32);
    }
    if y_count_mod_four == 2 {
        phase0_re = -F::new(1.0f32);
        phase0_im = F::new(0.0f32);
        phase1_re = -F::new(1.0f32);
        phase1_im = F::new(0.0f32);
    }
    if y_count_mod_four == 3 {
        phase0_re = F::new(0.0f32);
        phase0_im = -F::new(1.0f32);
        phase1_re = F::new(0.0f32);
        phase1_im = -F::new(1.0f32);
    }
    let index_low = index & 0xffff_ffffusize;
    let index_high = index >> 32;
    let mut y0 = index_low & y_mask_low as usize;
    y0 ^= y0 >> 16;
    y0 ^= y0 >> 8;
    y0 ^= y0 >> 4;
    y0 ^= y0 >> 2;
    y0 ^= y0 >> 1;
    let mut y0_high = index_high & y_mask_high as usize;
    y0_high ^= y0_high >> 16;
    y0_high ^= y0_high >> 8;
    y0_high ^= y0_high >> 4;
    y0_high ^= y0_high >> 2;
    y0_high ^= y0_high >> 1;
    let partner_low = partner & 0xffff_ffffusize;
    let partner_high = partner >> 32;
    let mut y1 = partner_low & y_mask_low as usize;
    y1 ^= y1 >> 16;
    y1 ^= y1 >> 8;
    y1 ^= y1 >> 4;
    y1 ^= y1 >> 2;
    y1 ^= y1 >> 1;
    let mut y1_high = partner_high & y_mask_high as usize;
    y1_high ^= y1_high >> 16;
    y1_high ^= y1_high >> 8;
    y1_high ^= y1_high >> 4;
    y1_high ^= y1_high >> 2;
    y1_high ^= y1_high >> 1;
    y0 ^= y0_high;
    y1 ^= y1_high;
    if (y0 & 1) != 0 {
        phase0_re = -phase0_re;
        phase0_im = -phase0_im;
    }
    if (y1 & 1) != 0 {
        phase1_re = -phase1_re;
        phase1_im = -phase1_im;
    }
    let mut z0 = index_low & z_mask_low as usize;
    z0 ^= z0 >> 16;
    z0 ^= z0 >> 8;
    z0 ^= z0 >> 4;
    z0 ^= z0 >> 2;
    z0 ^= z0 >> 1;
    let mut z0_high = index_high & z_mask_high as usize;
    z0_high ^= z0_high >> 16;
    z0_high ^= z0_high >> 8;
    z0_high ^= z0_high >> 4;
    z0_high ^= z0_high >> 2;
    z0_high ^= z0_high >> 1;
    z0 ^= z0_high;
    let mut z1 = partner_low & z_mask_low as usize;
    z1 ^= z1 >> 16;
    z1 ^= z1 >> 8;
    z1 ^= z1 >> 4;
    z1 ^= z1 >> 2;
    z1 ^= z1 >> 1;
    let mut z1_high = partner_high & z_mask_high as usize;
    z1_high ^= z1_high >> 16;
    z1_high ^= z1_high >> 8;
    z1_high ^= z1_high >> 4;
    z1_high ^= z1_high >> 2;
    z1_high ^= z1_high >> 1;
    z1 ^= z1_high;
    if (z0 & 1) != 0 {
        phase0_re = -phase0_re;
        phase0_im = -phase0_im;
    }
    if (z1 & 1) != 0 {
        phase1_re = -phase1_re;
        phase1_im = -phase1_im;
    }
    let a0_re = re[index];
    let a0_im = im[index];
    if flip_mask == 0 {
        let coeff_re = cosine + sine * phase0_im;
        let coeff_im = -sine * phase0_re;
        re[index] = coeff_re * a0_re - coeff_im * a0_im;
        im[index] = coeff_re * a0_im + coeff_im * a0_re;
        terminate!();
    }
    let a1_re = re[partner];
    let a1_im = im[partner];
    let coeff0_re = sine * phase1_im;
    let coeff0_im = -sine * phase1_re;
    let coeff1_re = sine * phase0_im;
    let coeff1_im = -sine * phase0_re;
    re[index] =
        cosine * a0_re - cosine * F::new(0.0f32) * a0_im + coeff0_re * a1_re - coeff0_im * a1_im;
    im[index] = cosine * a0_im + coeff0_re * a1_im + coeff0_im * a1_re;
    re[partner] = cosine * a1_re + coeff1_re * a0_re - coeff1_im * a0_im;
    im[partner] = cosine * a1_im + coeff1_re * a0_im + coeff1_im * a0_re;
}
