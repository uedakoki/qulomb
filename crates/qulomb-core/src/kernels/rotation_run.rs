#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply ordered Pauli rotations on one disjoint complex pair per owner.
pub fn apply_rotation_run_kernel(
    re: &mut [f32],
    im: &mut [f32],
    len: usize,
    flip: u32,
    anchor: u32,
    reference: u32,
    mask0: u32,
    mask1: u32,
    mask2: u32,
    small: u32,
    d0: f32,
    x0: f32,
    y0: f32,
    z0: f32,
    d1: f32,
    x1: f32,
    y1: f32,
    z1: f32,
    d2: f32,
    x2: f32,
    y2: f32,
    z2: f32,
    d3: f32,
    x3: f32,
    y3: f32,
    z3: f32,
    d4: f32,
    x4: f32,
    y4: f32,
    z4: f32,
    d5: f32,
    x5: f32,
    y5: f32,
    z5: f32,
    d6: f32,
    x6: f32,
    y6: f32,
    z6: f32,
    d7: f32,
    x7: f32,
    y7: f32,
    z7: f32,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }
    let i = ABSOLUTE_POS;
    if (i as u32 & anchor) != 0 {
        terminate!();
    }
    let bits = i as u32;
    let slot = ((bits & mask0).count_ones() & 1)
        | (((bits & mask1).count_ones() & 1) << 1)
        | (((bits & mask2).count_ones() & 1) << 2);
    let mut d = d0;
    let mut x = x0;
    let mut y = y0;
    let mut z = z0;
    if slot == 1 {
        d = d1;
        x = x1;
        y = y1;
        z = z1;
    }
    if slot == 2 {
        d = d2;
        x = x2;
        y = y2;
        z = z2;
    }
    if slot == 3 {
        d = d3;
        x = x3;
        y = y3;
        z = z3;
    }
    if slot == 4 {
        d = d4;
        x = x4;
        y = y4;
        z = z4;
    }
    if slot == 5 {
        d = d5;
        x = x5;
        y = y5;
        z = z5;
    }
    if slot == 6 {
        d = d6;
        x = x6;
        y = y6;
        z = z6;
    }
    if slot == 7 {
        d = d7;
        x = x7;
        y = y7;
        z = z7;
    }
    if ((bits & reference).count_ones() & 1) != 0 {
        x = -x;
        y = -y;
    }
    let base = ((small >> slot) & 1) as f32;
    let j = i ^ flip as usize;
    let ar = re[i];
    let ai = im[i];
    let br = re[j];
    let bi = im[j];
    re[i] = base * ar + (d * ar - z * ai - y * br + x * bi);
    im[i] = base * ai + (d * ai + z * ar - y * bi - x * br);
    re[j] = base * br + (d * br + z * bi + y * ar + x * ai);
    im[j] = base * bi + (d * bi - z * br + y * ai - x * ar);
}
