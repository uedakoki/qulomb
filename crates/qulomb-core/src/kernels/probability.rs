// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute computational-basis probabilities from complex amplitudes.
pub fn probabilities_kernel(re: &[f32], im: &[f32], probabilities: &mut [f32], len: usize) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let real = re[ABSOLUTE_POS];
    let imag = im[ABSOLUTE_POS];
    probabilities[ABSOLUTE_POS] = real * real + imag * imag;
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute a selected-qubit marginal probability vector from complex amplitudes.
pub fn marginal_probabilities_kernel(
    re: &[f32],
    im: &[f32],
    probabilities: &mut [f32],
    subset: &[u32],
    state_len: usize,
    subset_len: usize,
    output_len: usize,
) {
    let outcome = ABSOLUTE_POS;
    if outcome >= output_len {
        terminate!();
    }
    if subset_len == 0usize {
        probabilities[outcome] = 1.0;
        terminate!();
    }

    let mut basis = 0usize;
    let mut sum = 0.0;
    while basis < state_len {
        let mut projected = 0usize;
        let mut position = 0usize;
        while position < subset_len {
            let qubit = subset[position] as usize;
            let bit = (basis >> qubit) & 1usize;
            projected |= bit << position;
            position += 1usize;
        }
        if projected == outcome {
            let real = re[basis];
            let imag = im[basis];
            sum += real * real + imag * imag;
        }
        basis += 1usize;
    }
    probabilities[outcome] = sum;
}
