// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use super::measurement::amplitude_weight;
use cubecl::prelude::Cast;
use cubecl::prelude::*;

#[cube(launch_unchecked, address_type = "dynamic")]
/// Compute computational-basis probabilities from complex amplitudes.
pub fn probabilities_kernel<T: Float, A: Float>(
    re: &[T],
    im: &[T],
    probabilities: &mut [A],
    len: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let real = A::cast_from(re[ABSOLUTE_POS]);
    let imag = A::cast_from(im[ABSOLUTE_POS]);
    probabilities[ABSOLUTE_POS] = amplitude_weight::<A>(real, imag);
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

    probabilities[outcome] =
        gpu_marginal_probability::<f32>(re, im, subset, state_len, subset_len, outcome);
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Enumerate only the ascending basis indices projecting to each ordered outcome.
pub(crate) fn cpu_marginal_probabilities_kernel<T: Float>(
    re: &[T],
    im: &[T],
    subset: &[u32],
    values: &mut [f64],
    len: usize,
    outcomes: usize,
    subset_len: usize,
) {
    let mut outcome = ABSOLUTE_POS;
    while outcome < outcomes {
        values[outcome] = marginal_probability::<T, f64>(re, im, subset, len, subset_len, outcome);
        outcome += CUBE_COUNT_X as usize;
    }
}

#[cube]
fn marginal_probability<T: Float, A: Float>(
    re: &[T],
    im: &[T],
    subset: &[u32],
    len: usize,
    subset_len: usize,
    outcome: usize,
) -> A {
    let mut fixed = 0usize;
    let mut selected = 0usize;
    let mut position = 0usize;
    while position < subset_len {
        let qubit = subset[position] as usize;
        selected |= 1usize << qubit;
        fixed |= ((outcome >> position) & 1usize) << qubit;
        position += 1usize;
    }
    let mut sum = A::new(0.0f32);
    let mut basis = fixed;
    while basis < len {
        let real = A::cast_from(re[basis]);
        let imag = A::cast_from(im[basis]);
        sum += amplitude_weight::<A>(real, imag);
        // Carry through the selected positions, then restore their fixed bits.
        let next = (basis | selected) + 1usize;
        basis = (next ^ (next & selected)) | fixed;
    }
    sum
}

#[cube]
fn gpu_marginal_probability<A: Float>(
    re: &[A],
    im: &[A],
    subset: &[u32],
    len: usize,
    subset_len: usize,
    outcome: usize,
) -> A {
    let mut fixed = 0usize;
    let mut selected_mask = 0usize;
    let mut position = 0usize;
    while position < subset_len {
        let qubit = subset[position] as usize;
        selected_mask |= 1usize << qubit;
        fixed |= ((outcome >> position) & 1usize) << qubit;
        position += 1usize;
    }
    // Each bin contains a power of two weights. Level k holds a complete
    // block of 2^k weights when bit k of the processed count is set.
    let mut blocks = Array::<A>::new(64usize);
    let mut count = 0usize;
    let mut sum = A::new(0.0f32);
    let mut basis = fixed;
    while basis < len {
        sum = amplitude_weight::<A>(re[basis], im[basis]);
        let mut level = 0usize;
        let mut occupied = count;
        while occupied & 1usize != 0usize {
            sum += blocks[level];
            level += 1usize;
            occupied >>= 1usize;
        }
        blocks[level] = sum;
        count += 1usize;
        // Carry through the selected positions, then restore their fixed bits.
        let next = (basis | selected_mask) + 1usize;
        basis = (next ^ (next & selected_mask)) | fixed;
    }
    sum
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
#[cube(launch_unchecked, address_type = "dynamic")]
pub(crate) fn gpu_marginal_kernel<F: Float>(
    re: &[F],
    im: &[F],
    subset: &[u32],
    values: &mut [F],
    len: usize,
    outcomes: usize,
    subset_len: usize,
) {
    let outcome = ABSOLUTE_POS;
    if outcome < outcomes {
        if subset_len == 0usize {
            values[outcome] = F::new(1.0f32);
        } else {
            values[outcome] =
                gpu_marginal_probability::<F>(re, im, subset, len, subset_len, outcome);
        }
    }
}
