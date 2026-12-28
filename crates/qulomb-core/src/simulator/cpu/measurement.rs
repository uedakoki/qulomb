//! CPU mid-circuit measurement primitives.
//!
//! This module owns probability accumulation, stochastic outcome selection,
//! state collapse, and classical-register writes used by the CPU shot sampler.
//! Gate application remains owned by the CPU kernel module.

use crate::{
    error::CoreError,
    gate::Gate,
    kernels::measurement::{
        cpu_initialize_shot_kernel, cpu_measurement_collapse_kernel, cpu_measurement_norm_kernel,
    },
    simulator::runtime::{gate_grid, host},
};
use cubecl::{
    prelude::{AddressType, BufferArg, Client, CubeCount, CubeDim, CubeElement, Float},
    server::Handle,
};

use super::super::reduction::CompensatedSum;
use super::sampling::next_random;
#[cfg(kani)]
use crate::kernels::measurement::{amplitude_weight, collapsed_component, projected_outcome};

pub(super) fn measurement_outcome_count(target_count: usize) -> Result<usize, CoreError> {
    let shift = u32::try_from(target_count).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "measurement outcome width",
    })?;
    1usize
        .checked_shl(shift)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "measurement outcome width",
        })
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(26)] // Compare the 25-byte operation name and exit the loop.
fn measurement_outcome_count_checks_width() {
    let width: usize = kani::any();
    let count = measurement_outcome_count(width);
    kani::cover!(width == 1usize << 32);
    if width < 64 {
        assert!(count.is_ok_and(|n| n as u128 == 1u128 << width));
    } else {
        assert!(matches!(
            count,
            Err(CoreError::ResourceSizeOverflow {
                operation: "measurement outcome width"
            })
        ));
    }
}

/// The two planes remain on the CPU runtime across gate and measurement launches.
pub(super) struct Shot<'a, F> {
    client: &'a Client,
    re: Handle,
    im: Handle,
    len: usize,
    scalar: std::marker::PhantomData<F>,
}

pub(super) struct Projection {
    targets: Handle,
    count: usize,
}

impl<'a, F: Float + CubeElement> Shot<'a, F> {
    pub(super) fn new(client: &'a Client, len: usize) -> Result<Self, CoreError> {
        let bytes = len
            .checked_mul(size_of::<F>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot state plane",
            })?;
        Ok(Self {
            client,
            re: host::empty(client, bytes)?,
            im: host::empty(client, bytes)?,
            len,
            scalar: std::marker::PhantomData,
        })
    }

    pub(super) fn initialize(&self) -> Result<(), CoreError> {
        let (grid, dim, address) = gate_grid(self.client, self.len, AddressType::U64)
            .map_err(CoreError::BackendExecutionFailed)?;
        // SAFETY: Each lane initializes its own element in both full-length planes.
        unsafe {
            cpu_initialize_shot_kernel::launch_unchecked::<F>(
                self.client,
                grid,
                dim,
                address,
                BufferArg::from_raw_parts(self.re.clone(), self.len),
                BufferArg::from_raw_parts(self.im.clone(), self.len),
                self.len,
            );
        }
        Ok(())
    }

    pub(super) fn apply(
        &mut self,
        gate: &Gate,
        launch: impl FnOnce(&Client, &mut Handle, &mut Handle, usize, &Gate) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        launch(self.client, &mut self.re, &mut self.im, self.len, gate)
    }

    pub(super) fn sample(
        &self,
        targets: &[usize],
        scratch: &mut [f64],
        rng: &mut u64,
    ) -> Result<(usize, Projection), CoreError> {
        let outcome_count = measurement_outcome_count(targets.len())?;
        let probabilities = scratch.get_mut(..outcome_count).ok_or_else(|| {
            CoreError::BackendExecutionFailed(
                "measurement probability scratch is smaller than planned".to_owned(),
            )
        })?;
        let descriptor = Projection {
            targets: super::reduction::marginal_into::<F>(
                self.client,
                &self.re,
                &self.im,
                self.len,
                targets,
                probabilities,
            )?,
            count: targets.len(),
        };
        let outcome = select_measurement_outcome(probabilities, rng)?;
        Ok((outcome, descriptor))
    }

    pub(super) fn collapse(&self, descriptor: Projection, outcome: usize) -> Result<(), CoreError> {
        let norm = host::empty(self.client, size_of::<f64>())?;
        let (grid, dim, address) = gate_grid(self.client, self.len, AddressType::U64)
            .map_err(CoreError::BackendExecutionFailed)?;
        // SAFETY: One lane traverses both checked planes in index order and
        // writes one f64. The descriptor comes from the same gate as the draw.
        unsafe {
            cpu_measurement_norm_kernel::launch_unchecked::<F>(
                self.client,
                CubeCount::new_single(),
                CubeDim::new_1d(1),
                address,
                BufferArg::from_raw_parts(self.re.clone(), self.len),
                BufferArg::from_raw_parts(self.im.clone(), self.len),
                BufferArg::from_raw_parts(descriptor.targets.clone(), descriptor.count),
                BufferArg::from_raw_parts(norm.clone(), 1),
                self.len,
                descriptor.count,
                outcome,
            );
        }
        let mut weight = [0.0f64];
        host::read_into(self.client, norm, &mut weight)?;
        let scale = collapse_scale_f64(weight[0])?;
        // SAFETY: The same descriptor and planes remain live, and each lane
        // updates one disjoint amplitude after checking the logical length.
        unsafe {
            cpu_measurement_collapse_kernel::launch_unchecked::<F>(
                self.client,
                grid,
                dim,
                address,
                BufferArg::from_raw_parts(self.re.clone(), self.len),
                BufferArg::from_raw_parts(self.im.clone(), self.len),
                BufferArg::from_raw_parts(descriptor.targets, descriptor.count),
                self.len,
                descriptor.count,
                outcome,
                scale,
            );
        }
        Ok(())
    }

    pub(super) fn finish(&self) -> Result<(), CoreError> {
        host::sync(self.client, &[&self.re, &self.im])
    }
}

pub(super) fn select_measurement_outcome(
    probabilities: &[f64],
    rng: &mut u64,
) -> Result<usize, CoreError> {
    let mut total = CompensatedSum::default();
    for probability in probabilities {
        if !probability.is_finite() || *probability < 0.0 {
            return Err(CoreError::BackendExecutionFailed(
                "measurement probabilities are invalid".to_owned(),
            ));
        }
        total.add(*probability);
    }
    let total = total.finish();
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "measurement probability mass is not positive and finite".to_owned(),
        ));
    }

    let mut threshold = next_random(rng) * total;
    scan_distribution(probabilities, &mut |&probability| {
        advance_distribution(&mut threshold, probability)
    })
    .ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "measurement distribution has no positive outcome".to_owned(),
        )
    })
}

// Some(true) stops at a crossing, Some(false) remembers a supported
// candidate for round-off fallback, and None skips a zero weight.
pub(in crate::simulator) fn scan_distribution<T>(
    probabilities: &[T],
    advance: &mut impl FnMut(&T) -> Option<bool>,
) -> Option<usize> {
    let mut outcome = 0;
    let mut last = None;
    while outcome < probabilities.len() {
        match advance(&probabilities[outcome]) {
            Some(true) => return Some(outcome),
            Some(false) => last = Some(outcome),
            None => {}
        }
        outcome += 1;
    }
    last
}

pub(in crate::simulator) fn advance_distribution(
    threshold: &mut f64,
    probability: f64,
) -> Option<bool> {
    let positive = probability > 0.0;
    if positive && *threshold < probability {
        return Some(true);
    }
    *threshold -= probability;
    if positive {
        Some(false)
    } else {
        None
    }
}

fn collapse_scale_f64(norm: f64) -> Result<f64, CoreError> {
    if !norm.is_finite() || norm <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "sampled measurement outcome has zero or invalid norm".to_owned(),
        ));
    }
    // 1 / 2^-1024 overflows. Preserve the original rounding above that boundary.
    Ok(if norm <= f64::MIN_POSITIVE * 0.25 {
        norm.sqrt().recip()
    } else {
        (1.0 / norm).sqrt()
    })
}

#[cfg(kani)]
#[kani::proof]
fn collapse_scale_accepts_exactly_positive_finite_weights() {
    let p = f64::from_bits(kani::any());
    let valid = p > 0.0 && p.is_finite();
    match collapse_scale_f64(p) {
        Ok(value) => {
            assert!(valid && value > 0.0 && value.is_finite());
            kani::cover!(p.to_bits() == 1);
            kani::cover!(p == f64::MAX);
        }
        Err(error) => {
            assert!(!valid && matches!(error, CoreError::BackendExecutionFailed(_)));
            kani::cover!(p == 0.0);
            kani::cover!(p.is_nan());
        }
    }
}

pub(super) fn write_measurement_outcome(
    classical: &mut [u64],
    cbits: &[usize],
    outcome: usize,
) -> Result<(), CoreError> {
    let mut bit = 0;
    while bit < cbits.len() {
        let cbit = cbits[bit];
        let Some(limb) = classical.get_mut(cbit / 64) else {
            return Err(CoreError::BackendExecutionFailed(
                "measurement classical bit is outside planned storage".to_owned(),
            ));
        };
        let mask = 1u64 << (cbit % 64);
        if ((outcome >> bit) & 1) == 0 {
            *limb &= !mask;
        } else {
            *limb |= mask;
        }
        bit += 1;
    }
    Ok(())
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn measurement_packs_two_targets_in_order() {
    let index: usize = kani::any();
    let [a, b]: [usize; 2] = kani::any();
    let width = usize::BITS as usize;
    kani::assume(a < width && b < width && a != b);

    let outcome = projected_outcome(index, &[a as u32, b as u32], 2);
    let first = usize::from(index & (1usize << a) != 0);
    let second = usize::from(index & (1usize << b) != 0);
    assert!(outcome == first + 2 * second);
    kani::cover!(a == width - 1 && b == 0 && outcome == 1);
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(66)]
fn projection_preserves_arbitrary_machine_word_bit() {
    let source: usize = kani::any();
    // Map arbitrary bytes onto all possible in-range indices for 64-bit targets.
    let raw: [u8; 63] = kani::any();
    let targets = raw.map(|target| u32::from(target & 63));
    let width: usize = kani::any();
    kani::assume(width <= targets.len());
    let position: usize = kani::any();
    let outcome = projected_outcome(source, &targets[..width], width);
    assert!(outcome < (1usize << width));
    if position < width {
        let expected = source & (1usize << targets[position]) != 0;
        assert!((outcome & (1usize << position) != 0) == expected);
    }
    kani::cover!(width == 63 && position == 62 && targets[position] == 63);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn measurement_overwrites_two_bits_in_order() {
    let old: u128 = kani::any();
    let outcome: usize = kani::any();
    let [a, b]: [usize; 2] = kani::any();
    kani::assume(outcome < 4 && a < 128 && b < 128 && a != b);
    kani::cover!(a == 63 && b == 64 && old == u128::MAX && outcome == 0);
    kani::cover!(a == 64 && b == 63 && old == 0 && outcome == 1);
    kani::cover!(a == 127 && b == 65 && old == 0 && outcome == 2);

    let bits = outcome as u128;
    let expected = (old & !((1u128 << a) | (1u128 << b))) | ((bits & 1) << a) | ((bits >> 1) << b);
    let mut classical = [old as u64, (old >> 64) as u64];
    assert!(write_measurement_outcome(&mut classical, &[a, b], outcome).is_ok());
    let actual = u128::from(classical[0]) | (u128::from(classical[1]) << 64);
    assert!(actual == expected);
}

#[cfg(test)]
mod tests {
    use super::{next_random, select_measurement_outcome, CoreError};

    #[test]
    fn rejects_invalid_weights_and_non_finite_or_zero_total_mass() {
        for weights in [[-1.0, 2.0], [f64::NAN, 1.0], [f64::INFINITY, 1.0]] {
            assert_eq!(
                select_measurement_outcome(&weights, &mut 0),
                Err(CoreError::BackendExecutionFailed(
                    "measurement probabilities are invalid".to_owned()
                ))
            );
        }
        for weights in [[0.0, 0.0], [f64::MAX, f64::MAX]] {
            assert_eq!(
                select_measurement_outcome(&weights, &mut 0),
                Err(CoreError::BackendExecutionFailed(
                    "measurement probability mass is not positive and finite".to_owned()
                ))
            );
        }
    }

    #[test]
    fn uses_relative_weight_and_skips_zero_weight_outcomes() {
        // The first draws for states 0 and 1 are 0 and about 0.345, respectively.
        let weights = [0.0, 2.0, 0.0, 4.0, 0.0, 6.0, 0.0];
        assert_eq!(select_measurement_outcome(&weights, &mut 0), Ok(1));
        assert_eq!(select_measurement_outcome(&weights, &mut 1), Ok(3));
    }

    #[test]
    fn measurement_skips_zero_at_half_open_boundary() {
        let weights = [0.5, 0.0, 0.25, 0.25];
        assert_eq!(weights.iter().sum::<f64>(), 1.0);

        // M-004: these states produce consecutive draws on the 53-bit RNG grid.
        let step = 1.0 / ((1u64 << 53) as f64);
        for (mut seed, draw, outcome) in [
            (0xc083_c66b_0eba_d800, weights[0] - step, 0),
            (0x8000_0000_0000_0000, weights[0], 2),
            (0x3f7c_3994_f145_2800, weights[0] + step, 2),
        ] {
            let mut probe = seed;
            assert_eq!(next_random(&mut probe), draw);
            assert_eq!(select_measurement_outcome(&weights, &mut seed), Ok(outcome));
        }
    }

    fn run_collapse<F: super::Float + super::CubeElement>(
        re: &mut [F],
        im: &mut [F],
        targets: &[usize],
        outcome: usize,
    ) -> Result<(), CoreError> {
        super::host::with_client(|client| {
            let state = super::Shot::<F> {
                client,
                re: super::host::upload(client, re)?,
                im: super::host::upload(client, im)?,
                len: re.len(),
                scalar: std::marker::PhantomData,
            };
            let indices: Vec<_> = targets.iter().map(|&target| target as u32).collect();
            let descriptor = super::Projection {
                targets: super::host::upload(client, &indices)?,
                count: indices.len(),
            };
            state.collapse(descriptor, outcome)?;
            super::host::read_into(client, state.re, re)?;
            super::host::read_into(client, state.im, im)
        })
    }

    fn check_collapse<const N: usize>(
        mut re: [f64; N],
        mut im: [f64; N],
        targets: &[usize],
        outcome: usize,
        expected_re: [f64; N],
        expected_im: [f64; N],
    ) -> Result<(), CoreError> {
        let mut re32 = re.map(|x| x as f32);
        let mut im32 = im.map(|x| x as f32);
        run_collapse(&mut re32, &mut im32, targets, outcome)?;
        run_collapse(&mut re, &mut im, targets, outcome)?;
        assert_eq!(re32, expected_re.map(|x| x as f32));
        assert_eq!(im32, expected_im.map(|x| x as f32));
        assert_eq!(re, expected_re);
        assert_eq!(im, expected_im);
        Ok(())
    }

    #[test]
    fn collapse_f64_handles_the_smallest_positive_weight() -> Result<(), CoreError> {
        let mut re = [2.0_f64.powi(-537), 1.0];
        let mut im = [0.0; 2];
        run_collapse(&mut re, &mut im, &[0], 0)?;
        assert_eq!(re, [1.0, 0.0]);
        assert_eq!(im, [0.0; 2]);
        Ok(())
    }

    #[test]
    fn collapse_preserves_relative_phase() -> Result<(), CoreError> {
        // M-005: projecting q0 retains two terms, each of magnitude 1/√2.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let re = [0.5, 0.5, 0.5, 0.0];
        let im = [0.0, 0.0, 0.0, 0.5];
        check_collapse(re, im, &[0], 0, [h, 0.0, h, 0.0], [0.0; 4])?;
        check_collapse(re, im, &[0], 1, [0.0, h, 0.0, 0.0], [0.0, 0.0, 0.0, h])
    }

    #[test]
    fn collapse_respects_target_order() -> Result<(), CoreError> {
        // M-007: outcome 1 selects q2 or q0, leaving q1 coherent.
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let re = [0.0, 0.0, 0.0, -0.5, 0.5, 0.0, 0.0, 0.0];
        let im = [0.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0];
        for (targets, real, imag, value) in [([2, 0], 4, 6, h), ([0, 2], 3, 1, -h)] {
            let mut expected_re = [0.0; 8];
            let mut expected_im = [0.0; 8];
            expected_re[real] = value;
            expected_im[imag] = value;
            check_collapse(re, im, &targets, 1, expected_re, expected_im)?;
        }
        Ok(())
    }

    #[test]
    fn rounding_fallback_returns_last_positive_outcome_not_a_trailing_zero() {
        // With the largest possible draw, the subnormal mass rounds the
        // threshold up to the total. The fallback still must return a supported outcome.
        let mut rng = 0x7feb_d6e3_dc1c_af5b;
        assert_eq!(
            select_measurement_outcome(&[f64::from_bits(1), 0.0], &mut rng),
            Ok(0)
        );
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn promoted_f32_two_weight_measurement_classifies_support() {
    let [a, b] = kani::any::<[u32; 2]>().map(f32::from_bits);
    let [imaginary_a, imaginary_b]: [bool; 2] = kani::any();
    let re = [
        if imaginary_a { 0.0 } else { a },
        if imaginary_b { 0.0 } else { b },
    ];
    let im = [
        if imaginary_a { a } else { 0.0 },
        if imaginary_b { b } else { 0.0 },
    ];
    let weights = [0, 1].map(|i| amplitude_weight(f64::from(re[i]), f64::from(im[i])));
    let original_rng: u64 = kani::any();
    let mut rng = original_rng;
    let result = select_measurement_outcome(&weights, &mut rng);
    for (amplitude, mass) in [a, b].into_iter().zip(weights) {
        if amplitude.is_finite() {
            assert!(mass.is_finite());
            assert_eq!(mass > 0.0, amplitude != 0.0);
            assert!(mass >= 0.0);
        } else {
            assert!(!mass.is_finite());
        }
    }
    if a.is_finite() && b.is_finite() && (a != 0.0 || b != 0.0) {
        assert!(matches!(result, Ok(0) if a != 0.0) || matches!(result, Ok(1) if b != 0.0));
    } else {
        assert!(matches!(result, Err(CoreError::BackendExecutionFailed(_))));
        assert_eq!(rng, original_rng);
    }
    kani::cover!(a.to_bits() == 1 && b == 0.0 && matches!(result, Ok(0)));
    kani::cover!(b == f32::MAX && matches!(result, Ok(1)));
    kani::cover!(a.is_nan() && matches!(result, Err(_)));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(5)]
fn half_open_cdf_on_exact_binary_lattice() {
    let a = u64::from(kani::any::<u8>());
    let weights = [a as f64 / 256.0, 0.0, (256 - a) as f64 / 256.0, 0.0];
    let mut state: u64 = kani::any();
    let choice = select_measurement_outcome(&weights, &mut state);
    let q = state >> 11;
    let boundary = a << 45;
    let expected = if q < boundary { 0 } else { 2 };
    assert!(matches!(choice, Ok(outcome) if outcome == expected));
    kani::cover!(q == boundary && a != 0 && matches!(choice, Ok(2)));
    kani::cover!(q + 1 == boundary && matches!(choice, Ok(0)));
    kani::cover!(a == 0 && matches!(choice, Ok(2)));
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn collapsed_f64_single_basis_support_is_repeatable() {
    let exponent = u64::from(kani::any::<u16>());
    kani::assume(exponent <= 537);
    let amplitude = f64::from_bits((1023 - exponent) << 52);
    let selected = usize::from(kani::any::<bool>());
    let mut re = [1.0; 2];
    re[selected] = amplitude;
    let mut rng: u64 = kani::any();
    let scale = collapse_scale_f64(amplitude_weight(amplitude, 0.0)).unwrap();
    let weights = [0, 1].map(|i| {
        let keep = projected_outcome(i, &[0], 1) == selected;
        let value = collapsed_component(re[i], scale, keep);
        amplitude_weight(value, 0.0)
    });
    let result = select_measurement_outcome(&weights, &mut rng);
    assert!(matches!(result, Ok(outcome) if outcome == selected));
    kani::cover!(exponent == 537 && selected == 0);
    kani::cover!(exponent == 0 && selected == 1);
}
#[cfg(kani)]
#[kani::proof]
fn advance_distribution_matches_finite_machine_event() {
    let probability = f64::from_bits(kani::any());
    let before = f64::from_bits(kani::any());
    kani::assume(probability.is_finite() && probability >= 0.0);
    kani::assume(before.is_finite() && before >= 0.0);
    let mut actual = before;
    let event = advance_distribution(&mut actual, probability);
    if probability == 0.0 {
        assert_eq!(event, None);
        assert_eq!(actual.to_bits(), (before - probability).to_bits());
        kani::cover!(probability.to_bits() == (1u64 << 63));
    } else if before >= probability {
        assert_eq!(event, Some(false));
        assert_eq!(actual.to_bits(), (before - probability).to_bits());
        kani::cover!(before == probability && probability.to_bits() == 1);
    } else {
        assert_eq!(event, Some(true));
        assert_eq!(actual.to_bits(), before.to_bits());
        kani::cover!(before == 0.0 && probability.to_bits() == 1);
    }
    assert!(actual.is_finite() && actual >= 0.0);
}
#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn sampled_f64_component_square_classifies_rounded_support() {
    let bits: u64 = kani::any();
    let magnitude = bits & (u64::MAX >> 1);
    kani::assume(magnitude < f64::INFINITY.to_bits());
    let a = f64::from_bits(bits);
    let selected = usize::from(kani::any::<bool>());
    let imaginary: bool = kani::any();
    let mut re = [0.0; 2];
    let mut im = [0.0; 2];
    if imaginary {
        im[selected] = a;
    } else {
        re[selected] = a;
    }
    let scratch = [0, 1].map(|i| amplitude_weight(re[i], im[i]));
    let before: u64 = kani::any();
    let mut rng = before;
    let result = select_measurement_outcome(&scratch, &mut rng);
    assert_eq!(scratch[1 - selected], 0.0);

    // Adjacent binary64 magnitudes straddle the independently derived
    // round-to-even midpoints for a square going to zero or infinity.
    let first_nonzero = 0x1e56_a09e_667f_3bcd;
    let first_infinite = 0x5ff0_0000_0000_0000;
    if magnitude < first_nonzero {
        assert_eq!(scratch[selected], 0.0);
        assert!(matches!(result, Err(CoreError::BackendExecutionFailed(_))));
        assert_eq!(rng, before);
    } else if magnitude < first_infinite {
        assert!(scratch[selected] > 0.0 && scratch[selected].is_finite());
        assert!(matches!(result, Ok(found) if found == selected));
    } else {
        assert_eq!(scratch[selected], f64::INFINITY);
        assert!(matches!(result, Err(CoreError::BackendExecutionFailed(_))));
        assert_eq!(rng, before);
    }
    kani::cover!(magnitude == first_nonzero - 1);
    kani::cover!(magnitude == first_nonzero);
    kani::cover!(magnitude == first_infinite - 1);
    kani::cover!(magnitude == first_infinite);
}
#[cfg(kani)]
#[kani::proof]
fn ordinary_range_collapse_scale_is_bounded() {
    let p = f64::from_bits(kani::any());
    let min = f64::from_bits((1023 - 32) << 52);
    let max = f64::from_bits((1023 + 32) << 52);
    kani::assume(min <= p && p <= max);
    let result = collapse_scale_f64(p);
    let low = f64::from_bits((1023 - 17) << 52);
    let high = f64::from_bits((1023 + 17) << 52);
    assert!(matches!(result, Ok(scale) if low <= scale && scale <= high));
    kani::cover!(p == min);
    kani::cover!(p == max);
}
