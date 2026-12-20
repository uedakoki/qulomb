//! CPU mid-circuit measurement primitives.
//!
//! This module owns probability accumulation, stochastic outcome selection,
//! state collapse, and classical-register writes used by the CPU shot sampler.
//! Gate application remains owned by the CPU kernel module.

use crate::error::CoreError;

use super::super::reduction::CompensatedSum;
use super::sampling::next_random;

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

pub(super) fn measurement_outcome(index: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(0usize, |outcome, (bit, target)| {
            outcome | (((index >> target) & 1) << bit)
        })
}

pub(super) fn sample_measurement_f32(
    re: &[f32],
    im: &[f32],
    targets: &[usize],
    scratch: &mut [f64],
    rng: &mut u64,
) -> Result<usize, CoreError> {
    let outcome_count = measurement_outcome_count(targets.len())?;
    let probabilities = scratch.get_mut(..outcome_count).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "measurement probability scratch is smaller than planned".to_owned(),
        )
    })?;
    probabilities.fill(0.0);
    for index in 0..re.len() {
        let outcome = measurement_outcome(index, targets);
        probabilities[outcome] += f64::from(re[index]) * f64::from(re[index])
            + f64::from(im[index]) * f64::from(im[index]);
    }
    select_measurement_outcome(probabilities, rng)
}

pub(super) fn sample_measurement_f64(
    re: &[f64],
    im: &[f64],
    targets: &[usize],
    scratch: &mut [f64],
    rng: &mut u64,
) -> Result<usize, CoreError> {
    let outcome_count = measurement_outcome_count(targets.len())?;
    let probabilities = scratch.get_mut(..outcome_count).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "measurement probability scratch is smaller than planned".to_owned(),
        )
    })?;
    probabilities.fill(0.0);
    for index in 0..re.len() {
        let outcome = measurement_outcome(index, targets);
        probabilities[outcome] += re[index] * re[index] + im[index] * im[index];
    }
    select_measurement_outcome(probabilities, rng)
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

pub(super) fn collapse_measurement_f32(
    re: &mut [f32],
    im: &mut [f32],
    targets: &[usize],
    outcome: usize,
) -> Result<(), CoreError> {
    let mut norm = CompensatedSum::default();
    for index in 0..re.len() {
        if measurement_outcome(index, targets) == outcome {
            norm.add(
                f64::from(re[index]) * f64::from(re[index])
                    + f64::from(im[index]) * f64::from(im[index]),
            );
        }
    }
    let norm = norm.finish();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "sampled measurement outcome has zero or invalid norm".to_owned(),
        ));
    }
    let scale = (1.0 / norm).sqrt();
    for index in 0..re.len() {
        if measurement_outcome(index, targets) == outcome {
            re[index] = (f64::from(re[index]) * scale) as f32;
            im[index] = (f64::from(im[index]) * scale) as f32;
        } else {
            re[index] = 0.0;
            im[index] = 0.0;
        }
    }
    Ok(())
}

pub(super) fn collapse_measurement_f64(
    re: &mut [f64],
    im: &mut [f64],
    targets: &[usize],
    outcome: usize,
) -> Result<(), CoreError> {
    let mut norm = CompensatedSum::default();
    for index in 0..re.len() {
        if measurement_outcome(index, targets) == outcome {
            norm.add(re[index] * re[index] + im[index] * im[index]);
        }
    }
    let scale = collapse_scale_f64(norm.finish())?;
    for index in 0..re.len() {
        if measurement_outcome(index, targets) == outcome {
            re[index] *= scale;
            im[index] *= scale;
        } else {
            re[index] = 0.0;
            im[index] = 0.0;
        }
    }
    Ok(())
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
        super::collapse_measurement_f32(&mut re32, &mut im32, targets, outcome)?;
        super::collapse_measurement_f64(&mut re, &mut im, targets, outcome)?;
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
        super::collapse_measurement_f64(&mut re, &mut im, &[0], 0)?;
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
