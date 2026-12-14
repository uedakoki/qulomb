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

fn measurement_outcome(index: usize, targets: &[usize]) -> usize {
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
    let mut last_positive = None;
    for (outcome, probability) in probabilities.iter().copied().enumerate() {
        if probability > 0.0 {
            last_positive = Some(outcome);
            if threshold < probability {
                return Ok(outcome);
            }
        }
        threshold -= probability;
    }
    last_positive.ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "measurement distribution has no positive outcome".to_owned(),
        )
    })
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
    let norm = norm.finish();
    if !norm.is_finite() || norm <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "sampled measurement outcome has zero or invalid norm".to_owned(),
        ));
    }
    let scale = (1.0 / norm).sqrt();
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

pub(super) fn write_measurement_outcome(
    classical: &mut [u64],
    cbits: &[usize],
    outcome: usize,
) -> Result<(), CoreError> {
    for (bit, cbit) in cbits.iter().copied().enumerate() {
        let limb = classical.get_mut(cbit / 64).ok_or_else(|| {
            CoreError::BackendExecutionFailed(
                "measurement classical bit is outside planned storage".to_owned(),
            )
        })?;
        let mask = 1u64 << (cbit % 64);
        if ((outcome >> bit) & 1) == 0 {
            *limb &= !mask;
        } else {
            *limb |= mask;
        }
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

        // With total mass 1, the threshold is exactly the first positive weight.
        let mut rng = 1;
        let first = next_random(&mut rng);
        assert_eq!(
            select_measurement_outcome(&[first, 0.0, 1.0 - first], &mut 1),
            Ok(2)
        );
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
