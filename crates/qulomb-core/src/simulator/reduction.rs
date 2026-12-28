/// Deterministic Neumaier compensated accumulator for host-side reductions.
///
/// Contributions use `f64` for both statevector precisions. Keeping the
/// correction separate bounds drift when values span a large dynamic range or
/// Pauli signs cause substantial cancellation.
#[derive(Default)]
pub(super) struct CompensatedSum {
    sum: f64,
    correction: f64,
}

impl CompensatedSum {
    pub(super) fn add(&mut self, value: f64) {
        let next = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.correction += (self.sum - next) + value;
        } else {
            self.correction += (value - next) + self.sum;
        }
        self.sum = next;
    }

    pub(super) fn finish(self) -> f64 {
        self.sum + self.correction
    }
}

#[cfg(kani)]
#[kani::proof]
fn compensated_sum_preserves_bounds_for_small_nonnegative_contributions() {
    // Loose inductive bounds for f64 statevector validation. At these bounds a
    // contribution (or a correction) cannot round past the next larger float.
    const SUM_LIMIT: f64 = (1u64 << 60) as f64;
    const CORRECTION_LIMIT: f64 = (1u128 << 120) as f64;
    let sum: f64 = kani::any();
    let correction: f64 = kani::any();
    let contribution: f64 = kani::any();
    kani::assume((0.0..=SUM_LIMIT).contains(&sum));
    kani::assume(correction.abs() <= CORRECTION_LIMIT);
    kani::assume((0.0..=8.0).contains(&contribution));

    let mut accumulator = CompensatedSum { sum, correction };
    accumulator.add(contribution);
    assert!((0.0..=SUM_LIMIT).contains(&accumulator.sum));
    assert!(accumulator.correction.abs() <= CORRECTION_LIMIT);
    assert!(accumulator.finish().is_finite());
    kani::cover!(sum < contribution);
    kani::cover!(sum >= contribution);
}

#[cfg(test)]
mod tests {
    use super::CompensatedSum;

    #[test]
    fn retains_small_contribution_across_adversarial_cancellation() {
        let mut sum = CompensatedSum::default();
        for value in [1.0e16, 1.0, -1.0e16] {
            sum.add(value);
        }
        assert_eq!(sum.finish(), 1.0);
    }
}
