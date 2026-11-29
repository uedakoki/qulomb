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
