//! Host-side Pauli masks and reduction sizes shared by the `CubeCL` backends.

use crate::{
    error::CoreError,
    simulator::Pauli,
    statevector::{logical_qubit_mask, try_reserve_vec},
};

pub(crate) fn z_qubit_parity_mask(
    n_qubits: usize,
    z_qubits: &[usize],
    allow_identity: bool,
) -> Result<u64, CoreError> {
    if z_qubits.is_empty() && !allow_identity {
        return Err(CoreError::UnsupportedCapability(
            "single_term_z_expectation requires at least one Z qubit",
        ));
    }
    let mut mask = 0u64;
    for &qubit in z_qubits {
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let bit = logical_qubit_mask(qubit)?;
        if (mask & bit) != 0 {
            return Err(CoreError::UnsupportedCapability(
                "single_term_z_expectation requires unique Z qubits",
            ));
        }
        mask |= bit;
    }
    Ok(mask)
}

pub(crate) fn general_pauli_masks(
    n_qubits: usize,
    terms: &[Vec<(Pauli, usize)>],
    allow_identity: bool,
) -> Result<Vec<(u64, u64, usize)>, CoreError> {
    if terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires at least one term",
        ));
    }
    let mut masks = try_reserve_vec::<(u64, u64, usize)>(terms.len())?;
    for term in terms {
        if term.is_empty() && !allow_identity {
            return Err(CoreError::UnsupportedCapability(
                "general_pauli_expectations requires non-identity terms",
            ));
        }
        masks.push(pauli_masks(n_qubits, term)?);
    }
    Ok(masks)
}

pub(crate) fn pauli_masks(
    n_qubits: usize,
    term: &[(Pauli, usize)],
) -> Result<(u64, u64, usize), CoreError> {
    let mut seen = 0u64;
    let mut flip_mask = 0u64;
    let mut parity_mask = 0u64;
    let mut y_count = 0usize;
    for &(pauli, qubit) in term {
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let bit = logical_qubit_mask(qubit)?;
        if seen & bit != 0 {
            return Err(CoreError::UnsupportedCapability(
                "general_pauli_expectations requires unique qubits within each term",
            ));
        }
        seen |= bit;
        match pauli {
            Pauli::X => flip_mask |= bit,
            Pauli::Y => {
                flip_mask |= bit;
                parity_mask |= bit;
                y_count += 1;
            }
            Pauli::Z => parity_mask |= bit,
        }
    }
    Ok((flip_mask, parity_mask, y_count % 4))
}

#[cfg(any(feature = "cuda", feature = "metal", test))]
pub(crate) fn pairwise_dispatch_count(
    state_len: usize,
    term_count: usize,
    length_error: &'static str,
    count_error: &'static str,
) -> Result<(usize, usize), CoreError> {
    let padded = state_len
        .checked_next_power_of_two()
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: length_error,
        })?;
    let levels = padded.ilog2() as usize;
    let total = term_count
        .checked_mul(levels)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: count_error,
        })?;
    Ok((levels, total))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Pauli::{X, Y, Z};

    #[test]
    fn prepared_identity_and_raw_terms_have_distinct_admission() {
        assert_eq!(z_qubit_parity_mask(2, &[], true), Ok(0));
        assert!(z_qubit_parity_mask(2, &[], false).is_err());
        assert!(general_pauli_masks(2, &[vec![]], false).is_err());
        assert!(general_pauli_masks(2, &[], true).is_err());
        let terms = [vec![(X, 0), (Y, 1), (Z, 32)], vec![], vec![(Y, 32), (Y, 1)]];
        let high = 1u64 << 32;
        assert_eq!(
            general_pauli_masks(33, &terms, true),
            Ok(vec![(3, high | 2, 1), (0, 0, 0), (high | 2, high | 2, 2)])
        );
    }

    #[test]
    fn validate_each_term_before_advancing_to_the_next() {
        for allow_identity in [true, false] {
            assert!(z_qubit_parity_mask(2, &[1, 1], allow_identity).is_err());
            assert_eq!(
                general_pauli_masks(2, &[vec![(Z, 2)], vec![]], allow_identity),
                Err(CoreError::QubitOutOfRange(2))
            );
            assert!(matches!(
                general_pauli_masks(2, &[vec![(X, 1), (Y, 1)]], allow_identity),
                Err(CoreError::UnsupportedCapability(_))
            ));
        }
    }

    #[test]
    fn dispatch_counts_use_padded_tree_depth_and_check_overflow() {
        for (len, depth) in [(1, 0), (2, 1), (3, 2), (4, 2), (9, 4), (1 << 30, 30)] {
            assert_eq!(
                pairwise_dispatch_count(len, 3, "len", "count"),
                Ok((depth, 3 * depth))
            );
        }
        for (len, count, operation) in [(usize::MAX, 1, "len"), (3, usize::MAX, "count")] {
            assert_eq!(
                pairwise_dispatch_count(len, count, "len", "count"),
                Err(CoreError::ResourceSizeOverflow { operation })
            );
        }
    }
}
