//! QURI-independent stochastic request conversion for the private native bridge.

use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use qulomb_core::{
    error::CoreError,
    simulator::density::{KrausChannel, KrausOperator},
    statevector::state_len,
};

/// Convert ordered matrix payloads into the core's generic Kraus representation.
pub(super) fn prepare_channels<'py>(
    specifications: Vec<(
        usize,
        Vec<usize>,
        PyReadonlyArray3<'py, num_complex::Complex64>,
    )>,
) -> Result<(Vec<KrausChannel>, Vec<usize>), CoreError> {
    let mut channels = try_reserve::<KrausChannel>(specifications.len(), "trajectory channels")?;
    let mut boundaries = try_reserve::<usize>(specifications.len(), "trajectory boundaries")?;
    for (after_gate, targets, operators) in specifications {
        let dimension = state_len(targets.len())?;
        let matrix_len =
            dimension
                .checked_mul(dimension)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "trajectory Kraus matrix element count",
                })?;
        let shape = operators.shape();
        if shape[0] == 0 || shape[1] != dimension || shape[2] != dimension {
            return Err(CoreError::InvalidInput(
                "stochastic Kraus matrices must have shape (operators, 2^targets, 2^targets)",
            ));
        }
        let view = operators.as_array();
        let mut kraus_operators =
            try_reserve::<KrausOperator>(shape[0], "trajectory Kraus operators")?;
        for operator in 0..shape[0] {
            let mut real = try_reserve::<f64>(matrix_len, "trajectory Kraus real matrix")?;
            let mut imaginary =
                try_reserve::<f64>(matrix_len, "trajectory Kraus imaginary matrix")?;
            for row in 0..dimension {
                for column in 0..dimension {
                    let value = view[(operator, row, column)];
                    real.push(value.re);
                    imaginary.push(value.im);
                }
            }
            kraus_operators.push(KrausOperator::new(real, imaginary)?);
        }
        channels.push(KrausChannel::new(targets, kraus_operators)?);
        boundaries.push(after_gate);
    }
    Ok((channels, boundaries))
}

pub(super) fn try_reserve<T>(len: usize, operation: &'static str) -> Result<Vec<T>, CoreError> {
    let bytes = len
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: bytes,
            message: error.to_string(),
        })?;
    Ok(values)
}
