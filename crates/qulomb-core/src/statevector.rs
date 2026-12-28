use crate::error::CoreError;

/// The portable logical-index width used by backend-neutral statevector
/// contracts.  A 64-bit value is split into two u32 lanes at GPU boundaries.
pub const LOGICAL_INDEX_BITS: usize = u64::BITS as usize;

/// Largest circuit width whose basis indices fit in the portable logical
/// index contract (`2**n` amplitudes have indices `0..2**n-1`).
pub const MAX_LOGICAL_QUBITS: usize = LOGICAL_INDEX_BITS - 1;

/// Low/high u32 representation of a logical u64 value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogicalIndexLanes {
    /// Bits 0..31 of the logical value.
    pub low: u32,
    /// Bits 32..63 of the logical value.
    pub high: u32,
}

impl LogicalIndexLanes {
    /// Split a logical u64 value into the Metal ABI lanes.
    #[must_use]
    pub const fn from_u64(value: u64) -> Self {
        Self {
            low: value as u32,
            high: (value >> 32) as u32,
        }
    }

    /// Reconstruct the logical u64 value from Metal ABI lanes.
    #[must_use]
    pub const fn as_u64(self) -> u64 {
        (self.low as u64) | ((self.high as u64) << 32)
    }
}

/// Split a logical u64 value into low/high u32 lanes.
#[must_use]
pub const fn split_logical_index(value: u64) -> LogicalIndexLanes {
    LogicalIndexLanes::from_u64(value)
}

/// Reconstruct a logical u64 value from low/high u32 lanes.
#[must_use]
pub const fn join_logical_index(low: u32, high: u32) -> u64 {
    LogicalIndexLanes { low, high }.as_u64()
}

/// Return a logical u64 mask for `qubit` without truncating on 32-bit hosts.
///
/// # Errors
///
/// Returns [`CoreError::QubitIndexTooLarge`] when `qubit` is outside the
/// 64-bit logical index contract.
pub fn logical_qubit_mask(qubit: usize) -> Result<u64, CoreError> {
    if qubit >= LOGICAL_INDEX_BITS {
        return Err(CoreError::QubitIndexTooLarge(qubit));
    }
    Ok(1u64 << qubit)
}

/// Return the logical statevector length before converting it to a host
/// allocation length.  This keeps width validation independent from `usize`.
///
/// # Errors
///
/// Returns [`CoreError::QubitCountTooLarge`] when the requested width cannot be
/// represented by a logical u64 length.
pub fn logical_state_len(n_qubits: usize) -> Result<u64, CoreError> {
    if n_qubits >= LOGICAL_INDEX_BITS {
        return Err(CoreError::QubitCountTooLarge(n_qubits));
    }
    Ok(1u64 << n_qubits)
}

/// Floating-point precision used by a statevector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// Single precision amplitudes, exposed as `complex64`.
    F32,
    /// Double precision amplitudes, exposed as `complex128`.
    F64,
}

impl Precision {
    /// Size in bytes of one real or imaginary scalar.
    #[must_use]
    pub(crate) const fn scalar_bytes(self) -> usize {
        match self {
            Self::F32 => std::mem::size_of::<f32>(),
            Self::F64 => std::mem::size_of::<f64>(),
        }
    }

    /// Size in bytes of one logical complex amplitude in this `SoA` layout.
    ///
    /// A logical amplitude consists of one real and one imaginary scalar;
    /// they are stored in separate allocations, but are accounted together
    /// when calculating persistent statevector storage.
    #[must_use]
    pub(crate) const fn logical_element_bytes(self) -> usize {
        self.scalar_bytes() * 2
    }
}

/// Checked byte and length accounting for a statevector.
///
/// The statevector uses structure-of-arrays storage: `single_allocation_bytes`
/// is the size of either real or imaginary allocation while
/// `persistent_bytes` is the sum of both allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateVectorSizing {
    /// Number of qubits represented by this sizing result.
    n_qubits: usize,
    /// Checked statevector length (`2**n_qubits`).
    state_len: usize,
    /// Precision used for each real/imaginary scalar.
    precision: Precision,
    /// Bytes per real or imaginary scalar.
    scalar_bytes: usize,
    /// Alias for [`Self::scalar_bytes`], naming the `SoA` element explicitly.
    element_bytes: usize,
    /// Bytes per logical complex amplitude (`re` + `im`).
    logical_element_bytes: usize,
    /// Bytes retained by both persistent `SoA` allocations.
    persistent_bytes: usize,
    /// Bytes requested by either individual `SoA` allocation.
    single_allocation_bytes: usize,
}

impl StateVectorSizing {
    /// Compute checked statevector sizing for `n_qubits` and `precision`.
    ///
    /// No allocation is performed by this function.
    pub(crate) fn checked(n_qubits: usize, precision: Precision) -> Result<Self, CoreError> {
        let state_len = state_len(n_qubits)?;
        let scalar_bytes = precision.scalar_bytes();
        let single_allocation_bytes =
            state_len
                .checked_mul(scalar_bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "state_len * scalar_bytes",
                })?;
        let logical_element_bytes = precision.logical_element_bytes();
        let persistent_bytes = state_len.checked_mul(logical_element_bytes).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "state_len * logical_element_bytes",
            },
        )?;
        Ok(Self {
            n_qubits,
            state_len,
            precision,
            scalar_bytes,
            element_bytes: scalar_bytes,
            logical_element_bytes,
            persistent_bytes,
            single_allocation_bytes,
        })
    }
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(34)] // Compare the longest operation name (33 bytes) and exit.
fn state_vector_sizing_checks_bytes_and_errors() {
    let n: usize = kani::any();
    let (precision, bytes) = if kani::any() {
        (Precision::F32, 4u128)
    } else {
        (Precision::F64, 8u128)
    };
    let result = StateVectorSizing::checked(n, precision);
    if n >= 64 {
        assert!(matches!(result, Err(CoreError::QubitCountTooLarge(width)) if width == n));
        return;
    }

    let len = 1u128 << n;
    let single = len * bytes;
    let total = single * 2;
    let max = usize::MAX as u128;
    kani::cover!(n == 61 && precision == Precision::F32);
    kani::cover!(n == 60 && precision == Precision::F64);
    if single > max {
        assert!(matches!(
            result,
            Err(CoreError::ResourceSizeOverflow {
                operation: "state_len * scalar_bytes"
            })
        ));
    } else if total > max {
        assert!(matches!(
            result,
            Err(CoreError::ResourceSizeOverflow {
                operation: "state_len * logical_element_bytes"
            })
        ));
    } else {
        assert!(result.is_ok_and(|size| size.n_qubits == n
            && size.precision == precision
            && size.state_len as u128 == len
            && size.scalar_bytes as u128 == bytes
            && size.element_bytes as u128 == bytes
            && size.logical_element_bytes as u128 == 2 * bytes
            && size.single_allocation_bytes as u128 == single
            && size.persistent_bytes as u128 == total));
    }
}

/// A pure estimate of an operation's persistent and temporary allocations.
///
/// Temporary allocations passed to [`ResourceEstimate::from_sizing`] are
/// assumed to be simultaneously live.  Sequential work should be represented
/// by separate estimates, so it does not inflate the peak.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ResourceEstimate {
    /// Checked statevector sizing used by the operation.
    sizing: StateVectorSizing,
    /// Bytes in temporary allocations simultaneously live at the peak.
    temporary_peak_bytes: usize,
    /// Largest individual allocation required by the operation.
    single_allocation_bytes: usize,
    /// Persistent bytes plus the simultaneous temporary peak.
    estimated_peak_bytes: usize,
}

impl ResourceEstimate {
    /// Largest individual allocation required by the operation.
    #[must_use]
    pub(crate) const fn required_bytes(self) -> usize {
        self.single_allocation_bytes
    }

    /// Bytes retained by the statevector throughout execution.
    #[must_use]
    pub(crate) const fn persistent_bytes(self) -> usize {
        self.sizing.persistent_bytes
    }

    /// Bytes simultaneously live only at the execution peak.
    #[must_use]
    pub(crate) const fn temporary_bytes(self) -> usize {
        self.temporary_peak_bytes
    }

    /// Checked sum of persistent and simultaneously-live temporary bytes.
    #[must_use]
    pub(crate) const fn estimated_peak_bytes(self) -> usize {
        self.estimated_peak_bytes
    }

    #[must_use]
    pub(crate) const fn single_allocation_bytes(self) -> usize {
        self.single_allocation_bytes
    }
    /// Construct an estimate from statevector sizing and simultaneous
    /// temporary allocations.  No allocation is performed and no backend
    /// resource limit is enforced at this core layer.
    pub(crate) fn from_sizing(
        sizing: StateVectorSizing,
        temporary_allocations: &[usize],
    ) -> Result<Self, CoreError> {
        let mut temporary_peak_bytes = 0usize;
        let mut largest_temporary = 0usize;
        for &bytes in temporary_allocations {
            temporary_peak_bytes =
                temporary_peak_bytes
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "temporary allocation peak sum",
                    })?;
            largest_temporary = largest_temporary.max(bytes);
        }
        let estimated_peak_bytes = sizing
            .persistent_bytes
            .checked_add(temporary_peak_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + temporary peak bytes",
            })?;
        Ok(Self {
            sizing,
            temporary_peak_bytes,
            single_allocation_bytes: sizing.single_allocation_bytes.max(largest_temporary),
            estimated_peak_bytes,
        })
    }

    /// Build an estimate for distinct construction and execution lifetimes.
    /// Construction allocations do not overlap with statevector execution;
    /// execution allocations do overlap with the persistent `SoA` state.
    #[cfg(test)]
    pub(crate) fn from_sizing_with_peak_groups(
        sizing: StateVectorSizing,
        construction_allocations: &[usize],
        execution_allocations: &[usize],
    ) -> Result<Self, CoreError> {
        fn group(
            allocations: &[usize],
            operation: &'static str,
        ) -> Result<(usize, usize), CoreError> {
            let mut sum = 0usize;
            let mut largest = 0usize;
            for &bytes in allocations {
                sum = sum
                    .checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow { operation })?;
                largest = largest.max(bytes);
            }
            Ok((sum, largest))
        }
        let (construction_peak, construction_largest) =
            group(construction_allocations, "construction allocation peak sum")?;
        let (temporary_peak_bytes, execution_largest) = group(
            execution_allocations,
            "execution temporary allocation peak sum",
        )?;
        let execution_peak = sizing
            .persistent_bytes
            .checked_add(temporary_peak_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + execution temporary peak bytes",
            })?;
        Ok(Self {
            sizing,
            temporary_peak_bytes,
            single_allocation_bytes: sizing
                .single_allocation_bytes
                .max(construction_largest)
                .max(execution_largest),
            estimated_peak_bytes: construction_peak.max(execution_peak),
        })
    }

    /// Compute statevector-only persistent/peak accounting.
    pub(crate) fn for_statevector(
        n_qubits: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        Self::from_sizing(StateVectorSizing::checked(n_qubits, precision)?, &[])
    }

    pub(crate) fn for_statevector_with_lifetime_summaries(
        n_qubits: usize,
        precision: Precision,
        persistent_extra: (usize, usize),
        construction: (usize, usize),
        temporary_peak: (usize, usize),
    ) -> Result<Self, CoreError> {
        let sizing = StateVectorSizing::checked(n_qubits, precision)?;
        let persistent_bytes = sizing
            .persistent_bytes
            .checked_add(persistent_extra.0)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "persistent allocation sum",
            })?;
        let execution_peak = persistent_bytes.checked_add(temporary_peak.0).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + temporary peak bytes",
            },
        )?;
        Ok(Self {
            sizing: StateVectorSizing {
                persistent_bytes,
                ..sizing
            },
            temporary_peak_bytes: temporary_peak.0,
            single_allocation_bytes: sizing
                .single_allocation_bytes
                .max(persistent_extra.1)
                .max(construction.1)
                .max(temporary_peak.1),
            estimated_peak_bytes: construction.0.max(execution_peak),
        })
    }
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(40)] // Compare the 39-byte overflow operation name and exit.
fn lifetime_summaries_keep_phase_peaks_separate() {
    let construction: (usize, usize) = kani::any();
    let temporary: (usize, usize) = kani::any();
    kani::assume(construction.1 <= construction.0 && temporary.1 <= temporary.0);
    let result = ResourceEstimate::for_statevector_with_lifetime_summaries(
        3,
        Precision::F32,
        (0, 0),
        construction,
        temporary,
    );

    // Eight amplitudes in two 32-byte arrays, live during execution only.
    let build = construction.0 as u128;
    let run = 64 + temporary.0 as u128;
    kani::cover!(run == usize::MAX as u128 + 1);
    if run > usize::MAX as u128 {
        assert!(matches!(
            result,
            Err(CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + temporary peak bytes"
            })
        ));
        return;
    }
    kani::cover!(build == run + 1);
    kani::cover!(run == build + 1);
    let largest = 32u128.max(construction.1 as u128).max(temporary.1 as u128);
    let Ok(estimate) = result else { panic!() };
    assert!(estimate.persistent_bytes() == 64);
    assert!(estimate.temporary_bytes() == temporary.0);
    assert!(estimate.single_allocation_bytes() as u128 == largest);
    assert!(estimate.estimated_peak_bytes() as u128 == build.max(run));
}

#[cfg(test)]
fn validate_parts_len(re_len: usize, im_len: usize) -> Result<usize, CoreError> {
    if re_len != im_len {
        return Err(CoreError::InvalidInput(
            "statevector real and imaginary parts must have equal lengths",
        ));
    }
    if re_len == 0 || !re_len.is_power_of_two() {
        return Err(CoreError::InvalidInput(
            "statevector parts length must be a non-zero power of two",
        ));
    }
    Ok(re_len)
}

/// Reserve an exact vector capacity while mapping allocator refusal into the
/// stable core resource error.  Callers must perform all semantic validation
/// before invoking this helper; it intentionally performs no initialization.
pub(crate) fn try_reserve_vec<T>(len: usize) -> Result<Vec<T>, CoreError> {
    let bytes =
        len.checked_mul(std::mem::size_of::<T>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "allocation length * element size",
            })?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: bytes,
            message: error.to_string(),
        })?;
    Ok(values)
}

fn try_zeroed_vec<T: Default + Clone>(len: usize) -> Result<Vec<T>, CoreError> {
    let mut values = try_reserve_vec::<T>(len)?;
    values.resize(len, T::default());
    Ok(values)
}

fn try_copy_vec<T: Copy>(source: &[T]) -> Result<Vec<T>, CoreError> {
    let mut values = try_reserve_vec::<T>(source.len())?;
    values.extend_from_slice(source);
    Ok(values)
}

/// Structure-of-arrays statevector storage.
#[derive(Debug, Clone, PartialEq)]
pub struct StateVector {
    storage: StateVectorStorage,
}

#[derive(Debug, Clone, PartialEq)]
enum StateVectorStorage {
    F32 { re: Vec<f32>, im: Vec<f32> },
    F64 { re: Vec<f64>, im: Vec<f64> },
}

/// Precision-tagged immutable views into statevector amplitudes.
pub enum StateVectorParts<'a> {
    /// Single-precision structure-of-arrays storage.
    F32 {
        /// Real amplitude components.
        re: &'a [f32],
        /// Imaginary amplitude components.
        im: &'a [f32],
    },
    /// Double-precision structure-of-arrays storage.
    F64 {
        /// Real amplitude components.
        re: &'a [f64],
        /// Imaginary amplitude components.
        im: &'a [f64],
    },
}

/// Precision-tagged mutable views into statevector amplitudes.
pub enum StateVectorPartsMut<'a> {
    /// Single-precision structure-of-arrays storage.
    F32 {
        /// Mutable real amplitude components.
        re: &'a mut [f32],
        /// Mutable imaginary amplitude components.
        im: &'a mut [f32],
    },
    /// Double-precision structure-of-arrays storage.
    F64 {
        /// Mutable real amplitude components.
        re: &'a mut [f64],
        /// Mutable imaginary amplitude components.
        im: &'a mut [f64],
    },
}

impl StateVector {
    /// Materialize a state after the execution plan has already validated its
    /// length, basis index, precision, finiteness, and normalization.
    pub(crate) fn try_zero_with_validated_len(
        len: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        match precision {
            Precision::F32 => {
                let mut re = try_zeroed_vec::<f32>(len)?;
                re[0] = 1.0;
                Ok(Self {
                    storage: StateVectorStorage::F32 {
                        re,
                        im: try_zeroed_vec::<f32>(len)?,
                    },
                })
            }
            Precision::F64 => {
                let mut re = try_zeroed_vec::<f64>(len)?;
                re[0] = 1.0;
                Ok(Self {
                    storage: StateVectorStorage::F64 {
                        re,
                        im: try_zeroed_vec::<f64>(len)?,
                    },
                })
            }
        }
    }

    pub(crate) fn try_basis_with_validated_len(
        len: usize,
        index: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        let mut state = Self::try_zero_with_validated_len(len, precision)?;
        match state.parts_mut() {
            StateVectorPartsMut::F32 { re, .. } => {
                re[0] = 0.0;
                re[index] = 1.0;
            }
            StateVectorPartsMut::F64 { re, .. } => {
                re[0] = 0.0;
                re[index] = 1.0;
            }
        }
        Ok(state)
    }

    pub(crate) fn try_from_validated_f32_parts(re: &[f32], im: &[f32]) -> Result<Self, CoreError> {
        Ok(Self {
            storage: StateVectorStorage::F32 {
                re: try_copy_vec(re)?,
                im: try_copy_vec(im)?,
            },
        })
    }

    pub(crate) fn try_from_validated_f64_parts(re: &[f64], im: &[f64]) -> Result<Self, CoreError> {
        Ok(Self {
            storage: StateVectorStorage::F64 {
                re: try_copy_vec(re)?,
                im: try_copy_vec(im)?,
            },
        })
    }
    /// Try to create the |0...0⟩ basis state with the requested precision.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::QubitCountTooLarge`] or
    /// [`CoreError::ResourceSizeOverflow`] when checked sizing fails, and
    /// [`CoreError::ResourceAllocationFailed`] when a vector reservation is
    /// rejected by the allocator.
    #[cfg(test)]
    pub(crate) fn try_zero_with_precision(
        n_qubits: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        let sizing = ResourceEstimate::for_statevector(n_qubits, precision)?.sizing;
        let len = sizing.state_len;
        match precision {
            Precision::F32 => {
                let mut re = try_zeroed_vec::<f32>(len)?;
                re[0] = 1.0;
                let im = try_zeroed_vec::<f32>(len)?;
                Ok(Self {
                    storage: StateVectorStorage::F32 { re, im },
                })
            }
            Precision::F64 => {
                let mut re = try_zeroed_vec::<f64>(len)?;
                re[0] = 1.0;
                let im = try_zeroed_vec::<f64>(len)?;
                Ok(Self {
                    storage: StateVectorStorage::F64 { re, im },
                })
            }
        }
    }

    /// Try to create a computational basis state with the requested precision.
    ///
    /// # Errors
    ///
    /// Returns an error when checked sizing fails, `basis_index` is outside
    /// the statevector, or an allocation reservation is rejected.
    #[cfg(test)]
    pub(crate) fn try_basis(
        n_qubits: usize,
        basis_index: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        let len = state_len(n_qubits)?;
        if basis_index >= len {
            return Err(CoreError::BasisIndexOutOfRange {
                index: basis_index,
                state_len: len,
            });
        }
        let mut state = Self::try_zero_with_precision(n_qubits, precision)?;
        match &mut state.storage {
            StateVectorStorage::F32 { re, im } => {
                re[0] = 0.0;
                re[basis_index] = 1.0;
                im.fill(0.0);
            }
            StateVectorStorage::F64 { re, im } => {
                re[0] = 0.0;
                re[basis_index] = 1.0;
                im.fill(0.0);
            }
        }
        Ok(state)
    }

    /// Copy single precision amplitude arrays after checking their shape.
    ///
    /// Shape and checked sizing run before either `Vec` is allocated.  The
    /// copies reserve their exact capacity before extending the vectors.
    #[cfg(test)]
    pub(crate) fn try_from_f32_parts(re: &[f32], im: &[f32]) -> Result<Self, CoreError> {
        let len = validate_parts_len(re.len(), im.len())?;
        let _ = StateVectorSizing::checked(len.trailing_zeros() as usize, Precision::F32)?;
        let re = try_copy_vec(re)?;
        let im = try_copy_vec(im)?;
        Ok(Self {
            storage: StateVectorStorage::F32 { re, im },
        })
    }

    /// Copy double precision amplitude arrays after checking their shape.
    ///
    /// Shape and checked sizing run before either `Vec` is allocated.  The
    /// copies reserve their exact capacity before extending the vectors.
    #[cfg(test)]
    pub(crate) fn try_from_f64_parts(re: &[f64], im: &[f64]) -> Result<Self, CoreError> {
        let len = validate_parts_len(re.len(), im.len())?;
        let _ = StateVectorSizing::checked(len.trailing_zeros() as usize, Precision::F64)?;
        let re = try_copy_vec(re)?;
        let im = try_copy_vec(im)?;
        Ok(Self {
            storage: StateVectorStorage::F64 { re, im },
        })
    }

    /// Return the number of amplitudes in this statevector.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.storage {
            StateVectorStorage::F32 { re, .. } => re.len(),
            StateVectorStorage::F64 { re, .. } => re.len(),
        }
    }

    /// Return whether this statevector contains no amplitudes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Return the precision used by this statevector.
    #[must_use]
    pub fn precision(&self) -> Precision {
        match &self.storage {
            StateVectorStorage::F32 { .. } => Precision::F32,
            StateVectorStorage::F64 { .. } => Precision::F64,
        }
    }

    /// Return immutable amplitude storage with its precision encoded by the variant.
    #[must_use]
    pub fn parts(&self) -> StateVectorParts<'_> {
        match &self.storage {
            StateVectorStorage::F32 { re, im } => StateVectorParts::F32 { re, im },
            StateVectorStorage::F64 { re, im } => StateVectorParts::F64 { re, im },
        }
    }

    /// Return mutable amplitude storage with its precision encoded by the variant.
    pub fn parts_mut(&mut self) -> StateVectorPartsMut<'_> {
        match &mut self.storage {
            StateVectorStorage::F32 { re, im } => StateVectorPartsMut::F32 { re, im },
            StateVectorStorage::F64 { re, im } => StateVectorPartsMut::F64 { re, im },
        }
    }
}
/// Return the statevector length for `n_qubits`.
///
/// # Errors
///
/// Returns [`CoreError::QubitCountTooLarge`] when the length cannot be
/// represented by [`usize`].
pub fn state_len(n_qubits: usize) -> Result<usize, CoreError> {
    1usize
        .checked_shl(u32::try_from(n_qubits).unwrap_or(u32::MAX))
        .ok_or(CoreError::QubitCountTooLarge(n_qubits))
}

/// Return the bit mask for `qubit`.
///
/// # Errors
///
/// Returns [`CoreError::QubitIndexTooLarge`] when the mask cannot be
/// represented by [`usize`].
pub fn qubit_mask(qubit: usize) -> Result<usize, CoreError> {
    1usize
        .checked_shl(u32::try_from(qubit).unwrap_or(u32::MAX))
        .ok_or(CoreError::QubitIndexTooLarge(qubit))
}

#[cfg(kani)]
#[kani::proof]
fn logical_index_lanes_preserve_word_order() {
    const RADIX: u64 = 1 << 32;
    let value: u64 = kani::any();
    let lanes = LogicalIndexLanes::from_u64(value);
    assert!(u64::from(lanes.low) == value % RADIX);
    assert!(u64::from(lanes.high) == value / RADIX);

    let low: u32 = kani::any();
    let high: u32 = kani::any();
    let joined = LogicalIndexLanes { low, high }.as_u64();
    assert!(joined == u64::from(low) + RADIX * u64::from(high));
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::error::CoreErrorCode;

    #[test]
    fn sizing_distinguishes_soa_scalar_and_persistent_bytes() {
        let f32_size = StateVectorSizing::checked(3, Precision::F32).unwrap();
        assert_eq!(f32_size.state_len, 8);
        assert_eq!(f32_size.scalar_bytes, 4);
        assert_eq!(f32_size.element_bytes, 4);
        assert_eq!(f32_size.logical_element_bytes, 8);
        assert_eq!(f32_size.single_allocation_bytes, 32);
        assert_eq!(f32_size.persistent_bytes, 64);

        let f64_size = StateVectorSizing::checked(2, Precision::F64).unwrap();
        assert_eq!(f64_size.state_len, 4);
        assert_eq!(f64_size.scalar_bytes, 8);
        assert_eq!(f64_size.element_bytes, 8);
        assert_eq!(f64_size.logical_element_bytes, 16);
        assert_eq!(f64_size.single_allocation_bytes, 32);
        assert_eq!(f64_size.persistent_bytes, 64);
    }

    #[test]
    fn resource_estimate_counts_only_simultaneously_live_temporaries() {
        let sizing = StateVectorSizing::checked(3, Precision::F32).unwrap();
        let estimate = ResourceEstimate::from_sizing(sizing, &[8, 16]).unwrap();
        assert_eq!(estimate.temporary_peak_bytes, 24);
        assert_eq!(estimate.estimated_peak_bytes, 88);
        assert_eq!(estimate.single_allocation_bytes, 32);
    }

    #[test]
    fn peak_groups_use_checked_sums_for_each_lifetime_boundary() {
        let sizing = StateVectorSizing::checked(0, Precision::F32).unwrap();
        let expected_persistent = 2 * std::mem::size_of::<f32>();

        assert_eq!(
            ResourceEstimate::from_sizing_with_peak_groups(sizing, &[usize::MAX, 1], &[]),
            Err(CoreError::ResourceSizeOverflow {
                operation: "construction allocation peak sum",
            })
        );
        assert_eq!(
            ResourceEstimate::from_sizing_with_peak_groups(sizing, &[], &[usize::MAX, 1]),
            Err(CoreError::ResourceSizeOverflow {
                operation: "execution temporary allocation peak sum",
            })
        );
        assert_eq!(
            ResourceEstimate::from_sizing_with_peak_groups(
                sizing,
                &[],
                &[usize::MAX - expected_persistent + 1],
            ),
            Err(CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + execution temporary peak bytes",
            })
        );
    }

    #[test]
    fn checked_sizing_rejects_arithmetic_before_allocation() {
        let bit_width = usize::BITS as usize;
        assert_eq!(
            state_len(bit_width),
            Err(CoreError::QubitCountTooLarge(bit_width))
        );
        assert_eq!(
            CoreError::QubitCountTooLarge(bit_width).code(),
            CoreErrorCode::InvalidInput
        );
        assert_eq!(
            CoreError::ResourceLimitExceeded {
                requested_bytes: 2,
                limit_bytes: 1,
            }
            .code(),
            CoreErrorCode::ResourceLimitExceeded
        );
        assert_eq!(
            CoreError::ResourceAllocationFailed {
                requested_bytes: 2,
                message: "test".to_owned(),
            }
            .code(),
            CoreErrorCode::ResourceAllocationFailed
        );
        assert_eq!(
            StateVectorSizing::checked(usize::BITS as usize - 1, Precision::F64),
            Err(CoreError::ResourceSizeOverflow {
                operation: "state_len * scalar_bytes"
            })
        );
        assert_eq!(
            StateVectorSizing::checked(usize::BITS as usize - 3, Precision::F32),
            Err(CoreError::ResourceSizeOverflow {
                operation: "state_len * logical_element_bytes"
            })
        );
        assert_eq!(
            ResourceEstimate::from_sizing(
                StateVectorSizing::checked(0, Precision::F32).unwrap(),
                &[usize::MAX, 1]
            ),
            Err(CoreError::ResourceSizeOverflow {
                operation: "temporary allocation peak sum"
            })
        );
        assert_eq!(
            ResourceEstimate::from_sizing(
                StateVectorSizing::checked(0, Precision::F32).unwrap(),
                &[usize::MAX - 7],
            ),
            Err(CoreError::ResourceSizeOverflow {
                operation: "persistent bytes + temporary peak bytes"
            })
        );
    }

    #[test]
    fn fallible_constructors_validate_before_copying() {
        assert_eq!(
            StateVector::try_from_f32_parts(&[1.0], &[]),
            Err(CoreError::InvalidInput(
                "statevector real and imaginary parts must have equal lengths"
            ))
        );
        assert_eq!(
            StateVector::try_from_f64_parts(&[1.0, 0.0, 0.0], &[0.0, 0.0, 0.0]),
            Err(CoreError::InvalidInput(
                "statevector parts length must be a non-zero power of two"
            ))
        );
        let bit_width = usize::BITS as usize;
        assert_eq!(
            StateVector::try_zero_with_precision(bit_width, Precision::F32),
            Err(CoreError::QubitCountTooLarge(bit_width))
        );
        assert_eq!(
            StateVector::try_basis(2, 4, Precision::F64),
            Err(CoreError::BasisIndexOutOfRange {
                index: 4,
                state_len: 4,
            })
        );
    }

    #[test]
    fn precision_tagged_parts_round_trip_immutably_and_mutably() {
        let mut f32_state = StateVector::try_zero_with_precision(1, Precision::F32).unwrap();
        match f32_state.parts_mut() {
            StateVectorPartsMut::F32 { re, im } => {
                re[1] = 0.25;
                im[1] = -0.5;
            }
            StateVectorPartsMut::F64 { .. } => panic!("expected f32 tagged storage"),
        }
        match f32_state.parts() {
            StateVectorParts::F32 { re, im } => {
                assert_eq!(re, &[1.0, 0.25]);
                assert_eq!(im, &[0.0, -0.5]);
            }
            StateVectorParts::F64 { .. } => panic!("expected f32 tagged storage"),
        }

        let mut f64_state = StateVector::try_zero_with_precision(1, Precision::F64).unwrap();
        match f64_state.parts_mut() {
            StateVectorPartsMut::F64 { re, im } => {
                re[1] = 0.125;
                im[1] = -0.25;
            }
            StateVectorPartsMut::F32 { .. } => panic!("expected f64 tagged storage"),
        }
        match f64_state.parts() {
            StateVectorParts::F64 { re, im } => {
                assert_eq!(re, &[1.0, 0.125]);
                assert_eq!(im, &[0.0, -0.25]);
            }
            StateVectorParts::F32 { .. } => panic!("expected f64 tagged storage"),
        }
    }

    #[test]
    fn logical_index_lane_round_trip_preserves_width_boundaries() {
        for value in [
            (1u64 << 31) - 1,
            1u64 << 31,
            (1u64 << 32) - 1,
            1u64 << 32,
            (1u64 << 63) - 1,
        ] {
            let lanes = split_logical_index(value);
            assert_eq!(join_logical_index(lanes.low, lanes.high), value);
        }
        assert_eq!(logical_qubit_mask(31).unwrap(), 1u64 << 31);
        assert_eq!(logical_qubit_mask(32).unwrap(), 1u64 << 32);
        assert_eq!(logical_qubit_mask(63).unwrap(), 1u64 << 63);
    }

    #[test]
    fn logical_state_len_rejects_only_unrepresentable_width() {
        assert_eq!(logical_state_len(31).unwrap(), 1u64 << 31);
        assert_eq!(logical_state_len(32).unwrap(), 1u64 << 32);
        assert_eq!(logical_state_len(63).unwrap(), 1u64 << 63);
        assert_eq!(
            logical_state_len(64),
            Err(CoreError::QubitCountTooLarge(64))
        );
    }
}
