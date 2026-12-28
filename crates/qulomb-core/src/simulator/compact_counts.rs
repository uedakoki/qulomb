//! Compact terminal native-counts producer and host bridge helpers.
//!
//! This module is intentionally internal.  It turns the backends' retained
//! dense counter implementation into the frozen C1 envelope, and it provides
//! the only bridge back to the legacy dense host boundary.  The bridge always
//! invokes the C1 decoder before using a payload-derived index.

use crate::{
    compact_counts::{
        CompactNativeCount, CompactNativeCounts, CompactNativeCountsMetadata,
        NativeCountsPrecision, NativeCountsStrategy, MAX_COMPACT_NATIVE_COUNT_ENTRIES,
    },
    error::CoreError,
    statevector::{state_len, try_reserve_vec, Precision},
};

fn compact_precision(precision: Precision) -> NativeCountsPrecision {
    match precision {
        Precision::F32 => NativeCountsPrecision::F32,
        Precision::F64 => NativeCountsPrecision::F64,
    }
}

fn expected_metadata(
    n_qubits: usize,
    precision: Precision,
    shots: usize,
) -> Result<CompactNativeCountsMetadata, CoreError> {
    let n_qubits = u16::try_from(n_qubits).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "compact native counts qubit width conversion failed".to_owned(),
        )
    })?;
    let shots = u64::try_from(shots).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "compact native counts requested-shot conversion failed".to_owned(),
        )
    })?;
    Ok(CompactNativeCountsMetadata {
        n_qubits,
        precision: compact_precision(precision),
        strategy: NativeCountsStrategy::Stochastic,
        shots,
    })
}

/// Encode a checked dense terminal sampler result with the frozen C1 layout.
///
/// The dense path remains available to callers, but only nonzero counters are
/// retained in the compact representation.  Entry-count admission happens
/// before allocating the compact entry table.
pub fn encode_dense_sample_counts(
    n_qubits: usize,
    precision: Precision,
    shots: usize,
    counts: &[u32],
) -> Result<Vec<u8>, CoreError> {
    encode_dense_sample_counts_with_entry_count(n_qubits, precision, shots, counts)
        .map(|(payload, _)| payload)
}

pub(super) fn encode_dense_sample_counts_with_entry_count(
    n_qubits: usize,
    precision: Precision,
    shots: usize,
    counts: &[u32],
) -> Result<(Vec<u8>, usize), CoreError> {
    let expected_len = state_len(n_qubits)?;
    if counts.len() != expected_len {
        return Err(CoreError::BackendExecutionFailed(format!(
            "native sample counts length {} does not match expected state length {expected_len}",
            counts.len()
        )));
    }
    let entry_count = counts.iter().filter(|&&count| count != 0).count();
    if entry_count > MAX_COMPACT_NATIVE_COUNT_ENTRIES {
        return Err(CoreError::CompactNativeCounts(
            crate::compact_counts::CompactNativeCountsError::EntryCountLimit {
                entry_count: entry_count as u64,
                maximum: MAX_COMPACT_NATIVE_COUNT_ENTRIES,
            },
        ));
    }
    let mut entries = try_reserve_vec::<CompactNativeCount>(entry_count)?;
    for (state_index, &count) in counts.iter().enumerate() {
        if count != 0 {
            entries.push(CompactNativeCount {
                state_index: u64::try_from(state_index).map_err(|_| {
                    CoreError::BackendExecutionFailed(
                        "compact native counts state-index conversion failed".to_owned(),
                    )
                })?,
                count: u64::from(count),
            });
        }
    }
    let payload = encode_compact_sample_entries(n_qubits, precision, shots, entries)?;
    Ok((payload, entry_count))
}

/// Encode already-compacted terminal sampler rows with the frozen C1 layout.
///
/// Backends that compact their dense counters before host readback use this
/// boundary after decoding their bounded row table.  `CompactNativeCounts`
/// remains the sole canonicality and shot-conservation validator; malformed
/// device rows are terminal rather than eligible for a dense or probability
/// fallback.
pub fn encode_compact_sample_entries(
    n_qubits: usize,
    precision: Precision,
    shots: usize,
    entries: Vec<CompactNativeCount>,
) -> Result<Vec<u8>, CoreError> {
    CompactNativeCounts::try_new(expected_metadata(n_qubits, precision, shots)?, entries)
        .and_then(|counts| counts.encode())
        .map_err(CoreError::CompactNativeCounts)
}

/// Decode a compact terminal sampler payload into the legacy dense host form.
///
/// The C1 decoder verifies the complete untrusted envelope, including ordered
/// entries and shot conservation, before this function allocates or indexes
/// the dense destination.  Backend payload corruption is terminal and is not
/// eligible for a probability-path fallback.
pub fn decode_dense_sample_counts(
    payload: &[u8],
    n_qubits: usize,
    precision: Precision,
    shots: usize,
) -> Result<Vec<u32>, CoreError> {
    let decoded = CompactNativeCounts::decode(payload).map_err(CoreError::CompactNativeCounts)?;
    let expected_metadata = expected_metadata(n_qubits, precision, shots)?;
    if decoded.metadata != expected_metadata {
        return Err(CoreError::BackendExecutionFailed(
            "compact native counts metadata does not match the sampler request".to_owned(),
        ));
    }
    let expected_len = state_len(n_qubits)?;
    let mut counts = try_reserve_vec::<u32>(expected_len)?;
    counts.resize(expected_len, 0);
    for entry in decoded.entries {
        write_dense_entry(&mut counts, entry)?;
    }
    Ok(counts)
}

fn write_dense_entry(counts: &mut [u32], entry: CompactNativeCount) -> Result<(), CoreError> {
    let state_index = usize::try_from(entry.state_index).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "compact native counts state index cannot be represented on this host".to_owned(),
        )
    })?;
    let count = u32::try_from(entry.count).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "compact native counts value cannot be represented by the legacy dense bridge"
                .to_owned(),
        )
    })?;
    let destination = counts.get_mut(state_index).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "validated compact native counts state index is outside the dense bridge".to_owned(),
        )
    })?;
    *destination = count;
    Ok(())
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(128)]
fn dense_entry_checks_narrowing_and_updates_only_selected_index() {
    let original: [u32; 4] = kani::any();
    let [key, count]: [u64; 2] = kani::any();
    let len: usize = kani::any();
    kani::assume(len <= original.len());
    let mut destination = original;
    let result = write_dense_entry(
        &mut destination[..len],
        CompactNativeCount {
            state_index: key,
            count,
        },
    );
    if count >= 1u64 << 32 || key >= len as u64 {
        assert!(matches!(result, Err(CoreError::BackendExecutionFailed(_))));
        assert!(destination == original);
        kani::cover!(count == 1u64 << 32 && key == 3 && len == 4);
        kani::cover!(count == 1 && key == 4 && len == 4);
    } else {
        assert!(result.is_ok());
        for i in 0..original.len() {
            assert!(
                destination[i] as u64
                    == if i as u64 == key {
                        count
                    } else {
                        original[i] as u64
                    }
            );
        }
        kani::cover!(count == (1u64 << 32) - 1 && key == 3 && len == 4);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{decode_dense_sample_counts, encode_dense_sample_counts};
    use crate::{error::CoreError, statevector::Precision};

    #[test]
    fn compact_bridge_round_trips_sparse_dense_counts() {
        let dense = vec![0, 2, 0, 5];
        let payload = encode_dense_sample_counts(2, Precision::F32, 7, &dense).unwrap();

        assert_eq!(
            decode_dense_sample_counts(&payload, 2, Precision::F32, 7).unwrap(),
            dense
        );
    }

    #[test]
    fn compact_bridge_rejects_corrupt_payload_before_dense_reconstruction() {
        let payload = encode_dense_sample_counts(2, Precision::F32, 7, &[0, 2, 0, 5]).unwrap();
        let truncated = &payload[..payload.len() - 1];

        assert!(matches!(
            decode_dense_sample_counts(truncated, 2, Precision::F32, 7),
            Err(CoreError::CompactNativeCounts(_))
        ));
    }
}
