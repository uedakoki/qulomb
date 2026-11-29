//! Metal host payload validation and materialization boundary.

use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::prelude::*;

use crate::{
    compact_counts::{
        CompactNativeCount, CompactNativeCountsError, MAX_COMPACT_NATIVE_COUNT_ENTRIES,
    },
    error::CoreError,
    statevector::{state_len, try_reserve_vec},
};

use super::{
    resource::{COMPACT_SAMPLE_METADATA_WORDS, COMPACT_SAMPLE_ROW_WORDS, MAX_NATIVE_IDEAL_SHOTS},
    runtime::backend_panic_error,
};

pub(super) fn decode_shot_metadata(metadata: &[u32], shots: usize) -> Result<usize, CoreError> {
    if metadata.len() != 4 {
        return Err(CoreError::BackendExecutionFailed(
            "metal shot metadata has an inconsistent shape".to_owned(),
        ));
    }
    if metadata[0] != 0 {
        let message = match metadata[0] {
            1 => "metal measurement reported an invalid probability",
            2 => "metal aggregation row layout is inconsistent",
            3 => "metal aggregation row count overflowed its two-lane representation",
            4 => "metal aggregation count overflowed its two-lane representation",
            5 => "metal measurement reported a non-finite or non-positive total probability",
            6 => "metal measurement did not select a positive-probability outcome",
            7 => "metal measurement selected an invalid collapse norm",
            _ => "metal shot execution reported an unknown status",
        };
        return Err(CoreError::BackendExecutionFailed(message.to_owned()));
    }
    if metadata[3] != 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal shot metadata reserved lane is non-zero".to_owned(),
        ));
    }
    let row_count_u64 = u64::from(metadata[1]) | (u64::from(metadata[2]) << 32);
    let row_count = usize::try_from(row_count_u64).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "metal aggregation row count is not representable on the host".to_owned(),
        )
    })?;
    if row_count > shots || (shots != 0 && row_count == 0) {
        return Err(CoreError::BackendExecutionFailed(
            "metal aggregation row count is inconsistent with shots".to_owned(),
        ));
    }
    Ok(row_count)
}

pub(super) fn decode_sparse_shot_counts(
    values: &[u32],
    row_count: usize,
    row_words: usize,
    limbs: usize,
    n_clbits: usize,
    shots: usize,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    let expected_row_words = limbs
        .checked_mul(2)
        .and_then(|words| words.checked_add(2))
        .ok_or(CoreError::BackendExecutionFailed(
            "metal aggregation row layout overflowed".to_owned(),
        ))?;
    let expected_elements =
        row_count
            .checked_mul(row_words)
            .ok_or(CoreError::BackendExecutionFailed(
                "metal aggregation payload shape overflowed".to_owned(),
            ))?;
    if row_words != expected_row_words || values.len() != expected_elements {
        return Err(CoreError::BackendExecutionFailed(
            "metal aggregation payload has an inconsistent row layout".to_owned(),
        ));
    }
    let mut result = Vec::new();
    let result_bytes = row_count
        .checked_mul(std::mem::size_of::<(Vec<u64>, usize)>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "metal aggregation result reservation",
        })?;
    result
        .try_reserve(row_count)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: result_bytes,
            message: error.to_string(),
        })?;
    let mut total_count = 0usize;
    let mut seen_keys: Vec<Vec<u64>> = Vec::new();
    seen_keys
        .try_reserve(row_count)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: result_bytes,
            message: error.to_string(),
        })?;
    for row in 0..row_count {
        let base = row * row_words;
        let mut key = Vec::new();
        let key_bytes = limbs.checked_mul(std::mem::size_of::<u64>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "metal aggregation key reservation",
            },
        )?;
        key.try_reserve(limbs)
            .map_err(|error| CoreError::ResourceAllocationFailed {
                requested_bytes: key_bytes,
                message: error.to_string(),
            })?;
        for limb in 0..limbs {
            key.push(
                u64::from(values[base + limb * 2]) | (u64::from(values[base + limb * 2 + 1]) << 32),
            );
        }
        if seen_keys.iter().any(|existing| existing == &key) {
            return Err(CoreError::BackendExecutionFailed(
                "metal aggregation contains duplicate keys".to_owned(),
            ));
        }
        seen_keys.push(key.clone());
        let count_u64 = u64::from(values[base + row_words - 2])
            | (u64::from(values[base + row_words - 1]) << 32);
        let count = usize::try_from(count_u64).map_err(|_| {
            CoreError::BackendExecutionFailed(
                "metal aggregation count is not representable on the host".to_owned(),
            )
        })?;
        if count == 0 || count > shots {
            return Err(CoreError::BackendExecutionFailed(
                "metal aggregation row has an inconsistent count".to_owned(),
            ));
        }
        total_count = total_count
            .checked_add(count)
            .ok_or(CoreError::BackendExecutionFailed(
                "metal aggregation count sum overflowed".to_owned(),
            ))?;
        result.push((key, count));
    }
    if total_count != shots {
        return Err(CoreError::BackendExecutionFailed(
            "metal aggregation count sum mismatch".to_owned(),
        ));
    }
    if limbs != 0 && n_clbits % 64 != 0 {
        let valid = (1u64 << (n_clbits % 64)) - 1;
        if result
            .iter()
            .any(|(key, _)| key.last().copied().unwrap_or(0) & !valid != 0)
        {
            return Err(CoreError::BackendExecutionFailed(
                "metal aggregation key has high unused bits".to_owned(),
            ));
        }
    }
    Ok(result)
}

pub(super) fn decode_compact_sample_metadata(
    metadata: &[u32],
    row_capacity: usize,
    shots: usize,
) -> Result<usize, CoreError> {
    if metadata.len() != COMPACT_SAMPLE_METADATA_WORDS {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample metadata has an inconsistent shape".to_owned(),
        ));
    }
    if metadata[0] != 0 {
        if metadata[0] == 1 && row_capacity == MAX_COMPACT_NATIVE_COUNT_ENTRIES {
            return Err(CoreError::CompactNativeCounts(
                CompactNativeCountsError::EntryCountLimit {
                    entry_count: (MAX_COMPACT_NATIVE_COUNT_ENTRIES as u64) + 1,
                    maximum: MAX_COMPACT_NATIVE_COUNT_ENTRIES,
                },
            ));
        }
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample producer reported an unknown status".to_owned(),
        ));
    }
    if metadata[3] != 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample metadata reserved lane is non-zero".to_owned(),
        ));
    }
    let row_count_u64 = u64::from(metadata[1]) | (u64::from(metadata[2]) << 32);
    let row_count = usize::try_from(row_count_u64).map_err(|_| {
        CoreError::BackendExecutionFailed(
            "metal compact sample row count is not representable on the host".to_owned(),
        )
    })?;
    if row_count > row_capacity || row_count > shots || row_count > MAX_COMPACT_NATIVE_COUNT_ENTRIES
    {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample row count is inconsistent with its request".to_owned(),
        ));
    }
    if shots != 0 && row_count == 0 {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample row count is zero for positive shots".to_owned(),
        ));
    }
    Ok(row_count)
}

pub(super) fn decode_compact_sample_rows(
    values: &[u32],
    row_count: usize,
) -> Result<Vec<CompactNativeCount>, CoreError> {
    let expected_values =
        row_count
            .checked_mul(COMPACT_SAMPLE_ROW_WORDS)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "compact native counts row value count",
            })?;
    if values.len() != expected_values {
        return Err(CoreError::BackendExecutionFailed(
            "metal compact sample rows have an inconsistent shape".to_owned(),
        ));
    }
    let mut entries = try_reserve_vec::<CompactNativeCount>(row_count)?;
    for row in values.chunks_exact(COMPACT_SAMPLE_ROW_WORDS) {
        entries.push(CompactNativeCount {
            state_index: u64::from(row[0]),
            count: u64::from(row[1]),
        });
    }
    Ok(entries)
}

pub(super) fn validate_sample_counts_readback(
    counts: &[u32],
    shots: usize,
) -> Result<(), CoreError> {
    let total = checked_sample_count_total(counts.iter().copied().map(u64::from))?;
    if total
        != u64::try_from(shots).map_err(|_| {
            backend_panic_error("metal sample counts requested-shot conversion failed")
        })?
    {
        return Err(backend_panic_error(
            "metal sample counts readback total does not match requested shots",
        ));
    }
    Ok(())
}

pub(super) fn checked_sample_count_total<I>(counts: I) -> Result<u64, CoreError>
where
    I: IntoIterator<Item = u64>,
{
    counts.into_iter().try_fold(0u64, |total, count| {
        total
            .checked_add(count)
            .ok_or_else(|| backend_panic_error("metal sample counts readback total overflowed"))
    })
}

pub(super) fn checked_ideal_counts_len(n_qubits: usize, shots: usize) -> Result<usize, CoreError> {
    // State-length representability is an invalid-input check and therefore
    // precedes the f32 weighted-count capability boundary below. Keep this
    // numerical seam independent from native stochastic-count admission.
    let len = state_len(n_qubits)?;
    if shots > MAX_NATIVE_IDEAL_SHOTS {
        return Err(CoreError::UnsupportedCapability(
            "native ideal counts require shots <= 16777216",
        ));
    }
    Ok(len)
}

pub(super) fn try_copy_readback<T: Copy>(values: &[T]) -> Result<Vec<T>, CoreError> {
    try_copy_readback_with_capacity(values, values.len())
}

pub(super) fn try_copy_readback_with_capacity<T: Copy>(
    values: &[T],
    capacity: usize,
) -> Result<Vec<T>, CoreError> {
    let mut copied = try_reserve_vec::<T>(capacity.max(values.len()))?;
    copied.extend_from_slice(values);
    Ok(copied)
}

pub(super) fn try_copy_f32_as_f64(values: &[f32]) -> Result<Vec<f64>, CoreError> {
    let mut copied = try_reserve_vec::<f64>(values.len())?;
    for &value in values {
        copied.push(f64::from(value));
    }
    Ok(copied)
}

pub(super) fn checked_readback<'a, T: CubeElement>(
    bytes: &'a [u8],
    expected_elements: usize,
    context: &'static str,
) -> Result<&'a [T], CoreError> {
    let expected_bytes = expected_elements
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "readback element count * element size",
        })?;
    if bytes.len() != expected_bytes {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback returned {} bytes; expected {expected_bytes}",
            bytes.len()
        )));
    }
    if (bytes.as_ptr() as usize) % std::mem::align_of::<T>() != 0 {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback is not aligned for {}",
            T::type_name()
        )));
    }
    let values = catch_unwind(AssertUnwindSafe(|| T::from_bytes(bytes)))
        .map_err(|_| backend_panic_error("metal readback decoding failed"))?;
    if values.len() != expected_elements {
        return Err(CoreError::BackendExecutionFailed(format!(
            "metal {context} readback returned {} elements; expected {expected_elements}",
            values.len()
        )));
    }
    Ok(values)
}
