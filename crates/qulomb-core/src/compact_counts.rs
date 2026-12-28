//! Versioned compact terminal native-counts envelope.
//!
//! This is an internal backend/host boundary, not a public QURI payload.

use thiserror::Error;

/// Magic bytes identifying a compact native-counts envelope.
pub const COMPACT_NATIVE_COUNTS_MAGIC: [u8; 4] = *b"QLNC";
/// The only compact native-counts envelope version accepted by this codec.
pub const COMPACT_NATIVE_COUNTS_VERSION: u8 = 1;
/// Maximum number of nonzero entries accepted from an untrusted payload.
pub const MAX_COMPACT_NATIVE_COUNT_ENTRIES: usize = 1 << 24;

const HEADER_LEN: usize = 32;
const CHECKSUM_LEN: usize = 4;
const U32_WIDTH: u8 = 4;
const U64_WIDTH: u8 = 8;
const MAX_QUBITS: u16 = 63;

/// Statevector precision recorded by a compact native-counts producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeCountsPrecision {
    /// Single precision statevector execution.
    F32,
    /// Double precision statevector execution.
    F64,
}

impl NativeCountsPrecision {
    const fn wire_value(self) -> u8 {
        match self {
            Self::F32 => 1,
            Self::F64 => 2,
        }
    }

    fn from_wire(value: u8) -> Result<Self, CompactNativeCountsError> {
        match value {
            1 => Ok(Self::F32),
            2 => Ok(Self::F64),
            _ => Err(CompactNativeCountsError::InvalidPrecision(value)),
        }
    }
}

/// Terminal-sampling strategy recorded by a compact native-counts producer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NativeCountsStrategy {
    /// Stochastic terminal native sampling.
    Stochastic,
}

impl NativeCountsStrategy {
    const fn wire_value(self) -> u8 {
        match self {
            Self::Stochastic => 1,
        }
    }

    fn from_wire(value: u8) -> Result<Self, CompactNativeCountsError> {
        match value {
            1 => Ok(Self::Stochastic),
            _ => Err(CompactNativeCountsError::InvalidStrategy(value)),
        }
    }
}

/// Metadata shared by every compact native-counts entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactNativeCountsMetadata {
    /// Width of the sampled computational-basis state.
    pub n_qubits: u16,
    /// Precision used by the statevector producer.
    pub precision: NativeCountsPrecision,
    /// Terminal sampling strategy used by the producer.
    pub strategy: NativeCountsStrategy,
    /// Requested terminal shot total.
    pub shots: u64,
}

/// One nonzero terminal state count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactNativeCount {
    /// Little-endian computational-basis state index.
    pub state_index: u64,
    /// Positive count for `state_index`.
    pub count: u64,
}

/// Decoded compact terminal native-counts envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactNativeCounts {
    /// Envelope metadata.
    pub metadata: CompactNativeCountsMetadata,
    /// Strictly state-index-ordered, nonzero counts.
    pub entries: Vec<CompactNativeCount>,
}

impl CompactNativeCounts {
    /// Construct a validated canonical native-counts value.
    ///
    /// # Errors
    ///
    /// Returns an error if metadata or entries cannot form a canonical
    /// terminal native-counts result.
    pub fn try_new(
        metadata: CompactNativeCountsMetadata,
        entries: Vec<CompactNativeCount>,
    ) -> Result<Self, CompactNativeCountsError> {
        validate_value(metadata, &entries)?;
        Ok(Self { metadata, entries })
    }

    /// Encode this value in the deterministic v1 envelope.
    ///
    /// # Errors
    ///
    /// Returns an error if this value has been constructed without
    /// [`Self::try_new`] and no longer satisfies the canonical invariants.
    pub fn encode(&self) -> Result<Vec<u8>, CompactNativeCountsError> {
        let summary = validate_value(self.metadata, &self.entries)?;
        let index_width = canonical_width(summary.previous.unwrap_or(0));
        let count_width = canonical_width(summary.max_count);
        let length = encoded_len(self.entries.len(), index_width, count_width)?;
        let mut result = Vec::new();
        result.try_reserve_exact(length).map_err(|_| {
            CompactNativeCountsError::AllocationRejected {
                requested_bytes: length,
            }
        })?;
        result.extend_from_slice(&COMPACT_NATIVE_COUNTS_MAGIC);
        result.push(COMPACT_NATIVE_COUNTS_VERSION);
        result.push(HEADER_LEN as u8);
        result.push(index_width);
        result.push(count_width);
        result.push(self.metadata.precision.wire_value());
        result.push(self.metadata.strategy.wire_value());
        result.extend_from_slice(&0u16.to_le_bytes());
        result.extend_from_slice(&self.metadata.n_qubits.to_le_bytes());
        result.extend_from_slice(&0u16.to_le_bytes());
        result.extend_from_slice(&(self.entries.len() as u64).to_le_bytes());
        result.extend_from_slice(&self.metadata.shots.to_le_bytes());
        debug_assert_eq!(result.len(), HEADER_LEN);
        for entry in &self.entries {
            write_width(&mut result, entry.state_index, index_width);
            write_width(&mut result, entry.count, count_width);
        }
        result.extend_from_slice(&crc32_ieee(&result).to_le_bytes());
        debug_assert_eq!(result.len(), length);
        Ok(result)
    }

    /// Decode and fully validate an untrusted v1 compact envelope.
    ///
    /// The header, exact length, checksum, metadata, and every entry are
    /// checked before allocation for decoded entries.  A malformed payload
    /// therefore never controls a host allocation or unchecked table access.
    ///
    /// # Errors
    ///
    /// Returns a typed error for every malformed or noncanonical envelope.
    pub fn decode(bytes: &[u8]) -> Result<Self, CompactNativeCountsError> {
        let Some((header, rest)) = bytes.split_first_chunk::<HEADER_LEN>() else {
            return Err(truncated_header(bytes.len()));
        };
        if rest.len() < CHECKSUM_LEN {
            return Err(truncated_header(bytes.len()));
        }
        let FrameLayout {
            metadata,
            entry_count,
            index_width,
            count_width,
        } = read_frame_layout(header, bytes.len())?;
        let checksum_start = bytes.len() - CHECKSUM_LEN;
        let expected_checksum = read_u32(bytes, checksum_start);
        if crc32_ieee(&bytes[..checksum_start]) != expected_checksum {
            return Err(CompactNativeCountsError::ChecksumMismatch);
        }
        validate_metadata(metadata)?;
        validate_table(bytes, metadata, entry_count, index_width, count_width)?;

        let allocation_bytes = entry_count
            .checked_mul(std::mem::size_of::<CompactNativeCount>())
            .ok_or(CompactNativeCountsError::LengthOverflow)?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(entry_count).map_err(|_| {
            CompactNativeCountsError::AllocationRejected {
                requested_bytes: allocation_bytes,
            }
        })?;
        entries.extend(read_entries(bytes, entry_count, index_width, count_width));
        Ok(Self { metadata, entries })
    }
}

struct FrameLayout {
    metadata: CompactNativeCountsMetadata,
    entry_count: usize,
    index_width: u8,
    count_width: u8,
}

fn truncated_header(actual: usize) -> CompactNativeCountsError {
    CompactNativeCountsError::Truncated {
        minimum: HEADER_LEN + CHECKSUM_LEN,
        actual,
    }
}

// The caller checked the fixed header and trailer fit. Read the untrusted
// header and prove the table and checksum extent before either is examined.
fn read_frame_layout(
    header: &[u8; HEADER_LEN],
    actual_len: usize,
) -> Result<FrameLayout, CompactNativeCountsError> {
    if header[..4] != COMPACT_NATIVE_COUNTS_MAGIC {
        return Err(CompactNativeCountsError::InvalidMagic);
    }
    if header[4] != COMPACT_NATIVE_COUNTS_VERSION {
        return Err(CompactNativeCountsError::UnsupportedVersion(header[4]));
    }
    if usize::from(header[5]) != HEADER_LEN {
        return Err(CompactNativeCountsError::InvalidHeaderLength(header[5]));
    }
    let index_width = header[6];
    let count_width = header[7];
    validate_width(index_width, "index")?;
    validate_width(count_width, "count")?;
    let precision = NativeCountsPrecision::from_wire(header[8])?;
    let strategy = NativeCountsStrategy::from_wire(header[9])?;
    if header[10..12] != [0, 0] || header[14..16] != [0, 0] {
        return Err(CompactNativeCountsError::NonzeroReservedBytes);
    }
    let n_qubits = read_u16(header, 12);
    let entry_count = read_u64(header, 16);
    let shots = read_u64(header, 24);
    let entry_count = checked_entry_count(entry_count)?;
    let expected_len = encoded_len(entry_count, index_width, count_width)?;
    if actual_len < expected_len {
        return Err(CompactNativeCountsError::Truncated {
            minimum: expected_len,
            actual: actual_len,
        });
    }
    if actual_len > expected_len {
        return Err(CompactNativeCountsError::TrailingBytes {
            expected: expected_len,
            actual: actual_len,
        });
    }
    let metadata = CompactNativeCountsMetadata {
        n_qubits,
        precision,
        strategy,
        shots,
    };
    Ok(FrameLayout {
        metadata,
        entry_count,
        index_width,
        count_width,
    })
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(64)]
fn compact_frame_header_matches_v1_and_diagnostic_order() {
    use CompactNativeCountsError::{
        EntryCountLimit, InvalidHeaderLength, InvalidMagic, InvalidPrecision, InvalidStrategy,
        InvalidWidth, NonzeroReservedBytes, TrailingBytes, Truncated, UnsupportedVersion,
    };
    let header: [u8; 32] = kani::any();
    let size: usize = kani::any();
    kani::assume(size >= 36);
    let [a, b, c, d, version, header_len, i, w, p, s, r0, r1, q0, q1, r2, r3, e0, e1, e2, e3, e4, e5, e6, e7, s0, s1, s2, s3, s4, s5, s6, s7] =
        header;
    let unsigned_le = |bytes: [u8; 8]| {
        bytes
            .into_iter()
            .rev()
            .fold(0u128, |n, byte| n * 256 + u128::from(byte))
    };
    let entries = unsigned_le([e0, e1, e2, e3, e4, e5, e6, e7]);
    let shots = unsigned_le([s0, s1, s2, s3, s4, s5, s6, s7]);
    let wire = 36 + entries * (u128::from(i) + u128::from(w));
    let capacity = 1u128 << 24;
    let expected = match (a, b, c, d, version, header_len, i, w, p, s) {
        (b'Q', b'L', b'N', b'C', 1, 32, 4 | 8, 4 | 8, 1 | 2, 1) => {
            if u32::from(r0) + u32::from(r1) + u32::from(r2) + u32::from(r3) != 0 {
                Some(NonzeroReservedBytes)
            } else if entries > capacity {
                Some(EntryCountLimit {
                    entry_count: entries as u64,
                    maximum: capacity as usize,
                })
            } else if (size as u128) < wire {
                Some(Truncated {
                    minimum: wire as usize,
                    actual: size,
                })
            } else if size as u128 != wire {
                Some(TrailingBytes {
                    expected: wire as usize,
                    actual: size,
                })
            } else {
                None
            }
        }
        (b'Q', b'L', b'N', b'C', 1, 32, 4 | 8, 4 | 8, 1 | 2, _) => Some(InvalidStrategy(s)),
        (b'Q', b'L', b'N', b'C', 1, 32, 4 | 8, 4 | 8, _, _) => Some(InvalidPrecision(p)),
        (b'Q', b'L', b'N', b'C', 1, 32, 4 | 8, _, _, _) => Some(InvalidWidth {
            field: "count",
            width: w,
        }),
        (b'Q', b'L', b'N', b'C', 1, 32, _, _, _, _) => Some(InvalidWidth {
            field: "index",
            width: i,
        }),
        (b'Q', b'L', b'N', b'C', 1, _, _, _, _, _) => Some(InvalidHeaderLength(header_len)),
        (b'Q', b'L', b'N', b'C', _, _, _, _, _, _) => Some(UnsupportedVersion(version)),
        _ => Some(InvalidMagic),
    };
    let actual = read_frame_layout(&header, size);
    if let Some(error) = expected {
        kani::cover!(matches!(error, EntryCountLimit { .. }) && size == 36);
        kani::cover!(matches!(error, InvalidWidth { field: "index", .. }) && !matches!(w, 4 | 8));
        assert!(matches!(actual, Err(e) if e == error));
    } else {
        kani::cover!(entries == capacity && i == 8 && w == 8);
        kani::cover!(size == 36 && q0 == 0 && q1 == 0 && p == 2);
        let n_qubits = u16::from(q0) + 256 * u16::from(q1);
        let precision = if p == 1 {
            NativeCountsPrecision::F32
        } else {
            NativeCountsPrecision::F64
        };
        assert!(matches!(actual, Ok(layout)
            if layout.entry_count as u128 == entries
                && layout.index_width == i && layout.count_width == w
                && layout.metadata.n_qubits == n_qubits
                && layout.metadata.precision == precision
                && layout.metadata.strategy == NativeCountsStrategy::Stochastic
                && layout.metadata.shots as u128 == shots
        ));
    }
}

/// Typed failures at the compact native-counts trust boundary.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum CompactNativeCountsError {
    /// The envelope magic does not identify this codec.
    #[error("compact native counts magic is invalid")]
    InvalidMagic,
    /// The envelope version is not supported.
    #[error("compact native counts version {0} is unsupported")]
    UnsupportedVersion(u8),
    /// The fixed v1 header length byte is invalid.
    #[error("compact native counts header length {0} is invalid")]
    InvalidHeaderLength(u8),
    /// A fixed-width entry field declares an invalid width.
    #[error("compact native counts {field} width {width} is invalid")]
    InvalidWidth {
        /// Field whose width is invalid.
        field: &'static str,
        /// Invalid declared width.
        width: u8,
    },
    /// Metadata declares an unsupported precision.
    #[error("compact native counts precision {0} is invalid")]
    InvalidPrecision(u8),
    /// Metadata declares an unsupported terminal strategy.
    #[error("compact native counts strategy {0} is invalid")]
    InvalidStrategy(u8),
    /// A reserved header byte is nonzero.
    #[error("compact native counts reserved header bytes must be zero")]
    NonzeroReservedBytes,
    /// Qubit metadata is outside the portable logical-index contract.
    #[error("compact native counts qubit width {0} is invalid")]
    InvalidQubitWidth(u16),
    /// The declared entry count exceeds the frozen decoder limit.
    #[error("compact native counts entry count {entry_count} exceeds maximum {maximum}")]
    EntryCountLimit {
        /// Declared or supplied number of entries.
        entry_count: u64,
        /// Frozen maximum accepted entries.
        maximum: usize,
    },
    /// Checked encoded-length arithmetic overflowed.
    #[error("compact native counts encoded length overflowed")]
    LengthOverflow,
    /// Payload is shorter than its header or declared exact length.
    #[error("compact native counts payload is truncated: need {minimum} bytes, got {actual}")]
    Truncated {
        /// Minimum required bytes.
        minimum: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// Payload contains bytes after its exact declared envelope.
    #[error("compact native counts payload has trailing bytes: expected {expected}, got {actual}")]
    TrailingBytes {
        /// Exact expected bytes.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// The CRC32-IEEE trailer does not cover the preceding bytes.
    #[error("compact native counts checksum mismatch")]
    ChecksumMismatch,
    /// A state index is outside the metadata state range.
    #[error("compact native counts state index {state_index} is outside {n_qubits} qubits")]
    StateIndexOutOfRange {
        /// Invalid state index.
        state_index: u64,
        /// Declared qubit width.
        n_qubits: u16,
    },
    /// Counts must be strictly positive.
    #[error("compact native counts entries must have positive counts")]
    ZeroCount,
    /// Entries are not strictly sorted by state index.
    #[error("compact native counts entries must be strictly ordered by state index")]
    NonCanonicalOrder,
    /// Header widths are not the required minimum representation.
    #[error("compact native counts {field} width is not canonical")]
    NonCanonicalWidth {
        /// Field whose width is over-wide.
        field: &'static str,
    },
    /// The checked sum of counts overflowed `u64`.
    #[error("compact native counts shot total overflowed")]
    CountTotalOverflow,
    /// The sum of entries does not equal requested shots.
    #[error("compact native counts entry total {actual} does not match shots {expected}")]
    ShotTotalMismatch {
        /// Requested shots recorded in metadata.
        expected: u64,
        /// Sum of entry counts.
        actual: u64,
    },
    /// A codec allocation failed after checked size validation.
    #[error("compact native counts allocation of {requested_bytes} bytes was rejected")]
    AllocationRejected {
        /// Bytes requested by the decoded entry vector.
        requested_bytes: usize,
    },
}

#[derive(Default)]
struct RowSummary {
    previous: Option<u64>,
    total: u64,
    max_count: u64,
}

impl RowSummary {
    fn add(self, n_qubits: u16, row: CompactNativeCount) -> Result<Self, CompactNativeCountsError> {
        validate_entry(n_qubits, self.previous, row)?;
        let total = self
            .total
            .checked_add(row.count)
            .ok_or(CompactNativeCountsError::CountTotalOverflow)?;
        Ok(Self {
            previous: Some(row.state_index),
            total,
            max_count: self.max_count.max(row.count),
        })
    }
}

fn summarize_rows(
    n_qubits: u16,
    mut rows: impl Iterator<Item = CompactNativeCount>,
) -> Result<RowSummary, CompactNativeCountsError> {
    rows.try_fold(RowSummary::default(), |summary, row| {
        summary.add(n_qubits, row)
    })
}

fn validate_value(
    metadata: CompactNativeCountsMetadata,
    entries: &[CompactNativeCount],
) -> Result<RowSummary, CompactNativeCountsError> {
    validate_metadata(metadata)?;
    if entries.len() > MAX_COMPACT_NATIVE_COUNT_ENTRIES {
        return Err(CompactNativeCountsError::EntryCountLimit {
            entry_count: entries.len() as u64,
            maximum: MAX_COMPACT_NATIVE_COUNT_ENTRIES,
        });
    }
    let summary = summarize_rows(metadata.n_qubits, entries.iter().copied())?;
    validate_total(metadata.shots, entries.len(), summary.total)?;
    Ok(summary)
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn validate_value_matches_two_row_sum() {
    use CompactNativeCountsError::{CountTotalOverflow, ShotTotalMismatch};

    let [a, b, shots]: [u64; 3] = kani::any();
    kani::assume(a > 0 && b > 0);
    let metadata = CompactNativeCountsMetadata {
        n_qubits: 1,
        precision: NativeCountsPrecision::F32,
        strategy: NativeCountsStrategy::Stochastic,
        shots,
    };
    let entries = [
        CompactNativeCount {
            state_index: 0,
            count: a,
        },
        CompactNativeCount {
            state_index: 1,
            count: b,
        },
    ];
    let result = validate_value(metadata, &entries);
    let sum = u128::from(a) + u128::from(b);
    match u64::try_from(sum) {
        Ok(total) if total == shots => {
            kani::cover!(shots == u64::MAX);
            assert!(result.is_ok());
        }
        Ok(total) => {
            kani::cover!(shots == 0);
            assert!(matches!(
                result, Err(ShotTotalMismatch { expected, actual })
                if expected == shots && actual == total
            ));
        }
        Err(_) => {
            kani::cover!(sum == u128::from(u64::MAX) + 1 && shots == u64::MAX);
            assert!(matches!(result, Err(CountTotalOverflow)));
        }
    }
}

#[cfg(kani)]
#[kani::proof]
fn row_summary_step_matches_wide_arithmetic() {
    use CompactNativeCountsError::{
        CountTotalOverflow, NonCanonicalOrder, StateIndexOutOfRange, ZeroCount,
    };

    let n: u16 = kani::any();
    kani::assume((1..=63).contains(&n));
    let previous: Option<u64> = kani::any();
    let [total, max_count, key, count]: [u64; 4] = kani::any();
    let summary = RowSummary {
        previous,
        total,
        max_count,
    };
    let result = summary.add(
        n,
        CompactNativeCount {
            state_index: key,
            count,
        },
    );
    let sum = u64::try_from(u128::from(total) + u128::from(count));
    match (count, previous < Some(key), key >> n, sum) {
        (0, _, _, _) => assert!(matches!(result, Err(ZeroCount))),
        (_, false, _, _) => assert!(matches!(result, Err(NonCanonicalOrder))),
        (_, _, 0, Err(_)) => assert!(matches!(result, Err(CountTotalOverflow))),
        (_, _, 0, Ok(expected)) => {
            kani::cover!(key == (1 << 63) - 1 && count == u64::MAX && n == 63);
            assert!(matches!(
                result,
                Ok(s) if s.previous == Some(key) && s.total == expected &&
                    s.max_count == if max_count < count { count } else { max_count }
            ));
        }
        _ => assert!(matches!(
            result,
            Err(StateIndexOutOfRange { state_index, n_qubits })
            if state_index == key && n_qubits == n
        )),
    }
    kani::cover!(key == 1 && n == 1 && previous.is_none() && total == u64::MAX && count == 1);
}

fn validate_metadata(
    metadata: CompactNativeCountsMetadata,
) -> Result<(), CompactNativeCountsError> {
    if metadata.n_qubits == 0 || metadata.n_qubits > MAX_QUBITS {
        return Err(CompactNativeCountsError::InvalidQubitWidth(
            metadata.n_qubits,
        ));
    }
    Ok(())
}

fn validate_table(
    bytes: &[u8],
    metadata: CompactNativeCountsMetadata,
    entry_count: usize,
    index_width: u8,
    count_width: u8,
) -> Result<(), CompactNativeCountsError> {
    let rows = read_entries(bytes, entry_count, index_width, count_width);
    let summary = summarize_rows(metadata.n_qubits, rows)?;
    // Accepted rows are strictly ordered, so the final index is the largest.
    if index_width != canonical_width(summary.previous.unwrap_or(0)) {
        return Err(CompactNativeCountsError::NonCanonicalWidth { field: "index" });
    }
    if count_width != canonical_width(summary.max_count) {
        return Err(CompactNativeCountsError::NonCanonicalWidth { field: "count" });
    }
    validate_total(metadata.shots, entry_count, summary.total)
}

// Both consumers require the already-checked v1 widths and frame length.
fn read_entries(
    bytes: &[u8],
    entry_count: usize,
    index_width: u8,
    count_width: u8,
) -> impl Iterator<Item = CompactNativeCount> + '_ {
    let step = usize::from(index_width) + usize::from(count_width);
    (0..entry_count).map(move |row| {
        let start = HEADER_LEN + row * step;
        CompactNativeCount {
            state_index: read_width(bytes, start, index_width),
            count: read_width(bytes, start + usize::from(index_width), count_width),
        }
    })
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(10)]
fn compact_rows_read_both_columns_at_the_v1_offsets() {
    // Three rows exercise arbitrary bytes across boundaries, not just offset 0.
    let bytes: [u8; 84] = kani::any();
    let rows: usize = kani::any();
    kani::assume(rows <= 3);
    let iw: u8 = if kani::any() { 4 } else { 8 };
    let cw: u8 = if kani::any() { 4 } else { 8 };
    let i = usize::from(iw);
    let c = usize::from(cw);
    let len = 36 + rows * (i + c);
    let mut observed = 0;
    for (row, actual) in read_entries(&bytes[..len], rows, iw, cw).enumerate() {
        let start = 32 + row * (i + c);
        let from_little_endian = |values: &[u8]| {
            values
                .iter()
                .rev()
                .fold(0u64, |a, v| (a << 8) | u64::from(*v))
        };
        assert!(actual.state_index == from_little_endian(&bytes[start..start + i]));
        assert!(actual.count == from_little_endian(&bytes[start + i..start + i + c]));
        observed += 1;
    }
    assert!(observed == rows);
    kani::cover!(observed == 3 && iw != cw);
}

fn validate_entry(
    n_qubits: u16,
    previous: Option<u64>,
    entry: CompactNativeCount,
) -> Result<(), CompactNativeCountsError> {
    if entry.count == 0 {
        return Err(CompactNativeCountsError::ZeroCount);
    }
    if previous.is_some_and(|prior| entry.state_index <= prior) {
        return Err(CompactNativeCountsError::NonCanonicalOrder);
    }
    let state_len = 1u64 << n_qubits;
    if entry.state_index >= state_len {
        return Err(CompactNativeCountsError::StateIndexOutOfRange {
            state_index: entry.state_index,
            n_qubits,
        });
    }
    Ok(())
}

#[cfg(kani)]
#[kani::proof]
fn validate_entry_matches_v1() {
    use CompactNativeCountsError::{NonCanonicalOrder, StateIndexOutOfRange, ZeroCount};

    let n_qubits: u16 = kani::any();
    kani::assume((1..=63).contains(&n_qubits));
    let previous: Option<u64> = kani::any();
    let state_index: u64 = kani::any();
    let count: u64 = kani::any();

    let entry = CompactNativeCount { state_index, count };
    let result = validate_entry(n_qubits, previous, entry);
    // None sorts before every Some; only the low n_qubits may be set.
    match (count, previous < Some(state_index), state_index >> n_qubits) {
        (0, _, _) => assert!(matches!(result, Err(ZeroCount))),
        (_, false, _) => assert!(matches!(result, Err(NonCanonicalOrder))),
        (_, _, 0) => assert!(result.is_ok()),
        _ => assert!(
            matches!(result, Err(StateIndexOutOfRange { state_index: i, n_qubits: n })
            if i == state_index && n == n_qubits)
        ),
    }

    kani::cover!(n_qubits == 1 && previous == Some(0) && state_index == 0 && count == 1);
    kani::cover!(n_qubits == 1 && previous == Some(2) && state_index == 2 && count == 0);
    kani::cover!(n_qubits == 1 && previous == Some(2) && state_index == 2 && count == 1);
    kani::cover!(
        n_qubits == 63 && previous.is_none() && state_index == (1 << 63) - 1 && count == u64::MAX
    );
    kani::cover!(n_qubits == 63 && previous.is_none() && state_index == 1 << 63 && count == 1);
}

fn validate_total(
    shots: u64,
    entry_count: usize,
    total: u64,
) -> Result<(), CompactNativeCountsError> {
    if total != shots {
        return Err(CompactNativeCountsError::ShotTotalMismatch {
            expected: shots,
            actual: total,
        });
    }
    if shots == 0 && entry_count != 0 {
        return Err(CompactNativeCountsError::ShotTotalMismatch {
            expected: 0,
            actual: total,
        });
    }
    Ok(())
}

fn checked_entry_count(value: u64) -> Result<usize, CompactNativeCountsError> {
    if value > MAX_COMPACT_NATIVE_COUNT_ENTRIES as u64 {
        return Err(CompactNativeCountsError::EntryCountLimit {
            entry_count: value,
            maximum: MAX_COMPACT_NATIVE_COUNT_ENTRIES,
        });
    }
    usize::try_from(value).map_err(|_| CompactNativeCountsError::LengthOverflow)
}

fn encoded_len(
    entry_count: usize,
    index_width: u8,
    count_width: u8,
) -> Result<usize, CompactNativeCountsError> {
    let row_width = usize::from(index_width)
        .checked_add(usize::from(count_width))
        .ok_or(CompactNativeCountsError::LengthOverflow)?;
    HEADER_LEN
        .checked_add(
            entry_count
                .checked_mul(row_width)
                .ok_or(CompactNativeCountsError::LengthOverflow)?,
        )
        .and_then(|value| value.checked_add(CHECKSUM_LEN))
        .ok_or(CompactNativeCountsError::LengthOverflow)
}

#[cfg(kani)]
#[kani::proof]
fn encoded_len_matches_v1() {
    let n: usize = kani::any();
    kani::assume(n <= 1 << 24);
    let index_width: u8 = if kani::any() { 4 } else { 8 };
    let count_width: u8 = if kani::any() { 4 } else { 8 };
    kani::cover!(n == 1 << 24 && index_width == 8 && count_width == 8);

    let expected = 36 + (n as u128) * (u128::from(index_width) + u128::from(count_width));
    assert!(matches!(encoded_len(n, index_width, count_width), Ok(len) if len as u128 == expected));
}

fn canonical_width(value: u64) -> u8 {
    if value <= u64::from(u32::MAX) {
        U32_WIDTH
    } else {
        U64_WIDTH
    }
}

fn validate_width(width: u8, field: &'static str) -> Result<(), CompactNativeCountsError> {
    if width == U32_WIDTH || width == U64_WIDTH {
        Ok(())
    } else {
        Err(CompactNativeCountsError::InvalidWidth { field, width })
    }
}

fn write_width(output: &mut Vec<u8>, value: u64, width: u8) {
    match width {
        U32_WIDTH => output.extend_from_slice(&(value as u32).to_le_bytes()),
        U64_WIDTH => output.extend_from_slice(&value.to_le_bytes()),
        _ => unreachable!("width was validated before encoding"),
    }
}

fn read_width(bytes: &[u8], offset: usize, width: u8) -> u64 {
    match width {
        U32_WIDTH => u64::from(read_u32(bytes, offset)),
        U64_WIDTH => read_u64(bytes, offset),
        _ => unreachable!("width was validated before table access"),
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(9)]
fn integer_field_matches_v1() {
    let value: u64 = kani::any();
    let fits = value < 1 << 32;
    assert!(canonical_width(value) == if fits { 4 } else { 8 });

    // A larger entry in the same column can force a small value to use eight bytes.
    let width = if fits && kani::any() { 4 } else { 8 };
    kani::cover!(width == 4 && value == (1 << 32) - 1);
    kani::cover!(width == 8 && value == 1 << 32);
    kani::cover!(width == 8 && value == 0);
    let mut bytes = Vec::with_capacity(9);
    bytes.push(0xa5);
    write_width(&mut bytes, value, width);
    assert!(bytes.len() == 1 + usize::from(width) && bytes[0] == 0xa5);
    let mut rest = value;
    for i in 1..=usize::from(width) {
        assert!(u64::from(bytes[i]) == rest % 256);
        rest /= 256;
    }
    assert!(read_width(&bytes, 1, width) == value);
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
        bytes[offset + 4],
        bytes[offset + 5],
        bytes[offset + 6],
        bytes[offset + 7],
    ])
}

fn crc32_byte(mut crc: u32, byte: u8) -> u32 {
    crc ^= u32::from(byte);
    for _ in 0..8 {
        crc = if crc & 1 == 0 {
            crc >> 1
        } else {
            (crc >> 1) ^ 0xedb8_8320
        };
    }
    crc
}

fn crc32_ieee(bytes: &[u8]) -> u32 {
    !bytes.iter().copied().fold(!0u32, crc32_byte)
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(9)]
fn crc32_ieee_matches_v1() {
    let bytes: [u8; 2] = kani::any();
    // Use the normal polynomial with explicit input and output reflection.
    let mut remainder = u32::MAX;
    for byte in bytes {
        remainder ^= u32::from(byte.reverse_bits()) << 24;
        for _ in 0..8 {
            let top = remainder >> 31;
            remainder <<= 1;
            if top != 0 {
                remainder ^= 0x04c1_1db7;
            }
        }
    }
    assert!(crc32_ieee(&bytes) == !remainder.reverse_bits());
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(9)]
fn crc32_ieee_byte_preserves_arbitrary_reflected_remainder() {
    let seed: u32 = kani::any();
    let byte: u8 = kani::any();
    let mut normal = seed.reverse_bits() ^ (u32::from(byte.reverse_bits()) << 24);
    for _ in 0..8 {
        let top = normal >> 31;
        normal <<= 1;
        if top != 0 {
            normal ^= 0x04c1_1db7;
        }
    }
    assert!(crc32_byte(seed, byte).reverse_bits() == normal);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn metadata(shots: u64) -> CompactNativeCountsMetadata {
        CompactNativeCountsMetadata {
            n_qubits: 4,
            precision: NativeCountsPrecision::F32,
            strategy: NativeCountsStrategy::Stochastic,
            shots,
        }
    }

    fn packet(entries: &[(u64, u64)], shots: u64) -> Vec<u8> {
        CompactNativeCounts::try_new(
            metadata(shots),
            entries
                .iter()
                .map(|&(state_index, count)| CompactNativeCount { state_index, count })
                .collect(),
        )
        .unwrap()
        .encode()
        .unwrap()
    }

    fn rewrite_checksum(bytes: &mut [u8]) {
        let checksum_offset = bytes.len() - CHECKSUM_LEN;
        let checksum = crc32_ieee(&bytes[..checksum_offset]).to_le_bytes();
        bytes[checksum_offset..].copy_from_slice(&checksum);
    }

    #[test]
    fn crc32_ieee_check_values() {
        assert_eq!(crc32_ieee(b""), 0);
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn canonical_zero_one_and_many_entry_round_trips_are_deterministic() {
        for (entries, shots) in [(&[][..], 0), (&[(3, 7)][..], 7), (&[(1, 2), (8, 5)][..], 7)] {
            let encoded = packet(entries, shots);
            let decoded = CompactNativeCounts::decode(&encoded).unwrap();
            assert_eq!(decoded.encode().unwrap(), encoded);
            assert_eq!(CompactNativeCounts::decode(&encoded).unwrap(), decoded);
        }
    }

    #[test]
    fn canonical_layout_freezes_little_endian_minimal_width_header() {
        let encoded = packet(&[(1, 2), (8, 5)], 7);
        assert_eq!(&encoded[..4], b"QLNC");
        assert_eq!(encoded[4], 1);
        assert_eq!(encoded[5], 32);
        assert_eq!(&encoded[6..10], &[4, 4, 1, 1]);
        assert_eq!(&encoded[12..14], &4u16.to_le_bytes());
        assert_eq!(&encoded[16..24], &2u64.to_le_bytes());
        assert_eq!(&encoded[24..32], &7u64.to_le_bytes());
        assert_eq!(encoded.len(), 52);
    }

    #[test]
    fn compact_frame_length_boundaries() {
        // Exercise the decoder's arithmetic without allocating the table.
        let max = checked_entry_count(MAX_COMPACT_NATIVE_COUNT_ENTRIES as u64).unwrap();
        assert_eq!(encoded_len(0, 4, 4), Ok(36));
        assert_eq!(encoded_len(max, 4, 8), Ok(201_326_628));
        assert_eq!(encoded_len(max, 8, 8), Ok(268_435_492));
    }

    #[test]
    fn rejects_malformed_header_and_exact_length_failures() {
        let encoded = packet(&[(1, 1)], 1);
        assert!(matches!(
            CompactNativeCounts::decode(&encoded[..20]),
            Err(CompactNativeCountsError::Truncated { .. })
        ));
        let mut bad_magic = encoded.clone();
        bad_magic[0] = 0;
        assert_eq!(
            CompactNativeCounts::decode(&bad_magic),
            Err(CompactNativeCountsError::InvalidMagic)
        );
        let mut bad_version = encoded.clone();
        bad_version[4] = 2;
        assert_eq!(
            CompactNativeCounts::decode(&bad_version),
            Err(CompactNativeCountsError::UnsupportedVersion(2))
        );
        assert!(matches!(
            CompactNativeCounts::decode(&encoded[..encoded.len() - 1]),
            Err(CompactNativeCountsError::Truncated { .. })
        ));
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(matches!(
            CompactNativeCounts::decode(&trailing),
            Err(CompactNativeCountsError::TrailingBytes { .. })
        ));
    }

    #[test]
    fn rejects_checksum_metadata_width_and_oversize_before_table_allocation() {
        let encoded = packet(&[(1, 1)], 1);
        let mut checksum = encoded.clone();
        checksum[32] ^= 1;
        assert_eq!(
            CompactNativeCounts::decode(&checksum),
            Err(CompactNativeCountsError::ChecksumMismatch)
        );
        let mut width = encoded.clone();
        width[6] = 3;
        assert!(matches!(
            CompactNativeCounts::decode(&width),
            Err(CompactNativeCountsError::InvalidWidth { .. })
        ));
        let mut oversized = encoded;
        oversized[16..24]
            .copy_from_slice(&((MAX_COMPACT_NATIVE_COUNT_ENTRIES as u64) + 1).to_le_bytes());
        assert!(matches!(
            CompactNativeCounts::decode(&oversized),
            Err(CompactNativeCountsError::EntryCountLimit { .. })
        ));
        let mut precision = packet(&[(1, 1)], 1);
        precision[8] = 0;
        rewrite_checksum(&mut precision);
        assert_eq!(
            CompactNativeCounts::decode(&precision),
            Err(CompactNativeCountsError::InvalidPrecision(0))
        );
        let mut reserved = packet(&[(1, 1)], 1);
        reserved[10] = 1;
        rewrite_checksum(&mut reserved);
        assert_eq!(
            CompactNativeCounts::decode(&reserved),
            Err(CompactNativeCountsError::NonzeroReservedBytes)
        );
    }

    #[test]
    fn rejects_unsorted_duplicate_zero_and_out_of_range_entries_after_checksum_validation() {
        let mut unsorted = packet(&[(1, 1), (8, 2)], 3);
        unsorted[32..36].copy_from_slice(&8u32.to_le_bytes());
        unsorted[40..44].copy_from_slice(&1u32.to_le_bytes());
        rewrite_checksum(&mut unsorted);
        assert_eq!(
            CompactNativeCounts::decode(&unsorted),
            Err(CompactNativeCountsError::NonCanonicalOrder)
        );

        let mut duplicate = packet(&[(1, 1), (8, 2)], 3);
        duplicate[40..44].copy_from_slice(&1u32.to_le_bytes());
        rewrite_checksum(&mut duplicate);
        assert_eq!(
            CompactNativeCounts::decode(&duplicate),
            Err(CompactNativeCountsError::NonCanonicalOrder)
        );

        let mut zero = packet(&[(1, 1)], 1);
        zero[36..40].copy_from_slice(&0u32.to_le_bytes());
        rewrite_checksum(&mut zero);
        assert_eq!(
            CompactNativeCounts::decode(&zero),
            Err(CompactNativeCountsError::ZeroCount)
        );

        let mut range = packet(&[(1, 1)], 1);
        range[32..36].copy_from_slice(&16u32.to_le_bytes());
        rewrite_checksum(&mut range);
        assert!(matches!(
            CompactNativeCounts::decode(&range),
            Err(CompactNativeCountsError::StateIndexOutOfRange { .. })
        ));
    }

    #[test]
    fn rejects_noncanonical_width_and_shot_total_and_detects_source_overflow() {
        let mut overwide = packet(&[(1, 1)], 1);
        overwide[6] = 8;
        let row_start = HEADER_LEN;
        overwide.splice(row_start + 4..row_start + 4, [0, 0, 0, 0]);
        rewrite_checksum(&mut overwide);
        assert_eq!(
            CompactNativeCounts::decode(&overwide),
            Err(CompactNativeCountsError::NonCanonicalWidth { field: "index" })
        );

        let mut total = packet(&[(1, 1)], 1);
        total[24..32].copy_from_slice(&2u64.to_le_bytes());
        rewrite_checksum(&mut total);
        assert_eq!(
            CompactNativeCounts::decode(&total),
            Err(CompactNativeCountsError::ShotTotalMismatch {
                expected: 2,
                actual: 1
            })
        );

        assert_eq!(
            CompactNativeCounts::try_new(
                metadata(u64::MAX),
                vec![
                    CompactNativeCount {
                        state_index: 1,
                        count: u64::MAX
                    },
                    CompactNativeCount {
                        state_index: 2,
                        count: 1
                    },
                ],
            ),
            Err(CompactNativeCountsError::CountTotalOverflow)
        );
    }

    #[test]
    fn rejects_invalid_zero_shot_shape_and_values_that_need_u64_widths_round_trip() {
        assert!(matches!(
            CompactNativeCounts::try_new(
                metadata(0),
                vec![CompactNativeCount {
                    state_index: 1,
                    count: 1
                }],
            ),
            Err(CompactNativeCountsError::ShotTotalMismatch { .. })
        ));
        let encoded = CompactNativeCounts::try_new(
            CompactNativeCountsMetadata {
                n_qubits: 63,
                ..metadata((u32::MAX as u64) + 2)
            },
            vec![CompactNativeCount {
                state_index: (u32::MAX as u64) + 1,
                count: (u32::MAX as u64) + 2,
            }],
        )
        .unwrap()
        .encode()
        .unwrap();
        assert_eq!(&encoded[6..8], &[8, 8]);
        assert_eq!(
            CompactNativeCounts::decode(&encoded)
                .unwrap()
                .encode()
                .unwrap(),
            encoded
        );
    }

    #[test]
    fn seeded_bounded_payload_mutations_return_errors_without_panicking() {
        let canonical = packet(&[(1, 1), (8, 2)], 3);
        for seed in 0..64_usize {
            let mut payload = canonical.clone();
            match seed % 3 {
                0 => {
                    payload.truncate(seed % payload.len());
                }
                1 => payload.push(seed as u8),
                _ => {
                    let byte = seed % (payload.len() - CHECKSUM_LEN);
                    payload[byte] ^= 0x01;
                }
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                CompactNativeCounts::decode(&payload)
            }));
            assert!(result.is_ok(), "seed {seed} panicked");
            assert!(result.unwrap().is_err(), "seed {seed} was accepted");
        }
    }

    #[test]
    fn opt_in_stress_payload_mutations_return_errors_without_panicking() {
        if std::env::var("QULOMB_STRESS").ok().as_deref() != Some("1") {
            return;
        }
        let canonical = packet(&[(1, 1), (8, 2)], 3);
        for seed in 0..1024_usize {
            let mut payload = canonical.clone();
            match seed % 3 {
                0 => {
                    payload.truncate(seed % payload.len());
                }
                1 => payload.push(seed as u8),
                _ => {
                    let byte = seed % (payload.len() - CHECKSUM_LEN);
                    payload[byte] ^= 0x01;
                }
            }
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                CompactNativeCounts::decode(&payload)
            }));
            assert!(result.is_ok(), "seed {seed} panicked");
            assert!(result.unwrap().is_err(), "seed {seed} was accepted");
        }
    }
}
