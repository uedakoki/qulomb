use std::fmt;

use thiserror::Error;

use crate::compact_counts::CompactNativeCountsError;

/// Stable discriminator for errors returned by the core.
///
/// This enum deliberately describes the validation/runtime boundary rather
/// than the human-readable detail carried by [`CoreError`].  Consumers which
/// need to translate errors across a language boundary can therefore match on
/// this value without parsing an error string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoreErrorCode {
    /// The request contains an invalid value or shape.
    InvalidInput,
    /// The requested precision or capability is not supported.
    UnsupportedCapability,
    /// The request exceeds an explicitly supplied resource limit.
    ResourceLimitExceeded,
    /// Allocation failed after preflight validation succeeded.
    ResourceAllocationFailed,
    /// The requested runtime device is unavailable.
    DeviceUnavailable,
    /// The backend reported an execution failure.
    BackendExecutionFailed,
}

impl CoreErrorCode {
    /// Return the stable identifier used across language boundaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidInput => "invalid_input",
            Self::UnsupportedCapability => "unsupported_capability",
            Self::ResourceLimitExceeded => "resource_limit_exceeded",
            Self::ResourceAllocationFailed => "resource_allocation_failed",
            Self::DeviceUnavailable => "device_unavailable",
            Self::BackendExecutionFailed => "backend_execution_failed",
        }
    }
}

impl fmt::Display for CoreErrorCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Stable discriminator for capability errors that callers may handle
/// programmatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnsupportedCapabilityCode {
    /// Native Metal sampler counts cannot represent statevectors wider than
    /// the backend's explicit f32 native state-size contract.
    NativeSamplerCountsQubitLimit,
}

impl UnsupportedCapabilityCode {
    /// Return the stable identifier used across language boundaries.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NativeSamplerCountsQubitLimit => "native_sampler_counts_qubit_limit",
        }
    }
}

impl fmt::Display for UnsupportedCapabilityCode {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Errors returned by the simulator core.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum CoreError {
    /// A caller-provided payload has an invalid shape or value.
    #[error("invalid input: {0}")]
    InvalidInput(&'static str),
    /// The circuit width must be positive.
    #[error("n_qubits must be positive")]
    InvalidQubitCount,
    /// A statevector length cannot be represented for the requested circuit width.
    #[error("qubit count is too large for this platform: {0}")]
    QubitCountTooLarge(usize),
    /// A checked resource-size calculation overflowed.
    #[error("resource size arithmetic overflow: {operation}")]
    ResourceSizeOverflow {
        /// Name of the arithmetic operation which overflowed.
        operation: &'static str,
    },
    /// A qubit mask cannot be represented for the requested index.
    #[error("qubit index is too large for this platform: {0}")]
    QubitIndexTooLarge(usize),
    /// A qubit index is outside the circuit width.
    #[error("qubit index out of range: {0}")]
    QubitOutOfRange(usize),
    /// A computational basis index is outside the statevector.
    #[error("basis index {index} is outside statevector length {state_len}")]
    BasisIndexOutOfRange {
        /// Requested computational basis index.
        index: usize,
        /// Statevector length for the requested qubit count.
        state_len: usize,
    },
    /// A `CNOT` gate cannot use the same control and target.
    #[error("control and target must differ")]
    InvalidCnot,
    /// A `CZ` gate cannot use the same control and target.
    #[error("control and target must differ")]
    InvalidCz,
    /// A `SWAP` gate cannot use the same target twice.
    #[error("swap targets must differ")]
    InvalidSwap,
    /// A `TOFFOLI` gate requires three distinct qubits.
    #[error("toffoli qubits must be distinct")]
    InvalidToffoli,
    /// A scalar gate parameter is not finite.
    #[error("{0} must be finite")]
    InvalidGateParameter(&'static str),
    /// A `UnitaryMatrix` payload is invalid.
    #[error("{0}")]
    InvalidUnitaryMatrix(&'static str),
    /// A requested execution device is unavailable.
    #[error("device unavailable: {0}")]
    DeviceUnavailable(&'static str),
    /// A requested execution device is not supported.
    #[error("unsupported device: {0}")]
    UnsupportedDevice(String),
    /// A requested execution precision is not supported.
    #[error("unsupported precision: {0}")]
    UnsupportedPrecision(String),
    /// A requested capability is outside the public execution contract.
    #[error("unsupported capability: {0}")]
    UnsupportedCapability(&'static str),
    /// A requested capability is outside the public execution contract and
    /// carries a stable discriminator for structured handling.
    #[error("unsupported capability: {message}")]
    UnsupportedCapabilityWithCode {
        /// Stable discriminator for this capability boundary.
        code: UnsupportedCapabilityCode,
        /// Human-readable detail retained for diagnostics and compatibility.
        message: &'static str,
    },
    /// A requested allocation or estimated live-memory peak exceeds the
    /// caller-provided limit. This is returned during preflight, before any
    /// request-owned allocation is attempted.
    #[error(
        "resource limit exceeded: requested {requested_bytes} bytes, limit {limit_bytes} bytes"
    )]
    ResourceLimitExceeded {
        /// Requested bytes as defined by the execution request.
        requested_bytes: usize,
        /// Maximum bytes accepted by the caller/backend.
        limit_bytes: usize,
    },
    /// Allocation failed after all checked validation and resource checks.
    #[error("resource allocation failed for {requested_bytes} bytes: {message}")]
    ResourceAllocationFailed {
        /// Number of bytes requested from the allocator.
        requested_bytes: usize,
        /// Allocator/backend diagnostic.
        message: String,
    },
    /// Backend execution failed after validation completed.
    #[error("backend execution failed: {0}")]
    BackendExecutionFailed(String),
    /// A compact native-counts payload failed its trusted bridge validation.
    #[error("compact native counts validation failed: {0}")]
    CompactNativeCounts(CompactNativeCountsError),
}

impl CoreError {
    /// Return the stable category for this error.
    #[must_use]
    pub const fn code(&self) -> CoreErrorCode {
        match self {
            Self::InvalidInput(_)
            | Self::InvalidQubitCount
            | Self::QubitOutOfRange(_)
            | Self::BasisIndexOutOfRange { .. }
            | Self::InvalidCnot
            | Self::InvalidCz
            | Self::InvalidSwap
            | Self::InvalidToffoli
            | Self::InvalidGateParameter(_)
            | Self::InvalidUnitaryMatrix(_) => CoreErrorCode::InvalidInput,
            Self::QubitCountTooLarge(_)
            | Self::QubitIndexTooLarge(_)
            | Self::ResourceSizeOverflow { .. } => CoreErrorCode::InvalidInput,
            Self::UnsupportedPrecision(_)
            | Self::UnsupportedCapability(_)
            | Self::UnsupportedCapabilityWithCode { .. } => CoreErrorCode::UnsupportedCapability,
            Self::ResourceLimitExceeded { .. } => CoreErrorCode::ResourceLimitExceeded,
            Self::ResourceAllocationFailed { .. } => CoreErrorCode::ResourceAllocationFailed,
            Self::DeviceUnavailable(_) => CoreErrorCode::DeviceUnavailable,
            Self::UnsupportedDevice(_) => CoreErrorCode::UnsupportedCapability,
            Self::BackendExecutionFailed(_) | Self::CompactNativeCounts(_) => {
                CoreErrorCode::BackendExecutionFailed
            }
        }
    }
}
