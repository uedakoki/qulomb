//! Backend-observed Metal result values.
//!
//! Capability modules perform execution, reduction, or sampling; this module
//! owns the value types that carry their observed timing, dispatch, and
//! readback facts across the Metal facade.  These values are observational and
//! never select an allocation, dispatch, or fallback path.

use crate::statevector::StateVector;

/// Result of a Metal statevector execution with benchmark-facing metadata.
#[derive(Debug)]
pub struct MetalRunResult {
    /// Final state after eager host readback.
    pub state: StateVector,
    /// Time spent copying amplitudes from device buffers back to host memory.
    pub host_device_transfer_seconds: f64,
    /// Backend-validated statevector kernel dispatch count.
    pub kernel_dispatch_count: usize,
}

/// Result of a Metal probability execution with benchmark-facing metadata.
#[derive(Debug)]
pub struct MetalProbabilityResult {
    /// Final computational-basis probabilities after probability-only readback.
    pub probabilities: Vec<f32>,
    /// Time spent copying probabilities from device buffers back to host memory.
    pub host_device_transfer_seconds: f64,
}

/// Result of a Metal native Z-only expectation reduction.
#[derive(Debug)]
pub struct MetalExpectationResult {
    /// Unweighted scalar expectation after backend-side parity reduction.
    pub expectation: f64,
    /// Time spent copying the scalar expectation from device to host memory.
    pub host_device_transfer_seconds: f64,
    /// Number of bytes copied from device to host for the final scalar.
    pub host_device_transfer_bytes: usize,
    /// Number of reduction-pass dispatches, excluding contribution and copy dispatches.
    pub reduction_dispatch_count: usize,
    /// Logical peak bytes of simultaneously required contribution and partial-sum buffers.
    ///
    /// Statevector storage and the final readback buffer are excluded.
    pub temporary_buffer_bytes: usize,
}

/// Result of a Metal native multi-term Z-only expectation reduction.
#[derive(Debug)]
pub struct MetalMultiExpectationResult {
    /// Unweighted expectations in the same order as the input terms.
    pub expectations: Vec<f64>,
    /// Time spent copying the small expectation vector from device to host.
    pub host_device_transfer_seconds: f64,
    /// Number of bytes copied from device to host for the final small vector.
    pub host_device_transfer_bytes: usize,
    /// Sum of reduction-pass dispatches across all terms.
    pub reduction_dispatch_count: usize,
    /// Maximum per-term logical peak of simultaneous contribution and partial-sum buffers.
    ///
    /// Terms reduce sequentially. Statevector storage and final readback are excluded.
    pub temporary_buffer_bytes: usize,
}

/// Result of a Metal native stochastic sampler execution.
#[derive(Debug)]
pub struct MetalSampleCountsResult {
    /// Dense counts indexed by little-endian computational-basis state.
    pub counts: Vec<u32>,
    /// Time spent copying dense counts from device to host memory.
    pub host_device_transfer_seconds: f64,
    /// Number of bytes copied from device to host for dense counts.
    pub host_device_transfer_bytes: usize,
}

/// Result of a Metal sampler compact-payload execution.
#[doc(hidden)]
#[derive(Debug)]
pub struct MetalCompactSampleCountsResult {
    /// Frozen C1 compact terminal native-counts payload.
    pub payload: Vec<u8>,
    /// Number of canonical nonzero rows retained in `payload`.
    pub payload_entry_count: usize,
    /// Time spent constructing the canonical C1 envelope after compact rows
    /// have crossed the backend/host boundary.
    pub encode_seconds: f64,
    /// Time spent copying compact producer metadata and rows from device to
    /// host memory. Dense device counters never cross this boundary.
    pub host_device_transfer_seconds: f64,
    /// Number of compact metadata/row bytes copied from device to host.
    pub host_device_transfer_bytes: usize,
}

/// Result of a Metal native ideal sampler execution.
#[derive(Debug)]
pub struct MetalIdealCountsResult {
    /// Dense deterministic weighted counts indexed by little-endian basis state.
    pub weighted_counts: Vec<f32>,
    /// Time spent copying weighted counts from device to host memory.
    pub host_device_transfer_seconds: f64,
    /// Number of bytes copied from device to host for dense weighted counts.
    pub host_device_transfer_bytes: usize,
}
