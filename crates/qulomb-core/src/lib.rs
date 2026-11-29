//! Core simulator types and backends for Qulomb.
#![warn(missing_docs)]

/// Immutable quantum-circuit model.
pub mod circuit;
/// Internal compact terminal native-counts payload codec.
#[doc(hidden)]
pub mod compact_counts;
/// Execution-device identifiers.
pub mod device;
/// Core simulator errors.
pub mod error;
/// Supported gate definitions.
pub mod gate;
/// GPU kernel implementations.
#[cfg(any(
    feature = "metal",
    feature = "cuda",
    all(feature = "vulkan", target_os = "linux")
))]
pub mod kernels;
/// Internal parameterized circuit snapshots and reusable plans.
#[doc(hidden)]
pub mod parametric;
/// Execution backends.
pub mod simulator;
/// Structure-of-arrays statevector storage.
pub mod statevector;
