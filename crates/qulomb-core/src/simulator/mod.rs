//! Simulator facade and backend-neutral contracts.
//!
//! The implementation is organized by ownership boundary: planning owns
//! immutable snapshots, resource owns allocation/readback accounting, prepared
//! owns lifecycle/output state, and dispatch owns backend selection.

/// Internal compact terminal-counts producer and bridge helpers.
#[doc(hidden)]
pub mod compact_counts;
/// Host CPU backend.
pub mod cpu;
/// QURI-independent density-matrix requests and CPU execution.
pub mod density;
#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
mod device_reduction;
mod dispatch;
mod fusion;
#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
mod gpu;
/// Apple Metal backend.
#[cfg(feature = "metal")]
pub mod metal;
// The experimental entry is deliberately crate-private until hardware coverage expands.
mod plan;
mod prepared;
mod reduction;
mod resource;
mod runtime;
/// QURI-independent stochastic trajectory requests for native bridges.
#[doc(hidden)]
pub mod trajectory;
#[cfg(all(feature = "vulkan", target_os = "linux"))]
#[allow(dead_code)]
pub(crate) mod vulkan;
#[cfg(any(feature = "metal", feature = "cuda"))]
mod wide_measurement;

#[cfg(feature = "cuda")]
pub use dispatch::run_cuda_shots;
pub use dispatch::Pauli;
#[cfg(feature = "cuda")]
pub use dispatch::{cuda_probabilities, prepare_cuda, run_cuda};
#[cfg(feature = "vulkan")]
pub use dispatch::{prepare_vulkan, run_vulkan, run_vulkan_shots, vulkan_probabilities};
pub use plan::{
    validate_interleaved_statevector_f32, validate_interleaved_statevector_f64, InitialState,
    RunOptions,
};
pub use prepared::{PreparedReductionResult, PreparedState, PreparedStateAccounting};
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use runtime::cuda_f32_norm_accepted;

pub(crate) use dispatch::{PlanBackend, PlanBackendKind};
pub(crate) use plan::{ExecutionPlan, HostPlan, HostPlanKey};
pub(crate) use prepared::prepared_state_accounting;
pub(crate) use resource::{DeviceAllocationMember, PlanReadback};

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use prepared::PreparedBackend;
#[cfg(test)]
pub(crate) use resource::{
    device_lifetime_groups, readback_host_lifetime, HostAllocationMember, MetalShotLayout,
};

#[cfg(feature = "cuda")]
pub use dispatch::{
    cuda_probabilities_f32, cuda_target_os_supported, prepare_cuda_f32, run_cuda_f32,
};
