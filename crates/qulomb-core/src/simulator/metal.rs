mod density;
mod device;
mod dispatch;
mod execution;
mod metrics;
mod prepared;
#[expect(
    clippy::manual_is_multiple_of,
    clippy::chunks_exact_to_as_chunks,
    reason = "Source verification matches the exact readback arithmetic and chunk operations"
)]
mod readback;
mod reduction;
mod resource;
mod runtime;
mod sampling;
mod trajectory;

pub use density::{estimate_density_peak_bytes, run_density};
pub use execution::{
    run, run_no_readback_with_options, run_unfused_with_options,
    run_unfused_with_options_and_metrics, run_with_metrics, run_with_options,
    run_with_options_and_metrics,
};
pub use metrics::{
    MetalCompactSampleCountsResult, MetalExpectationResult, MetalIdealCountsResult,
    MetalMultiExpectationResult, MetalProbabilityResult, MetalRunResult, MetalSampleCountsResult,
};
pub use prepared::prepare_state;
pub(crate) use prepared::PreparedMetalState;
pub use reduction::{
    general_pauli_expectations_with_metrics, multi_term_z_expectations_with_metrics,
    multi_term_z_expectations_with_strategy_and_metrics, probabilities_with_metrics,
    single_term_z_expectation, single_term_z_expectation_with_metrics,
    single_term_z_expectation_with_strategy_and_metrics, MetalReductionStrategy,
};
pub use sampling::{
    ideal_counts_with_metrics, ideal_counts_with_options_and_metrics, run_shots,
    sample_compact_counts_with_metrics, sample_compact_counts_with_options_and_metrics,
    sample_counts_with_metrics,
};
pub use trajectory::run_trajectory;
