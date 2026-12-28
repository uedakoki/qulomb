//! CPU backend facade.
//!
//! Concrete CPU responsibilities are kept in focused internal modules:
//! execution consumes immutable plans, kernels apply gates, sampling owns
//! shot execution, prepared owns the CPU prepared-state bridge, and reduction
//! owns expectations and marginals.

mod execution;
pub(super) mod kernels;
mod measurement;
mod prepared;
mod reduction;
mod sampling;
mod sequence;

pub use super::{InitialState, RunOptions};
pub(super) use execution::execute_plan;
pub use execution::{
    run, run_no_readback_with_options, run_unfused_with_options, run_with_options,
};
pub(super) use kernels::{
    complex_mul_f64, launch_f32, launch_f32_with_offset, launch_f64, launch_f64_with_offset,
};
pub(super) use measurement::{advance_distribution, scan_distribution};
pub use prepared::prepare_state;
pub use reduction::{
    general_pauli_expectations_with_options, multi_term_z_expectations_with_options,
    single_term_z_expectation, single_term_z_expectation_with_options,
};
pub(super) use reduction::{
    marginal_output_len, prepared_general_pauli_expectations, prepared_marginal_probabilities,
    prepared_multi_term_z_expectations, prepared_single_term_z_expectation,
    validate_general_pauli_terms, validate_marginal_subset, validate_z_qubits, validate_z_terms,
};
pub(super) use sampling::{initialize_rng, next_random};
pub use sampling::{
    run_shots, sample_compact_counts_with_metrics, sample_compact_counts_with_options_and_metrics,
    sample_counts_with_metrics, sample_counts_with_options_and_metrics,
    CpuCompactSampleCountsResult, CpuSampleCountsResult, ShotCounts,
};
