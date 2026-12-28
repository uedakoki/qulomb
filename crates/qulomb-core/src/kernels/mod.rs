/// Controlled-gate kernels.
pub mod controlled;
/// Density-matrix initialization and execution kernels.
pub mod density;
/// Diagonal-run phase kernels.
pub mod diagonal;
/// Mid-circuit measurement kernels.
pub mod measurement;
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) mod measurement_wide;
/// Variable multi-controlled gate kernels.
pub mod multi_controlled;
/// Pauli expectation kernels.
pub mod pauli_expectation;
/// Pauli rotation kernels.
pub mod pauli_rotation;
/// Probability readback kernels.
pub mod probability;
pub(crate) mod rotation_run;
/// Native sampler kernels.
pub mod sampler;
/// Single-qubit gate kernels.
pub mod single_qubit;
/// Swap-gate kernels.
pub mod swap;
/// Native stochastic trajectory kernels.
pub mod trajectory;
/// Two-qubit matrix kernels.
pub mod two_qubit;
/// Dense arbitrary-arity unitary kernels.
pub mod unitary;
