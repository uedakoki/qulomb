#![allow(clippy::expect_used, clippy::unwrap_used)]

#[path = "support/conformance.rs"]
mod conformance;

use conformance::{run_case, Backend};
use qulomb_core::statevector::Precision;

#[test]
fn cpu_gate_ordering_f32() {
    run_case(Backend::Cpu, Precision::F32);
}

#[test]
fn cpu_gate_ordering_f64() {
    run_case(Backend::Cpu, Precision::F64);
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_gate_ordering_f32() {
    run_case(Backend::Metal, Precision::F32);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA-capable Linux runtime"]
fn cuda_gate_ordering_f32() {
    run_case(Backend::Cuda, Precision::F32);
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA-capable Linux runtime with f64"]
fn cuda_gate_ordering_f64() {
    run_case(Backend::Cuda, Precision::F64);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an explicitly selected physical Vulkan GPU"]
fn vulkan_gate_ordering_f32() {
    run_case(Backend::Vulkan, Precision::F32);
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires an explicitly selected physical Vulkan GPU with f64"]
fn vulkan_gate_ordering_f64() {
    run_case(Backend::Vulkan, Precision::F64);
}

#[cfg(all(feature = "vulkan", target_os = "linux", target_pointer_width = "64"))]
#[test]
fn vulkan_rejects_unrepresentable_pauli_width_before_adapter_lookup(
) -> Result<(), qulomb_core::error::CoreError> {
    use qulomb_core::{
        circuit::CircuitBuilder,
        error::CoreError,
        simulator::{run_vulkan, InitialState, RunOptions},
    };
    let circuit = CircuitBuilder::new(31)?.build()?;
    for precision in [Precision::F32, Precision::F64] {
        let options = RunOptions {
            precision,
            initial_state: InitialState::Zero,
        };
        assert!(matches!(
            run_vulkan(&circuit, options, true),
            Err(CoreError::ResourceLimitExceeded { .. })
        ));
    }
    Ok(())
}
