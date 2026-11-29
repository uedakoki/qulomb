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
