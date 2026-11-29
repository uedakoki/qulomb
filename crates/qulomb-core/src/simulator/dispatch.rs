//! Backend selection and common dispatch boundary.
//!
//! The planner emits a `PlanBackend` once; backend adapters consume that
//! decision without repeating selection or fusion decisions.

use crate::{error::CoreError, statevector::Precision};

#[cfg(feature = "cuda")]
use crate::{
    circuit::Circuit,
    statevector::{state_len, StateVector},
};

use super::fusion::LoweredOperation;

#[cfg(feature = "cuda")]
use super::{
    plan::{ExecutionPlan, RunOptions, ValidatedInitialState},
    prepared::PreparedState,
    resource::{DeviceAllocationMember, PlanReadback},
    runtime,
};

/// Backend-specific dispatch selected during planning. Consumers never make a
/// second fusion decision.
#[derive(Debug)]
pub(crate) enum PlanBackend {
    CpuSequential(Vec<LoweredOperation>),
    CpuDirect,
    #[cfg(feature = "cuda")]
    CudaDirect,
    MetalFused(Vec<LoweredOperation>),
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    VulkanDirect,
    MetalDirect,
    MetalShots,
}

impl PlanBackend {
    pub(super) fn uses_device_allocations(&self) -> bool {
        match self {
            Self::MetalFused(_) | Self::MetalDirect | Self::MetalShots => true,
            #[cfg(feature = "cuda")]
            Self::CudaDirect => true,
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            Self::VulkanDirect => true,
            Self::CpuSequential(_) | Self::CpuDirect => false,
        }
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlanBackendKind {
    CpuSequential,
    CpuSequentialF64,
    CpuDirect,
    #[cfg(feature = "cuda")]
    CudaDirect,
    MetalFused,
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    VulkanDirect,
    MetalDirect,
    MetalShots,
}

impl PlanBackendKind {
    pub(super) fn validate_precision(self, precision: Precision) -> Result<(), CoreError> {
        match (self, precision) {
            (Self::CpuDirect, Precision::F32 | Precision::F64)
            | (Self::CpuSequentialF64, Precision::F64)
            | (
                Self::CpuSequential | Self::MetalFused | Self::MetalDirect | Self::MetalShots,
                Precision::F32,
            ) => Ok(()),
            #[cfg(feature = "cuda")]
            (Self::CudaDirect, Precision::F32) => Ok(()),
            #[cfg(feature = "cuda")]
            (Self::CudaDirect, Precision::F64) => Err(CoreError::UnsupportedCapability(
                "unsupported precision for device: cuda does not support f64",
            )),
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            (Self::VulkanDirect, Precision::F32) => Ok(()),
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            (Self::VulkanDirect, Precision::F64) => Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports only f32",
            )),
            (Self::CpuSequential, Precision::F64) => Err(CoreError::UnsupportedCapability(
                "CPU sequential lowering supports only f32",
            )),
            (Self::CpuSequentialF64, Precision::F32) => Err(CoreError::UnsupportedCapability(
                "CPU f64 sequential lowering supports only f64",
            )),
            (Self::MetalFused | Self::MetalDirect | Self::MetalShots, Precision::F64) => {
                Err(CoreError::UnsupportedCapability(
                    "unsupported precision for device: metal does not support f64",
                ))
            }
        }
    }
}

/// Non-identity single-qubit Pauli operator used by gate and reduction APIs.
pub use crate::gate::Pauli;

/// Return whether this build target can execute the explicit CUDA backend.
#[cfg(feature = "cuda")]
#[must_use]
pub const fn cuda_target_os_supported() -> bool {
    runtime::cuda_target_os_supported()
}

/// Execute an explicit CUDA f32 statevector request.
///
/// The CUDA feature must be enabled to expose this path. Validation and
/// capability preflight complete before allocation or CUDA context creation;
/// execution is then routed only to the CUDA adapter.
///
/// # Errors
///
/// Returns [`CoreError`] for invalid input, unsupported CUDA capabilities,
/// resource failures, unavailable CUDA devices, or CUDA execution failures.
#[cfg(feature = "cuda")]
pub fn run_cuda_f32(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<StateVector, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let initial_state = ValidatedInitialState::validate(options, PlanBackendKind::CudaDirect, len)?;
    runtime::validate_cuda_f32_gates(circuit.n_qubits(), circuit.gates())?;
    let plan = ExecutionPlan::new_with_readback_and_fusion(
        circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        PlanReadback::StateVector,
        gate_fusion,
    )?;
    let initial = initial_state.materialize(len, Precision::F32)?;
    let crate::statevector::StateVectorParts::F32 { re, im } = initial.parts() else {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA f32 execution materialized a non-f32 statevector".to_owned(),
        ));
    };
    runtime::run_cuda_f32(
        plan.circuit().n_qubits(),
        re,
        im,
        plan.circuit().gates(),
        plan.cuda_fused_operations(),
    )
}

/// Execute an explicit CUDA f32 probability-vector request for private adapters.
///
/// The returned byte count is the observed device-to-host probability payload.
///
/// # Errors
///
/// Returns [`CoreError`] for invalid input, unsupported CUDA capabilities,
/// resource failures, unavailable CUDA devices, or CUDA execution failures.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn cuda_probabilities_f32(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<(Vec<f32>, f64, usize), CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let initial_state = ValidatedInitialState::validate(options, PlanBackendKind::CudaDirect, len)?;
    runtime::validate_cuda_f32_gates(circuit.n_qubits(), circuit.gates())?;
    let probability_readback = PlanReadback::buffer(
        len,
        std::mem::size_of::<f32>(),
        len,
        std::mem::size_of::<f32>(),
    )?;
    let PlanReadback::Buffer { raw_bytes, .. } = probability_readback else {
        unreachable!("probability readback must describe a buffer")
    };
    let plan = ExecutionPlan::new_with_readback_and_fusion(
        circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[DeviceAllocationMember::Output(raw_bytes)],
        probability_readback,
        gate_fusion,
    )?;
    let initial = initial_state.materialize(len, Precision::F32)?;
    let crate::statevector::StateVectorParts::F32 { re, im } = initial.parts() else {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA probability execution materialized a non-f32 statevector".to_owned(),
        ));
    };
    runtime::run_cuda_f32_probabilities(
        plan.circuit().n_qubits(),
        re,
        im,
        plan.circuit().gates(),
        plan.cuda_fused_operations(),
    )
}

/// Execute explicit CUDA f32 shots with device-side measurement trajectories.
///
/// # Errors
///
/// Returns [`CoreError`] for invalid measurements, unsupported CUDA gates or
/// precision, resource failures, unavailable CUDA devices, or CUDA failures.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn run_cuda_shots(
    circuit: &Circuit,
    shots: usize,
    precision: Precision,
    seed: Option<u64>,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    runtime::run_cuda_shots(circuit, shots, precision, seed)
}

/// Prepare an explicit CUDA f32 state for internal reductions.
///
/// # Errors
///
/// Returns [`CoreError`] for invalid input, unsupported CUDA capabilities,
/// resource failures, unavailable CUDA devices, or CUDA execution failures.
#[cfg(feature = "cuda")]
pub fn prepare_cuda_f32(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let initial_state = ValidatedInitialState::validate(options, PlanBackendKind::CudaDirect, len)?;
    runtime::validate_cuda_f32_gates(circuit.n_qubits(), circuit.gates())?;
    let plan = ExecutionPlan::new_with_readback_and_fusion(
        circuit,
        options,
        PlanBackendKind::CudaDirect,
        &[],
        PlanReadback::NoReadback,
        gate_fusion,
    )?;
    let accounting = super::prepared_state_accounting(&plan)?;
    let initial = initial_state.materialize(len, Precision::F32)?;
    let crate::statevector::StateVectorParts::F32 { re, im } = initial.parts() else {
        return Err(CoreError::BackendExecutionFailed(
            "CUDA f32 preparation materialized a non-f32 statevector".to_owned(),
        ));
    };
    let state = runtime::prepare_cuda_f32(
        plan.circuit().n_qubits(),
        re,
        im,
        plan.circuit().gates(),
        plan.cuda_fused_operations(),
    )?;
    let host = plan.into_host();
    Ok(PreparedState::new_cuda(host, state, accounting))
}
