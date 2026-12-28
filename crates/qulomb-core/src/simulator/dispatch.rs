//! Backend selection and common dispatch boundary.
//!
//! The planner emits a `PlanBackend` once; backend adapters consume that
//! decision without repeating selection or fusion decisions.

use crate::{error::CoreError, statevector::Precision};

#[cfg(any(feature = "cuda", feature = "vulkan"))]
use crate::{circuit::Circuit, statevector::StateVector};

use super::fusion::LoweredOperation;
#[cfg(any(feature = "cuda", feature = "vulkan"))]
use super::{PreparedState, RunOptions};
#[cfg(feature = "cuda")]
use crate::statevector::state_len;

#[cfg(feature = "cuda")]
use super::{
    plan::{ExecutionPlan, ValidatedInitialState},
    resource::{DeviceAllocationMember, PlanReadback},
    runtime,
};

/// Backend-specific dispatch selected during planning. Consumers never make a
/// second fusion decision.
#[derive(Debug)]
pub(crate) enum PlanBackend {
    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    Gpu(Option<Vec<LoweredOperation>>),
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
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            Self::Gpu(_) => true,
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
    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    Gpu(super::gpu::Gpu),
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
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            (Self::Gpu(_), _) => Ok(()),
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
                "this cuda execution path supports only f32",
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

#[cfg(any(test, feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
pub(super) fn check_gpu_precision(
    features: &cubecl::features::Features,
    precision: Precision,
) -> Result<(), CoreError> {
    use cubecl::{
        features::TypeUsage,
        ir::{ElemType, FloatKind},
    };

    let kind = match precision {
        Precision::F32 => FloatKind::F32,
        Precision::F64 => FloatKind::F64,
    };
    let usage = features.type_usage(ElemType::Float(kind));
    if !usage.is_superset(TypeUsage::Conversion | TypeUsage::Arithmetic | TypeUsage::Buffer) {
        return Err(CoreError::UnsupportedCapability(
            "GPU lacks arithmetic or storage for requested precision",
        ));
    }
    Ok(())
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

/// Execute explicit CUDA shots with device-side measurement trajectories.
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
    match precision {
        Precision::F32 => runtime::run_cuda_shots(circuit, shots, precision, seed),
        Precision::F64 => super::gpu::Gpu::Cuda.shots(circuit, shots, precision, seed),
    }
}

/// Execute mid-circuit measurements on the selected Vulkan adapter.
///
/// # Errors
/// Returns input, capability, resource, device or execution errors without fallback.
#[cfg(feature = "vulkan")]
pub fn run_vulkan_shots(
    circuit: &Circuit,
    shots: usize,
    precision: Precision,
    seed: Option<u64>,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    #[cfg(target_os = "linux")]
    {
        super::gpu::Gpu::Vulkan.shots(circuit, shots, precision, seed)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (circuit, shots, precision, seed);
        Err(CoreError::UnsupportedCapability(
            "vulkan is supported only on linux",
        ))
    }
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

/// Execute a CUDA statevector with the requested precision.
///
/// # Errors
/// Returns input, capability, resource, device or execution errors without fallback.
#[cfg(feature = "cuda")]
pub fn run_cuda(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<StateVector, CoreError> {
    match options.precision {
        Precision::F32 => run_cuda_f32(circuit, options, gate_fusion),
        Precision::F64 => super::gpu::Gpu::Cuda.run(circuit, options, gate_fusion),
    }
}

#[cfg(feature = "vulkan")]
#[doc(hidden)]
pub fn vulkan_probabilities(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<(Vec<f64>, f64, usize), CoreError> {
    #[cfg(target_os = "linux")]
    {
        super::gpu::Gpu::Vulkan.probabilities(circuit, options, gate_fusion)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (circuit, options, gate_fusion);
        Err(CoreError::UnsupportedCapability(
            "vulkan is supported only on linux",
        ))
    }
}

#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn cuda_probabilities(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<(Vec<f64>, f64, usize), CoreError> {
    super::gpu::Gpu::Cuda.probabilities(circuit, options, gate_fusion)
}

/// Retain a CUDA state for Pauli expectations at the requested precision.
///
/// # Errors
/// Returns the same validation and execution errors as [`run_cuda`].
#[cfg(feature = "cuda")]
pub fn prepare_cuda(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    match options.precision {
        Precision::F32 => prepare_cuda_f32(circuit, options, gate_fusion),
        Precision::F64 => super::gpu::Gpu::Cuda.prepare(circuit, options, gate_fusion),
    }
}

/// Execute on the physical GPU named by `QULOMB_VULKAN_ADAPTER`.
///
/// # Errors
/// Returns input, capability, resource, device or execution errors without fallback.
#[cfg(feature = "vulkan")]
pub fn run_vulkan(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<StateVector, CoreError> {
    #[cfg(target_os = "linux")]
    {
        super::gpu::Gpu::Vulkan.run(circuit, options, gate_fusion)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (circuit, options, gate_fusion);
        Err(CoreError::UnsupportedCapability(
            "vulkan is supported only on linux",
        ))
    }
}

/// Retain a Vulkan state for Pauli expectations at the requested precision.
///
/// # Errors
/// Returns the same validation and execution errors as [`run_vulkan`].
#[cfg(feature = "vulkan")]
pub fn prepare_vulkan(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    #[cfg(target_os = "linux")]
    {
        super::gpu::Gpu::Vulkan.prepare(circuit, options, gate_fusion)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (circuit, options, gate_fusion);
        Err(CoreError::UnsupportedCapability(
            "vulkan is supported only on linux",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cubecl::{
        features::{EnumSet, Features, TypeUsage},
        ir::{ElemType, FloatKind},
    };

    fn usage(mask: u8) -> EnumSet<TypeUsage> {
        let mut enabled = EnumSet::empty();
        for (bit, capability) in [
            TypeUsage::Conversion,
            TypeUsage::Arithmetic,
            TypeUsage::Buffer,
            TypeUsage::DotProduct,
        ]
        .into_iter()
        .enumerate()
        {
            if mask & (1 << bit) != 0 {
                enabled.insert(capability);
            }
        }
        enabled
    }

    #[test]
    fn gpu_usage_is_checked_independently_per_precision() {
        let mut features = Features::default();
        for single in 0..16 {
            features
                .types
                .elem
                .insert(ElemType::Float(FloatKind::F32), usage(single));
            for double in 0..16 {
                features
                    .types
                    .elem
                    .insert(ElemType::Float(FloatKind::F64), usage(double));
                for (precision, mask) in [(Precision::F32, single), (Precision::F64, double)] {
                    let result = check_gpu_precision(&features, precision);
                    // Only the high bit (DotProduct) is optional.
                    let valid = match mask {
                        0b0111 | 0b1111 => result.is_ok(),
                        _ => matches!(result, Err(CoreError::UnsupportedCapability(_))),
                    };
                    assert!(
                        valid,
                        "{precision:?}: f32={single:04b}, f64={double:04b}: {result:?}"
                    );
                }
            }
        }
    }
}
