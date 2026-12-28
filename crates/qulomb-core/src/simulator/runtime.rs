//! Private backend-neutral runtime dispatch and lifecycle containment.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::error::CoreError;

#[cfg(feature = "cuda")]
mod cuda;

#[cfg(any(
    feature = "metal",
    feature = "cuda",
    all(feature = "vulkan", target_os = "linux")
))]
pub(crate) mod folded;
pub(crate) mod host;
pub(crate) mod pauli;
pub(crate) mod rotation;
#[cfg(any(feature = "metal", feature = "cuda"))]
mod shot_memory;
#[cfg(any(feature = "metal", feature = "cuda"))]
pub(crate) mod shots;

#[cfg(feature = "cuda")]
pub use cuda::cuda_f32_norm_accepted;
#[cfg(feature = "cuda")]
pub(crate) use cuda::PreparedCudaState;

#[cfg(feature = "cuda")]
pub(super) fn cuda_client() -> Result<Client, CoreError> {
    let context = cuda::CudaDispatch::new(0).open_client()?;
    Ok(context.client().clone())
}

use cubecl::prelude::{AddressType, Client, CubeCount, CubeDim};

/// Split the wide group count before narrowing individual axes. Gate work is
/// a nonzero power of two (a full state or its pairs). Rounding the last
/// occupied axis adds less than one preceding slab of idle lanes.
fn gate_axes(work: usize, units: u32, limits: (u32, u32, u32)) -> Option<([u32; 3], u64)> {
    let (mx, my, mz) = limits;
    if work == 0 || units == 0 || mx == 0 || my == 0 {
        return None;
    }
    let groups = work.div_ceil(units as usize);
    let x = groups.min(mx as usize);
    let rows = groups.div_ceil(x);
    let y = rows.min(my as usize);
    let z = rows.div_ceil(y);
    if z > mz as usize {
        return None;
    }
    // Each factor fits u32. Even the last lane of a 2^64-lane grid fits u64.
    let last = (x as u128) * (y as u128) * (z as u128) * u128::from(units) - 1;
    Some(([x as u32, y as u32, z as u32], u64::try_from(last).ok()?))
}

pub(super) fn gate_grid(
    client: &Client,
    work: usize,
    address: AddressType,
) -> Result<(CubeCount, CubeDim, AddressType), String> {
    let properties = client.properties();
    let hardware = &properties.hardware;
    if hardware.plane_size_max == 0 || hardware.plane_size_max > hardware.max_units_per_cube {
        return Err("invalid gate plane size".to_owned());
    }
    let dim = CubeDim::new(client, work);
    let (x, y, z) = hardware.max_cube_dim;
    if dim.x > x || dim.y > y || dim.z > z {
        return Err("gate block exceeds device limits".to_owned());
    }
    let ([x, y, z], last) = gate_axes(work, dim.num_elems(), hardware.max_cube_count)
        .ok_or_else(|| "gate grid is not representable".to_owned())?;
    let width = if last > u64::from(u32::MAX) {
        AddressType::U64
    } else {
        address
    };
    if !properties.supports_address(width) {
        return Err("unsupported gate grid address width".to_owned());
    }
    Ok((CubeCount::new_3d(x, y, z), dim, width))
}

/// Run one validated f32 statevector request on the CUDA adapter.
///
/// This remains a crate-private, backend-neutral seam: concrete `CubeCL` CUDA
/// types stay confined to `runtime::cuda`, and there is deliberately no
/// alternate backend path after this function is selected.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda_f32(
    n_qubits: usize,
    real: &[f32],
    imag: &[f32],
    gates: &[crate::gate::Gate],
    fused_operations: Option<&[crate::simulator::fusion::LoweredOperation]>,
) -> Result<crate::statevector::StateVector, CoreError> {
    let result = cuda::CudaDispatch::new(0).run_f32(cuda::CudaF32ExecutionRequest {
        n_qubits,
        real,
        imag,
        gates,
        fused_operations,
    })?;
    let (real, imag) = result.observed_statevector().components();
    crate::statevector::StateVector::try_from_validated_f32_parts(real, imag)
}

/// Execute a QURI-neutral exact density request on the CUDA device.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda_density(
    request: crate::simulator::density::DensityRequest<'_>,
) -> Result<crate::simulator::density::DensityResult, CoreError> {
    cuda::CudaDispatch::new(0).run_density(request)
}

/// Execute native CUDA f32 stochastic trajectories without falling back.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda_trajectory(
    request: crate::simulator::trajectory::StochasticRequest<'_>,
) -> Result<crate::simulator::trajectory::StochasticResult, CoreError> {
    cuda::CudaDispatch::new(0).run_trajectory(request)
}

/// Execute an explicit CUDA f32 request and read back only probabilities.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda_f32_probabilities(
    n_qubits: usize,
    real: &[f32],
    imag: &[f32],
    gates: &[crate::gate::Gate],
    fused_operations: Option<&[crate::simulator::fusion::LoweredOperation]>,
) -> Result<(Vec<f32>, f64, usize), CoreError> {
    cuda::CudaDispatch::new(0).run_probabilities_f32(cuda::CudaF32ExecutionRequest {
        n_qubits,
        real,
        imag,
        gates,
        fused_operations,
    })
}

/// Execute repeated native CUDA shots and read back only classical registers.
#[cfg(feature = "cuda")]
pub(crate) fn run_cuda_shots(
    circuit: &crate::circuit::Circuit,
    shots: usize,
    precision: crate::statevector::Precision,
    seed: Option<u64>,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    cuda::CudaDispatch::new(0).run_shots(circuit, shots, precision, seed)
}

/// Prepare an explicit CUDA f32 state without materializing its statevector.
#[cfg(feature = "cuda")]
pub(crate) fn prepare_cuda_f32(
    n_qubits: usize,
    real: &[f32],
    imag: &[f32],
    gates: &[crate::gate::Gate],
    fused_operations: Option<&[crate::simulator::fusion::LoweredOperation]>,
) -> Result<PreparedCudaState, CoreError> {
    cuda::CudaDispatch::new(0).prepare_f32(cuda::CudaF32ExecutionRequest {
        n_qubits,
        real,
        imag,
        gates,
        fused_operations,
    })
}

/// Validate CUDA-specific f32 gate support before any host or device
/// allocation. This preserves the public invalid/capability/resource/runtime
/// precedence for the explicit CUDA path.
#[cfg(feature = "cuda")]
pub(crate) fn validate_cuda_f32_gates(
    n_qubits: usize,
    gates: &[crate::gate::Gate],
) -> Result<(), CoreError> {
    cuda::validate_f32_gates(n_qubits, gates)
}

#[cfg(feature = "cuda")]
pub(crate) const fn cuda_target_os_supported() -> bool {
    cuda::cuda_target_os_supported()
}

/// Observable lifecycle stages shared by runtime-specific adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LifecycleStage {
    PreContext,
    Launch,
    Synchronization,
    Readback,
}

impl LifecycleStage {
    const fn label(self) -> &'static str {
        match self {
            Self::PreContext => "pre-context",
            Self::Launch => "launch",
            Self::Synchronization => "synchronization",
            Self::Readback => "readback",
        }
    }
}

fn stage_error(backend: &'static str, stage: LifecycleStage, detail: Option<String>) -> CoreError {
    if stage == LifecycleStage::PreContext {
        return CoreError::DeviceUnavailable(backend);
    }
    let suffix = detail.map_or_else(String::new, |detail| format!(": {detail}"));
    CoreError::BackendExecutionFailed(format!("{backend} {} stage failed{suffix}", stage.label()))
}

pub(super) fn catch_stage<T>(
    backend: &'static str,
    stage: LifecycleStage,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, CoreError> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(detail)) => Err(stage_error(backend, stage, Some(detail))),
        Err(_) => Err(stage_error(backend, stage, None)),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::{catch_stage, LifecycleStage};
    use crate::error::{CoreError, CoreErrorCode};

    #[test]
    fn gate_grid_covers_exactly_the_representable_requests() {
        for mx in 0..=5 {
            for my in 0..=5 {
                for mz in 0..=5 {
                    for work in 0..=128 {
                        let grid = super::gate_axes(work, 3, (mx, my, mz));
                        assert_eq!(
                            grid.is_some(),
                            work > 0 && work <= (mx * my * mz * 3) as usize
                        );
                        if let Some(([x, y, z], last)) = grid {
                            assert!(x <= mx && y <= my && z <= mz);
                            assert_eq!(last + 1, u64::from(x * y * z * 3));
                            assert!(last >= work as u64 - 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_err_init_001_contains_pre_context_errors_and_panics() {
        for panics in [false, true] {
            let error = catch_stage(
                "cuda",
                LifecycleStage::PreContext,
                || -> Result<(), String> {
                    if panics {
                        panic!("injected CUDA failure");
                    }
                    Err("injected CUDA failure".to_owned())
                },
            )
            .unwrap_err();
            assert_eq!(error, CoreError::DeviceUnavailable("cuda"));
            assert_eq!(error.code(), CoreErrorCode::DeviceUnavailable);
        }
    }

    #[test]
    fn cuda_err_runtime_001_preserves_post_context_stage_and_contains_panics() {
        for stage in [
            LifecycleStage::Launch,
            LifecycleStage::Synchronization,
            LifecycleStage::Readback,
        ] {
            for panics in [false, true] {
                let error = catch_stage("cuda", stage, || -> Result<(), String> {
                    if panics {
                        panic!("injected CUDA failure");
                    }
                    Err("injected CUDA failure".to_owned())
                })
                .unwrap_err();
                assert_eq!(error.code(), CoreErrorCode::BackendExecutionFailed);
                let CoreError::BackendExecutionFailed(message) = error else {
                    panic!("post-context failure must be an execution error");
                };
                assert!(message.contains(stage.label()));
            }
        }
    }

    #[test]
    fn successful_stage_returns_the_operation_result() {
        assert_eq!(
            catch_stage("cuda", LifecycleStage::Readback, || Ok(1)),
            Ok(1)
        );
    }
}
