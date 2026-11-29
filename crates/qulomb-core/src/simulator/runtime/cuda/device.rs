//! Private CUDA device/client lifecycle and availability boundary.

use cubecl::{cuda::CudaDevice, prelude::Client};

use crate::error::CoreError;

use super::{catch_stage, LifecycleStage};

pub struct CudaContext {
    client: Client,
}

impl CudaContext {
    pub(super) const fn client(&self) -> &Client {
        &self.client
    }
}

impl super::CudaDispatch {
    /// Initialize the `CubeCL` client at the pre-context containment boundary.
    /// #271 can consume the returned private context for its real launch and
    /// probe implementation without exposing runtime-specific types.
    pub(super) fn initialize_client(self) -> Result<CudaContext, CoreError> {
        cuda_runtime_preflight(
            cuda_target_os_supported(),
            std::env::var("QULOMB_FORCE_CUDA_UNAVAILABLE")
                .ok()
                .as_deref()
                == Some("1"),
        )?;
        let device = CudaDevice::new(self.ordinal);
        let client = catch_stage("cuda", LifecycleStage::PreContext, || {
            Ok(cubecl::Device::Cuda(device).client())
        })?;
        Ok(CudaContext { client })
    }

    /// Exercise the minimum CUDA runtime boundary without launching a quantum
    /// kernel. The allocation and explicit synchronization make deferred
    /// driver/context failures observable to the developer diagnostic.
    pub(super) fn smoke(self) -> Result<(), CoreError> {
        let context = self.initialize_client()?;

        let allocation = super::resource::catch_resource_stage(std::mem::size_of::<f32>(), || {
            // Four bytes is sufficient to require one device allocation while
            // keeping this diagnostic independent from statevector kernels.
            let allocation = context.client().empty(std::mem::size_of::<f32>());

            // Check the allocation's enqueue-time status on the device runner
            // before synchronization, preserving the resource error category.
            super::resource::ensure_buffer_registered(&context, allocation.clone())?;

            Ok(allocation)
        })?;

        catch_stage("cuda", LifecycleStage::Synchronization, || {
            cubecl::future::block_on(context.client().sync()).map_err(|error| error.to_string())
        })?;

        drop(allocation);
        Ok(())
    }
}

pub const fn cuda_target_os_supported() -> bool {
    cfg!(target_os = "linux")
}

pub fn cuda_runtime_preflight(
    target_supported: bool,
    force_unavailable: bool,
) -> Result<(), CoreError> {
    if !target_supported {
        return Err(CoreError::UnsupportedCapability(
            "cuda is supported only on linux",
        ));
    }
    if force_unavailable {
        return Err(CoreError::DeviceUnavailable("cuda"));
    }
    Ok(())
}
