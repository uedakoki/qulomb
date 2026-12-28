//! Private CUDA device/client lifecycle and availability boundary.

use cubecl::{cuda::CudaDevice, prelude::Client};

use crate::error::CoreError;

use super::{catch_stage, LifecycleStage};

pub struct CudaContext {
    client: Client,
}

impl CudaContext {
    pub(in crate::simulator::runtime) const fn client(&self) -> &Client {
        &self.client
    }
}

impl super::CudaDispatch {
    /// The original CUDA kernels use f32 for every state and coefficient plane.
    pub(in crate::simulator::runtime) fn initialize_client(self) -> Result<CudaContext, CoreError> {
        let context = self.open_client()?;
        crate::simulator::dispatch::check_gpu_precision(
            &context.client().properties().features,
            crate::statevector::Precision::F32,
        )?;
        Ok(context)
    }

    /// Initialize the `CubeCL` client at the pre-context containment boundary.
    /// The private context keeps runtime-specific types out of the public API.
    pub(in crate::simulator::runtime) fn open_client(self) -> Result<CudaContext, CoreError> {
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
    #[cfg(target_os = "linux")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};

        static DRIVER_FOUND: AtomicBool = AtomicBool::new(false);
        if !DRIVER_FOUND.load(Ordering::Relaxed) {
            // SAFETY: trust the same driver search path and library constructors
            // as cudarc's loader. The probe retains no symbols after unloading.
            if !unsafe { cudarc::driver::sys::is_culib_present() } {
                return Err(CoreError::DeviceUnavailable("cuda"));
            }
            DRIVER_FOUND.store(true, Ordering::Relaxed);
        }
    }
    Ok(())
}
