//! Metal device/client lifecycle boundary.
//!
//! Device construction and synchronization are kept here so capability
//! modules do not duplicate runtime availability handling.

use std::panic::{catch_unwind, AssertUnwindSafe};

use cubecl::prelude::*;

use crate::error::CoreError;

use super::runtime::backend_panic_error;

pub(super) fn client_initialization_panic_error() -> CoreError {
    CoreError::DeviceUnavailable("metal")
}

pub(super) fn metal_client() -> Result<Client, CoreError> {
    // The native runtime explicitly selects MSL 3.2 for CubeCL's generated
    // lambdas; WGPU's default depends on the host executable's build SDK.
    // ChannelDeviceHandle initializes the Metal server on its runner thread. CubeCL
    // catches and logs the original setup panic, drops the callback, then the
    // caller observes only a generic channel panic. Since the original cause
    // cannot be recovered, every panic at this operation boundary is the
    // stable Metal-device-unavailable category.
    catch_unwind(AssertUnwindSafe(|| {
        cubecl::Device::Metal(Default::default()).client()
    }))
    .map_err(|_| client_initialization_panic_error())
}

pub(super) fn sync_client(
    client: &Client,
    outputs: &[&cubecl::server::Handle],
) -> Result<(), CoreError> {
    // CubeCL 0.11's bare barrier only reports device faults. Check the output
    // buffers too so failed launches cannot pass without readback.
    match catch_unwind(AssertUnwindSafe(|| {
        cubecl::future::block_on(client.sync_buffers(outputs.iter().copied()))
    })) {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => Err(CoreError::BackendExecutionFailed(format!(
            "metal synchronization failed: {error}"
        ))),
        Err(_) => Err(backend_panic_error("metal synchronization failed")),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[cube(launch_unchecked)]
    fn unsupported_f64_kernel(output: &mut [f64]) {
        output[0] = 1.0f64;
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal runtime"]
    fn synchronization_reports_failed_launch_without_readback() {
        let client = metal_client().unwrap();
        let output = client.empty(std::mem::size_of::<f64>());
        let valid_output = client.create_from_slice(u32::as_bytes(&[0]));
        // SAFETY: One work item writes the only element in an eight-byte buffer.
        // Metal does not support f64, so compilation fails before execution.
        unsafe {
            unsupported_f64_kernel::launch_unchecked(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                BufferArg::from_raw_parts(output.clone(), 1),
            );
        }
        assert!(matches!(
            sync_client(&client, &[&valid_output, &output]),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }
}
