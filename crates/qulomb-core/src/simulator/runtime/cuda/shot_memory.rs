//! Inspect the CUDA context owned by the device runner without rebinding it.

use cubecl::prelude::Client;
use cudarc::driver::{result, sys};

use super::{catch_stage, LifecycleStage};
use crate::error::CoreError;

pub(in crate::simulator::runtime) fn free_bytes(client: &Client) -> Result<Option<u64>, CoreError> {
    let ordinal = i32::from(client.service_id().device.index_id);
    catch_stage("cuda", LifecycleStage::Launch, || {
        client
            .exclusive(move || {
                if result::ctx::get_current()
                    .map_err(|e| e.to_string())?
                    .is_none()
                {
                    return Ok(None);
                }
                let mut device = 0;
                // SAFETY: device is writable for the duration of the driver call.
                unsafe { sys::cuCtxGetDevice(&mut device) }
                    .result()
                    .map_err(|e| e.to_string())?;
                if device != ordinal {
                    return Ok(None);
                }
                let (free, _) = result::mem_get_info().map_err(|e| e.to_string())?;
                Ok(Some(free as u64))
            })
            .map_err(|e| e.to_string())?
    })
}

#[cfg(test)]
#[test]
#[ignore = "requires native CUDA ordinal 0"]
fn cuda_shot_memory_uses_the_runners_current_device() -> Result<(), CoreError> {
    let context = super::CudaDispatch::new(0).initialize_client()?;
    let client = context.client();
    let capacity = client.properties().memory.max_memory();
    let free = free_bytes(client)?;
    assert!(matches!((free, capacity), (Some(n), Some(limit)) if n > 0 && n <= limit));
    Ok(())
}
