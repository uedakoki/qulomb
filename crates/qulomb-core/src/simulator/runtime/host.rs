//! CPU runtime entry and checked transfers between owned state and `CubeCL`.

use super::{catch_stage, LifecycleStage};
use crate::error::CoreError;
use cubecl::{
    cpu::compute::server::CpuServer,
    prelude::{Client, CubeElement},
    server::Handle,
};
use std::panic::{catch_unwind, AssertUnwindSafe};

pub(crate) fn with_client<T>(
    run: impl FnOnce(&Client) -> Result<T, CoreError>,
) -> Result<T, CoreError> {
    let client = catch_stage("cpu", LifecycleStage::PreContext, || {
        Ok(cubecl::Device::Cpu(Default::default()).client())
    })?;
    catch_stage("cpu", LifecycleStage::Launch, || Ok(run(&client)))?
}

fn allocate(
    client: &Client,
    bytes: usize,
    create: impl FnOnce() -> Handle,
) -> Result<Handle, CoreError> {
    let limit = usize::try_from(client.properties().memory.max_page_size).unwrap_or(usize::MAX);
    if bytes > limit {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: bytes,
            limit_bytes: limit,
        });
    }
    let failed = |message| CoreError::ResourceAllocationFailed {
        requested_bytes: bytes,
        message,
    };
    let handle = catch_unwind(AssertUnwindSafe(create))
        .map_err(|_| failed("buffer allocation failed".to_owned()))?;
    client.check([&handle]).map_err(|e| failed(e.to_string()))?;
    Ok(handle)
}

pub(crate) fn empty(client: &Client, bytes: usize) -> Result<Handle, CoreError> {
    allocate(client, bytes, || client.empty(bytes))
}

pub(crate) fn is_cpu(client: &Client) -> bool {
    client.service_id().service == std::any::TypeId::of::<CpuServer>()
}

pub(crate) fn upload<T: CubeElement>(client: &Client, data: &[T]) -> Result<Handle, CoreError> {
    let bytes = T::as_bytes(data);
    if !is_cpu(client) {
        return allocate(client, bytes.len(), || client.create_from_slice(bytes));
    }
    let handle = empty(client, bytes.len())?;
    sync(client, &[&handle])?;
    // The fresh handle has not been published or used in a kernel. Hold the
    // managed resource until the exact logical range has been initialized.
    let mut resource = client
        .get_resource::<CpuServer>(handle.clone())
        .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
    let dst = resource.resource_mut().write();
    let Some(dst) = dst.get_mut(..bytes.len()) else {
        return Err(CoreError::BackendExecutionFailed(
            "short CPU upload buffer".to_owned(),
        ));
    };
    dst.copy_from_slice(bytes);
    Ok(handle)
}

pub(crate) fn sync(client: &Client, buffers: &[&Handle]) -> Result<(), CoreError> {
    catch_stage("cpu", LifecycleStage::Synchronization, || {
        cubecl::future::block_on(client.sync_buffers(buffers.iter().copied()))
            .map_err(|e| e.to_string())
    })
}

pub(crate) fn read_into<T: CubeElement>(
    client: &Client,
    handle: Handle,
    dst: &mut [T],
) -> Result<(), CoreError> {
    sync(client, &[&handle])?;
    catch_stage("cpu", LifecycleStage::Readback, || {
        let bytes = client.read_one(handle).map_err(|e| e.to_string())?;
        if bytes.len() != size_of_val(dst) {
            return Err("unexpected CPU buffer length".to_owned());
        }
        dst.copy_from_slice(T::from_bytes(&bytes));
        Ok(())
    })
}
