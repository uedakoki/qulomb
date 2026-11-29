//! Private CUDA device-resource ownership.
//!
//! This module owns checked CUDA allocation sizing, host-to-device uploads,
//! and the temporary state resources consumed by the launch kernels.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::error::CoreError;

use super::CudaContext;

pub(super) struct CudaStateBuffers {
    pub(super) real: cubecl::server::Handle,
    pub(super) imag: cubecl::server::Handle,
}

pub(super) struct CudaUnitaryResources {
    pub(super) matrix_re: cubecl::server::Handle,
    pub(super) matrix_im: cubecl::server::Handle,
    pub(super) masks_low: cubecl::server::Handle,
    pub(super) masks_high: cubecl::server::Handle,
    pub(super) arity: usize,
    pub(super) dim: usize,
    pub(super) matrix_elements: usize,
    pub(super) target_masks: Vec<usize>,
}

impl CudaUnitaryResources {
    pub(super) fn upload(
        context: &CudaContext,
        targets: &[usize],
        matrix_re: &[f32],
        matrix_im: &[f32],
    ) -> Result<Self, String> {
        let arity = targets.len();
        let dim = 1usize
            .checked_shl(arity as u32)
            .ok_or_else(|| "CUDA unitary dimension overflow".to_owned())?;
        let matrix_elements = dim
            .checked_mul(dim)
            .ok_or_else(|| "CUDA unitary matrix element count overflow".to_owned())?;
        if matrix_re.len() != matrix_elements || matrix_im.len() != matrix_elements {
            return Err("CUDA unitary matrix payload has an unexpected shape".to_owned());
        }
        let mut target_masks = Vec::new();
        target_masks
            .try_reserve_exact(arity)
            .map_err(|error| format!("CUDA unitary target-mask allocation failed: {error}"))?;
        for &target in targets {
            target_masks.push(
                1usize
                    .checked_shl(target as u32)
                    .ok_or_else(|| "CUDA unitary target mask overflow".to_owned())?,
            );
        }
        let mut masks_low = Vec::new();
        let mut masks_high = Vec::new();
        masks_low
            .try_reserve_exact(arity)
            .map_err(|error| format!("CUDA unitary mask-lane allocation failed: {error}"))?;
        masks_high
            .try_reserve_exact(arity)
            .map_err(|error| format!("CUDA unitary mask-lane allocation failed: {error}"))?;
        masks_low.extend(target_masks.iter().map(|mask| *mask as u32));
        masks_high.extend(target_masks.iter().map(|mask| (*mask as u64 >> 32) as u32));
        let matrix_re = upload_f32(context, matrix_re)?;
        let matrix_im = upload_f32(context, matrix_im)?;
        let masks_low = upload_u32(context, &masks_low)?;
        let masks_high = upload_u32(context, &masks_high)?;
        Ok(Self {
            matrix_re,
            matrix_im,
            masks_low,
            masks_high,
            arity,
            dim,
            matrix_elements,
            target_masks,
        })
    }
}

impl CudaStateBuffers {
    pub(super) fn initialize_zero(context: &CudaContext, len: usize) -> Result<Self, String> {
        let mut real = Vec::new();
        real.try_reserve_exact(len)
            .map_err(|error| format!("CUDA state initialization allocation failed: {error}"))?;
        real.resize(len, 0.0);
        real[0] = 1.0;
        let mut imag = Vec::new();
        imag.try_reserve_exact(len)
            .map_err(|error| format!("CUDA state initialization allocation failed: {error}"))?;
        imag.resize(len, 0.0);
        let real = upload_f32(context, &real)?;
        let imag = upload_f32(context, &imag)?;
        Ok(Self { real, imag })
    }

    pub(super) fn initialize_from_parts(
        context: &CudaContext,
        real: &[f32],
        imag: &[f32],
    ) -> Result<Self, String> {
        let real = upload_f32(context, real)?;
        let imag = upload_f32(context, imag)?;
        Ok(Self { real, imag })
    }

    pub(super) fn allocate_empty(context: &CudaContext, len: usize) -> Result<Self, String> {
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "CUDA scratch buffer size overflow".to_owned())?;
        let real = context.client().empty(bytes);
        let imag = context.client().empty(bytes);
        ensure_buffer_registered(context, real.clone())?;
        ensure_buffer_registered(context, imag.clone())?;
        Ok(Self { real, imag })
    }
}

pub(super) fn allocate_empty(
    context: &CudaContext,
    bytes: usize,
) -> Result<cubecl::server::Handle, String> {
    let handle = context.client().empty(bytes);
    ensure_buffer_registered(context, handle.clone())?;
    Ok(handle)
}

pub(super) fn state_buffers_bytes(len: usize) -> Result<usize, CoreError> {
    checked_device_bytes(
        len.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA statevector component count",
        })?,
        "CUDA statevector buffers",
    )
}

pub(super) fn state_component_bytes(len: usize) -> Result<usize, CoreError> {
    checked_device_bytes(len, "CUDA statevector component buffer")
}

fn checked_device_bytes(elements: usize, operation: &'static str) -> Result<usize, CoreError> {
    elements
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

pub(super) fn unitary_resource_bytes(arity: usize) -> Result<usize, CoreError> {
    unitary_resource_allocation_bytes(arity)?
        .into_iter()
        .try_fold(0usize, |total, bytes| {
            total
                .checked_add(bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "CUDA unitary resource buffers",
                })
        })
}

pub(super) fn unitary_resource_allocation_bytes(arity: usize) -> Result<[usize; 4], CoreError> {
    let dim = 1usize
        .checked_shl(arity as u32)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA unitary dimension",
        })?;
    let matrix_elements = dim
        .checked_mul(dim)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA unitary matrix elements",
        })?;
    let matrix_bytes = checked_device_bytes(matrix_elements, "CUDA unitary matrix buffer")?;
    let mask_bytes = checked_device_bytes(arity, "CUDA unitary target mask buffer")?;
    Ok([matrix_bytes, matrix_bytes, mask_bytes, mask_bytes])
}

pub(super) fn max_allocation_bytes(context: &CudaContext) -> Result<usize, CoreError> {
    usize::try_from(context.client().properties().memory.max_page_size).map_err(|_| {
        CoreError::ResourceSizeOverflow {
            operation: "CUDA device max_page_size conversion",
        }
    })
}

pub(super) fn preflight_allocation(bytes: usize, limit_bytes: usize) -> Result<(), CoreError> {
    if bytes > limit_bytes {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: bytes,
            limit_bytes,
        });
    }
    Ok(())
}

pub(super) fn catch_resource_stage<T>(
    requested_bytes: usize,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, CoreError> {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(Ok(value)) => Ok(value),
        Ok(Err(detail)) => Err(CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: detail,
        }),
        Err(_) => Err(CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: "CUDA allocation operation panicked".to_owned(),
        }),
    }
}

pub(super) fn ensure_buffer_registered(
    context: &CudaContext,
    handle: cubecl::server::Handle,
) -> Result<(), String> {
    context
        .client()
        .check([&handle])
        .map_err(|error| error.to_string())
}

pub(super) fn upload_f32(
    context: &CudaContext,
    values: &[f32],
) -> Result<cubecl::server::Handle, String> {
    let bytes = f32_bytes(values)?;
    let handle = context.client().create_from_slice(&bytes);
    ensure_buffer_registered(context, handle.clone())?;
    Ok(handle)
}

pub(super) fn upload_u32(
    context: &CudaContext,
    values: &[u32],
) -> Result<cubecl::server::Handle, String> {
    let bytes = u32_bytes(values)?;
    let handle = context.client().create_from_slice(&bytes);
    ensure_buffer_registered(context, handle.clone())?;
    Ok(handle)
}

pub(super) fn f32_bytes(values: &[f32]) -> Result<Vec<u8>, String> {
    let byte_len = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| "CUDA f32 upload byte length overflow".to_owned())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|error| format!("CUDA f32 upload allocation failed: {error}"))?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}

pub(super) fn u32_bytes(values: &[u32]) -> Result<Vec<u8>, String> {
    let byte_len = values
        .len()
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| "CUDA u32 upload byte length overflow".to_owned())?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_len)
        .map_err(|error| format!("CUDA u32 upload allocation failed: {error}"))?;
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    Ok(bytes)
}
