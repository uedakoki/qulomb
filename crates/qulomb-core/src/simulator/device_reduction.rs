//! Typed readback and resource checks for the shared GPU Pauli tree.

use super::{
    gpu::{check_capacity, Gpu},
    runtime::{folded, host, pauli::general_pauli_masks},
    Pauli, PreparedReductionResult,
};
use crate::error::CoreError;
use cubecl::{prelude::*, server::Handle};
use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    time::Instant,
};

struct Reduction<'a> {
    planes: folded::Planes<'a>,
    limit: usize,
    serial: bool,
}

pub(super) fn evaluate<F: Float + CubeElement + Into<f64>>(
    client: &Client,
    re: &Handle,
    im: &Handle,
    len: usize,
    terms: &[Vec<(Pauli, usize)>],
    max_buffer_bytes: usize,
    gpu: Gpu,
) -> Result<PreparedReductionResult, CoreError> {
    if !len.is_power_of_two() || len > 1 << 30 {
        return Err(CoreError::UnsupportedCapability(
            "Pauli fold requires at most 30 qubits",
        ));
    }
    let masks = general_pauli_masks(len.ilog2() as usize, terms, true)?;
    let backend = Reduction {
        planes: folded::Planes {
            client,
            re_handle: re,
            im_handle: im,
            len,
        },
        limit: max_buffer_bytes,
        serial: match gpu {
            #[cfg(feature = "cuda")]
            Gpu::Cuda => false,
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            Gpu::Vulkan => true,
        },
    };
    catch_unwind(AssertUnwindSafe(|| folded::evaluate::<F>(&backend, &masks)))
        .map_err(|_| CoreError::BackendExecutionFailed("GPU Pauli reduction failed".to_owned()))?
}

pub(super) fn inner_product<F: Float + CubeElement + Into<f64>>(
    ket: folded::Planes<'_>,
    bra: folded::Planes<'_>,
    limit: usize,
    gpu: Gpu,
) -> Result<PreparedReductionResult, CoreError> {
    let backend = Reduction {
        planes: ket,
        limit,
        serial: match gpu {
            #[cfg(feature = "cuda")]
            Gpu::Cuda => false,
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            Gpu::Vulkan => true,
        },
    };
    folded::inner_product::<F>(&backend, bra)
}

impl<F: Float + CubeElement + Into<f64>> folded::Backend<F> for Reduction<'_> {
    fn serial_finish(&self) -> bool {
        self.serial
    }
    fn planes(&self) -> folded::Planes<'_> {
        self.planes
    }

    fn allocate(
        &self,
        output_bytes: usize,
        scratch_bytes: usize,
        extent: usize,
    ) -> Result<folded::Buffers, CoreError> {
        let client = self.planes.client;
        let requested_bytes = output_bytes.max(scratch_bytes);
        if requested_bytes > self.limit {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes,
                limit_bytes: self.limit,
            });
        }
        let hardware = &client.properties().hardware;
        let block = if self.serial { 1 } else { folded::BLOCK_SIZE };
        if extent > u32::MAX as usize
            || hardware.max_units_per_cube < block as u32
            || hardware.max_cube_dim.0 < block as u32
            || hardware.max_cube_count.0 < 4
            || hardware.max_shared_memory_size < block * size_of::<F>()
        {
            return Err(CoreError::UnsupportedCapability(
                "GPU Pauli reduction exceeds device limits",
            ));
        }
        check_capacity(
            self.planes
                .len
                .checked_mul(size_of::<F>())
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "GPU reduction state plane",
                })?,
            scratch_bytes,
            output_bytes,
            client.properties().memory.max_memory(),
        )?;
        Ok(folded::Buffers {
            address: AddressType::U32,
            scratch: host::empty(client, scratch_bytes)?,
            output: host::empty(client, output_bytes)?,
        })
    }

    fn launch(&self, _message: &'static str, run: impl FnOnce()) -> Result<(), CoreError> {
        run();
        Ok(())
    }

    fn read_expectations(
        &self,
        output: Handle,
        count: usize,
        _context: &'static str,
        mut values: Vec<f64>,
        reduction_dispatch_count: usize,
        temporary_buffer_bytes: usize,
    ) -> Result<PreparedReductionResult, CoreError> {
        let client = self.planes.client;
        cubecl::future::block_on(client.sync_buffers([&output]))
            .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
        let start = Instant::now();
        let bytes = client
            .read_one(output)
            .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
        let host_device_transfer_seconds = start.elapsed().as_secs_f64();
        if bytes.len() != count * size_of::<F>() {
            return Err(CoreError::BackendExecutionFailed(
                "unexpected Pauli readback length".to_owned(),
            ));
        }
        values.extend(F::from_bytes(&bytes).iter().copied().map(Into::<f64>::into));
        Ok(PreparedReductionResult {
            values,
            host_device_transfer_seconds,
            host_device_transfer_bytes: bytes.len(),
            reduction_dispatch_count,
            temporary_buffer_bytes,
        })
    }
}

pub(super) fn probabilities<F: Float + CubeElement + Into<f64>>(
    planes: folded::Planes<'_>,
    limit: usize,
    subset: Option<&[usize]>,
) -> Result<PreparedReductionResult, CoreError> {
    use crate::kernels::probability::{gpu_marginal_kernel, probabilities_kernel};
    use crate::statevector::try_reserve_vec;

    let folded::Planes {
        client,
        re_handle,
        im_handle,
        len,
    } = planes;
    let count = match subset {
        Some(qs) => super::cpu::marginal_output_len(qs.len())?,
        None => len,
    };
    let descriptor_bytes = subset.map_or(0, |qs| qs.len().max(1) * size_of::<u32>());
    let plane = len
        .checked_mul(size_of::<F>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "GPU probability plane",
        })?;
    let output_bytes = count * size_of::<F>();
    let requested_bytes = output_bytes.max(descriptor_bytes);
    if requested_bytes > limit {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes,
            limit_bytes: limit,
        });
    }
    check_capacity(
        plane,
        descriptor_bytes,
        output_bytes,
        client.properties().memory.max_memory(),
    )?;
    let address = if len > u32::MAX as usize {
        AddressType::U64
    } else {
        AddressType::U32
    };
    let (grid, dim, width) = super::runtime::gate_grid(client, count, address)
        .map_err(|_| CoreError::UnsupportedCapability("unsupported GPU probability grid"))?;
    let values = try_reserve_vec(count)?;
    let output = host::empty(client, output_bytes)?;
    // SAFETY: The retained planes each have len scalars. Validated distinct
    // qubits index those planes, and the grid covers exactly count live bins.
    unsafe {
        let re = BufferArg::from_raw_parts(re_handle.clone(), len);
        let im = BufferArg::from_raw_parts(im_handle.clone(), len);
        let out = BufferArg::from_raw_parts(output.clone(), count);
        if let Some(qs) = subset {
            let mut indices = try_reserve_vec(qs.len().max(1))?;
            for &q in qs {
                indices.push(q as u32);
            }
            if indices.is_empty() {
                indices.push(0);
            }
            let descriptors = host::upload(client, &indices)?;
            gpu_marginal_kernel::launch_unchecked::<F>(
                client,
                grid,
                dim,
                width,
                re,
                im,
                BufferArg::from_raw_parts(descriptors, indices.len()),
                out,
                len,
                count,
                qs.len(),
            );
        } else {
            probabilities_kernel::launch_unchecked::<F, F>(
                client, grid, dim, width, re, im, out, len,
            );
        }
    }
    let backend = Reduction {
        planes,
        limit,
        serial: false,
    };
    <Reduction as folded::Backend<F>>::read_expectations(
        &backend,
        output,
        count,
        "GPU probabilities",
        values,
        1,
        descriptor_bytes,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_probability_bins_and_payloads() -> Result<(), CoreError> {
        host::with_client(|client| {
            for precision in [
                crate::statevector::Precision::F32,
                crate::statevector::Precision::F64,
            ] {
                let re = [0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0];
                let im = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0];
                let upload = |xs: [f64; 8]| match precision {
                    crate::statevector::Precision::F32 => {
                        host::upload(client, &xs.map(|x| x as f32))
                    }
                    crate::statevector::Precision::F64 => host::upload(client, &xs),
                };
                let planes = folded::Planes {
                    client,
                    re_handle: &upload(re)?,
                    im_handle: &upload(im)?,
                    len: 8,
                };
                let reduce = |subset: Option<&[usize]>, limit| match precision {
                    crate::statevector::Precision::F32 => {
                        probabilities::<f32>(planes, limit, subset)
                    }
                    crate::statevector::Precision::F64 => {
                        probabilities::<f64>(planes, limit, subset)
                    }
                };
                let full = reduce(None, usize::MAX)?;
                assert_eq!(full.values, [0., 0.25, 0., 0.25, 0.25, 0.25, 0., 0.]);
                assert_eq!(
                    full.host_device_transfer_bytes,
                    8 * precision.scalar_bytes()
                );
                let bins = reduce(Some(&[2, 0]), usize::MAX)?;
                assert_eq!(bins.values, [0., 0.25, 0.5, 0.25]);
                assert_eq!(
                    bins.host_device_transfer_bytes,
                    4 * precision.scalar_bytes()
                );
                assert_eq!(reduce(Some(&[]), usize::MAX)?.values, [1.]);
                assert!(matches!(
                    reduce(None, 31),
                    Err(CoreError::ResourceLimitExceeded { .. })
                ));
            }
            Ok(())
        })
    }
}
