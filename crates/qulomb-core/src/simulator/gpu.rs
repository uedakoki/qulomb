//! Shared statevector execution for typed `CubeCL` GPU kernels.
mod shots;
use super::{
    cpu::kernels::{launch_state, Amplitude},
    device_reduction,
    prepared::PreparedBackend,
    prepared_state_accounting,
    runtime::{self, catch_stage, LifecycleStage},
    ExecutionPlan, Pauli, PlanBackend, PlanBackendKind, PlanReadback, PreparedReductionResult,
    PreparedState, RunOptions,
};
use crate::{
    circuit::Circuit,
    error::CoreError,
    statevector::{state_len, try_reserve_vec, Precision, StateVector, StateVectorPartsMut},
};
use cubecl::{
    prelude::{AddressType, Client, CubeDim, CubeElement},
    server::Handle,
};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum Gpu {
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    Vulkan,
}

pub(super) fn check_capacity(
    plane: usize,
    scratch: usize,
    output: usize,
    capacity: Option<u64>,
) -> Result<(), CoreError> {
    let requested_bytes = plane
        .checked_mul(2)
        .and_then(|n| n.checked_add(scratch))
        .and_then(|n| n.checked_add(output))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "live GPU buffers",
        })?;
    let limit_bytes = capacity
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(usize::MAX);
    if requested_bytes > limit_bytes {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes,
            limit_bytes,
        });
    }
    Ok(())
}

pub(super) fn check_grid(client: &Client, len: usize, scalar: usize) -> Result<(), CoreError> {
    let hardware = &client.properties().hardware;
    let (x, y, z) = hardware.max_cube_count;
    if hardware.plane_size_max == 0 || hardware.plane_size_max > hardware.max_units_per_cube {
        return Err(CoreError::UnsupportedCapability("invalid GPU plane size"));
    }
    let units = CubeDim::new(client, len).num_elems();
    let limit_bytes = [x, y, z, units]
        .into_iter()
        .fold(scalar, |n, axis| n.saturating_mul(axis as usize));
    if len > limit_bytes / scalar {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: len * scalar,
            limit_bytes,
        });
    }
    runtime::gate_grid(client, len, AddressType::U32).map_err(|_| {
        CoreError::UnsupportedCapability("GPU lacks the required block or address width")
    })?;
    Ok(())
}

impl Gpu {
    pub(super) fn name(self) -> &'static str {
        match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => "cuda",
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            Self::Vulkan => "vulkan",
        }
    }

    pub(super) fn client(self, precision: Precision) -> Result<(Client, usize), CoreError> {
        let (client, limit) = match self {
            #[cfg(feature = "cuda")]
            Self::Cuda => (runtime::cuda_client()?, usize::MAX),
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            Self::Vulkan => super::vulkan::public_client(precision)?,
        };
        let properties = client.properties();
        super::dispatch::check_gpu_precision(&properties.features, precision)?;
        let page = usize::try_from(properties.memory.max_page_size).unwrap_or(usize::MAX);
        Ok((client, limit.min(page)))
    }

    pub(super) fn run(
        self,
        circuit: &Circuit,
        options: RunOptions<'_>,
        fusion: bool,
    ) -> Result<StateVector, CoreError> {
        let (_, state, _) = self.execute(circuit, options, fusion, PlanReadback::StateVector)?;
        Ok(state)
    }

    pub(super) fn prepare(
        self,
        circuit: &Circuit,
        options: RunOptions<'_>,
        fusion: bool,
    ) -> Result<PreparedState, CoreError> {
        let (plan, _, resident) =
            self.execute(circuit, options, fusion, PlanReadback::NoReadback)?;
        Ok(PreparedState {
            accounting: prepared_state_accounting(&plan)?,
            host: Some(plan.into_host()),
            backend: Some(PreparedBackend::Gpu(resident)),
        })
    }

    pub(super) fn probabilities(
        self,
        circuit: &Circuit,
        options: RunOptions<'_>,
        fusion: bool,
    ) -> Result<(Vec<f64>, f64, usize), CoreError> {
        let len = state_len(circuit.n_qubits())?;
        let readback =
            PlanReadback::buffer(len, options.precision.scalar_bytes(), len, size_of::<f64>())?;
        let (_, _, resident) = self.execute(circuit, options, fusion, readback)?;
        let result = resident.probabilities(None)?;
        Ok((
            result.values,
            result.host_device_transfer_seconds,
            result.host_device_transfer_bytes,
        ))
    }

    fn execute<'a>(
        self,
        circuit: &Circuit,
        options: RunOptions<'a>,
        fusion: bool,
        readback: PlanReadback,
    ) -> Result<(ExecutionPlan<'a>, StateVector, Resident), CoreError> {
        #[cfg(feature = "cuda")]
        if self == Self::Cuda {
            if !runtime::cuda_target_os_supported() {
                return Err(CoreError::UnsupportedCapability(
                    "cuda is supported only on linux",
                ));
            }
            if std::env::var("QULOMB_FORCE_CUDA_UNAVAILABLE").as_deref() == Ok("1") {
                return Err(CoreError::DeviceUnavailable("cuda"));
            }
        }
        let output = match readback {
            PlanReadback::Buffer { raw_bytes, .. } => {
                Some(super::DeviceAllocationMember::Output(raw_bytes))
            }
            _ => None,
        };
        let plan = ExecutionPlan::new_with_readback_and_fusion(
            circuit,
            options,
            PlanBackendKind::Gpu(self),
            output.as_slice(),
            readback,
            fusion,
        )?;
        let len = state_len(circuit.n_qubits())?;
        // The folded Pauli masks reserve the top two bits for the phase.
        let plane = len.checked_mul(options.precision.scalar_bytes()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "GPU state plane",
            },
        )?;
        if len > 1 << 30 {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: plane,
                limit_bytes: (1usize << 30).saturating_mul(options.precision.scalar_bytes()),
            });
        }
        let (client, limit) = self.client(options.precision)?;
        let (largest, workspace) = plan.gate_device_storage();
        let requested = plane.max(largest);
        if requested > limit {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: requested,
                limit_bytes: limit,
            });
        }
        check_capacity(plane, workspace, 0, client.properties().memory.max_memory())?;
        check_grid(&client, len, options.precision.scalar_bytes())?;
        let mut state = plan.initial_state().materialize(len, options.precision)?;
        let transfer = matches!(readback, PlanReadback::StateVector);
        let resident = catch_stage(self.name(), LifecycleStage::Launch, || {
            Ok(match state.parts_mut() {
                StateVectorPartsMut::F32 { re, im } => {
                    self.launch(client, limit, &plan, re, im, transfer)
                }
                StateVectorPartsMut::F64 { re, im } => {
                    self.launch(client, limit, &plan, re, im, transfer)
                }
            })
        })??;
        Ok((plan, state, resident))
    }

    fn launch<F: Amplitude>(
        self,
        client: Client,
        limit: usize,
        plan: &ExecutionPlan<'_>,
        real: &mut [F],
        imag: &mut [F],
        transfer: bool,
    ) -> Result<Resident, CoreError> {
        let PlanBackend::Gpu(operations) = plan.backend() else {
            return Err(CoreError::BackendExecutionFailed(
                "incompatible GPU plan".to_owned(),
            ));
        };
        let mut re = runtime::host::upload(&client, real)?;
        let mut im = runtime::host::upload(&client, imag)?;
        launch_state::<F>(
            &client,
            &mut re,
            &mut im,
            real.len(),
            plan.circuit(),
            operations.as_deref(),
        )?;
        let resident = Resident {
            gpu: self,
            client,
            re,
            im,
            len: real.len(),
            precision: plan.options().precision,
            limit,
        };
        resident.synchronize()?;
        if transfer {
            resident.read(&resident.re, real)?;
            resident.read(&resident.im, imag)?;
        }
        Ok(resident)
    }
}

pub(crate) struct Resident {
    pub(super) gpu: Gpu,
    pub(super) client: Client,
    re: Handle,
    im: Handle,
    len: usize,
    pub(super) precision: Precision,
    limit: usize,
}

impl std::fmt::Debug for Resident {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Resident")
            .field("gpu", &self.gpu)
            .field("precision", &self.precision)
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Resident {
    fn planes(&self) -> runtime::folded::Planes<'_> {
        runtime::folded::Planes {
            client: &self.client,
            re_handle: &self.re,
            im_handle: &self.im,
            len: self.len,
        }
    }

    pub(super) fn probabilities(
        &self,
        subset: Option<&[usize]>,
    ) -> Result<PreparedReductionResult, CoreError> {
        catch_stage(self.gpu.name(), LifecycleStage::Launch, || {
            Ok(match self.precision {
                Precision::F32 => {
                    device_reduction::probabilities::<f32>(self.planes(), self.limit, subset)
                }
                Precision::F64 => {
                    device_reduction::probabilities::<f64>(self.planes(), self.limit, subset)
                }
            })
        })?
    }

    pub(super) fn inner_product(&self, bra: &Self) -> Result<PreparedReductionResult, CoreError> {
        if self.gpu != bra.gpu || self.precision != bra.precision {
            return Err(CoreError::InvalidInput(
                "incompatible overlap backend or precision",
            ));
        }
        catch_stage(self.gpu.name(), LifecycleStage::Launch, || {
            Ok(match self.precision {
                Precision::F32 => device_reduction::inner_product::<f32>(
                    self.planes(),
                    bra.planes(),
                    self.limit,
                    self.gpu,
                ),
                Precision::F64 => device_reduction::inner_product::<f64>(
                    self.planes(),
                    bra.planes(),
                    self.limit,
                    self.gpu,
                ),
            })
        })?
    }

    pub(super) fn synchronize(&self) -> Result<(), CoreError> {
        catch_stage(self.gpu.name(), LifecycleStage::Synchronization, || {
            cubecl::future::block_on(self.client.sync()).map_err(|e| e.to_string())
        })
    }

    fn read<F: CubeElement>(&self, handle: &Handle, dst: &mut [F]) -> Result<(), CoreError> {
        catch_stage(self.gpu.name(), LifecycleStage::Readback, || {
            let bytes = self
                .client
                .read_one(handle.clone())
                .map_err(|e| e.to_string())?;
            if bytes.len() != size_of_val(dst) {
                return Err("unexpected GPU buffer length".to_owned());
            }
            dst.copy_from_slice(F::from_bytes(&bytes));
            Ok(())
        })
    }

    pub(super) fn z_terms<'a>(
        &self,
        rows: impl ExactSizeIterator<Item = &'a [usize]>,
    ) -> Result<PreparedReductionResult, CoreError> {
        let mut terms = try_reserve_vec(rows.len())?;
        for row in rows {
            let mut term = try_reserve_vec(row.len())?;
            term.extend(row.iter().map(|&i| (Pauli::Z, i)));
            terms.push(term);
        }
        self.evaluate(&terms)
    }

    pub(super) fn evaluate(
        &self,
        terms: &[Vec<(Pauli, usize)>],
    ) -> Result<PreparedReductionResult, CoreError> {
        catch_stage(self.gpu.name(), LifecycleStage::Launch, || {
            Ok(match self.precision {
                Precision::F32 => device_reduction::evaluate::<f32>(
                    &self.client,
                    &self.re,
                    &self.im,
                    self.len,
                    terms,
                    self.limit,
                    self.gpu,
                ),
                Precision::F64 => device_reduction::evaluate::<f64>(
                    &self.client,
                    &self.re,
                    &self.im,
                    self.len,
                    terms,
                    self.limit,
                    self.gpu,
                ),
            })
        })?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_and_workspace_must_fit_together() {
        assert_eq!(check_capacity(8, 4, 2, Some(22)), Ok(()));
        assert_eq!(
            check_capacity(8, 4, 2, Some(21)),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 22,
                limit_bytes: 21,
            })
        );
        assert!(matches!(
            check_capacity(usize::MAX / 2, 1, 1, None),
            Err(CoreError::ResourceSizeOverflow { .. })
        ));
    }
}
