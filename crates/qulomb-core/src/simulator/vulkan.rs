//! Linux Vulkan/SPIR-V adapter and the original f32 diagnostic path.
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;

use cubecl::{prelude::*, WgpuCompilationOptions};
use cubecl_wgpu::{init_device_with_api, vulkan, RuntimeOptions, Vulkan, WgpuSetup};

use super::{DeviceAllocationMember, ExecutionPlan, PlanBackendKind, PlanReadback, RunOptions};
use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    statevector::{
        state_len, try_reserve_vec, Precision, StateVector, StateVectorParts, StateVectorPartsMut,
    },
};

const WORKGROUP: u32 = 64;

#[cfg(test)]
static DEVICE_REGISTRATIONS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(crate) struct VulkanResult {
    pub(crate) state: StateVector,
    pub(crate) probabilities: Vec<f32>,
    pub(crate) z_expectation: f32,
}

pub(crate) struct VulkanContext {
    client: Client,
    limits: wgpu::Limits,
    info: wgpu::AdapterInfo,
    features: wgpu::Features,
}

fn backend_work<T>(operation: &str, work: impl FnOnce() -> T) -> Result<T, CoreError> {
    catch_unwind(AssertUnwindSafe(work))
        .map_err(|_| CoreError::BackendExecutionFailed(format!("vulkan {operation} panicked")))
}

fn allocate<T>(requested_bytes: usize, work: impl FnOnce(usize) -> T) -> Result<T, CoreError> {
    catch_unwind(AssertUnwindSafe(|| work(requested_bytes))).map_err(|_| {
        CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: "vulkan buffer allocation panicked".to_owned(),
        }
    })
}

fn admit_precision(features: wgpu::Features, precision: Precision) -> Result<(), CoreError> {
    if precision == Precision::F64 && !features.contains(wgpu::Features::SHADER_F64) {
        return Err(CoreError::UnsupportedCapability(
            "vulkan f64 requires SHADER_F64 on the logical device",
        ));
    }
    Ok(())
}

pub(super) fn public_client(precision: Precision) -> Result<(Client, usize), CoreError> {
    // CubeCL registers a new server for each initialization. Share that registration
    // across precisions, but never reuse one for a different requested adapter.
    static CONTEXTS: Mutex<BTreeMap<String, VulkanContext>> = Mutex::new(BTreeMap::new());
    let name = std::env::var("QULOMB_VULKAN_ADAPTER")
        .ok()
        .filter(|s| !s.is_empty())
        .ok_or(CoreError::DeviceUnavailable("vulkan"))?;
    let mut contexts = CONTEXTS
        .lock()
        .map_err(|_| CoreError::DeviceUnavailable("vulkan"))?;
    let context = match contexts.entry(name) {
        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::btree_map::Entry::Vacant(entry) => {
            let context = VulkanContext::new(entry.key()).map_err(|error| match error {
                CoreError::BackendExecutionFailed(_) => CoreError::DeviceUnavailable("vulkan"),
                other => other,
            })?;
            entry.insert(context)
        }
    };
    admit_precision(context.features, precision)?;
    let limits = &context.limits;
    let memory = &context.client.properties().memory;
    let alignment = memory
        .alignment
        .max(u64::from(limits.min_storage_buffer_offset_alignment))
        .max(u64::from(limits.min_uniform_buffer_offset_alignment));
    if !alignment.is_power_of_two() {
        return Err(CoreError::BackendExecutionFailed(
            "invalid Vulkan alignment".to_owned(),
        ));
    }
    let cap = memory
        .max_page_size
        .min(limits.max_buffer_size)
        .min(limits.max_storage_buffer_binding_size);
    Ok((
        context.client.clone(),
        usize::try_from(cap - cap % alignment).unwrap_or(usize::MAX),
    ))
}

impl VulkanContext {
    // Select an exact adapter name rather than accepting an implicit CPU adapter.
    pub(crate) fn new(adapter_name: &str) -> Result<Self, CoreError> {
        let instance = backend_work("instance initialization", || {
            wgpu::Instance::new(wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            })
        })?;
        let adapters = backend_work("adapter enumeration", || {
            cubecl::future::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
        })?;
        #[cfg(test)]
        eprintln!(
            "Enumerated Vulkan adapters: {:?}",
            adapters
                .iter()
                .map(wgpu::Adapter::get_info)
                .collect::<Vec<_>>()
        );
        let adapter = adapters
            .into_iter()
            .filter(|adapter| {
                matches!(
                    adapter.get_info().device_type,
                    wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                )
            })
            .find(|adapter| {
                let info = adapter.get_info();
                info.backend == wgpu::Backend::Vulkan && info.name == adapter_name
            })
            .ok_or(CoreError::DeviceUnavailable("vulkan"))?;
        let features = adapter.features();
        admit_features(features)?;
        let info = adapter.get_info();
        let (device, queue) = backend_work("device request", || {
            cubecl::future::block_on(vulkan::request_vulkan_device(&adapter))
        })?
        .ok_or(CoreError::UnsupportedCapability(
            "vulkan adapter lacks CubeCL SPIR-V prerequisites",
        ))?;
        let limits = device.limits();
        let features = device.features();
        let proof_adapter = adapter.clone();
        let id = backend_work("CubeCL initialization", || {
            #[cfg(test)]
            DEVICE_REGISTRATIONS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            init_device_with_api::<Vulkan>(
                WgpuSetup {
                    instance,
                    adapter,
                    device,
                    queue,
                    backend: wgpu::Backend::Vulkan,
                },
                RuntimeOptions::default(),
            )
        })?;
        let client = backend_work("client lookup", || cubecl::Device::Wgpu(id).client())?;
        // The server uses this same registration and AutoCompiler selector.
        // Runtime::name() alone cannot prove which compiler was selected.
        let mut properties = client.properties().clone();
        let mut options = WgpuCompilationOptions::default();
        if !vulkan::register_vulkan_features(&proof_adapter, &mut properties, &mut options)
            || !options.supports_vulkan_compiler
        {
            return Err(CoreError::UnsupportedCapability(
                "vulkan SPIR-V compiler selection failed",
            ));
        }
        if !options.supports_u64 {
            return Err(CoreError::UnsupportedCapability(
                "vulkan compiler lacks u64 arithmetic",
            ));
        }
        Ok(Self {
            client,
            limits,
            info,
            features,
        })
    }
}

pub(super) fn validate_gate_capabilities(circuit: &Circuit) -> Result<(), CoreError> {
    if circuit.gates().iter().any(|gate| {
        !matches!(
            gate,
            Gate::H { .. }
                | Gate::X { .. }
                | Gate::Rx { .. }
                | Gate::Ry { .. }
                | Gate::Rz { .. }
                | Gate::Cnot { .. }
        )
    }) {
        return Err(CoreError::UnsupportedCapability(
            "vulkan prototype supports H/X/Rx/Ry/Rz/CNOT only",
        ));
    }
    // U32 addressing is independent of the u64 arithmetic in the shared kernels.
    if state_len(circuit.n_qubits())? > u32::MAX as usize {
        return Err(CoreError::UnsupportedCapability(
            "vulkan prototype requires U32 addresses",
        ));
    }
    Ok(())
}

fn request_plan<'a>(
    circuit: &Circuit,
    options: RunOptions<'a>,
    z_target: usize,
) -> Result<ExecutionPlan<'a>, CoreError> {
    circuit.validate()?;
    let len = state_len(circuit.n_qubits())?;
    // Shared initial-state validation precedes unsupported precision/gates.
    super::plan::ValidatedInitialState::validate(options, PlanBackendKind::VulkanDirect, len)?;
    if z_target >= circuit.n_qubits() {
        return Err(CoreError::QubitOutOfRange(z_target));
    }
    validate_gate_capabilities(circuit)?;
    let bytes = checked_bytes(len)?;
    let raw_bytes = bytes.checked_mul(3).and_then(|n| n.checked_add(4)).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "vulkan combined readback",
        },
    )?;
    ExecutionPlan::new_with_readback_and_pre_dispatch_outputs(
        circuit,
        options,
        PlanBackendKind::VulkanDirect,
        &[
            DeviceAllocationMember::Output(bytes),
            // The in-place Z reduction buffer is allocated before dispatch and
            // retained through readback, just like the probability output.
            DeviceAllocationMember::Output(bytes),
            DeviceAllocationMember::Output(4),
        ],
        PlanReadback::Buffer {
            raw_bytes,
            final_vec_bytes: bytes,
        },
    )
}

fn admit_features(features: wgpu::Features) -> Result<(), CoreError> {
    if !features.contains(wgpu::Features::SHADER_INT64) {
        return Err(CoreError::UnsupportedCapability(
            "vulkan requires SHADER_INT64 arithmetic",
        ));
    }
    if !features.contains(wgpu::Features::PASSTHROUGH_SHADERS) {
        return Err(CoreError::UnsupportedCapability(
            "vulkan requires PASSTHROUGH_SHADERS",
        ));
    }
    Ok(())
}

fn checked_bytes(len: usize) -> Result<usize, CoreError> {
    len.checked_mul(4).ok_or(CoreError::ResourceSizeOverflow {
        operation: "vulkan f32 buffer bytes",
    })
}

fn preflight(
    plan: &ExecutionPlan<'_>,
    limits: &wgpu::Limits,
    page_size: u64,
    alignment: u64,
) -> Result<(), CoreError> {
    if limits.max_compute_invocations_per_workgroup < WORKGROUP
        || limits.max_compute_workgroup_size_x < WORKGROUP
        || limits.max_compute_workgroup_size_y < 1
        || limits.max_compute_workgroup_size_z < 1
        || limits.max_storage_buffers_per_shader_stage < 4
        || limits.max_uniform_buffers_per_shader_stage < 1
        || limits.max_bind_groups < 1
        || limits.max_bindings_per_bind_group < 4
    {
        return Err(CoreError::UnsupportedCapability(
            "vulkan limits cannot support prototype bindings/workgroup",
        ));
    }
    let alignment = alignment
        .max(u64::from(limits.min_storage_buffer_offset_alignment))
        .max(u64::from(limits.min_uniform_buffer_offset_alignment));
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(CoreError::BackendExecutionFailed(
            "vulkan allocation alignment is invalid".to_owned(),
        ));
    }
    // ponytail: a single bounded 1-D dispatch suffices for this prototype.
    // Revisit multidimensional dispatch only for a separately approved larger workload.
    let dispatch_bytes =
        u64::from(limits.max_compute_workgroups_per_dimension) * u64::from(WORKGROUP) * 4;
    let cap = page_size
        .min(limits.max_buffer_size)
        .min(limits.max_storage_buffer_binding_size)
        .min(dispatch_bytes);
    for member in plan.device_allocations() {
        let bytes = member.bytes() as u64;
        let padded = bytes
            .checked_add(alignment - 1)
            .map(|n| n / alignment * alignment)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "vulkan aligned allocation",
            })?;
        if padded > cap {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: usize::try_from(padded).map_err(|_| {
                    CoreError::ResourceSizeOverflow {
                        operation: "vulkan padded bytes",
                    }
                })?,
                limit_bytes: usize::try_from(cap).unwrap_or(usize::MAX),
            });
        }
    }
    Ok(())
}

fn dimensions(items: usize) -> (CubeCount, CubeDim) {
    // preflight bounds the full state, so every gate/reduction subset fits too.
    (
        CubeCount::Static(items.div_ceil(WORKGROUP as usize) as u32, 1, 1),
        CubeDim::new_1d(WORKGROUP),
    )
}

fn decode(bytes: &[u8], len: usize) -> Result<&[f32], CoreError> {
    if bytes.len() != checked_bytes(len)?
        || !(bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>())
    {
        return Err(CoreError::BackendExecutionFailed(
            "vulkan readback shape/alignment mismatch".to_owned(),
        ));
    }
    backend_work("readback decode", || f32::from_bytes(bytes))
}

impl VulkanContext {
    // The caller retains this explicitly initialized context. Running a request
    // validates it before execution and never performs adapter lookup/registration.
    pub(crate) fn run(
        &self,
        circuit: &Circuit,
        options: RunOptions<'_>,
        z_target: usize,
    ) -> Result<VulkanResult, CoreError> {
        let plan = request_plan(circuit, options, z_target)?;
        self.execute(plan, z_target)
    }

    fn execute(&self, plan: ExecutionPlan<'_>, z_target: usize) -> Result<VulkanResult, CoreError> {
        let client = &self.client;
        if !client.properties().supports_address(AddressType::U32) {
            return Err(CoreError::UnsupportedCapability(
                "vulkan lacks U32 addressing",
            ));
        }
        let memory = &client.properties().memory;
        preflight(&plan, &self.limits, memory.max_page_size, memory.alignment)?;
        let len = state_len(plan.circuit().n_qubits())?;
        let bytes = checked_bytes(len)?;
        let mut state = plan.initial_state().materialize(len, Precision::F32)?;
        let StateVectorParts::F32 { re, im } = state.parts() else {
            return Err(CoreError::BackendExecutionFailed(
                "vulkan plan precision mismatch".to_owned(),
            ));
        };
        // Keep buffer allocation panics separate from launch/sync/readback failures.
        let re_handle = allocate(bytes, |_| client.create_from_slice(f32::as_bytes(re)))?;
        let im_handle = allocate(bytes, |_| client.create_from_slice(f32::as_bytes(im)))?;
        let probabilities = allocate(bytes, |size| client.empty(size))?;
        let contributions = allocate(bytes, |size| client.empty(size))?;
        let scalar = allocate(4, |size| client.empty(size))?;
        // SAFETY: This closure is used only for the preflighted len-element f32 buffers.
        let arg = |handle: &cubecl::server::Handle| unsafe {
            BufferArg::from_raw_parts(handle.clone(), len)
        };
        backend_work("kernel dispatch", || {
            for gate in plan.circuit().gates() {
                if let Some((target, matrix)) = gate.single_qubit_matrix() {
                    let [r00, i00, r01, i01, r10, i10, r11, i11] = matrix.kernel_entries();
                    let (count, dim) = dimensions(len / 2);
                    // SAFETY: Validated gate target gives disjoint pairs within two len-element buffers.
                    unsafe {
                        crate::kernels::single_qubit::apply_single_qubit_kernel::launch_unchecked::<
                            f32,
                        >(
                            client,
                            count,
                            dim,
                            AddressType::U32,
                            arg(&re_handle),
                            arg(&im_handle),
                            1u32 << target,
                            0,
                            len / 2,
                            r00,
                            i00,
                            r01,
                            i01,
                            r10,
                            i10,
                            r11,
                            i11,
                        );
                    }
                } else if let Gate::Cnot { control, target } = gate {
                    let (count, dim) = dimensions(len);
                    // SAFETY: Validated distinct qubits produce disjoint swaps, bounded by len.
                    unsafe {
                        crate::kernels::controlled::apply_cnot_kernel::launch_unchecked::<f32>(
                            client,
                            count,
                            dim,
                            AddressType::U32,
                            arg(&re_handle),
                            arg(&im_handle),
                            *control as u32,
                            0,
                            *target as u32,
                            0,
                            len,
                        );
                    }
                }
            }
            let (count, dim) = dimensions(len);
            // SAFETY: Preflight checked all len-element buffers and dispatch bounds; the kernels guard excess lanes.
            unsafe {
                crate::kernels::probability::probabilities_kernel::launch_unchecked::<f32, f32>(
                    client,
                    count.clone(),
                    dim,
                    AddressType::U32,
                    arg(&re_handle),
                    arg(&im_handle),
                    arg(&probabilities),
                    len,
                );
                crate::kernels::pauli_expectation::z_expectation_contributions_kernel::launch_unchecked(
                    client, count, dim, AddressType::U32, arg(&re_handle), arg(&im_handle), arg(&contributions), 1u32 << z_target, 0, len,
                );
            }
            let mut stride = len / 2;
            while stride > 0 {
                let (count, dim) = dimensions(stride);
                // SAFETY: Each lane updates one left element and reads its disjoint right partner within len.
                unsafe {
                    crate::kernels::pauli_expectation::pairwise_sum_kernel::launch_unchecked(
                        client,
                        count,
                        dim,
                        AddressType::U32,
                        arg(&contributions),
                        stride,
                        len,
                    );
                }
                stride /= 2;
            }
            // SAFETY: One guarded work item copies contributions[0] to the one-element scalar buffer.
            unsafe {
                crate::kernels::pauli_expectation::copy_expectation_scalar_kernel::launch_unchecked(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    AddressType::U32,
                    arg(&contributions),
                    BufferArg::from_raw_parts(scalar.clone(), 1),
                    0,
                );
            }
        })?;
        drop(plan);
        backend_work("sync", || cubecl::future::block_on(client.sync()))?.map_err(|error| {
            CoreError::BackendExecutionFailed(format!("vulkan synchronization failed: {error}"))
        })?;
        let (re_bytes, im_bytes, probability_bytes, scalar_bytes) =
            backend_work("readback", || {
                (
                    client.read_one_unchecked(re_handle),
                    client.read_one_unchecked(im_handle),
                    client.read_one_unchecked(probabilities),
                    client.read_one_unchecked(scalar),
                )
            })?;
        let re = decode(&re_bytes, len)?;
        let im = decode(&im_bytes, len)?;
        let probability = decode(&probability_bytes, len)?;
        let expectation = decode(&scalar_bytes, 1)?[0];
        if re
            .iter()
            .chain(im)
            .chain(probability)
            .any(|value| !value.is_finite())
            || !expectation.is_finite()
        {
            return Err(CoreError::BackendExecutionFailed(
                "vulkan readback contains non-finite values".to_owned(),
            ));
        }
        let StateVectorPartsMut::F32 {
            re: state_re,
            im: state_im,
        } = state.parts_mut()
        else {
            return Err(CoreError::BackendExecutionFailed(
                "vulkan state precision mismatch".to_owned(),
            ));
        };
        state_re.copy_from_slice(re);
        state_im.copy_from_slice(im);
        let mut probabilities = try_reserve_vec(len)?;
        probabilities.extend_from_slice(probability);
        Ok(VulkanResult {
            state,
            probabilities,
            z_expectation: expectation,
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    use crate::{
        circuit::CircuitBuilder,
        simulator::{cpu, InitialState},
    };

    fn zero_options() -> RunOptions<'static> {
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        }
    }

    #[test]
    fn unsupported_and_invalid_requests_are_rejected_by_the_plan() {
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let bad_shape = RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &[1.0],
                im: &[0.0],
            },
        };
        assert_eq!(
            request_plan(&circuit, bad_shape, 0).err().unwrap().code(),
            crate::error::CoreErrorCode::InvalidInput
        );
        let bad_basis = RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(2),
        };
        assert!(matches!(
            request_plan(&circuit, bad_basis, 0),
            Err(CoreError::BasisIndexOutOfRange { .. })
        ));
        let f64_options = RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        };
        assert!(matches!(
            request_plan(&circuit, f64_options, 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports only f32"
            ))
        ));
        assert!(matches!(
            request_plan(&circuit, zero_options(), 1),
            Err(CoreError::QubitOutOfRange(1))
        ));
        let mut builder = CircuitBuilder::new(1).unwrap();
        builder.z(0).unwrap();
        assert!(matches!(
            request_plan(&builder.build().unwrap(), zero_options(), 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports H/X/Rx/Ry/Rz/CNOT only"
            ))
        ));
        let mut unsupported = CircuitBuilder::new(1).unwrap();
        unsupported.u1(0, 1e40).unwrap();
        assert!(matches!(
            request_plan(&unsupported.build().unwrap(), zero_options(), 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports H/X/Rx/Ry/Rz/CNOT only"
            ))
        ));
        let wide = CircuitBuilder::new(32).unwrap().build().unwrap();
        assert!(matches!(
            request_plan(&wide, zero_options(), 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype requires U32 addresses"
            ))
        ));
    }

    #[test]
    fn f64_requires_enabled_shader_support_without_disabling_f32() {
        let features = wgpu::Features::SHADER_INT64 | wgpu::Features::PASSTHROUGH_SHADERS;
        assert!(matches!(
            admit_precision(features, Precision::F64),
            Err(CoreError::UnsupportedCapability(_))
        ));
        assert!(admit_precision(features, Precision::F32).is_ok());
        assert!(admit_precision(features | wgpu::Features::SHADER_F64, Precision::F64).is_ok());
    }

    #[test]
    fn capabilities_are_admitted_separately() {
        assert!(matches!(
            admit_features(wgpu::Features::PASSTHROUGH_SHADERS),
            Err(CoreError::UnsupportedCapability(
                "vulkan requires SHADER_INT64 arithmetic"
            ))
        ));
        assert!(matches!(
            admit_features(wgpu::Features::SHADER_INT64),
            Err(CoreError::UnsupportedCapability(
                "vulkan requires PASSTHROUGH_SHADERS"
            ))
        ));
        assert!(
            admit_features(wgpu::Features::SHADER_INT64 | wgpu::Features::PASSTHROUGH_SHADERS)
                .is_ok()
        );
    }

    #[test]
    fn readback_peak_includes_the_retained_reduction_buffer() {
        let circuit = CircuitBuilder::new(10).unwrap().build().unwrap();
        let plan = request_plan(&circuit, zero_options(), 0).unwrap();
        let plane = 1024 * size_of::<f32>();
        let device = 4 * plane + 4;
        let raw = 3 * plane + 4;
        assert_eq!(
            plan.resource_estimate().temporary_bytes(),
            device + raw + plane
        );
    }

    #[test]
    fn resources_and_auxiliary_buffers_are_preflighted() {
        let circuit = CircuitBuilder::new(3).unwrap().build().unwrap();
        let plan = request_plan(&circuit, zero_options(), 0).unwrap();
        let limits = wgpu::Limits {
            min_uniform_buffer_offset_alignment: 4,
            min_storage_buffer_offset_alignment: 4,
            ..wgpu::Limits::default()
        };
        assert!(preflight(&plan, &limits, 32, 4).is_ok());
        assert_eq!(
            preflight(&plan, &limits, 31, 4),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 32,
                limit_bytes: 31
            })
        );
        assert_eq!(
            preflight(&plan, &limits, 32, 64),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 64,
                limit_bytes: 32
            })
        );
        let mut bound = limits.clone();
        bound.max_compute_workgroups_per_dimension = 0;
        assert!(matches!(
            preflight(&plan, &bound, 32, 4),
            Err(CoreError::ResourceLimitExceeded { limit_bytes: 0, .. })
        ));
        bound = limits.clone();
        bound.max_compute_workgroup_size_x = WORKGROUP - 1;
        assert!(matches!(
            preflight(&plan, &bound, 32, 4),
            Err(CoreError::UnsupportedCapability(_))
        ));
        // An oversized output must reject before a work closure can allocate/dispatch.
        let extra = ExecutionPlan::new(
            &circuit,
            zero_options(),
            PlanBackendKind::VulkanDirect,
            &[DeviceAllocationMember::Output(33)],
        )
        .unwrap();
        let mut calls = 0;
        let outcome = preflight(&extra, &limits, 32, 4).map(|()| calls += 1);
        assert_eq!(
            outcome,
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 36,
                limit_bytes: 32
            })
        );
        assert_eq!(calls, 0);
        let dispatch_circuit = CircuitBuilder::new(7).unwrap().build().unwrap();
        let dispatch_plan = request_plan(&dispatch_circuit, zero_options(), 0).unwrap();
        bound = limits;
        bound.max_compute_workgroups_per_dimension = 1;
        assert_eq!(
            preflight(&dispatch_plan, &bound, 1024, 4),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 512,
                limit_bytes: 256
            })
        );
    }

    #[test]
    fn readback_and_backend_errors_keep_their_categories() {
        for bytes in [4, 32] {
            assert_eq!(allocate(bytes, |size| size).unwrap(), bytes);
            assert!(matches!(
                allocate(bytes, |_| panic!("injected allocation failure")),
                Err(CoreError::ResourceAllocationFailed { requested_bytes, .. })
                    if requested_bytes == bytes
            ));
        }
        let values = [1.0f32, 2.0];
        assert_eq!(decode(f32::as_bytes(&values), 2).unwrap(), values);
        assert!(matches!(
            decode(f32::as_bytes(&values), 1),
            Err(CoreError::BackendExecutionFailed(_))
        ));
        let words = [0u32; 3];
        assert!(matches!(
            decode(&u32::as_bytes(&words)[1..9], 2),
            Err(CoreError::BackendExecutionFailed(_))
        ));
        assert!(matches!(
            checked_bytes(usize::MAX),
            Err(CoreError::ResourceSizeOverflow { .. })
        ));
        assert!(matches!(
            backend_work("injected runtime failure", || panic!("injection")),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn width_cutoff_and_preflight_precedence_need_no_state_allocation() {
        let circuit = CircuitBuilder::new(31).unwrap().build().unwrap();
        let mut wrong_gate = CircuitBuilder::new(32).unwrap();
        wrong_gate.z(0).unwrap();
        let wrong_gate = wrong_gate.build().unwrap();
        let wide = CircuitBuilder::new(32).unwrap().build().unwrap();
        assert!(matches!(
            request_plan(&wide, zero_options(), 32),
            Err(CoreError::QubitOutOfRange(32))
        ));
        assert!(matches!(
            request_plan(&wrong_gate, zero_options(), 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports H/X/Rx/Ry/Rz/CNOT only"
            ))
        ));
        assert!(matches!(
            request_plan(&wide, zero_options(), 0),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype requires U32 addresses"
            ))
        ));
        assert!(matches!(
            request_plan(
                &wrong_gate,
                RunOptions {
                    precision: Precision::F64,
                    initial_state: InitialState::Zero,
                },
                32,
            ),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports only f32"
            ))
        ));
        // The plan contains sizes, not 2^31-element arrays.
        let plan = request_plan(&circuit, zero_options(), 30).unwrap();
        let limits = wgpu::Limits {
            max_buffer_size: u64::MAX,
            max_storage_buffer_binding_size: u64::MAX,
            max_compute_workgroups_per_dimension: 65_535,
            ..wgpu::Limits::default()
        };
        assert_eq!(
            preflight(&plan, &limits, u64::MAX, 256),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 1usize << 33,
                limit_bytes: 65_535 * 64 * 4,
            })
        );
    }

    #[test]
    fn plan_handoff_keeps_all_gates_and_f32_plane_order() {
        let mut circuit = CircuitBuilder::new(1).unwrap();
        for _ in 0..64 {
            circuit.h(0).unwrap();
        }
        circuit.x(0).unwrap();
        let circuit = circuit.build().unwrap();
        let plan = request_plan(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::F32StateVector {
                    re: &[0.0, -1.0],
                    im: &[0.0, 0.0],
                },
            },
            0,
        )
        .unwrap();
        assert_eq!(plan.circuit().gates().len(), 65);
        assert!(matches!(plan.circuit().gates()[64], Gate::X { target: 0 }));
        let mut state = plan.initial_state().materialize(2, Precision::F32).unwrap();
        let StateVectorPartsMut::F32 { re, im } = state.parts_mut() else {
            panic!("Vulkan input plan must contain f32");
        };
        assert_eq!(re, [0.0, -1.0]);
        assert_eq!(im, [0.0, 0.0]);
        re.copy_from_slice(&[0.5, 0.0]);
        im.copy_from_slice(&[0.0, -0.25]);
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("Vulkan output plan must contain f32");
        };
        assert_eq!(re, [0.5, 0.0]);
        assert_eq!(im, [0.0, -0.25]);
    }

    #[test]
    #[ignore = "requires an explicitly named physical Vulkan GPU"]
    fn hardware_analytic_state_and_z() {
        let adapter =
            std::env::var("QULOMB_VULKAN_ADAPTER").expect("set exact Vulkan adapter name");
        let context = VulkanContext::new(&adapter).expect("Vulkan/SPIR-V initialization");
        assert!(matches!(
            context.info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ));
        let check = |circuit: Circuit,
                     initial_state,
                     z_target,
                     re: [f32; 4],
                     im: [f32; 4],
                     probabilities: [f32; 4],
                     z| {
            let options = RunOptions {
                initial_state,
                ..zero_options()
            };
            let actual = context.run(&circuit, options, z_target).unwrap();
            let StateVectorParts::F32 {
                re: actual_re,
                im: actual_im,
            } = actual.state.parts()
            else {
                panic!("Vulkan must return f32");
            };
            let test = |actual: &[f32], expected: &[f32]| {
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    assert!((a - b).abs() <= 1e-5, "{a} != {b}");
                }
            };
            test(actual_re, &re);
            test(actual_im, &im);
            test(&actual.probabilities, &probabilities);
            test(&[actual.z_expectation], &[z]);
        };
        use std::f64::consts::PI;
        let u = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
        let v = 3.0f32.sqrt() * u;
        let mut phase = CircuitBuilder::new(2).unwrap();
        phase.x(1).unwrap();
        phase.ry(0, PI / 3.0).unwrap();
        phase.cnot(0, 1).unwrap();
        phase.rz(0, PI / 2.0).unwrap();
        check(
            phase.build().unwrap(),
            InitialState::Zero,
            1,
            [0.0, u, v, 0.0],
            [0.0, u, -v, 0.0],
            [0.0, 0.25, 0.75, 0.0],
            -0.5,
        );

        let mut pair = CircuitBuilder::new(2).unwrap();
        pair.h(1).unwrap();
        pair.rx(0, PI / 3.0).unwrap();
        check(
            pair.build().unwrap(),
            InitialState::Basis(2),
            0,
            [v, 0.0, -v, 0.0],
            [0.0, -u, 0.0, u],
            [0.375, 0.125, 0.375, 0.125],
            0.5,
        );
    }

    fn assert_parity(
        context: &VulkanContext,
        circuit: &Circuit,
        options: RunOptions<'_>,
        target: usize,
    ) {
        let actual = context
            .run(circuit, options, target)
            .expect("Vulkan execution must succeed");
        let expected = cpu::run_with_options(circuit, options).unwrap();
        let StateVectorParts::F32 { re, im } = actual.state.parts() else {
            panic!("f32 state")
        };
        let StateVectorParts::F32 {
            re: cpu_re,
            im: cpu_im,
        } = expected.parts()
        else {
            panic!("f32 CPU state")
        };
        assert_eq!(re.len(), cpu_re.len());
        assert_eq!(im.len(), cpu_im.len());
        assert_eq!(actual.probabilities.len(), re.len());
        let mut norm = 0.0f64;
        let mut expectation = 0.0f64;
        for index in 0..re.len() {
            // Existing Metal f32 parity tolerance, without relaxation for Vulkan.
            assert!(re[index].is_finite() && im[index].is_finite());
            assert!((re[index] - cpu_re[index]).abs() <= 1e-5, "real at {index}");
            assert!(
                (im[index] - cpu_im[index]).abs() <= 1e-5,
                "imaginary at {index}"
            );
            let probability = f64::from(cpu_re[index]).powi(2) + f64::from(cpu_im[index]).powi(2);
            assert!((f64::from(actual.probabilities[index]) - probability).abs() <= 1e-5);
            norm += f64::from(re[index]).powi(2) + f64::from(im[index]).powi(2);
            expectation += if index & (1 << target) == 0 {
                probability
            } else {
                -probability
            };
        }
        assert!((norm - 1.0).abs() <= 1e-5);
        assert!((f64::from(actual.z_expectation) - expectation).abs() <= 1e-5);
    }

    #[test]
    #[ignore = "requires explicitly selected Vulkan hardware; absence is a failure"]
    fn hardware_parity() {
        let adapter =
            std::env::var("QULOMB_VULKAN_ADAPTER").expect("set exact Vulkan adapter name");
        let before = DEVICE_REGISTRATIONS.load(std::sync::atomic::Ordering::Relaxed);
        let context = VulkanContext::new(&adapter).expect("Vulkan/SPIR-V initialization");
        let initialized = DEVICE_REGISTRATIONS.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(initialized, before + 1);
        assert!(
            matches!(
                context.info.device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            ),
            "hardware test requires a physical GPU; selected {:?}",
            context.info.device_type
        );
        eprintln!("Vulkan adapter: {:?}\nenabled features: {:?}\nlimits: {:?}\ncompiler: SPIR-V supports_vulkan=true", context.info, context.features, context.limits);
        assert!(matches!(
            VulkanContext::new("__qulomb_missing_adapter__"),
            Err(CoreError::DeviceUnavailable("vulkan"))
        ));
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        assert!(matches!(
            context.run(
                &circuit,
                RunOptions {
                    precision: Precision::F64,
                    initial_state: InitialState::Basis(2),
                },
                0,
            ),
            Err(CoreError::BasisIndexOutOfRange { .. })
        ));
        assert!(matches!(
            context.run(
                &circuit,
                RunOptions {
                    precision: Precision::F64,
                    initial_state: InitialState::Zero,
                },
                0,
            ),
            Err(CoreError::UnsupportedCapability(
                "vulkan prototype supports only f32"
            ))
        ));
        // Bell and GHZ (including enough lanes to span several workgroups).
        for width in [2, 3, 10] {
            let mut builder = CircuitBuilder::new(width).unwrap();
            builder.h(0).unwrap();
            for target in 1..width {
                builder.cnot(0, target).unwrap();
            }
            assert_parity(
                &context,
                &builder.build().unwrap(),
                zero_options(),
                width - 1,
            );
        }
        // Primitive asymmetric rotation oracles via CPU, both basis states.
        for gate in [
            Gate::H { target: 0 },
            Gate::X { target: 0 },
            Gate::Rx {
                target: 0,
                angle: 0.37,
            },
            Gate::Ry {
                target: 0,
                angle: -0.51,
            },
            Gate::Rz {
                target: 0,
                angle: 0.29,
            },
        ] {
            let mut builder = CircuitBuilder::new(1).unwrap();
            builder.push(gate).unwrap();
            let circuit = builder.build().unwrap();
            for basis in [0, 1] {
                assert_parity(
                    &context,
                    &circuit,
                    RunOptions {
                        precision: Precision::F32,
                        initial_state: InitialState::Basis(basis),
                    },
                    0,
                );
            }
        }
        // Fixed-seed short sequences cover every gate, with asymmetric control/target ordering.
        for seed in [7u64, 41, 524] {
            let mut rng = seed;
            let mut builder = CircuitBuilder::new(5).unwrap();
            for step in 0..36 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                let target = (rng >> 32) as usize % 5;
                let angle = (rng as u32 as f64 / u32::MAX as f64 - 0.5) * 3.0;
                match step % 6 {
                    0 => builder.h(target).unwrap(),
                    1 => builder.x(target).unwrap(),
                    2 => builder.rx(target, angle).unwrap(),
                    3 => builder.ry(target, angle).unwrap(),
                    4 => builder.rz(target, angle).unwrap(),
                    _ => builder
                        .cnot(target, (target + 1 + (rng as usize % 4)) % 5)
                        .unwrap(),
                };
            }
            assert_parity(
                &context,
                &builder.build().unwrap(),
                zero_options(),
                seed as usize % 5,
            );
        }
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert_parity(
            &context,
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::F32StateVector {
                    re: &[half, 0.0],
                    im: &[0.0, half],
                },
            },
            0,
        );
        // Independent MPFR factors + dense little-endian tensor action, not
        // parity against the now-shared CPU coefficient path.
        let mut wide_angles = CircuitBuilder::new(3).unwrap();
        wide_angles.rx(2, 1e40).unwrap();
        wide_angles.ry(0, 1e30).unwrap();
        wide_angles.rz(0, 1e40).unwrap();
        wide_angles.cnot(0, 2).unwrap();
        wide_angles.rx(0, 1e40).unwrap();
        let actual = context
            .run(
                &wide_angles.build().unwrap(),
                RunOptions {
                    precision: Precision::F32,
                    initial_state: InitialState::F32StateVector {
                        re: &[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5],
                        im: &[0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5],
                    },
                },
                0,
            )
            .unwrap();
        let StateVectorParts::F32 { re, im } = actual.state.parts() else {
            panic!("f32 state")
        };
        let want = [
            (0x3fabcdb83ee2cd7a, 0xbfddfd5c157ca226),
            (0x3fddfd5c157ca226, 0x3fe52274963d3f05),
            (0x3fc65398ceb6d853, 0x3f94b2f595e1699f),
            (0xbfcf77e3d050a7ff, 0x3fc65398ceb6d853),
        ];
        for i in 0..8 {
            let (r, j) = if i & 2 == 0 {
                (0.0, 0.0)
            } else {
                let (r, j) = want[(i >> 2) * 2 + (i & 1)];
                (f64::from_bits(r), f64::from_bits(j))
            };
            assert!((f64::from(re[i]) - r).abs() <= 1e-5);
            assert!((f64::from(im[i]) - j).abs() <= 1e-5);
            assert!((f64::from(actual.probabilities[i]) - (r * r + j * j)).abs() <= 1e-5);
        }
        let after_runs = DEVICE_REGISTRATIONS.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(
            after_runs, initialized,
            "repeated runs must reuse the registered device"
        );
        eprintln!("CubeCL registrations: before={before}, initialized={initialized}, after_runs={after_runs}");
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
#[path = "../../../../verification/vulkan-statevector/offline.rs"]
mod offline_verification;
