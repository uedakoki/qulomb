// Synthetic capabilities only; no dependencies initialized, no device, no state arrays.
use std::panic::{catch_unwind, AssertUnwindSafe};

include!("grid_fixture.rs");
include!("admission.rs");

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CoreError {
    DeviceUnavailable(&'static str),
    QubitCountTooLarge(usize),
    UnsupportedCapability(&'static str),
    ResourceSizeOverflow {
        operation: &'static str,
    },
    BackendExecutionFailed(String),
    ResourceLimitExceeded {
        requested_bytes: usize,
        limit_bytes: usize,
    },
}

// The authentic planner's admitted two state descriptors. No vector data or
// device is constructed. The complete planner/route files are bound separately.
struct ExecutionPlan<'a> {
    estimate: ResourceEstimate,
    allocations: &'a [DeviceAllocationMember],
}
impl ExecutionPlan<'_> {
    fn resource_estimate(&self) -> ResourceEstimate {
        self.estimate
    }
    fn device_allocations(&self) -> &[DeviceAllocationMember] {
        self.allocations
    }
}

struct Unitary;
impl Unitary {
    fn targets(&self) -> &[usize] {
        unreachable!("no unitary matrix payload")
    }
}
enum Gate {
    Cnot,
    MultiControlled,
    UnitaryMatrix(Unitary),
}

struct CudaContext {
    client: Client,
}
impl CudaContext {
    fn client(&self) -> &Client {
        &self.client
    }
}
fn multi_grid(
    context: &CudaContext,
    len: usize,
    controls_high: u32,
) -> Result<(CubeCount, u32, AddressType), CoreError> {
    catch_stage("cuda", LifecycleStage::Launch, || {
        let (count, dim, address) = cuda::multi_controlled_grid(context, len, controls_high, 1)?;
        Ok((count, dim.num_elems(), address))
    })
}

fn pauli_grid(
    context: &CudaContext,
    len: usize,
    pair: bool,
) -> Result<(CubeCount, u32, AddressType), CoreError> {
    catch_stage("cuda", LifecycleStage::Launch, || {
        let (count, dim, address) = if pair {
            cuda::pair(context, len, 1, 0)?
        } else {
            cuda::rotation(context, len, &[0], 0, 0, 0)?
        };
        Ok((count, dim.num_elems(), address))
    })
}

fn main() {
    assert_eq!(usize::BITS, 64);
    let profile = |axes, max_page_size| {
        Client(Properties {
            hardware: Hardware {
                plane_size_max: 32,
                block: CubeDim { x: 32, y: 1, z: 1 },
                max_units_per_cube: 256,
                max_cube_dim: (1024, 1024, 64),
                max_cube_count: axes,
            },
            memory: Memory {
                max_page_size,
                alignment: 256,
            },
            wide_addresses: true,
        })
    };
    let metal_axes = (u32::MAX, u32::MAX, u32::MAX);
    let cuda_axes = ((1 << 31) - 1, 65535, 65535);
    let apple = profile(metal_axes, 1 << 39);
    let mut tiny = profile((3, 3, 3), 64);
    tiny.0.wide_addresses = false;
    let tall = CudaContext {
        client: profile((1, 1, 65536), 1 << 39),
    };
    assert_eq!(
        multi_grid(&tall, 65536 * 32, 0),
        Ok((CubeCount::Static(1, 1, 65536), 32, AddressType::U32)),
        "last legal Z must survive conversion"
    );
    assert_eq!(gate_axes(27, 1, (3, 3, 3)), Some(([3, 3, 3], 26)));
    // The actual helpers accept exactly the per-plane allocation, even if
    // the combined size is greater. The page size is injected.
    let len = state_len(37).unwrap();
    let estimate = ResourceEstimate::for_statevector(37, Precision::F32).unwrap();
    let plane = estimate.single_allocation_bytes();
    assert_eq!(plane, 512usize << 30);
    assert_eq!(estimate.persistent_bytes(), 2 * plane);
    assert_eq!(resource::state_component_bytes(len), Ok(plane));
    assert_eq!(resource::state_buffers_bytes(len), Ok(2 * plane));
    let plan = ExecutionPlan {
        estimate,
        allocations: &[
            DeviceAllocationMember::StateReal(plane),
            DeviceAllocationMember::StateImaginary(plane),
        ],
    };
    let at_limit = 1u64 << 39;
    let too_small = CoreError::ResourceLimitExceeded {
        requested_bytes: plane,
        limit_bytes: plane - 1,
    };
    assert_eq!(
        metal::preflight_execution_buffers(
            &plan,
            len,
            metal::resource_limits(&profile(metal_axes, at_limit - 1)).unwrap()
        ),
        Err(too_small),
    );
    metal::preflight_execution_buffers(&plan, len, metal::resource_limits(&apple).unwrap())
        .expect("exact plane page must pass the actual Metal check");
    let cuda_small = CudaContext {
        client: profile(cuda_axes, at_limit - 1),
    };
    let cuda = CudaContext {
        client: profile(cuda_axes, at_limit),
    };
    assert_eq!(
        cuda::preflight_device_allocations(&cuda_small, len, &[Gate::Cnot]),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: plane,
            limit_bytes: plane - 1
        }),
    );
    cuda::preflight_device_allocations(&cuda, len, &[Gate::Cnot])
        .expect("exact plane page must pass the actual CUDA check");
    let last = LogicalIndexLanes::from_u64((len - 1) as u64);
    let metal_index = metal::required_address_type(len, &[last]);
    assert_eq!(metal_index, AddressType::U64);
    assert_eq!(metal::validate_address_type(&apple, metal_index), Ok(()));
    assert!(matches!(
        metal::validate_address_type(&tiny, metal_index),
        Err(CoreError::UnsupportedCapability(_))
    ));
    assert_eq!(
        cuda::cuda_address_type(&cuda, len, &[len - 1]),
        Ok(AddressType::U64)
    );
    assert_eq!(metal::required_address_type(1 << 31, &[]), AddressType::U32);
    assert_eq!(
        cuda::cuda_address_type(&CudaContext { client: tiny }, len, &[len - 1]),
        Err("CUDA backend does not support the requested logical address width".to_owned())
    );
    assert_eq!(
        cuda::cuda_address_type(&cuda, 1 << 31, &[]),
        Ok(AddressType::U32)
    );
    cuda::preflight_device_allocations(&cuda, len, &[Gate::MultiControlled]).unwrap();
    let failure = |detail: &str| {
        Err(CoreError::BackendExecutionFailed(format!(
            "cuda launch stage failed: {detail}"
        )))
    };
    let wide = Ok((CubeCount::Static(cuda_axes.0, 3, 1), 32, AddressType::U64));
    assert_eq!(
        multi_grid(&cuda, len + 1, 0),
        wide,
        "nonzero wrapped CUDA group count"
    );
    assert_eq!(
        multi_grid(&cuda, len, 0),
        wide,
        "CUDA MultiControlled must check all 2^37 lanes"
    );
    let ordinary_cuda = |context: &CudaContext| {
        cuda::preflight_device_allocations(context, len, &[Gate::Cnot])?;
        catch_stage("cuda", LifecycleStage::Launch, || {
            cuda::controlled(context, 0, 1, len)
        })
    };
    let ordinary_metal = |client: &Client| {
        metal::preflight_execution_buffers(&plan, len, metal::resource_limits(client)?)?;
        metal::controlled(
            client,
            LogicalIndexLanes::from_u64(0),
            LogicalIndexLanes::from_u64(1),
            len,
        )
    };
    // Both inputs exceed the old one-word count. The actual control launches
    // must use every row, after the independent state-plane admission.
    assert_eq!(
        ordinary_cuda(&cuda),
        Ok(CubeCount::Static(cuda_axes.0, 3, 1)),
        "ordinary CUDA must cover the whole state"
    );
    assert_eq!(
        ordinary_metal(&apple),
        Ok(CubeCount::Static(metal_axes.0, 2, 1)),
        "ordinary Metal must cover the whole state"
    );
    for page in [at_limit - 1, at_limit] {
        let bad = CudaContext {
            client: profile((1, 1, 1), page),
        };
        let error = |prefix: &str| {
            if page < at_limit {
                CoreError::ResourceLimitExceeded {
                    requested_bytes: plane,
                    limit_bytes: plane - 1,
                }
            } else {
                CoreError::BackendExecutionFailed(format!("{prefix}gate grid is not representable"))
            }
        };
        assert_eq!(
            ordinary_cuda(&bad),
            Err(error("cuda launch stage failed: "))
        );
        assert_eq!(ordinary_metal(bad.client()), Err(error("")));
    }
    // Exercise two different externally supplied block shapes.
    for (work, units, expected_address) in [
        (16, 32, AddressType::U32),
        (1 << 31, 256, AddressType::U32),
        (len / 2, 32, AddressType::U64),
        (len - 1, 256, AddressType::U64),
        (len + 256, 256, AddressType::U64),
    ] {
        let mut supplied = CudaContext {
            client: profile(cuda_axes, at_limit),
        };
        supplied.client.0.hardware.block.y = units / 32;
        let (CubeCount::Static(x, y, z), actual, address) = multi_grid(&supplied, work, 0).unwrap();
        assert_eq!((actual, address), (units, expected_address));
        assert!(x <= cuda_axes.0 && y <= cuda_axes.1 && z <= cuda_axes.2);
        let lanes = [x, y, z, units]
            .map(u128::from)
            .into_iter()
            .product::<u128>();
        assert!(lanes >= work as u128);
        assert!(lanes <= 1u128 << if address == AddressType::U32 { 32 } else { 64 });
    }
    let mut narrow = CudaContext {
        client: profile(cuda_axes, at_limit),
    };
    narrow.client.0.hardware.max_units_per_cube = 32;
    let last_work = u32::MAX as usize * 32;
    assert_eq!(
        multi_grid(&narrow, last_work, 0),
        Ok((CubeCount::Static(cuda_axes.0, 3, 1), 32, AddressType::U64))
    );
    assert_eq!(multi_grid(&narrow, last_work + 1, 0), wide);
    // Both wrong work choices still launch at 36q. At 37q the full grid uses another row.
    assert_eq!(
        pauli_grid(&cuda, len / 2, false),
        Ok((CubeCount::Static(cuda_axes.0, 2, 1), 32, AddressType::U64)),
        "PauliRotation needs the full grid"
    );
    assert_eq!(
        pauli_grid(&cuda, len / 2, true),
        Ok((CubeCount::Static(1 << 30, 1, 1), 32, AddressType::U64)),
        "Pauli pair needs only half the grid"
    );
    assert_eq!(
        pauli_grid(&cuda, len, true),
        pauli_grid(&cuda, len / 2, false)
    );
    for (pair, scale) in [(false, 1), (true, 2)] {
        assert_eq!(pauli_grid(&cuda, scale * len, pair), wide);
        assert_eq!(pauli_grid(&cuda, scale * (len + 1), pair), wide);
        assert_eq!(
            pauli_grid(&narrow, scale * last_work, pair),
            Ok((CubeCount::Static(cuda_axes.0, 3, 1), 32, AddressType::U64))
        );
        assert_eq!(pauli_grid(&narrow, scale * (last_work + 1), pair), wide);
        assert_eq!(
            pauli_grid(&cuda, 1 << 31, pair).unwrap().2,
            AddressType::U32
        );
        assert_eq!(
            pauli_grid(&cuda, 1 << 32, pair).unwrap().2,
            AddressType::U64
        );
    }
    // A half-width launch must retain the full buffer address even for stride 1.
    narrow.client.0.wide_addresses = false;
    assert_eq!(
        pauli_grid(&narrow, 1 << 32, true),
        failure("CUDA Pauli pair: unsupported gate grid address width")
    );
    narrow.client.0.wide_addresses = true;
    for high in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
        assert_eq!(
            cuda::rotation(&narrow, 16, &[0], high.0, high.1, high.2)
                .unwrap()
                .2,
            AddressType::U64
        );
    }
    // Exactly 2^32 padded lanes still have a U32 last index.
    assert_eq!(
        pauli_grid(&narrow, u32::MAX as usize, false).unwrap().2,
        AddressType::U32,
        "last U32 lane"
    );
    // A U32 logical length can still require U64 for padded lanes.
    narrow.client.0.hardware.max_cube_count = ((1 << 27) - 1, 2, 1);
    assert_eq!(
        multi_grid(&narrow, u32::MAX as usize, 0).unwrap().2,
        AddressType::U64
    );
    assert_eq!(
        pauli_grid(&narrow, u32::MAX as usize, false).unwrap().2,
        AddressType::U64
    );
    narrow.client.0.hardware.max_cube_count = (3, 3, 3);
    assert_eq!(
        multi_grid(&narrow, 27 * 32, 0),
        Ok((CubeCount::Static(3, 3, 3), 32, AddressType::U32))
    );
    assert_eq!(
        multi_grid(&narrow, 27 * 32 + 1, 0),
        failure("CUDA multi-controlled: gate grid is not representable"),
        "out-of-range Z must fail before launch"
    );
    assert_eq!(multi_grid(&narrow, 16, 1).unwrap().2, AddressType::U64);
    narrow.client.0.wide_addresses = false;
    assert_eq!(
        multi_grid(&narrow, 16, 1),
        failure("CUDA multi-controlled: unsupported gate grid address width")
    );
    narrow.client.0.hardware.max_cube_dim = (31, 1, 1);
    assert_eq!(
        multi_grid(&narrow, 16, 0),
        failure("CUDA multi-controlled: gate block exceeds device limits")
    );
    // With synthetic extremes, the request fits u32 but padding overflows usize.
    let mut huge = CudaContext {
        client: profile(cuda_axes, at_limit),
    };
    let hw = &mut huge.client.0.hardware;
    hw.max_units_per_cube = u32::MAX;
    hw.plane_size_max = u32::MAX;
    hw.block.x = u32::MAX;
    hw.max_cube_dim = (u32::MAX, 1, 1);
    assert_eq!(
        pauli_grid(&huge, (u32::MAX as usize).pow(2), false),
        failure("CUDA PauliRotation: gate grid is not representable")
    );
    narrow.client.0.hardware.max_units_per_cube = 256;
    narrow.client.0.hardware.block.y = 8;
    for axes in [(31, 8, 1), (32, 7, 1), (32, 8, 0)] {
        narrow.client.0.hardware.max_cube_dim = axes;
        assert_eq!(
            pauli_grid(&narrow, 512, true),
            failure("CUDA Pauli pair: gate block exceeds device limits")
        );
    }
    for plane in [0, 257] {
        narrow.client.0.hardware.plane_size_max = plane;
        assert_eq!(
            pauli_grid(&narrow, 16, false),
            failure("CUDA PauliRotation: invalid gate plane size")
        );
    }
    println!("CUDA Pauli pair and rotation: distinct checked work, full address, launch errors");
    println!(
        "CUDA MultiControlled: checked grid covers 36q, wide axes cover 37q/32 and nonzero wrap"
    );
    println!(
        "real Metal/CUDA per-plane preflight on synthetic caps: one byte below rejects, exact page accepts"
    );
    println!("37q full backing alone is 512 GiB per f32 plane. No buffers/driver.");
}
