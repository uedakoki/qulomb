// Offline SPIR-V compilation only; no device/client/buffer is constructed.
use cubecl::{
    ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties},
    prelude::*,
    profile::TimingMethod,
    Compiler, WgpuCompilationOptions,
};
use cubecl_wgpu::{AutoCompiler, WgpuCompiler};
use std::{fs, path::Path, sync::Arc};

use super::WORKGROUP;
use crate::kernels::{
    controlled::apply_cnot_kernel::ApplyCnotKernel,
    pauli_expectation::{
        copy_expectation_scalar_kernel::CopyExpectationScalarKernel,
        folded::{finish_serial::FinishSerial, first::First, next::Next},
        pairwise_sum_kernel::PairwiseSumKernel,
        z_expectation_contributions_kernel::ZExpectationContributionsKernel,
    },
    probability::probabilities_kernel::ProbabilitiesKernel,
    single_qubit::apply_single_qubit_kernel::ApplySingleQubitKernel,
};

#[test]
#[ignore = "offline compiler evidence; requires QULOMB_VULKAN_SPIRV_OUT"]
fn emit_vulkan_statevector_spirv() {
    let out = std::env::var_os("QULOMB_VULKAN_SPIRV_OUT").unwrap();
    let out = Path::new(&out);
    let options = WgpuCompilationOptions {
        supports_u64: true,
        supports_vulkan_compiler: true,
        vulkan: cubecl::VulkanCompilationOptions {
            max_spirv_version: (1, 6),
            max_vector_size: 4,
            push_constant_size: 128,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut compiler = AutoCompiler::init(wgpu::Backend::Vulkan, &options);
    assert!(matches!(compiler, AutoCompiler::SpirV(_)));
    fs::write(out.join("options.txt"), format!("{options:#?}\n")).unwrap();
    let hardware = HardwareProperties {
        load_width: 128,
        vector_register_count: None,
        plane_size_min: 32,
        plane_size_max: 32,
        max_bindings: 4,
        max_shared_memory_size: 16_384,
        max_cube_count: (65_535, 65_535, 65_535),
        max_units_per_cube: 256,
        max_cube_dim: (256, 64, 64),
        num_streaming_multiprocessors: None,
        num_tensor_cores: None,
        min_tensor_cores_dim: None,
        num_cpu_cores: None,
        last_level_cache_size: None,
        max_vector_size: 4,
        cube_mma_reserved_shared_memory: 0,
    };
    let props = Arc::new(DeviceProperties::new(
        Default::default(),
        MemoryDeviceProperties::new(1 << 20, 256),
        hardware,
        TimingMethod::Device,
        DeviceIdentity {
            fingerprint: "offline-qulomb-vulkan".into(),
            name: "nonphysical compile recipe".into(),
            physical: None,
        },
    ));
    let target = Arc::new(TargetProperties::default());
    // Exercise the real host packer, with unequal low/high canaries so the
    // two fields cannot be silently exchanged. Real Vulkan passes high=0.
    let mut info = cubecl::InfoBuilder::default();
    info.scalars.push(0x1234_5678u32);
    info.scalars.push(0xdead_beefu32);
    info.scalars.push_raw(&8u32.to_ne_bytes(), ElemType::Index);
    for len in [8, 8, 8] {
        info.metadata.register_buffer(len, AddressType::U32);
    }
    let packed = info.finish(AddressType::U32);
    let bytes: Vec<_> = packed.data.iter().flat_map(|w| w.to_ne_bytes()).collect();
    for (offset, expected) in [(0, 8u32), (8, 0x1234_5678), (12, 0xdead_beef)] {
        assert_eq!(bytes[offset..offset + 4], expected.to_ne_bytes());
    }
    fs::write(out.join("z-info.bin"), bytes).unwrap();
    let settings =
        |dim: CubeDim| KernelSettings::new(dim.into(), ExecutionMode::Unchecked, AddressType::U32);
    let buffer = || BufferCompilationArg { inplace: None };
    let probs = ProbabilitiesKernel::<f32, f32>::new(
        settings(CubeDim::new_1d(WORKGROUP)),
        props.clone(),
        target.clone(),
        buffer(),
        buffer(),
        buffer(),
        (),
    );
    let z = ZExpectationContributionsKernel::new(
        settings(CubeDim::new_1d(WORKGROUP)),
        props.clone(),
        target.clone(),
        buffer(),
        buffer(),
        buffer(),
        (),
        (),
        (),
    );
    let sum = PairwiseSumKernel::new(
        settings(CubeDim::new_1d(WORKGROUP)),
        props.clone(),
        target.clone(),
        buffer(),
        (),
        (),
    );
    let copy = CopyExpectationScalarKernel::new(
        settings(CubeDim::new_1d(1)),
        props.clone(),
        target.clone(),
        buffer(),
        buffer(),
        (),
    );
    let mut emit = |name: &str, kernel: &dyn CubeKernel| {
        assert!(kernel.source().is_none());
        let definition = cubecl::define_kernel(kernel).unwrap();
        let entrypoint = definition.settings.kernel_name.clone();
        let compiled = compiler.compile(definition, &options).unwrap();
        let repr = compiled.as_spirv().unwrap();
        let binary: Vec<_> = repr
            .assembled_module
            .iter()
            .flat_map(|n| n.to_le_bytes())
            .collect();
        fs::write(out.join(format!("{name}.spv")), binary).unwrap();
        fs::write(
            out.join(format!("{name}.txt")),
            format!(
                "{:#?}\n{entrypoint}\n{:?}\n{:?}\n",
                kernel.id(),
                repr.immediate_size,
                AutoCompiler::buffer_io(&compiled)
            ),
        )
        .unwrap();
    };
    emit("prob", &probs);
    emit("z", &z);
    emit("sum", &sum);
    emit("copy", &copy);

    macro_rules! typed_modules {
        ($ty:ty, $suffix:literal, $dim:expr, $dir:expr) => {{
            let pair = ApplySingleQubitKernel::<$ty>::new(
                settings($dim),
                props.clone(),
                target.clone(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
            );
            let cnot = ApplyCnotKernel::<$ty>::new(
                settings($dim),
                props.clone(),
                target.clone(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
            );

            let first = First::<$ty>::new(
                settings($dim),
                props.clone(),
                target.clone(),
                buffer(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                (),
                4,
                false,
            );
            let next = Next::<$ty>::new(
                settings($dim),
                props.clone(),
                target.clone(),
                buffer(),
                (),
                (),
                (),
            );
            let finish = FinishSerial::<$ty>::new(
                settings(CubeDim::new_1d(1)),
                props.clone(),
                target.clone(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                (),
                (),
                (),
            );
            emit(&format!("{}pair{}", $dir, $suffix), &pair);
            emit(&format!("{}cnot{}", $dir, $suffix), &cnot);
            emit(&format!("{}first{}", $dir, $suffix), &first);
            emit(&format!("{}next{}", $dir, $suffix), &next);
            if ($dir).is_empty() {
                emit(concat!("finish_serial", $suffix), &finish);
            }
        }};
    }
    typed_modules!(f32, "", CubeDim::new_1d(WORKGROUP), "");
    typed_modules!(f64, "_f64", CubeDim::new_1d(WORKGROUP), "");
    for planes in [1, 2, 4, 8] {
        let dir = format!("32x{planes}/");
        fs::create_dir_all(out.join(&dir)).unwrap();
        let dim = CubeDim::new_2d(32, planes);
        typed_modules!(f32, "", dim, &dir);
        typed_modules!(f64, "_f64", dim, &dir);
    }
}
