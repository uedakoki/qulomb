// Offline evidence only. Append to a disposable copy of kernels/multi_controlled.rs.
#[cfg(test)]
mod offline_controlled_probe {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_controlled_msl() {
        let properties = Arc::new(DeviceProperties::new(
            Default::default(),
            MemoryDeviceProperties::new(1 << 20, 256),
            HardwareProperties {
                load_width: 128,
                vector_register_count: None,
                plane_size_min: 32,
                plane_size_max: 32,
                max_bindings: 30,
                max_shared_memory_size: 32768,
                max_cube_count: (u32::MAX, u32::MAX, u32::MAX),
                max_units_per_cube: 1024,
                max_cube_dim: (1024, 1024, 1024),
                num_streaming_multiprocessors: None,
                num_tensor_cores: None,
                min_tensor_cores_dim: None,
                num_cpu_cores: None,
                last_level_cache_size: None,
                max_vector_size: 4,
                cube_mma_reserved_shared_memory: 0,
            },
            TimingMethod::Device,
            DeviceIdentity {
                fingerprint: "offline_msl_typed_witness".into(),
                name: "nonphysical Metal compile-only witness".into(),
                physical: None,
            },
        ));
        let target = Arc::new(TargetProperties::default());
        let mut options = CompilationOptions::default();
        options.supports_features.fast_math = true;
        let out = std::env::var("QULOMB_CONTROLLED_OUT").unwrap();
            for address in [AddressType::U32, AddressType::U64] {
            let b = || BufferCompilationArg { inplace: None };
            let kernel = apply_multi_controlled_kernel::ApplyMultiControlledKernel::new(
                KernelSettings::new(CubeDim::new_1d(32).into(), ExecutionMode::Unchecked, address),
                properties.clone(), target.clone(), b(), b(), (), (), (), (), (), (), (), (), (), (), (), (), (),);
            let label = format!("{out}/controlled-{address:?}");
            let compiled = CompiledKernel::compile(
                &kernel, kernel.define(), &mut MslCompiler::default(), &options,
            ).unwrap();
            std::fs::write(format!("{label}.msl"), compiled.source).unwrap();
            std::fs::write(format!("{label}.meta"), format!("name:{}\nid:{:#?}\n",kernel.name(),kernel.id())).unwrap();
        }
    }
}
