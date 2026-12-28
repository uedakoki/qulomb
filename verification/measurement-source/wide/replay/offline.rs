// Offline evidence only, not part of the product.
#[cfg(test)]
mod offline_native_wide_probe {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_native_wide_measurement() {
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
        let out = std::env::var("QULOMB_WIDE_EMIT_OUT").unwrap();
        let mut cuda_options = CudaCompilationOptions {
            arch: Some(cubecl_ir::nvidia::SmArch::new(89, true)),
            ..Default::default()
        };
        cuda_options.cpp.supports_features.grid_constants = true;
        {
            let b = || BufferCompilationArg { inplace: None };
            let opts = || {
                (
                    KernelSettings::new(
                        CubeDim::new_1d(32).into(),
                        ExecutionMode::Unchecked,
                        AddressType::U64,
                    ),
                    properties.clone(),
                    target.clone(),
                )
            };
            let (k, p, t) = opts();
            let mass = probabilities_kernel::ProbabilitiesKernel::new(
                k,
                p,
                t,
                b(),
                b(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
            );
            let (k, p, t) = opts();
            let tile = leaf_kernel::LeafKernel::new(k, p, t, b(), b(), (), (), (), ());
            let (k, p, t) = opts();
            let level = parent_kernel::ParentKernel::new(k, p, t, b(), (), (), (), (), (), ());
            let (k, p, t) = opts();
            let select = select_write_kernel::SelectWriteKernel::new(
                k,
                p,
                t,
                b(),
                b(),
                b(),
                b(),
                b(),
                b(),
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
            let kernels: [(&str, &dyn CubeKernel); 4] = [
                ("wide-prob", &mass),
                ("wide-tile", &tile),
                ("wide-level", &level),
                ("wide-select", &select),
            ];
            for (name, kernel) in kernels {
                let compiled = CompiledKernel::compile(
                    kernel,
                    kernel.define(),
                    &mut MslCompiler::default(),
                    &options,
                )
                .unwrap();
                let kernel_file = format!("{out}/{name}-U64");
                std::fs::write(format!("{kernel_file}.msl"), compiled.source).unwrap();
                let cuda = CompiledKernel::compile(
                    kernel,
                    kernel.define(),
                    &mut CudaCompiler::default(),
                    &cuda_options,
                )
                .unwrap();
                std::fs::write(format!("{kernel_file}.ll"), cuda.source).unwrap();
                let Some(CudaRepresentation::Llvm(module)) = cuda.repr else {
                    panic!("not the default LLVM compiler")
                };
                let ptx = module
                    .ptx
                    .iter()
                    .map(|&c| c as u8)
                    .take_while(|&c| c != 0)
                    .collect::<Vec<_>>();
                std::fs::write(format!("{kernel_file}.ptx"), ptx).unwrap();
                std::fs::write(
                    format!("{kernel_file}.meta"),
                    format!("name: {}\nid: {:#?}\n", kernel.name(), kernel.id()),
                )
                .unwrap();
            }
        }
    }
}
