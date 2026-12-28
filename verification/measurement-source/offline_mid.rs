// Offline evidence only, not part of the product.
#[cfg(test)]
mod offline_mid_measurement_probe {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_mid_measurement_kernels() {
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
        let out = std::env::var("QULOMB_MID_EMIT_OUT").unwrap();
        let mut cuda_options = CudaCompilationOptions {
            arch: Some(cubecl_ir::nvidia::SmArch::new(89, true)),
            ..Default::default()
        };
        cuda_options.cpp.supports_features.grid_constants = true;
        for (address, wide, result_suffix) in [
            (AddressType::U32, false, ""),
            (AddressType::U64, false, ""),
            (AddressType::U64, true, "-wide"),
        ] {
            let b = || BufferCompilationArg { inplace: None };
            let opts = || {
                (
                    KernelSettings::new(
                        CubeDim::new_1d(32).into(),
                        ExecutionMode::Unchecked,
                        address,
                    ),
                    properties.clone(),
                    target.clone(),
                )
            };

            let (k, p, t) = opts();
            let prob = measurement_probabilities_kernel::MeasurementProbabilitiesKernel::new(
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
            let select = measurement_sample_write_kernel::MeasurementSampleWriteKernel::new(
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
                wide,
            );
            let (k, p, t) = opts();
            let collapse = measurement_collapse_kernel::MeasurementCollapseKernel::new(
                k,
                p,
                t,
                b(),
                b(),
                b(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                wide,
            );
            let kernels: [(&str, &dyn CubeKernel); 3] = [
                ("mid-prob", &prob),
                ("mid-select", &select),
                ("mid-collapse", &collapse),
            ];
            for (name, kernel) in kernels {
                if wide && name == "mid-prob" {
                    continue;
                }
                let compiled = CompiledKernel::compile(
                    kernel,
                    kernel.define(),
                    &mut MslCompiler::default(),
                    &options,
                )
                .unwrap();
                let kernel_file = format!("{out}/{name}-{address:?}{result_suffix}");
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
