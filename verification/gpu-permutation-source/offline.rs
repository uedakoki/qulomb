// Offline evidence only. Append to a disposable copy of kernels/controlled.rs.
#[cfg(test)]
mod offline_permutation_probe {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_cuda::{
        CudaCompilationOptions, CudaCompiler, CudaRepresentation, compiler::CudaBackend,
    };
    use cubecl_ir::nvidia::SmArch;
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_llvm::nvptx::ptx_version::PtxVersion;
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_permutation_kernels() {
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
        let out = std::env::var("QULOMB_PERMUTATION_OUT").unwrap();
        for planes in [1, 8] {
            let address = AddressType::U32;
            let settings = || {
                KernelSettings::new(
                    CubeDim::new_2d(32, planes).into(),
                    ExecutionMode::Unchecked,
                    address,
                )
            };
            let b = || BufferCompilationArg { inplace: None };
            let cnot = apply_cnot_kernel::ApplyCnotKernel::new(
                settings(),
                properties.clone(),
                target.clone(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
            );
            let swap = crate::kernels::swap::apply_swap_kernel::ApplySwapKernel::new(
                settings(),
                properties.clone(),
                target.clone(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
            );
            let toffoli = apply_toffoli_kernel::ApplyToffoliKernel::new(
                settings(),
                properties.clone(),
                target.clone(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
                (),
                (),
            );
            let opts = CudaCompilationOptions {
                cpp: {
                    let mut cpp = options.clone();
                    cpp.supports_features.grid_constants = true;
                    cpp.supports_features.dp4a = true;
                    cpp
                },
                arch: Some(SmArch::new(89, true)),
                ptx_version: PtxVersion::for_driver(13030),
            };
            for (gate, kernel) in [
                ("cnot", &cnot as &dyn CubeKernel),
                ("swap", &swap),
                ("toffoli", &toffoli),
            ] {
                let stem = format!("{out}/{gate}-p{planes}");
                let compiled = CompiledKernel::compile(
                    kernel,
                    kernel.define(),
                    &mut MslCompiler::default(),
                    &options,
                )
                .unwrap();
                std::fs::write(format!("{stem}.msl"), compiled.source).unwrap();
                std::fs::write(
                    format!("{stem}.meta"),
                    format!("name:{}\nid:{:#?}\n", kernel.name(), kernel.id()),
                )
                .unwrap();
                let compiled = CompiledKernel::compile(
                    kernel,
                    kernel.define(),
                    &mut CudaCompiler::new(CudaBackend::Llvm),
                    &opts,
                )
                .unwrap();
                let Some(CudaRepresentation::Llvm(module)) = compiled.repr else {
                    panic!("not LLVM")
                };
                std::fs::write(
                    format!("{stem}.ptx"),
                    module
                        .ptx
                        .iter()
                        .map(|&x| x as u8)
                        .take_while(|&x| x != 0)
                        .collect::<Vec<_>>(),
                )
                .unwrap();
                std::fs::write(format!("{stem}.ll"), module.ir).unwrap();
            }
        }
    }
}
