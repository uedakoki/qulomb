// Verification only: append to a disposable copy of kernels/density.rs.
#[cfg(test)]
mod offline_density_observable {
    use super::*;
    use crate::kernels::pauli_expectation::{
        copy_expectation_scalar_kernel::CopyExpectationScalarKernel,
        pairwise_sum_kernel::PairwiseSumKernel,
    };
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_density_observable() {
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
                fingerprint: "offline_density_observable".into(),
                name: "nonphysical density observable compile-only witness".into(),
                physical: None,
            },
        ));
        let target = Arc::new(TargetProperties::default());
        let mut metal = CompilationOptions::default();
        metal.supports_features.fast_math = true;
        let mut cuda = CudaCompilationOptions {
            arch: Some(cubecl_ir::nvidia::SmArch::new(89, true)),
            ..Default::default()
        };
        cuda.cpp.supports_features.grid_constants = true;
        let out = std::env::var("QULOMB_DENSITY_OBSERVABLE_OUT").unwrap();
        let b = || BufferCompilationArg { inplace: None };
        for address in [AddressType::U32, AddressType::U64] {
            macro_rules! emit {
                ($leaf:literal, $kernel:ident, $metal_units:literal, $($arg:expr),+) => {{
                    let base = format!("{out}/{}-{address:?}", $leaf);
                    let build = |units| $kernel::new(
                        KernelSettings::new(CubeDim::new_1d(units).into(),
                            ExecutionMode::Unchecked, address),
                        properties.clone(), target.clone(), $($arg),+
                    );
                    let k = build($metal_units);
                    let msl = CompiledKernel::compile(
                        &k, k.define(), &mut MslCompiler::default(), &metal,
                    ).unwrap();
                    std::fs::write(format!("{base}.msl"), msl.source).unwrap();
                    let k = build(32);
                    let m = CompiledKernel::compile(
                        &k, k.define(), &mut CudaCompiler::default(), &cuda,
                    ).unwrap();
                    std::fs::write(format!("{base}.ll"), m.source).unwrap();
                    let Some(CudaRepresentation::Llvm(module)) = m.repr else {
                        panic!("not the default CUDA LLVM compiler");
                    };
                    let ptx = module.ptx.iter().map(|&c| c as u8)
                        .take_while(|&c| c != 0).collect::<Vec<_>>();
                    std::fs::write(format!("{base}.ptx"), ptx).unwrap();
                }};
            }
            if std::env::var_os("QULOMB_DENSITY_EXECUTION").is_some() {
                use conjugate_density_imaginary_kernel::ConjugateDensityImaginaryKernel;
                use initialize_density_kernel::InitializeDensityKernel;
                use pure_state_density_kernel::PureStateDensityKernel;
                emit!(
                    "density-basis",
                    InitializeDensityKernel,
                    32,
                    b(),
                    b(),
                    (),
                    (),
                    ()
                );
                emit!(
                    "density-outer",
                    PureStateDensityKernel,
                    32,
                    b(),
                    b(),
                    b(),
                    b(),
                    ()
                );
                emit!(
                    "density-conjugate",
                    ConjugateDensityImaginaryKernel,
                    32,
                    b(),
                    ()
                );
                continue;
            }
            if std::env::var_os("QULOMB_DENSITY_KRAUS").is_some() {
                use kraus_density_kernel::KrausDensityKernel;
                emit!(
                    "density-kraus",
                    KrausDensityKernel,
                    32,
                    b(), b(), b(), b(), b(), b(), b(), (), (), (), ()
                );
                continue;
            }
            use density_pauli_contributions_kernel::DensityPauliContributionsKernel;
            emit!(
                "density-pauli",
                DensityPauliContributionsKernel,
                32,
                b(),
                b(),
                b(),
                (),
                (),
                (),
                (),
                (),
                ()
            );
            emit!("density-pairwise", PairwiseSumKernel, 32, b(), (), ());
            emit!(
                "density-scalar",
                CopyExpectationScalarKernel,
                1,
                b(),
                b(),
                ()
            );
        }
    }
}
