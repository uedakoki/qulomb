// Offline evidence only. Append to a disposable copy of kernels/single_qubit.rs.
#[cfg(test)]
mod offline_pair_probe {
    use super::*;
    use cubecl_common::profile::TimingMethod;
    use cubecl_cpp::{MslCompiler, shared::CompilationOptions};
    use cubecl_ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;
    use cubecl_cuda::{CudaCompiler, CudaCompilationOptions, CudaRepresentation, compiler::CudaBackend};
    use cubecl_ir::nvidia::SmArch;
    use cubecl_llvm::nvptx::ptx_version::PtxVersion;

    #[test]
    #[ignore]
    fn emit_pair_kernels_both_address_widths() {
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
            DeviceIdentity { fingerprint: "offline_msl_typed_witness".into(), name: "nonphysical Metal compile-only witness".into(), physical: None },
        ));
        let target = Arc::new(TargetProperties::default());
        let mut options = CompilationOptions::default();
        options.supports_features.fast_math = true;
        let out = std::env::var("QULOMB_PAIR_OUT").unwrap();
        // Check the genuine host block packer without creating GPU buffers.
        let mut info = cubecl::InfoBuilder::default();
        let len = 1u64 << 33;
        let pair_count = len / 2;
        let q32_stride = crate::statevector::LogicalIndexLanes::from_u64(1u64 << 32);
        info.scalars.push(q32_stride.low);
        info.scalars.push(q32_stride.high);
        info.scalars.push_raw(&pair_count.to_ne_bytes(), cubecl_ir::ElemType::Index);
        let coefficients = [0.25f32, -0.125, 0.5, 1.0, -0.25, 0.75, -1.0, 0.0];
        for v in coefficients { info.scalars.push(v); }
        info.metadata.register_buffer(len, AddressType::U64);
        info.metadata.register_buffer(len, AddressType::U64);
        let actual = info.finish(AddressType::U64);
        let bytes = actual.data.iter().flat_map(|w| w.to_ne_bytes()).collect::<Vec<_>>();
        let expected = pair_count.to_ne_bytes().into_iter()
            .chain(coefficients.into_iter().flat_map(f32::to_ne_bytes))
            .chain(q32_stride.low.to_ne_bytes()).chain(q32_stride.high.to_ne_bytes())
            .chain(len.to_ne_bytes()).chain(len.to_ne_bytes()).collect::<Vec<_>>();
        assert_eq!(bytes, expected);
        assert_eq!(actual.dynamic_metadata_offset, 8);
        std::fs::write(format!("{out}/pack-u64.bin"), bytes).unwrap();
        for (address, planes) in [(AddressType::U32,1), (AddressType::U64,1), (AddressType::U64,8)] {
            let b = || BufferCompilationArg { inplace: None };
            let opts = || (KernelSettings::new(CubeDim::new_2d(32,planes).into(), ExecutionMode::Unchecked, address), properties.clone(), target.clone());

            let (k,p,t) = opts();
            let kernel = apply_single_qubit_kernel::ApplySingleQubitKernel::new(
                k,p,t,b(),b(),(),(),(),(),(),(),(),(),(),(),(),
            );
            let compiled = CompiledKernel::compile(&kernel, kernel.define(), &mut MslCompiler::default(), &options).unwrap();
            std::fs::write(format!("{out}/pair-{address:?}-p{planes}.msl"), compiled.source).unwrap();
            std::fs::write(format!("{out}/pair-{address:?}-p{planes}.meta"), format!("name:{}\nid:{:#?}\n",kernel.name(),kernel.id())).unwrap();
            let opts = CudaCompilationOptions { cpp: { let mut cpp = options.clone(); cpp.supports_features.grid_constants = true; cpp.supports_features.dp4a = true; cpp }, arch: Some(SmArch::new(89,true)), ptx_version: PtxVersion::for_driver(13030) };
            let compiled = CompiledKernel::compile(&kernel, kernel.define(), &mut CudaCompiler::new(CudaBackend::Llvm), &opts).unwrap();
            let Some(CudaRepresentation::Llvm(module)) = compiled.repr else { panic!("not LLVM") };
            std::fs::write(format!("{out}/pair-{address:?}-p{planes}.ptx"), module.ptx.iter().map(|&x| x as u8).take_while(|&x| x != 0).collect::<Vec<_>>()).unwrap();
            std::fs::write(format!("{out}/pair-{address:?}-p{planes}.ll"), module.ir).unwrap();
        }
    }
}
