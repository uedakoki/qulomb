// Offline evidence only. Append to a disposable copy of kernels/unitary.rs.
#[cfg(test)]
mod offline_unitary_probe {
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
    fn emit_generic_unitary() {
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
        let out = std::env::var("QULOMB_UNITARY_OUT").unwrap();
        for address in [AddressType::U32, AddressType::U64] {
            // The real CubeCL packer receives eight lengths, not eight
            // allocated buffers. The two coefficient-plane lengths expose
            // the U32 boundary even for an otherwise small state.
            let mut info = cubecl::InfoBuilder::default();
            let counts = [1u64 << 16, 16, 1 << 16];
            let buffer_counts = [
                counts[0],
                counts[0],
                counts[0],
                counts[0],
                1 << 32,
                1 << 32,
                counts[1],
                counts[1],
            ];
            let mut expected = Vec::new();
            for scalar in counts {
                if address == AddressType::U32 {
                    let bytes = (scalar as u32).to_ne_bytes();
                    info.scalars.push_raw(&bytes, cubecl_ir::ElemType::Index);
                    expected.extend(bytes);
                } else {
                    let bytes = scalar.to_ne_bytes();
                    info.scalars.push_raw(&bytes, cubecl_ir::ElemType::Index);
                    expected.extend(bytes);
                }
            }
            expected.resize(expected.len().next_multiple_of(8), 0);
            for elements in buffer_counts {
                info.metadata.register_buffer(elements, address);
                match address {
                    AddressType::U32 => expected.extend((elements as u32).to_ne_bytes()),
                    AddressType::U64 => expected.extend(elements.to_ne_bytes()),
                }
            }
            let packed = info.finish(address);
            let actual = packed
                .data
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
            assert_eq!(8 * packed.dynamic_metadata_offset, expected.len());
            std::fs::write(format!("{out}/pack-{address:?}.bin"), actual).unwrap();
            let p = properties.clone();
            let t = target.clone();
            let k = KernelSettings::new(
                CubeDim::new_1d(32).into(),
                ExecutionMode::Unchecked,
                address,
            );
            let b = || BufferCompilationArg { inplace: None };
            let kernel = apply_unitary_kernel::ApplyUnitaryKernel::new(
                k,
                p,
                t,
                b(),
                b(),
                b(),
                b(),
                b(),
                b(),
                b(),
                b(),
                (),
                (),
                (),
            );
            let label = format!("{out}/generic-unitary-{address:?}");
            let compiled = CompiledKernel::compile(
                &kernel,
                kernel.define(),
                &mut MslCompiler::default(),
                &options,
            )
            .unwrap();
            std::fs::write(format!("{label}.msl"), compiled.source).unwrap();
            std::fs::write(
                format!("{label}.meta"),
                format!("name:{}\nid:{:#?}\n", kernel.name(), kernel.id()),
            )
            .unwrap();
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
            let compiled = CompiledKernel::compile(
                &kernel,
                kernel.define(),
                &mut CudaCompiler::new(CudaBackend::Llvm),
                &opts,
            )
            .unwrap();
            let Some(CudaRepresentation::Llvm(module)) = compiled.repr else {
                panic!("not LLVM")
            };
            std::fs::write(
                format!("{label}.ptx"),
                module
                    .ptx
                    .iter()
                    .map(|&x| x as u8)
                    .take_while(|&x| x != 0)
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            std::fs::write(format!("{label}.ll"), module.ir).unwrap();
        }
    }
}
