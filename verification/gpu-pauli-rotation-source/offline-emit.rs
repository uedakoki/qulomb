#[cfg(test)]
mod offline_pauli_rotation_probe {
    use super::*;
    use cubecl::ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl::profile::TimingMethod;
    use cubecl_cpp::{shared::CompilationOptions, MslCompiler};
    use cubecl_server::kernel::CompiledKernel;
    use std::sync::Arc;

    #[test]
    #[ignore]
    fn emit_pauli_rotation() {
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

        let out = std::env::var("QULOMB_PAULI_CAPTURE").unwrap();
        std::fs::write(format!("{out}/options.txt"), format!("{options:#?}")).unwrap();
        for address in [AddressType::U32, AddressType::U64] {
            // Independent field layout for the real host ABI packer, without buffers.
            // Every canary is distinct, including the low and high mask words.
            let width = if address == AddressType::U32 { 4 } else { 8 };
            let len = if width == 4 { 8 } else { 1u64 << 35 };
            let counts = [len, 3];
            let masks = [5u32, 1, 2, 8, 4, 16, 3];
            let coeffs = [0.25f32, -0.75];
            let mut info = cubecl::InfoBuilder::default();
            let mut expected = Vec::new();
            for val in counts {
                let bytes = val.to_ne_bytes();
                info.scalars.push_raw(&bytes[..width], ElemType::Index);
                expected.extend_from_slice(&bytes[..width]);
            }
            for v in coeffs {
                info.scalars.push(v);
                expected.extend_from_slice(&v.to_ne_bytes());
            }
            for v in masks {
                info.scalars.push(v);
                expected.extend_from_slice(&v.to_ne_bytes());
            }
            expected.resize(expected.len().next_multiple_of(8), 0);
            for _ in 0..2 {
                info.metadata.register_buffer(len, address);
                expected.extend_from_slice(&len.to_ne_bytes()[..width]);
            }
            let packed = info.finish(address);
            let actual: Vec<_> = packed
                .data
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .collect();
            assert_eq!(actual, expected);
            std::fs::write(format!("{out}/info-{address:?}.bin"), actual).unwrap();
            let settings = KernelSettings::new(
                CubeDim::new_1d(32).into(),
                ExecutionMode::Unchecked,
                address,
            );
            let b = || BufferCompilationArg { inplace: None };
            let kernel = apply_pauli_rotation_kernel::ApplyPauliRotationKernel::new(
                settings,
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
                (),
                (),
                (),
                (),
            );
            let compiled = CompiledKernel::compile(
                &kernel,
                kernel.define(),
                &mut MslCompiler::default(),
                &options,
            )
            .unwrap();
            std::fs::write(format!("{out}/pauli-{address:?}.msl"), compiled.source).unwrap();
            std::fs::write(
                format!("{out}/pauli-{address:?}.meta"),
                format!("{:?} {}", kernel.id(), compiled.entrypoint_name),
            )
            .unwrap();
        }
    }
}
