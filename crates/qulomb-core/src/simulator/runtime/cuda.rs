//! Private `CubeCL` CUDA adapter.
//!
//! Concrete `CubeCL` CUDA types remain behind this private facade. Common planning,
//! public core signatures, and the Python/QURI protocol use only neutral
//! dispatch and lifecycle types.

#![allow(dead_code)]

use crate::gate::Gate;
use crate::simulator::fusion::LoweredOperation;

use super::{catch_stage, LifecycleStage};

#[expect(
    clippy::chunks_exact_to_as_chunks,
    reason = "Source verification matches the exact readback arithmetic and chunk operations"
)]
mod density;
mod device;
#[expect(
    clippy::chunks_exact_to_as_chunks,
    reason = "Source verification matches the exact readback arithmetic and chunk operations"
)]
mod execution;
mod kernels;
mod resource;
#[cfg(target_os = "linux")]
pub(super) mod shot_memory;
mod trajectory;

pub(super) use device::{cuda_target_os_supported, CudaContext};
pub use execution::cuda_f32_norm_accepted;
pub(crate) use execution::{validate_f32_gates, PreparedCudaState};

const H_AMPLITUDE: f32 = core::f32::consts::FRAC_1_SQRT_2;
const BASELINE_TOLERANCE: f32 = 1.0e-5;
const BASELINE_ATOL: f32 = 1.0e-5;
const BASELINE_RTOL: f32 = 1.0e-5;
const ONE_QUBIT_STATE_LEN: usize = 2;
const TWO_QUBIT_STATE_LEN: usize = 4;

/// An internal-only CUDA f32 execution request. This intentionally carries
/// raw statevector components and Gate IR rather than becoming part of the
/// public simulator device-selection protocol.
pub(super) struct CudaF32ExecutionRequest<'a> {
    pub(super) n_qubits: usize,
    pub(super) real: &'a [f32],
    pub(super) imag: &'a [f32],
    pub(super) gates: &'a [Gate],
    /// Canonical lowered operations prepared by the dispatch planner. CUDA
    /// consumes this immutable representation and never re-runs planning.
    pub(super) fused_operations: Option<&'a [LoweredOperation]>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CudaDispatch {
    ordinal: usize,
}

impl CudaDispatch {
    pub(super) const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    pub(super) const fn ordinal(self) -> usize {
        self.ordinal
    }
}
#[cfg(test)]
mod tests {
    #![allow(clippy::expect_used, clippy::unwrap_used)]

    use std::env;

    use super::super::{catch_stage, LifecycleStage};
    use super::device::cuda_runtime_preflight;
    use super::execution::{
        decode_f32_readback, preflight_f32_request, probe_error_stage, statevector_ledger,
        within_amplitude_tolerance, CudaExecutionResult, CudaStatevector,
    };
    use super::resource::{
        catch_resource_stage, f32_bytes, preflight_allocation, state_component_bytes, u32_bytes,
        unitary_resource_allocation_bytes, unitary_resource_bytes,
    };
    use super::{CudaDispatch, CudaF32ExecutionRequest, BASELINE_ATOL, BASELINE_RTOL, H_AMPLITUDE};
    use crate::{
        circuit::CircuitBuilder,
        error::{CoreError, CoreErrorCode},
        gate::Gate,
        simulator::cpu,
        simulator::fusion::{
            lower_operations, plan_operations, LoweringCapability, NoDiagonalCapability,
        },
        statevector::{Precision, StateVectorParts},
    };

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    #[ignore = "requires native CUDA; runs two tiny device rows"]
    fn cuda_wide_outcome_wire() -> Result<(), CoreError> {
        let context = CudaDispatch::new(0).initialize_client()?;
        crate::kernels::measurement::tests::wide_outcome_wire(context.client());
        Ok(())
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    #[ignore = "requires native CUDA ordinal 0; 4 rows of 8192 amplitudes"]
    fn wide_measurement_small_native_cuda() -> Result<(), CoreError> {
        let context = CudaDispatch::new(0).initialize_client()?;
        crate::simulator::wide_measurement::tests::check_device_selector(context.client().clone());
        Ok(())
    }

    fn error_probe_category(error: &CoreError) -> &'static str {
        match error.code() {
            CoreErrorCode::ResourceLimitExceeded | CoreErrorCode::ResourceAllocationFailed => {
                "resource"
            }
            CoreErrorCode::DeviceUnavailable => "device",
            CoreErrorCode::BackendExecutionFailed => "runtime",
            CoreErrorCode::InvalidInput | CoreErrorCode::UnsupportedCapability => "invalid",
        }
    }

    #[test]
    fn cuda_error_probe_emits_actual_record() {
        let Ok(probe_id) = env::var("QULOMB_CUDA_ERROR_PROBE_ID") else {
            return;
        };
        let error = match probe_id.as_str() {
            "CUDA-ERR-INIT-001" => catch_stage(
                "cuda",
                LifecycleStage::PreContext,
                || -> Result<(), String> { Err("contained initialization failure".to_owned()) },
            )
            .expect_err("the contained initialization failure must be returned"),
            "CUDA-ERR-RESOURCE-001" => catch_resource_stage(16, || -> Result<(), String> {
                Err("contained allocation failure".to_owned())
            })
            .expect_err("the contained allocation failure must be returned"),
            "CUDA-ERR-RUNTIME-001" => catch_stage(
                "cuda",
                LifecycleStage::Synchronization,
                || -> Result<(), String> { Err("contained synchronization failure".to_owned()) },
            )
            .expect_err("the contained synchronization failure must be returned"),
            unsupported => panic!("unsupported CUDA error probe ID: {unsupported}"),
        };
        println!(
            "CUDA-ERROR-PROBE-ACTUAL status=error error_code={} category={}",
            error.code(),
            error_probe_category(&error)
        );
    }

    #[test]
    fn cuda_runtime_preflight_preserves_target_before_forced_unavailable() {
        assert_eq!(
            cuda_runtime_preflight(false, true),
            Err(CoreError::UnsupportedCapability(
                "cuda is supported only on linux"
            ))
        );
        assert_eq!(
            cuda_runtime_preflight(true, true),
            Err(CoreError::DeviceUnavailable("cuda"))
        );
    }

    fn request<'a>(
        n_qubits: usize,
        real: &'a [f32],
        imag: &'a [f32],
        gates: &'a [Gate],
    ) -> CudaF32ExecutionRequest<'a> {
        CudaF32ExecutionRequest {
            n_qubits,
            real,
            imag,
            gates,
            fused_operations: None,
        }
    }

    fn cpu_reference(n_qubits: usize, gates: &[Gate]) -> (Vec<f32>, Vec<f32>) {
        let mut builder = CircuitBuilder::new(n_qubits).unwrap();
        for gate in gates {
            builder.push(gate.clone()).unwrap();
        }
        let circuit = builder.build().expect("snapshot must succeed");
        let state = cpu::run(&circuit).unwrap();
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("f32 CPU reference must produce f32 amplitudes");
        };
        (re.to_vec(), im.to_vec())
    }

    fn complex_rotation_unitary(arity: usize) -> (Vec<f32>, Vec<f32>) {
        let dimension = 1usize << arity;
        let matrix_len = dimension * dimension;
        let amplitude = std::f32::consts::FRAC_1_SQRT_2;
        let mut real = vec![0.0; matrix_len];
        let mut imag = vec![0.0; matrix_len];
        for local in (0..dimension).step_by(2) {
            real[local * dimension + local] = amplitude;
            real[(local + 1) * dimension + local + 1] = amplitude;
            imag[local * dimension + local + 1] = amplitude;
            imag[(local + 1) * dimension + local] = amplitude;
        }
        (real, imag)
    }

    fn cuda_parity_result(
        n_qubits: usize,
        gates: &[Gate],
        gate_fusion: bool,
    ) -> CudaExecutionResult {
        let len = 1usize << n_qubits;
        let mut real = vec![0.0; len];
        real[0] = 1.0;
        let fused_operations = if gate_fusion {
            let mut builder = CircuitBuilder::new(n_qubits).unwrap();
            for gate in gates {
                builder.push(gate.clone()).unwrap();
            }
            let circuit = builder.build().expect("snapshot must succeed");
            let planned = plan_operations(&circuit, &NoDiagonalCapability).unwrap();
            Some(lower_operations(&planned, LoweringCapability::FusedSingleQubitRun).unwrap())
        } else {
            None
        };
        CudaDispatch::new(0)
            .run_f32(CudaF32ExecutionRequest {
                n_qubits,
                real: &real,
                imag: &vec![0.0; len],
                gates,
                fused_operations: fused_operations.as_deref(),
            })
            .unwrap()
    }

    fn assert_cuda_matches_cpu(
        n_qubits: usize,
        gates: &[Gate],
        gate_fusion: bool,
    ) -> CudaExecutionResult {
        let (expected_real, expected_imag) = cpu_reference(n_qubits, gates);
        let result = cuda_parity_result(n_qubits, gates, gate_fusion);
        let (actual_real, actual_imag) = result.observed_statevector().components();
        for (actual, expected) in actual_real.iter().zip(&expected_real) {
            assert!(within_amplitude_tolerance(*actual, *expected));
        }
        for (actual, expected) in actual_imag.iter().zip(&expected_imag) {
            assert!(within_amplitude_tolerance(*actual, *expected));
        }
        result
    }

    fn assert_cuda_matches_cpu_from_basis(
        n_qubits: usize,
        gates: &[Gate],
        basis_index: usize,
    ) -> CudaExecutionResult {
        let mut builder = CircuitBuilder::new(n_qubits).unwrap();
        for gate in gates {
            builder.push(gate.clone()).unwrap();
        }
        let expected = cpu::run_with_options(
            &builder.build().expect("snapshot must succeed"),
            cpu::RunOptions {
                precision: Precision::F32,
                initial_state: cpu::InitialState::Basis(basis_index),
            },
        )
        .unwrap();
        let StateVectorParts::F32 {
            re: expected_real,
            im: expected_imag,
        } = expected.parts()
        else {
            panic!("f32 CPU reference must produce f32 amplitudes");
        };
        let len = 1usize << n_qubits;
        let mut real = vec![0.0; len];
        real[basis_index] = 1.0;
        let result = CudaDispatch::new(0)
            .run_f32(CudaF32ExecutionRequest {
                n_qubits,
                real: &real,
                imag: &vec![0.0; len],
                gates,
                fused_operations: None,
            })
            .unwrap();
        let (actual_real, actual_imag) = result.observed_statevector().components();
        for (actual, expected) in actual_real.iter().zip(expected_real) {
            assert!(within_amplitude_tolerance(*actual, *expected));
        }
        for (actual, expected) in actual_imag.iter().zip(expected_imag) {
            assert!(within_amplitude_tolerance(*actual, *expected));
        }
        result
    }

    #[test]
    fn cuda_request_preflight_rejects_invalid_shape_finiteness_and_norm() {
        let cases = [
            request(2, &[1.0; 3], &[0.0; 4], &[]),
            request(1, &[f32::NAN, 0.0], &[0.0; 2], &[]),
            request(1, &[1.0, 1.0], &[0.0; 2], &[]),
        ];

        for request in cases {
            let error = preflight_f32_request(&request).unwrap_err();
            assert_eq!(error.code(), CoreErrorCode::InvalidInput);
        }
    }

    #[test]
    fn cuda_request_preflight_rejects_non_finite_direct_gate_parameters() {
        let cases = [
            (
                Gate::Rx {
                    target: 0,
                    angle: f64::NAN,
                },
                "rx angle",
            ),
            (
                Gate::Ry {
                    target: 0,
                    angle: f64::INFINITY,
                },
                "ry angle",
            ),
            (
                Gate::Rz {
                    target: 0,
                    angle: f64::NEG_INFINITY,
                },
                "rz angle",
            ),
            (
                Gate::U1 {
                    target: 0,
                    lambda: f64::NAN,
                },
                "u1 lambda",
            ),
            (
                Gate::U2 {
                    target: 0,
                    phi: f64::NAN,
                    lambda: 0.0,
                },
                "u2 phi",
            ),
            (
                Gate::U2 {
                    target: 0,
                    phi: 0.0,
                    lambda: f64::INFINITY,
                },
                "u2 lambda",
            ),
            (
                Gate::U3 {
                    target: 0,
                    theta: f64::NAN,
                    phi: 0.0,
                    lambda: 0.0,
                },
                "u3 theta",
            ),
            (
                Gate::U3 {
                    target: 0,
                    theta: 0.0,
                    phi: f64::NEG_INFINITY,
                    lambda: 0.0,
                },
                "u3 phi",
            ),
            (
                Gate::U3 {
                    target: 0,
                    theta: 0.0,
                    phi: 0.0,
                    lambda: f64::NAN,
                },
                "u3 lambda",
            ),
        ];
        for (gate, expected_parameter) in cases {
            assert_eq!(
                preflight_f32_request(&request(1, &[1.0, 0.0], &[0.0; 2], &[gate])),
                Err(CoreError::InvalidGateParameter(expected_parameter))
            );
        }
    }

    #[test]
    fn cuda_host_payload_encoding_is_little_endian() {
        assert_eq!(
            f32_bytes(&[1.0, -2.5]).unwrap(),
            vec![0, 0, 128, 63, 0, 0, 32, 192]
        );
        assert_eq!(u32_bytes(&[0x0102_0304]).unwrap(), vec![4, 3, 2, 1]);
        assert_eq!(
            decode_f32_readback(&[0, 0, 128, 63, 0, 0, 32, 192], 2, "test", "real").unwrap(),
            vec![1.0, -2.5]
        );
    }

    #[test]
    fn cuda_request_preflight_accepts_wide_storage_without_readmitting_rounded_planes() {
        // The original Gram residual is below 2e-5, the f32 square is above it.
        let scale = (1.0_f64 + 1.999e-5).sqrt();
        let real = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for targets in [vec![2], vec![2, 0], vec![2, 0, 1]] {
            let dim = 1 << targets.len();
            let mut im = vec![0.0; dim * dim];
            for index in 0..dim {
                im[index * dim + index] = scale;
            }
            assert!(matches!(
                Gate::unitary_matrix(
                    targets.clone(),
                    vec![0.0; im.len()],
                    im.iter().map(|&v| v as f32).collect()
                ),
                Err(CoreError::InvalidUnitaryMatrix(_))
            ));
            let gate = Gate::unitary_matrix_f64(targets, vec![0.0; im.len()], im).unwrap();
            let gates = std::slice::from_ref(&gate);
            assert_eq!(
                preflight_f32_request(&request(3, &real, &[0.0; 8], gates)),
                Ok(8)
            );
            assert_eq!(
                preflight_f32_request(&request(2, &real[..4], &[0.0; 4], gates)),
                Err(CoreError::QubitOutOfRange(2))
            );
            assert_eq!(
                preflight_f32_request(&request(2, &real, &[0.0; 4], gates)),
                Err(CoreError::InvalidInput(
                    "cuda f32 statevector components must each have length 2**n_qubits"
                ))
            );
        }
    }

    #[test]
    fn cuda_request_preflight_accepts_arbitrary_arity_f32_unitary() {
        let mut re = vec![0.0; 64];
        for index in 0..8 {
            re[index * 8 + index] = 1.0;
        }
        let gate = Gate::unitary_matrix(vec![0, 1, 2], re, vec![0.0; 64]).unwrap();
        assert_eq!(
            preflight_f32_request(&request(
                3,
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                &[0.0; 8],
                &[gate]
            )),
            Ok(8)
        );
    }

    #[test]
    fn cuda_unitary_resource_sizes_scale_with_arity_and_use_checked_limits() {
        assert_eq!(
            unitary_resource_allocation_bytes(2).unwrap(),
            [64, 64, 8, 8]
        );
        assert_eq!(unitary_resource_bytes(3).unwrap(), 536);
        assert_eq!(
            unitary_resource_allocation_bytes(4).unwrap(),
            [1024, 1024, 16, 16]
        );
        assert_eq!(state_component_bytes(8).unwrap(), 32);
        assert_eq!(
            state_component_bytes(usize::MAX),
            Err(CoreError::ResourceSizeOverflow {
                operation: "CUDA statevector component buffer",
            })
        );
        assert_eq!(
            unitary_resource_bytes(usize::BITS as usize),
            Err(CoreError::ResourceSizeOverflow {
                operation: "CUDA unitary dimension",
            })
        );

        assert!(preflight_allocation(1024, 1024).is_ok());
        assert_eq!(
            preflight_allocation(1025, 1024),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: 1025,
                limit_bytes: 1024,
            })
        );
    }

    #[test]
    fn cuda_request_preflight_accepts_permuted_four_qubit_targets() {
        let mut re = vec![0.0; 256];
        for index in 0..16 {
            re[index * 16 + index] = 1.0;
        }
        let gate = Gate::unitary_matrix(vec![3, 0, 2, 1], re, vec![0.0; 256]).unwrap();
        let mut real = vec![0.0; 16];
        real[5] = 1.0;
        assert_eq!(
            preflight_f32_request(&request(4, &real, &[0.0; 16], &[gate])),
            Ok(16)
        );
    }

    #[test]
    fn cuda_request_preflight_checks_named_gate_target_ranges_and_distinctness() {
        for gates in [
            &[Gate::H { target: 2 }][..],
            &[Gate::Cnot {
                control: 0,
                target: 0,
            }][..],
            &[Gate::Toffoli {
                control1: 0,
                control2: 1,
                target: 1,
            }][..],
        ] {
            let error = preflight_f32_request(&request(2, &[1.0, 0.0, 0.0, 0.0], &[0.0; 4], gates))
                .unwrap_err();
            assert_eq!(error.code(), CoreErrorCode::InvalidInput);
        }
    }

    #[test]
    fn cuda_request_preflight_covers_supported_named_gate_families() {
        let gates = [
            Gate::X { target: 0 },
            Gate::Y { target: 0 },
            Gate::Z { target: 0 },
            Gate::H { target: 0 },
            Gate::S { target: 0 },
            Gate::Sdag { target: 0 },
            Gate::T { target: 0 },
            Gate::Tdag { target: 0 },
            Gate::Rx {
                target: 0,
                angle: 0.2,
            },
            Gate::Ry {
                target: 0,
                angle: 0.2,
            },
            Gate::Rz {
                target: 0,
                angle: 0.2,
            },
            Gate::SqrtX { target: 0 },
            Gate::SqrtXdag { target: 0 },
            Gate::SqrtY { target: 0 },
            Gate::SqrtYdag { target: 0 },
            Gate::Cnot {
                control: 0,
                target: 1,
            },
            Gate::Cz {
                control: 0,
                target: 1,
            },
            Gate::Swap {
                target1: 0,
                target2: 1,
            },
            Gate::Toffoli {
                control1: 0,
                control2: 1,
                target: 2,
            },
        ];
        for gate in &gates {
            let n_qubits = if matches!(gate, Gate::Toffoli { .. }) {
                3
            } else {
                2
            };
            let len = 1usize << n_qubits;
            let mut real = vec![0.0; len];
            real[0] = 1.0;
            assert!(preflight_f32_request(&request(
                n_qubits,
                &real,
                &vec![0.0; len],
                std::slice::from_ref(gate)
            ))
            .is_ok());
        }
    }

    #[test]
    fn cuda_h_baseline_validation_accepts_the_expected_f32_statevector() {
        let state = CudaStatevector::from_parts(vec![H_AMPLITUDE, H_AMPLITUDE], vec![0.0, 0.0]);

        assert!(
            state.validate_h_baseline().is_ok(),
            "the specified H baseline state must validate"
        );
        assert_eq!(
            state.components(),
            (&[H_AMPLITUDE, H_AMPLITUDE][..], &[0.0, 0.0][..])
        );
    }

    #[test]
    fn cuda_h_baseline_validation_rejects_invalid_shape_finiteness_norm_and_amplitude() {
        let invalid_states = [
            CudaStatevector::from_parts(vec![H_AMPLITUDE], vec![0.0]),
            CudaStatevector::from_parts(vec![f32::NAN, H_AMPLITUDE], vec![0.0, 0.0]),
            CudaStatevector::from_parts(vec![1.0, 1.0], vec![0.0, 0.0]),
            CudaStatevector::from_parts(vec![H_AMPLITUDE, -H_AMPLITUDE], vec![0.0, 0.0]),
        ];

        for state in invalid_states {
            assert!(state.validate_h_baseline().is_err());
        }
    }

    #[test]
    fn cuda_amplitude_validation_uses_absolute_and_relative_tolerance() {
        let expected = H_AMPLITUDE;
        assert!(within_amplitude_tolerance(
            expected * (1.0 + BASELINE_RTOL * 0.5),
            expected
        ));
        assert!(!within_amplitude_tolerance(
            expected * (1.0 + 1.0e-4),
            expected
        ));
        assert!(within_amplitude_tolerance(BASELINE_ATOL * 0.5, 0.0));
        assert!(!within_amplitude_tolerance(BASELINE_ATOL * 2.0, 0.0));
    }

    #[test]
    fn cuda_statevector_ledger_fixture_contains_observed_amplitudes() {
        let state = CudaStatevector::from_parts(vec![H_AMPLITUDE, H_AMPLITUDE], vec![0.0, 0.0]);
        assert_eq!(statevector_ledger(&state), "0.70710677+0i, 0.70710677+0i");
    }

    #[test]
    fn cuda_allocation_failures_keep_the_resource_error_code() {
        let error = match catch_resource_stage(16, || -> Result<(), String> {
            Err("allocation unavailable".to_owned())
        }) {
            Ok(()) => panic!("allocation failure must not become a runtime success"),
            Err(error) => error,
        };
        assert_eq!(
            error.code(),
            crate::error::CoreErrorCode::ResourceAllocationFailed
        );
        assert_eq!(probe_error_stage(&error), "resource");
    }

    #[test]
    fn cuda_cnot_baseline_validation_accepts_little_endian_bell_state() {
        let state = CudaStatevector::from_parts(
            vec![H_AMPLITUDE, 0.0, 0.0, H_AMPLITUDE],
            vec![0.0, 0.0, 0.0, 0.0],
        );

        assert!(
            state.validate_cnot_baseline().is_ok(),
            "the specified little-endian Bell state must validate"
        );
        let result = CudaExecutionResult::completed(state);
        assert!(result.runtime_completed());
        assert_eq!(
            result.observed_statevector().components(),
            (
                &[H_AMPLITUDE, 0.0, 0.0, H_AMPLITUDE][..],
                &[0.0, 0.0, 0.0, 0.0][..]
            )
        );
    }

    #[test]
    fn cuda_cnot_baseline_validation_rejects_invalid_shape_finiteness_norm_and_endianness() {
        let invalid_states = [
            CudaStatevector::from_parts(vec![H_AMPLITUDE; 3], vec![0.0; 3]),
            CudaStatevector::from_parts(vec![H_AMPLITUDE, 0.0, 0.0, f32::NAN], vec![0.0; 4]),
            CudaStatevector::from_parts(vec![1.0, 0.0, 0.0, 1.0], vec![0.0; 4]),
            CudaStatevector::from_parts(vec![H_AMPLITUDE, 0.0, H_AMPLITUDE, 0.0], vec![0.0; 4]),
        ];

        for state in invalid_states {
            assert!(state.validate_cnot_baseline().is_err());
        }
    }

    #[test]
    #[ignore = "requires CUDA ordinal 0; CUDA-PARITY-21-GATES"]
    fn cuda_parity_21_gates() {
        let gates = [
            Gate::X { target: 0 },
            Gate::Y { target: 0 },
            Gate::Z { target: 0 },
            Gate::H { target: 0 },
            Gate::S { target: 0 },
            Gate::Sdag { target: 0 },
            Gate::T { target: 0 },
            Gate::Tdag { target: 0 },
            Gate::Rx {
                target: 0,
                angle: 0.2,
            },
            Gate::Ry {
                target: 0,
                angle: -0.3,
            },
            Gate::Rz {
                target: 0,
                angle: 0.4,
            },
            Gate::SqrtX { target: 0 },
            Gate::SqrtY { target: 0 },
            Gate::U1 {
                target: 0,
                lambda: 0.5,
            },
            Gate::U2 {
                target: 0,
                phi: -0.6,
                lambda: 0.7,
            },
            Gate::U3 {
                target: 0,
                theta: 0.8,
                phi: -0.9,
                lambda: 1.0,
            },
            Gate::Cnot {
                control: 0,
                target: 1,
            },
            Gate::Cz {
                control: 0,
                target: 1,
            },
            Gate::Swap {
                target1: 0,
                target2: 1,
            },
            Gate::Toffoli {
                control1: 0,
                control2: 1,
                target: 2,
            },
        ];

        for gate in &gates {
            let n_qubits = if matches!(gate, Gate::Toffoli { .. }) {
                3
            } else {
                2
            };
            assert_cuda_matches_cpu(n_qubits, std::slice::from_ref(gate), false);
        }
        let one_qubit_unitary =
            Gate::unitary_matrix(vec![0], vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]).unwrap();
        assert_cuda_matches_cpu(2, std::slice::from_ref(&one_qubit_unitary), false);
        let two_qubit_unitary = Gate::unitary_matrix(
            vec![0, 1],
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vec![0.0; 16],
        )
        .unwrap();
        let observed =
            assert_cuda_matches_cpu_from_basis(2, std::slice::from_ref(&two_qubit_unitary), 1);
        assert!(within_amplitude_tolerance(
            observed.observed_statevector().components().0[2],
            1.0
        ));
        println!(
            "CUDA-PARITY-21-GATES observed: [{}]",
            statevector_ledger(observed.observed_statevector())
        );
    }

    #[test]
    #[ignore = "requires CUDA ordinal 0; CUDA-CANONICAL-BELL"]
    fn cuda_parity_canonical_bell() {
        let gates = [
            Gate::H { target: 0 },
            Gate::Cnot {
                control: 0,
                target: 1,
            },
        ];
        let result = assert_cuda_matches_cpu(2, &gates, false);
        println!(
            "CUDA-CANONICAL-BELL observed: [{}]",
            statevector_ledger(result.observed_statevector())
        );
    }

    #[test]
    #[ignore = "requires CUDA ordinal 0; CUDA-CANONICAL-GHZ"]
    fn cuda_parity_canonical_ghz() {
        let gates = [
            Gate::H { target: 0 },
            Gate::Cnot {
                control: 0,
                target: 1,
            },
            Gate::Cnot {
                control: 1,
                target: 2,
            },
        ];
        let result = assert_cuda_matches_cpu(3, &gates, false);
        println!(
            "CUDA-CANONICAL-GHZ observed: [{}]",
            statevector_ledger(result.observed_statevector())
        );
    }

    #[test]
    #[ignore = "requires CUDA ordinal 0; CUDA-FUSION-001"]
    fn cuda_parity_fused_and_unfused() {
        let gates = [
            Gate::H { target: 0 },
            Gate::Rx {
                target: 0,
                angle: 0.3,
            },
            Gate::Rz {
                target: 1,
                angle: -0.4,
            },
            Gate::X { target: 0 },
            Gate::Cnot {
                control: 0,
                target: 1,
            },
            Gate::S { target: 1 },
            Gate::Sdag { target: 1 },
        ];
        let unfused = assert_cuda_matches_cpu(2, &gates, false);
        let fused = assert_cuda_matches_cpu(2, &gates, true);
        let (unfused_real, unfused_imag) = unfused.observed_statevector().components();
        let (fused_real, fused_imag) = fused.observed_statevector().components();
        for (left, right) in unfused_real.iter().zip(fused_real) {
            assert!(within_amplitude_tolerance(*left, *right));
        }
        for (left, right) in unfused_imag.iter().zip(fused_imag) {
            assert!(within_amplitude_tolerance(*left, *right));
        }
        println!(
            "CUDA-FUSION-001 observed: fused=[{}]; unfused=[{}]",
            statevector_ledger(fused.observed_statevector()),
            statevector_ledger(unfused.observed_statevector())
        );
    }

    #[test]
    #[ignore = "requires CUDA ordinal 0; CUDA-UNITARY-ARBITRARY-001"]
    fn cuda_parity_arbitrary_arity_unitaries() {
        let (real_3, imag_3) = complex_rotation_unitary(3);
        let unitary_3 = Gate::unitary_matrix(vec![2, 0, 1], real_3, imag_3).unwrap();
        let gates_3 = [
            Gate::H { target: 0 },
            Gate::Cnot {
                control: 0,
                target: 2,
            },
            unitary_3,
            Gate::X { target: 1 },
        ];
        let observed_3 = assert_cuda_matches_cpu_from_basis(3, &gates_3, 5);

        let (real_4, imag_4) = complex_rotation_unitary(4);
        let unitary_4 = Gate::unitary_matrix(vec![3, 1, 0, 2], real_4, imag_4).unwrap();
        let two_qubit = Gate::unitary_matrix(
            vec![2, 0],
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            vec![0.0; 16],
        )
        .unwrap();
        let gates_4 = [
            Gate::H { target: 1 },
            two_qubit,
            unitary_4,
            Gate::Cnot {
                control: 3,
                target: 0,
            },
            Gate::X { target: 2 },
        ];
        let observed_4 = assert_cuda_matches_cpu_from_basis(4, &gates_4, 9);
        println!(
            "CUDA-UNITARY-ARBITRARY-001 observed: 3q=[{}]; 4q=[{}]",
            statevector_ledger(observed_3.observed_statevector()),
            statevector_ledger(observed_4.observed_statevector())
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and ordinal 0"]
    fn cuda_runtime_initialization() {
        if let Err(error) = CudaDispatch::new(0).initialize_client() {
            panic!("CUDA ordinal 0 must initialize for the runtime diagnostic: {error:?}");
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and ordinal 0"]
    fn cuda_runtime_smoke() {
        if let Err(error) = CudaDispatch::new(0).smoke() {
            panic!("CUDA runtime smoke must allocate and synchronize: {error:?}");
        }
    }

    #[test]
    #[ignore = "requires a CUDA driver and ordinal 0"]
    fn cuda_h_baseline_runtime_execution() {
        let result = match CudaDispatch::new(0).run_h_baseline() {
            Ok(result) => result,
            Err(error) => {
                panic!("CUDA H baseline must initialize, execute, synchronize, and validate: {error:?}")
            }
        };
        assert!(result.runtime_completed());
        assert_eq!(
            result.observed_statevector().components(),
            (&[H_AMPLITUDE, H_AMPLITUDE][..], &[0.0, 0.0][..])
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and ordinal 0"]
    fn cuda_cnot_baseline_runtime_execution() {
        let result = match CudaDispatch::new(0).run_cnot_baseline() {
            Ok(result) => result,
            Err(error) => panic!(
                "CUDA CNOT baseline must initialize, execute, synchronize, and validate: {error:?}"
            ),
        };

        assert!(result.runtime_completed());
        assert_eq!(
            result.observed_statevector().components(),
            (
                &[H_AMPLITUDE, 0.0, 0.0, H_AMPLITUDE][..],
                &[0.0, 0.0, 0.0, 0.0][..]
            )
        );
    }

    #[test]
    #[ignore = "requires a CUDA driver and ordinal 0"]
    fn cuda_baseline_runtime_execution() {
        let (h, cnot) = match CudaDispatch::new(0).run_baseline_probes() {
            Ok(results) => results,
            Err(error) => {
                println!("cuda_probe_error_code: {}", error.code().as_str());
                println!("cuda_probe_error_stage: {}", probe_error_stage(&error));
                panic!("CUDA H+CNOT baselines must share one initialized client: {error:?}")
            }
        };
        assert!(h.runtime_completed());
        assert!(cnot.runtime_completed());
        println!(
            "cuda_observed_h: [{}]",
            statevector_ledger(h.observed_statevector())
        );
        println!(
            "cuda_observed_cnot: [{}]",
            statevector_ledger(cnot.observed_statevector())
        );
    }
}
