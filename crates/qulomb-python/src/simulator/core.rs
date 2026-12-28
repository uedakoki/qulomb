use qulomb_core::{
    circuit::Circuit,
    device::Device,
    error::CoreError,
    simulator::{
        cpu,
        trajectory::{run_cpu, StochasticApplication, StochasticRequest},
        PreparedState, RunOptions,
    },
    statevector::{Precision, StateVector, StateVectorParts},
};

#[cfg(feature = "metal")]
use qulomb_core::simulator::metal;

use super::request::OwnedInitialState;

#[cfg(feature = "cuda")]
pub(super) const CUDA_UNSUPPORTED_OPERATION: &str =
    "requested native operation is not supported on cuda";

#[cfg(feature = "vulkan")]
pub(super) const VULKAN_UNSUPPORTED_OPERATION: CoreError =
    CoreError::UnsupportedCapability("requested native operation is not supported on vulkan");

/// Core output for a statevector execution before Python materialization.
pub(super) struct StateVectorCoreResult {
    pub(super) device: Device,
    pub(super) state: StateVector,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) kernel_dispatch_count: Option<usize>,
}

pub(super) enum ProbabilityValues {
    F32(Vec<f32>),
    #[cfg(any(feature = "cuda", feature = "vulkan"))]
    F64(Vec<f64>),
}

/// Core output for a probability-vector execution.
pub(super) struct ProbabilityCoreResult {
    pub(super) probabilities: ProbabilityValues,
    pub(super) host_device_transfer_seconds: f64,
}

/// Core output for dense native sampling.
pub(super) struct DenseSampleCountsCoreResult {
    pub(super) counts: Vec<u32>,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
}

/// Core output for the compact native-counts producer.
pub(super) struct CompactSampleCountsCoreResult {
    pub(super) payload: Vec<u8>,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
    pub(super) encode_seconds: f64,
}

/// Core output for the ideal native sampler.
pub(super) struct IdealCountsCoreResult {
    pub(super) weighted_counts: Vec<f32>,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
}

/// Core output for a scalar reduction.
pub(super) struct ScalarReductionCoreResult {
    pub(super) value: f64,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
}

#[cfg(feature = "metal")]
pub(super) struct StrategyScalarReductionCoreResult {
    pub(super) value: f64,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
    pub(super) reduction_dispatch_count: usize,
    pub(super) temporary_buffer_bytes: usize,
}

/// Core output for a small-vector reduction.
pub(super) struct ReductionCoreResult {
    pub(super) values: Vec<f64>,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
    pub(super) reduction_dispatch_count: usize,
    pub(super) temporary_buffer_bytes: usize,
}

pub(super) fn run_statevector(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    initial_state: &OwnedInitialState,
    gate_fusion: bool,
) -> Result<StateVectorCoreResult, CoreError> {
    let options = qulomb_core::simulator::cpu::RunOptions {
        precision,
        initial_state: initial_state.as_borrowed(),
    };
    let (state, host_device_transfer_seconds, kernel_dispatch_count) = match device {
        Device::Cpu => {
            let state = if gate_fusion {
                cpu::run_with_options(circuit, options)
            } else {
                cpu::run_unfused_with_options(circuit, options)
            }?;
            (state, 0.0, None)
        }
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                return Err(CoreError::DeviceUnavailable("metal"));
            }
            #[cfg(feature = "metal")]
            {
                let result = if gate_fusion {
                    metal::run_with_options_and_metrics(circuit, options)
                } else {
                    metal::run_unfused_with_options_and_metrics(circuit, options)
                }?;
                (
                    result.state,
                    result.host_device_transfer_seconds,
                    Some(result.kernel_dispatch_count),
                )
            }
        }
        #[cfg(feature = "cuda")]
        Device::Cuda => {
            let state = qulomb_core::simulator::run_cuda(circuit, options, gate_fusion)?;
            (state, 0.0, None)
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => {
            let state = qulomb_core::simulator::run_vulkan(circuit, options, gate_fusion)?;
            (state, 0.0, None)
        }
    };
    Ok(StateVectorCoreResult {
        device,
        state,
        host_device_transfer_seconds,
        kernel_dispatch_count,
    })
}

pub(super) fn run_shots(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    shots: usize,
    seed: Option<u64>,
) -> Result<Vec<(Vec<u64>, usize)>, CoreError> {
    match device {
        Device::Cpu => cpu::run_shots(circuit, shots, precision, seed),
        Device::Metal => {
            #[cfg(feature = "metal")]
            {
                metal::run_shots(circuit, shots, precision, seed)
            }
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => qulomb_core::simulator::run_vulkan_shots(circuit, shots, precision, seed),
        #[cfg(feature = "cuda")]
        Device::Cuda => qulomb_core::simulator::run_cuda_shots(circuit, shots, precision, seed),
    }
}

pub(super) fn run_trajectory(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    initial_state: &OwnedInitialState,
    applications: &[StochasticApplication<'_>],
    shots: u64,
    seed: Option<u64>,
) -> Result<Vec<(u64, u64)>, CoreError> {
    let request = StochasticRequest {
        circuit,
        options: RunOptions {
            precision,
            initial_state: initial_state.as_borrowed(),
        },
        applications,
        shots,
        seed,
    };
    match device {
        Device::Cpu => run_cpu(request),
        Device::Metal => {
            #[cfg(feature = "metal")]
            {
                metal::run_trajectory(request)
            }
            #[cfg(not(feature = "metal"))]
            {
                let _ = request;
                Err(CoreError::DeviceUnavailable("metal"))
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => qulomb_core::simulator::trajectory::run_vulkan(request),
        #[cfg(feature = "cuda")]
        Device::Cuda => qulomb_core::simulator::trajectory::run_cuda(request),
    }
    .map(qulomb_core::simulator::trajectory::StochasticResult::into_counts)
}

pub(super) fn probabilities(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    initial_state: &OwnedInitialState,
) -> Result<ProbabilityCoreResult, CoreError> {
    let options = RunOptions {
        precision,
        initial_state: initial_state.as_borrowed(),
    };
    let (probabilities, host_device_transfer_seconds) = match device {
        Device::Cpu => {
            let state = cpu::run_with_options(circuit, options)?;
            let StateVectorParts::F32 { re, im } = state.parts() else {
                return Err(CoreError::BackendExecutionFailed(
                    "CPU probability execution returned non-f32 statevector".to_owned(),
                ));
            };
            let probabilities: Vec<f32> = re
                .iter()
                .zip(im)
                .map(|(re, im)| re * re + im * im)
                .collect();
            (ProbabilityValues::F32(probabilities), 0.0)
        }
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                return Err(CoreError::DeviceUnavailable("metal"));
            }
            #[cfg(feature = "metal")]
            {
                let result = metal::probabilities_with_metrics(circuit, options)?;
                (
                    ProbabilityValues::F32(result.probabilities),
                    result.host_device_transfer_seconds,
                )
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => {
            let (values, seconds, _) =
                qulomb_core::simulator::vulkan_probabilities(circuit, options, true)?;
            let probabilities = match precision {
                Precision::F32 => {
                    let mut single =
                        super::trajectory::try_reserve(values.len(), "Vulkan f32 probabilities")?;
                    single.extend(values.into_iter().map(|value| value as f32));
                    ProbabilityValues::F32(single)
                }
                Precision::F64 => ProbabilityValues::F64(values),
            };
            (probabilities, seconds)
        }
        #[cfg(feature = "cuda")]
        Device::Cuda => match precision {
            Precision::F32 => {
                let (values, seconds, _) =
                    qulomb_core::simulator::cuda_probabilities_f32(circuit, options, true)?;
                (ProbabilityValues::F32(values), seconds)
            }
            Precision::F64 => {
                let (values, seconds, _) =
                    qulomb_core::simulator::cuda_probabilities(circuit, options, true)?;
                (ProbabilityValues::F64(values), seconds)
            }
        },
    };
    Ok(ProbabilityCoreResult {
        probabilities,
        host_device_transfer_seconds,
    })
}

pub(super) fn sample_counts(
    device: Device,
    circuit: &Circuit,
    shots: usize,
    seed: u32,
) -> Result<DenseSampleCountsCoreResult, CoreError> {
    match device {
        Device::Cpu => {
            let result = cpu::sample_counts_with_metrics(circuit, shots, seed)?;
            Ok(DenseSampleCountsCoreResult {
                counts: result.counts,
                host_device_transfer_seconds: result.host_device_transfer_seconds,
                host_device_transfer_bytes: result.host_device_transfer_bytes,
            })
        }
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                let result = metal::sample_counts_with_metrics(circuit, shots, seed)?;
                Ok(DenseSampleCountsCoreResult {
                    counts: result.counts,
                    host_device_transfer_seconds: result.host_device_transfer_seconds,
                    host_device_transfer_bytes: result.host_device_transfer_bytes,
                })
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => Err(VULKAN_UNSUPPORTED_OPERATION),
        #[cfg(feature = "cuda")]
        Device::Cuda => Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION)),
    }
}

pub(super) fn compact_sample_counts(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    shots: usize,
    seed: u32,
    initial_state: &OwnedInitialState,
) -> Result<CompactSampleCountsCoreResult, CoreError> {
    let options = qulomb_core::simulator::RunOptions {
        precision,
        initial_state: initial_state.as_borrowed(),
    };
    let (payload, host_device_transfer_seconds, host_device_transfer_bytes, encode_seconds) =
        match device {
            Device::Cpu => {
                let result = cpu::sample_compact_counts_with_options_and_metrics(
                    circuit, shots, seed, options,
                )?;
                (
                    result.payload,
                    result.host_device_transfer_seconds,
                    result.host_device_transfer_bytes,
                    result.encode_seconds,
                )
            }
            Device::Metal => {
                #[cfg(not(feature = "metal"))]
                {
                    return Err(CoreError::DeviceUnavailable("metal"));
                }
                #[cfg(feature = "metal")]
                {
                    let result = metal::sample_compact_counts_with_options_and_metrics(
                        circuit, shots, seed, options,
                    )?;
                    (
                        result.payload,
                        result.host_device_transfer_seconds,
                        result.host_device_transfer_bytes,
                        result.encode_seconds,
                    )
                }
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan => return Err(VULKAN_UNSUPPORTED_OPERATION),
            #[cfg(feature = "cuda")]
            Device::Cuda => {
                return Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION))
            }
        };
    Ok(CompactSampleCountsCoreResult {
        payload,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        encode_seconds,
    })
}

pub(super) fn ideal_counts(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    shots: usize,
    initial_state: &OwnedInitialState,
) -> Result<IdealCountsCoreResult, CoreError> {
    #[cfg(not(feature = "metal"))]
    let _ = (precision, circuit, shots, initial_state);

    match device {
        Device::Cpu => Err(CoreError::UnsupportedCapability(
            "native ideal counts require the metal device",
        )),
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                let result = metal::ideal_counts_with_options_and_metrics(
                    circuit,
                    shots,
                    qulomb_core::simulator::RunOptions {
                        precision,
                        initial_state: initial_state.as_borrowed(),
                    },
                )?;
                Ok(IdealCountsCoreResult {
                    weighted_counts: result.weighted_counts,
                    host_device_transfer_seconds: result.host_device_transfer_seconds,
                    host_device_transfer_bytes: result.host_device_transfer_bytes,
                })
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => Err(VULKAN_UNSUPPORTED_OPERATION),
        #[cfg(feature = "cuda")]
        Device::Cuda => Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION)),
    }
}

pub(super) fn single_term_z_expectation(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    z_qubits: &[usize],
) -> Result<ScalarReductionCoreResult, CoreError> {
    match device {
        Device::Cpu => Ok(ScalarReductionCoreResult {
            value: cpu::single_term_z_expectation_with_options(
                circuit,
                z_qubits,
                qulomb_core::simulator::cpu::RunOptions {
                    precision,
                    initial_state: qulomb_core::simulator::cpu::InitialState::Zero,
                },
            )?,
            host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
        }),
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                let result = metal::single_term_z_expectation_with_metrics(circuit, z_qubits)?;
                Ok(ScalarReductionCoreResult {
                    value: result.expectation,
                    host_device_transfer_seconds: result.host_device_transfer_seconds,
                    host_device_transfer_bytes: result.host_device_transfer_bytes,
                })
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => Err(VULKAN_UNSUPPORTED_OPERATION),
        #[cfg(feature = "cuda")]
        Device::Cuda => Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION)),
    }
}

#[cfg(feature = "metal")]
pub(super) fn single_term_z_expectation_with_strategy(
    circuit: &Circuit,
    z_qubits: &[usize],
    strategy: metal::MetalReductionStrategy,
) -> Result<StrategyScalarReductionCoreResult, CoreError> {
    let result =
        metal::single_term_z_expectation_with_strategy_and_metrics(circuit, z_qubits, strategy)?;
    Ok(StrategyScalarReductionCoreResult {
        value: result.expectation,
        host_device_transfer_seconds: result.host_device_transfer_seconds,
        host_device_transfer_bytes: result.host_device_transfer_bytes,
        reduction_dispatch_count: result.reduction_dispatch_count,
        temporary_buffer_bytes: result.temporary_buffer_bytes,
    })
}

pub(super) fn multi_term_z_expectations(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    z_qubit_terms: &[Vec<usize>],
) -> Result<ReductionCoreResult, CoreError> {
    match device {
        Device::Cpu => {
            let values = cpu::multi_term_z_expectations_with_options(
                circuit,
                z_qubit_terms,
                qulomb_core::simulator::cpu::RunOptions {
                    precision,
                    initial_state: qulomb_core::simulator::cpu::InitialState::Zero,
                },
            )?;
            let bytes_per_expectation = match precision {
                Precision::F32 => std::mem::size_of::<f32>(),
                Precision::F64 => std::mem::size_of::<f64>(),
            };
            Ok(ReductionCoreResult {
                values,
                host_device_transfer_seconds: 0.0,
                host_device_transfer_bytes: z_qubit_terms.len() * bytes_per_expectation,
                // The CPU plan validated one five-word mask per term before launch.
                reduction_dispatch_count: 1,
                temporary_buffer_bytes: z_qubit_terms.len() * size_of::<[u32; 5]>(),
            })
        }
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                let result = metal::multi_term_z_expectations_with_metrics(circuit, z_qubit_terms)?;
                Ok(ReductionCoreResult {
                    values: result.expectations,
                    host_device_transfer_seconds: result.host_device_transfer_seconds,
                    host_device_transfer_bytes: result.host_device_transfer_bytes,
                    reduction_dispatch_count: result.reduction_dispatch_count,
                    temporary_buffer_bytes: result.temporary_buffer_bytes,
                })
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => Err(VULKAN_UNSUPPORTED_OPERATION),
        #[cfg(feature = "cuda")]
        Device::Cuda => Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION)),
    }
}

#[cfg(feature = "metal")]
pub(super) fn multi_term_z_expectations_with_strategy(
    circuit: &Circuit,
    z_qubit_terms: &[Vec<usize>],
    strategy: metal::MetalReductionStrategy,
) -> Result<ReductionCoreResult, CoreError> {
    let result = metal::multi_term_z_expectations_with_strategy_and_metrics(
        circuit,
        z_qubit_terms,
        strategy,
    )?;
    Ok(ReductionCoreResult {
        values: result.expectations,
        host_device_transfer_seconds: result.host_device_transfer_seconds,
        host_device_transfer_bytes: result.host_device_transfer_bytes,
        reduction_dispatch_count: result.reduction_dispatch_count,
        temporary_buffer_bytes: result.temporary_buffer_bytes,
    })
}

pub(super) fn run_no_readback(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    initial_state: &OwnedInitialState,
    gate_fusion: bool,
) -> Result<(), CoreError> {
    let options = qulomb_core::simulator::cpu::RunOptions {
        precision,
        initial_state: initial_state.as_borrowed(),
    };
    match device {
        Device::Cpu => cpu::run_no_readback_with_options(circuit, options, gate_fusion),
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                metal::run_no_readback_with_options(circuit, options, gate_fusion)
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan => Err(VULKAN_UNSUPPORTED_OPERATION),
        #[cfg(feature = "cuda")]
        Device::Cuda => Err(CoreError::UnsupportedCapability(CUDA_UNSUPPORTED_OPERATION)),
    }
}

pub(super) fn prepare_state(
    device: Device,
    precision: Precision,
    circuit: &Circuit,
    initial_state: &OwnedInitialState,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    let options = qulomb_core::simulator::cpu::RunOptions {
        precision,
        initial_state: initial_state.as_borrowed(),
    };
    match device {
        Device::Cpu => cpu::prepare_state(circuit, options, gate_fusion),
        Device::Metal => {
            #[cfg(not(feature = "metal"))]
            {
                Err(CoreError::DeviceUnavailable("metal"))
            }
            #[cfg(feature = "metal")]
            {
                metal::prepare_state(circuit, options, gate_fusion)
            }
        }
        #[cfg(feature = "cuda")]
        Device::Cuda => qulomb_core::simulator::prepare_cuda(circuit, options, gate_fusion),
        #[cfg(feature = "vulkan")]
        Device::Vulkan => qulomb_core::simulator::prepare_vulkan(circuit, options, gate_fusion),
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn cuda_unsupported_native_operations_keep_capability_error() -> Result<(), CoreError> {
        let circuit = Circuit::new(1)?;
        let initial_state = OwnedInitialState::Zero;
        let results = [
            sample_counts(Device::Cuda, &circuit, 1, 0).map(|_| ()),
            compact_sample_counts(Device::Cuda, Precision::F32, &circuit, 1, 0, &initial_state)
                .map(|_| ()),
            ideal_counts(Device::Cuda, Precision::F32, &circuit, 1, &initial_state).map(|_| ()),
            single_term_z_expectation(Device::Cuda, Precision::F32, &circuit, &[0]).map(|_| ()),
            multi_term_z_expectations(Device::Cuda, Precision::F32, &circuit, &[vec![0]])
                .map(|_| ()),
            run_no_readback(Device::Cuda, Precision::F32, &circuit, &initial_state, true),
        ];
        for result in results {
            let Err(error) = result else {
                panic!("unsupported CUDA operation must fail before device initialization");
            };
            assert!(matches!(error, CoreError::UnsupportedCapability(_)));
            assert_eq!(error.code().as_str(), "unsupported_capability");
            assert_eq!(
                error.to_string(),
                "unsupported capability: requested native operation is not supported on cuda"
            );
        }
        Ok(())
    }
}
