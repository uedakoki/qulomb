use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use qulomb_core::{
    error::CoreError,
    gate::Gate,
    simulator::{
        density::{
            estimate_cpu_peak_bytes, estimate_cuda_density_peak_bytes, run_cpu,
            validate_density_request, validate_kraus_channel_values, DensityChannelApplication,
            DensityOutputRequest, DensityRequest, KrausChannel, KrausOperator,
        },
        RunOptions,
    },
    statevector::{state_len, Precision},
};

use crate::{circuit::NativeCircuit, simulator::request, simulator::to_py_err};

#[pyclass(frozen)]
pub(crate) struct NativeDensitySimulator {
    device: String,
    precision: String,
}

#[pymethods]
impl NativeDensitySimulator {
    #[new]
    fn new(device: &str, precision: &str) -> Self {
        Self {
            device: device.to_owned(),
            precision: precision.to_owned(),
        }
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        circuit,
        state64=None,
        channel_specs=Vec::new(),
        probabilities=false,
        pauli_terms=Vec::new(),
        max_memory_bytes=None,
        adapter_owned_bytes=0,
    ))]
    fn preflight(
        &self,
        circuit: &NativeCircuit,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        channel_specs: Vec<(usize, Vec<usize>, usize)>,
        probabilities: bool,
        pauli_terms: Vec<Vec<(String, usize)>>,
        max_memory_bytes: Option<usize>,
        adapter_owned_bytes: usize,
    ) -> PyResult<()> {
        let precision = request::parse_precision(&self.precision).map_err(to_py_err)?;
        let n_qubits = circuit.inner.n_qubits();
        if let Some(state) = state64.as_ref() {
            let values = state.as_array();
            match precision {
                Precision::F32 => qulomb_core::simulator::validate_interleaved_statevector_f32(
                    values
                        .iter()
                        .map(|value| (value.re as f32, value.im as f32)),
                    n_qubits,
                ),
                Precision::F64 => qulomb_core::simulator::validate_interleaved_statevector_f64(
                    values.iter().map(|value| (value.re, value.im)),
                    n_qubits,
                ),
            }
            .map_err(to_py_err)?;
        }

        let mut channel_shapes = Vec::with_capacity(channel_specs.len());
        let mut max_channel_arity = 0;
        let mut previous_boundary = 0;
        for (after_gate, targets, operator_count) in &channel_specs {
            if *after_gate > circuit.inner.gates().len() {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density channel boundary exceeds circuit gate count",
                )));
            }
            if *after_gate < previous_boundary {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density channel applications must be ordered by gate boundary",
                )));
            }
            previous_boundary = *after_gate;
            if *operator_count == 0 || targets.is_empty() {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density Kraus channels require targets and operators",
                )));
            }
            for (index, target) in targets.iter().enumerate() {
                if *target >= n_qubits {
                    return Err(to_py_err(CoreError::QubitOutOfRange(*target)));
                }
                if targets[..index].contains(target) {
                    return Err(to_py_err(CoreError::InvalidInput(
                        "density Kraus targets must be unique",
                    )));
                }
            }
            state_len(targets.len()).map_err(to_py_err)?;
            channel_shapes.push((targets.len(), *operator_count));
            max_channel_arity = max_channel_arity.max(targets.len());
        }

        validate_pauli_metadata(&pauli_terms, n_qubits).map_err(to_py_err)?;
        let terms = request::parse_pauli_terms(pauli_terms).map_err(to_py_err)?;
        validate_density_support(self.device.as_str(), precision, &circuit.inner)
            .map_err(to_py_err)?;

        let probability_count = if probabilities {
            state_len(n_qubits).map_err(to_py_err)?
        } else {
            0
        };
        let state_copy_bytes = state64
            .as_ref()
            .map(|state| {
                let complex_bytes = match precision {
                    Precision::F32 => std::mem::size_of::<num_complex::Complex32>(),
                    Precision::F64 => std::mem::size_of::<num_complex::Complex64>(),
                };
                state.len().checked_mul(complex_bytes).ok_or_else(|| {
                    to_py_err(CoreError::ResourceSizeOverflow {
                        operation: "density initial_state bridge copy bytes",
                    })
                })
            })
            .transpose()?;
        preflight_density_memory(
            self.device.as_str(),
            &circuit.inner,
            precision,
            max_channel_arity,
            probability_count,
            terms.len(),
            &channel_shapes,
            state64.is_some(),
            state_copy_bytes.unwrap_or(0),
            adapter_owned_bytes,
            max_memory_bytes,
        )
        .map_err(to_py_err)?;
        validate_density_build_support(self.device.as_str()).map_err(to_py_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        circuit,
        initial_state_kind,
        basis_index,
        state32=None,
        state64=None,
        channel_applications=Vec::new(),
        probabilities=false,
        pauli_terms=Vec::new(),
        max_memory_bytes=None,
        adapter_owned_bytes=0,
    ))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        channel_applications: Vec<(
            usize,
            Vec<usize>,
            PyReadonlyArray3<'_, num_complex::Complex64>,
        )>,
        probabilities: bool,
        pauli_terms: Vec<Vec<(String, usize)>>,
        max_memory_bytes: Option<usize>,
        adapter_owned_bytes: usize,
    ) -> PyResult<(Option<Bound<'py, PyArray1<f64>>>, Vec<f64>, f64)> {
        let precision = request::parse_precision(&self.precision).map_err(to_py_err)?;
        let n_qubits = circuit.inner.n_qubits();

        validate_initial_state(
            initial_state_kind,
            basis_index,
            state32.as_ref(),
            state64.as_ref(),
            precision,
            n_qubits,
        )
        .map_err(to_py_err)?;

        let mut max_channel_arity = 0;
        let mut previous_boundary = 0;
        for (after_gate, targets, operators) in &channel_applications {
            if *after_gate > circuit.inner.gates().len() {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density channel boundary exceeds circuit gate count",
                )));
            }
            if *after_gate < previous_boundary {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density channel applications must be ordered by gate boundary",
                )));
            }
            previous_boundary = *after_gate;
            max_channel_arity = max_channel_arity.max(targets.len());

            let shape = operators.shape();
            let dimension = state_len(targets.len()).map_err(to_py_err)?;
            if shape[0] == 0 || shape[1] != dimension || shape[2] != dimension {
                return Err(to_py_err(CoreError::InvalidInput(
                    "density Kraus matrices must have shape (operators, 2^targets, 2^targets)",
                )));
            }
            let view = operators.as_array();
            validate_kraus_channel_values(
                n_qubits,
                targets,
                shape[0],
                dimension,
                precision,
                |operator, row, column| {
                    let value = view[(operator, row, column)];
                    (value.re, value.im)
                },
            )
            .map_err(to_py_err)?;
        }

        validate_pauli_metadata(&pauli_terms, n_qubits).map_err(to_py_err)?;
        let terms = request::parse_pauli_terms(pauli_terms).map_err(to_py_err)?;

        validate_density_support(self.device.as_str(), precision, &circuit.inner)
            .map_err(to_py_err)?;

        let probability_count = if probabilities {
            state_len(n_qubits).map_err(to_py_err)?
        } else {
            0
        };
        let channel_shapes = channel_applications
            .iter()
            .map(|(_, targets, operators)| (targets.len(), operators.shape()[0]))
            .collect::<Vec<_>>();
        let (estimated_native_bytes, bridge_overhead) = preflight_density_memory(
            self.device.as_str(),
            &circuit.inner,
            precision,
            max_channel_arity,
            probability_count,
            terms.len(),
            &channel_shapes,
            matches!(initial_state_kind, "f32_statevector" | "f64_statevector"),
            initial_state_copy_bytes(
                initial_state_kind,
                state32.as_ref(),
                state64.as_ref(),
                precision,
            )
            .map_err(to_py_err)?,
            adapter_owned_bytes,
            max_memory_bytes,
        )
        .map_err(to_py_err)?;
        let native_limit = max_memory_bytes.map(|limit| limit - bridge_overhead);
        validate_density_build_support(self.device.as_str()).map_err(to_py_err)?;

        let initial_state = request::prepare_initial_state(
            n_qubits,
            precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;

        let mut channels = Vec::with_capacity(channel_applications.len());
        let mut application_indices = Vec::with_capacity(channel_applications.len());
        for (after_gate, targets, operators) in channel_applications {
            let view = operators.as_array();
            let shape = operators.shape();
            let dimension = state_len(targets.len()).map_err(to_py_err)?;
            let matrix_elements = dimension.checked_mul(dimension).ok_or_else(|| {
                to_py_err(CoreError::ResourceSizeOverflow {
                    operation: "density Kraus matrix element count",
                })
            })?;
            let component_bytes = matrix_elements
                .checked_mul(std::mem::size_of::<f64>())
                .ok_or_else(|| {
                    to_py_err(CoreError::ResourceSizeOverflow {
                        operation: "density Kraus component bytes",
                    })
                })?;
            let mut kraus_operators = Vec::with_capacity(shape[0]);
            for operator in 0..shape[0] {
                let mut real = Vec::new();
                real.try_reserve_exact(matrix_elements).map_err(|error| {
                    to_py_err(CoreError::ResourceAllocationFailed {
                        requested_bytes: component_bytes,
                        message: error.to_string(),
                    })
                })?;
                let mut imaginary = Vec::new();
                imaginary
                    .try_reserve_exact(matrix_elements)
                    .map_err(|error| {
                        to_py_err(CoreError::ResourceAllocationFailed {
                            requested_bytes: component_bytes,
                            message: error.to_string(),
                        })
                    })?;
                for row in 0..dimension {
                    for column in 0..dimension {
                        let value = view[(operator, row, column)];
                        real.push(value.re);
                        imaginary.push(value.im);
                    }
                }
                kraus_operators.push(KrausOperator::new(real, imaginary).map_err(to_py_err)?);
            }
            let channel = KrausChannel::new(targets, kraus_operators).map_err(to_py_err)?;
            application_indices.push((after_gate, channels.len()));
            channels.push(channel);
        }

        let applications = application_indices
            .iter()
            .map(|(after_gate, index)| {
                DensityChannelApplication::new(*after_gate, &channels[*index])
            })
            .collect::<Vec<_>>();
        let output = if probabilities {
            DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms)
        } else {
            DensityOutputRequest::PauliExpectations(&terms)
        };
        let density_request = DensityRequest {
            circuit: &circuit.inner,
            options: RunOptions {
                precision,
                initial_state: initial_state.as_borrowed(),
            },
            channel_applications: &applications,
            output,
            max_memory_bytes: native_limit,
        };
        validate_density_request(&density_request).map_err(to_py_err)?;

        let result = py
            .detach(|| match self.device.as_str() {
                "cpu" => run_cpu(density_request),
                "metal" => {
                    #[cfg(feature = "metal")]
                    {
                        qulomb_core::simulator::metal::run_density(density_request)
                    }
                    #[cfg(not(feature = "metal"))]
                    {
                        let _ = density_request;
                        Err(CoreError::DeviceUnavailable("metal"))
                    }
                }
                "cuda" => {
                    #[cfg(feature = "cuda")]
                    {
                        qulomb_core::simulator::density::run_cuda(density_request)
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        let _ = density_request;
                        Err(CoreError::UnsupportedDevice("cuda".to_owned()))
                    }
                }
                _ => Err(CoreError::UnsupportedCapability(
                    "density-matrix noise execution supports only cpu, metal, or cuda",
                )),
            })
            .map_err(|error| match error {
                CoreError::ResourceLimitExceeded {
                    requested_bytes,
                    limit_bytes,
                } if Some(limit_bytes) == native_limit
                    && requested_bytes == estimated_native_bytes =>
                {
                    match requested_bytes.checked_add(bridge_overhead) {
                        Some(total_requested_bytes) => {
                            to_py_err(CoreError::ResourceLimitExceeded {
                                requested_bytes: total_requested_bytes,
                                limit_bytes: max_memory_bytes.unwrap_or(0),
                            })
                        }
                        None => to_py_err(CoreError::ResourceSizeOverflow {
                            operation: "density estimated peak plus bridge-owned bytes",
                        }),
                    }
                }
                other => to_py_err(other),
            })?;
        let (trace, output_probabilities, expectations) = result.into_parts();
        Ok((
            output_probabilities.map(|values| values.into_pyarray(py)),
            expectations,
            trace,
        ))
    }
}

fn validate_density_support(
    device: &str,
    precision: Precision,
    circuit: &qulomb_core::circuit::Circuit,
) -> Result<(), CoreError> {
    if circuit
        .gates()
        .iter()
        .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Err(CoreError::UnsupportedCapability(
            "density execution does not support mid-circuit measurement",
        ));
    }
    match device {
        "cpu" => Ok(()),
        "metal" if precision == Precision::F64 => Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        )),
        "metal" => Ok(()),
        "cuda" => {
            request::parse_device("cuda")?;
            if precision == Precision::F64 {
                return Err(CoreError::UnsupportedCapability(
                    "unsupported precision for device: cuda does not support f64",
                ));
            }
            #[cfg(feature = "cuda")]
            if !qulomb_core::simulator::cuda_target_os_supported() {
                return Err(CoreError::UnsupportedCapability(
                    "cuda is supported only on linux",
                ));
            }
            Ok(())
        }
        other => match request::parse_device(other) {
            Err(error) => Err(error),
            Ok(_) => Err(CoreError::UnsupportedCapability(
                "density-matrix noise execution supports only cpu or metal",
            )),
        },
    }
}

fn validate_density_build_support(device: &str) -> Result<(), CoreError> {
    if device == "metal" && (!cfg!(feature = "metal") || !cfg!(target_os = "macos")) {
        return Err(CoreError::DeviceUnavailable("metal"));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn preflight_density_memory(
    device: &str,
    circuit: &qulomb_core::circuit::Circuit,
    precision: Precision,
    max_channel_arity: usize,
    probability_count: usize,
    expectation_count: usize,
    channel_shapes: &[(usize, usize)],
    has_initial_state_vector: bool,
    initial_state_copy_bytes: usize,
    adapter_owned_bytes: usize,
    max_memory_bytes: Option<usize>,
) -> Result<(usize, usize), CoreError> {
    let estimated_native_bytes = match device {
        "cpu" => estimate_cpu_peak_bytes(
            circuit,
            precision,
            max_channel_arity,
            probability_count,
            expectation_count,
        )?,
        "metal" => qulomb_core::simulator::density::estimate_metal_density_peak_bytes(
            circuit,
            channel_shapes,
            has_initial_state_vector,
            probability_count,
            expectation_count,
        )?,
        "cuda" => estimate_cuda_density_peak_bytes(
            circuit,
            channel_shapes,
            has_initial_state_vector,
            probability_count,
            expectation_count,
        )?,
        _ => {
            return Err(CoreError::UnsupportedCapability(
                "density-matrix noise execution supports only cpu, metal, or cuda",
            ));
        }
    };
    let channel_copy_bytes = channel_shapes
        .iter()
        .try_fold(0usize, |total, (arity, count)| {
            let dimension = state_len(*arity)?;
            let matrix_elements =
                dimension
                    .checked_mul(dimension)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "density Kraus matrix element count",
                    })?;
            let channel_elements =
                count
                    .checked_mul(matrix_elements)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "density Kraus operator batch size",
                    })?;
            let channel_bytes = channel_elements
                .checked_mul(std::mem::size_of::<num_complex::Complex64>())
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "density Kraus bridge copy bytes",
                })?;
            total
                .checked_add(channel_bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "density bridge owned copy bytes",
                })
        })?;
    let bridge_overhead = adapter_owned_bytes
        .checked_add(initial_state_copy_bytes)
        .and_then(|bytes| bytes.checked_add(channel_copy_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density total bridge-owned bytes",
        })?;
    let total_peak_bytes = estimated_native_bytes.checked_add(bridge_overhead).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "density estimated peak plus bridge-owned bytes",
        },
    )?;
    if let Some(limit_bytes) = max_memory_bytes {
        if total_peak_bytes > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: total_peak_bytes,
                limit_bytes,
            });
        }
    }
    Ok((estimated_native_bytes, bridge_overhead))
}

fn validate_initial_state(
    kind: &str,
    basis_index: usize,
    state32: Option<&PyReadonlyArray1<'_, num_complex::Complex32>>,
    state64: Option<&PyReadonlyArray1<'_, num_complex::Complex64>>,
    precision: Precision,
    n_qubits: usize,
) -> Result<(), CoreError> {
    match kind {
        "zero" if state32.is_none() && state64.is_none() => Ok(()),
        "basis" if state32.is_none() && state64.is_none() => {
            let len = state_len(n_qubits)?;
            if basis_index < len {
                Ok(())
            } else {
                Err(CoreError::BasisIndexOutOfRange {
                    index: basis_index,
                    state_len: len,
                })
            }
        }
        "f32_statevector" if state64.is_none() => {
            let values = state32.ok_or(CoreError::InvalidInput(
                "f32 initial_state requires a complex64 array",
            ))?;
            let values = values.as_array();
            qulomb_core::simulator::validate_interleaved_statevector_f32(
                values.iter().map(|value| (value.re, value.im)),
                n_qubits,
            )?;
            if precision != Precision::F32 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
            Ok(())
        }
        "f64_statevector" if state32.is_none() => {
            let values = state64.ok_or(CoreError::InvalidInput(
                "f64 initial_state requires a complex128 array",
            ))?;
            let values = values.as_array();
            qulomb_core::simulator::validate_interleaved_statevector_f64(
                values.iter().map(|value| (value.re, value.im)),
                n_qubits,
            )?;
            if precision != Precision::F64 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
            Ok(())
        }
        "zero" | "basis" | "f32_statevector" | "f64_statevector" => Err(CoreError::InvalidInput(
            "initial_state payload does not match its kind",
        )),
        _ => Err(CoreError::UnsupportedCapability(
            "unsupported initial_state type",
        )),
    }
}

fn initial_state_copy_bytes(
    kind: &str,
    state32: Option<&PyReadonlyArray1<'_, num_complex::Complex32>>,
    state64: Option<&PyReadonlyArray1<'_, num_complex::Complex64>>,
    precision: Precision,
) -> Result<usize, CoreError> {
    let element_size = match kind {
        "f32_statevector" => {
            state32
                .ok_or(CoreError::InvalidInput(
                    "f32 initial_state requires a complex64 array",
                ))?
                .len();
            std::mem::size_of::<f32>() * 2
        }
        "f64_statevector" => {
            state64
                .ok_or(CoreError::InvalidInput(
                    "f64 initial_state requires a complex128 array",
                ))?
                .len();
            std::mem::size_of::<f64>() * 2
        }
        "zero" | "basis" => return Ok(0),
        _ => {
            return Err(CoreError::UnsupportedCapability(
                "unsupported initial_state type",
            ));
        }
    };
    let len = match precision {
        Precision::F32 => state32.map(|state| state.len()),
        Precision::F64 => state64.map(|state| state.len()),
    }
    .ok_or(CoreError::InvalidInput(
        "initial_state payload does not match its kind",
    ))?;
    len.checked_mul(element_size)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density initial_state bridge copy bytes",
        })
}

fn validate_pauli_metadata(
    terms: &[Vec<(String, usize)>],
    n_qubits: usize,
) -> Result<(), CoreError> {
    for term in terms {
        let mut seen = 0usize;
        for (_, qubit) in term {
            if *qubit >= n_qubits {
                return Err(CoreError::QubitOutOfRange(*qubit));
            }
            let mask = 1usize
                .checked_shl(u32::try_from(*qubit).unwrap_or(u32::MAX))
                .ok_or(CoreError::QubitIndexTooLarge(*qubit))?;
            if seen & mask != 0 {
                return Err(CoreError::InvalidInput(
                    "density Pauli terms require unique qubits",
                ));
            }
            seen |= mask;
        }
    }
    for term in terms {
        for (pauli, _) in term {
            if !matches!(pauli.as_str(), "X" | "Y" | "Z") {
                return Err(CoreError::UnsupportedCapability(
                    "general_pauli_expectations supports only X, Y, and Z",
                ));
            }
        }
    }
    Ok(())
}
