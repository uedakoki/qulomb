use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::prelude::*;
use qulomb_core::{device::Device, error::CoreError, statevector::Precision};

use crate::{
    circuit::{NativeCircuit, NativeParametricCircuit},
    statevector::NativeStateVector,
};

type ObservableRow = (Option<Py<NativeCircuit>>, Vec<Vec<(String, usize)>>);

mod core;
mod density;
mod error;
mod parametric;
mod prepared;
mod request;
mod result;
mod trajectory;

pub(crate) use self::density::NativeDensitySimulator;
pub(crate) use self::prepared::NativePreparedState;
use self::{
    core as core_bridge, error::to_py_err, parametric as parametric_bridge,
    request as request_bridge, result as result_bridge, trajectory as trajectory_bridge,
};

#[pyclass(frozen)]
pub(crate) struct NativeSimulator {
    device: Device,
    precision: Precision,
}

#[pymethods]
impl NativeSimulator {
    #[new]
    fn new(device: &str, precision: &str) -> PyResult<Self> {
        let device = request_bridge::parse_device(device).map_err(to_py_err)?;
        let precision = request_bridge::parse_precision(precision).map_err(to_py_err)?;
        if matches!(device, Device::Metal) && precision == Precision::F64 {
            return Err(to_py_err(CoreError::UnsupportedCapability(
                "unsupported precision for device: metal does not support f64",
            )));
        }
        #[cfg(all(feature = "vulkan", not(target_os = "linux")))]
        if matches!(device, Device::Vulkan) {
            return Err(to_py_err(CoreError::UnsupportedCapability(
                "vulkan is supported only on linux",
            )));
        }
        #[cfg(feature = "cuda")]
        if matches!(device, Device::Cuda) && !qulomb_core::simulator::cuda_target_os_supported() {
            return Err(to_py_err(CoreError::UnsupportedCapability(
                "cuda is supported only on linux",
            )));
        }
        if matches!(device, Device::Metal)
            && (!cfg!(feature = "metal")
                || !cfg!(target_os = "macos")
                || std::env::var("QULOMB_FORCE_METAL_UNAVAILABLE")
                    .ok()
                    .as_deref()
                    == Some("1"))
        {
            return Err(to_py_err(CoreError::DeviceUnavailable("metal")));
        }
        #[cfg(feature = "cuda")]
        if matches!(device, Device::Cuda)
            && std::env::var("QULOMB_FORCE_CUDA_UNAVAILABLE")
                .ok()
                .as_deref()
                == Some("1")
        {
            return Err(to_py_err(CoreError::DeviceUnavailable("cuda")));
        }
        Ok(Self { device, precision })
    }

    fn estimate_batch(&self, py: Python<'_>, rows: Vec<ObservableRow>) -> PyResult<Vec<Vec<f64>>> {
        py.detach(|| {
            let mut prepared: Option<qulomb_core::simulator::PreparedState> = None;
            let mut results =
                trajectory_bridge::try_reserve(rows.len(), "observable batch results")?;
            for (circuit, terms) in rows {
                if let Some(circuit) = circuit {
                    if let Some(mut previous) = prepared.take() {
                        previous.dispose()?;
                    }
                    prepared = Some(core_bridge::prepare_state(
                        self.device,
                        self.precision,
                        &circuit.get().inner,
                        &request_bridge::OwnedInitialState::Zero,
                        true,
                    )?);
                }
                let state = prepared.as_mut().ok_or(CoreError::InvalidInput(
                    "first batch row requires a circuit",
                ))?;
                let terms = request_bridge::parse_pauli_terms(terms)?;
                results.push(state.observable_expectations(&terms)?.values);
            }
            if let Some(mut state) = prepared {
                state.dispose()?;
            }
            Ok(results)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (circuit, initial_state_kind, basis_index, state32=None, state64=None))]
    fn run(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<NativeStateVector> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        py.detach(|| {
            core_bridge::run_statevector(
                self.device,
                self.precision,
                &circuit.inner,
                &initial_state,
                true,
            )
            .and_then(result_bridge::statevector)
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (circuit, initial_state_kind, basis_index, state32=None, state64=None))]
    fn run_unfused(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<NativeStateVector> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        py.detach(|| {
            core_bridge::run_statevector(
                self.device,
                self.precision,
                &circuit.inner,
                &initial_state,
                false,
            )
            .and_then(result_bridge::statevector)
        })
        .map_err(to_py_err)
    }

    /// Execute one vector against a private reusable parameterized plan.
    ///
    /// Binding lowers into a fresh concrete circuit before entering the
    /// backend.  The plan and every parameter-independent operation remain
    /// reusable, while backend state is never carried from one vector to the
    /// next.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        circuit,
        values,
        initial_state_kind="zero",
        basis_index=0,
        state32=None,
        state64=None,
        gate_fusion=true,
    ))]
    fn run_parametric(
        &self,
        py: Python<'_>,
        circuit: &NativeParametricCircuit,
        values: Vec<f64>,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        gate_fusion: bool,
    ) -> PyResult<NativeStateVector> {
        // Validate and lower the vector before copying any caller-provided
        // state.  Invalid vector shape/finiteness must not allocate or
        // otherwise prepare parameter-dependent backend state.
        let concrete = parametric_bridge::bind(circuit, &values).map_err(to_py_err)?;
        let initial_state = request_bridge::prepare_initial_state(
            concrete.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        py.detach(|| {
            parametric_bridge::run(
                self.device,
                self.precision,
                &concrete,
                &initial_state,
                gate_fusion,
            )
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (circuit, shots, seed=None))]
    fn run_shots(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        shots: usize,
        seed: Option<u64>,
    ) -> PyResult<Vec<(Vec<u64>, usize)>> {
        py.detach(|| {
            core_bridge::run_shots(self.device, self.precision, &circuit.inner, shots, seed)
        })
        .map_err(to_py_err)
    }

    /// Run ordered generic Kraus applications and return sparse `(index, count)` rows.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyo3(signature = (
        circuit,
        shots,
        seed=None,
        initial_state_kind="zero",
        basis_index=0,
        state32=None,
        state64=None,
        channel_applications=Vec::new(),
    ))]
    fn run_trajectory(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        shots: u64,
        seed: Option<u64>,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        channel_applications: Vec<(
            usize,
            Vec<usize>,
            PyReadonlyArray3<'_, num_complex::Complex64>,
        )>,
    ) -> PyResult<Vec<(u64, u64)>> {
        if shots == 0 {
            return Ok(Vec::new());
        }
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        let (channels, boundaries) =
            trajectory_bridge::prepare_channels(channel_applications).map_err(to_py_err)?;
        let mut applications = trajectory_bridge::try_reserve(
            boundaries.len(),
            "trajectory bridge application storage",
        )
        .map_err(to_py_err)?;
        for (index, after_gate) in boundaries.iter().copied().enumerate() {
            let channel = channels.get(index).ok_or_else(|| {
                to_py_err(CoreError::BackendExecutionFailed(
                    "stochastic channel conversion lost an application".to_owned(),
                ))
            })?;
            applications.push(
                qulomb_core::simulator::trajectory::StochasticApplication::new(after_gate, channel),
            );
        }
        py.detach(|| {
            core_bridge::run_trajectory(
                self.device,
                self.precision,
                &circuit.inner,
                &initial_state,
                &applications,
                shots,
                seed,
            )
        })
        .map_err(to_py_err)
    }

    #[pyo3(signature = (circuit, initial_state_kind="zero", basis_index=0, state32=None, state64=None))]
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<(Bound<'py, PyAny>, f64)> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        let result = py
            .detach(|| {
                core_bridge::probabilities(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    &initial_state,
                )
            })
            .map_err(to_py_err)?;
        Ok(result_bridge::probabilities(py, result))
    }

    fn sample_counts<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        shots: usize,
        seed: u32,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, f64, usize)> {
        let result = py
            .detach(|| core_bridge::sample_counts(self.device, &circuit.inner, shots, seed))
            .map_err(to_py_err)?;
        Ok(result_bridge::dense_sample_counts(py, result))
    }

    /// Execute terminal sampling through the compact native-counts bridge.
    ///
    /// The backend producer creates the frozen compact payload and this host
    /// boundary decodes it before reconstructing the retained dense private
    /// `NumPy` shape.  This is deliberately separate from `sample_counts` so a
    /// later selector can retain the dense producer for ineligible requests.
    // PyO3 carries the statevector union as typed optional buffers at this boundary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        circuit,
        shots,
        seed,
        initial_state_kind="zero",
        basis_index=0,
        state32=None,
        state64=None,
    ))]
    fn sample_compact_counts<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        shots: usize,
        seed: u32,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, f64, usize)> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        let result = py
            .detach(|| {
                core_bridge::compact_sample_counts(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    shots,
                    seed,
                    &initial_state,
                )
                .and_then(|result| {
                    result_bridge::decode_compact_sample_counts(
                        result,
                        circuit.inner.n_qubits(),
                        self.precision,
                        shots,
                    )
                })
            })
            .map_err(to_py_err)?;
        Ok(result_bridge::compact_sample_counts(py, result))
    }

    /// Execute compact terminal sampling with exact C1 codec observability.
    ///
    /// This benchmark-private detail path deliberately leaves the production
    /// three-element `sample_compact_counts` tuple unchanged.
    #[allow(clippy::type_complexity)]
    fn _sample_compact_counts_details<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        shots: usize,
        seed: u32,
    ) -> PyResult<(Bound<'py, PyArray1<u32>>, f64, usize, usize, f64, f64)> {
        let initial_state = request_bridge::OwnedInitialState::Zero;
        let result = py
            .detach(|| {
                core_bridge::compact_sample_counts(
                    self.device,
                    Precision::F32,
                    &circuit.inner,
                    shots,
                    seed,
                    &initial_state,
                )
                .and_then(|result| {
                    result_bridge::decode_compact_sample_counts(
                        result,
                        circuit.inner.n_qubits(),
                        Precision::F32,
                        shots,
                    )
                })
            })
            .map_err(to_py_err)?;
        Ok(result_bridge::compact_sample_counts_details(py, result))
    }

    // PyO3 carries the statevector union as typed optional buffers at this boundary.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (circuit, shots, initial_state_kind="zero", basis_index=0, state32=None, state64=None))]
    fn ideal_counts<'py>(
        &self,
        py: Python<'py>,
        circuit: &NativeCircuit,
        shots: usize,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, f64, usize)> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        let result = py
            .detach(|| {
                core_bridge::ideal_counts(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    shots,
                    &initial_state,
                )
            })
            .map_err(to_py_err)?;
        Ok(result_bridge::ideal_counts(py, result))
    }

    fn single_term_z_expectation(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        z_qubits: Vec<usize>,
    ) -> PyResult<(f64, f64, usize)> {
        let result = py
            .detach(|| {
                core_bridge::single_term_z_expectation(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    &z_qubits,
                )
            })
            .map_err(to_py_err)?;
        Ok(result_bridge::scalar_reduction(result))
    }

    fn _single_term_z_expectation_with_strategy(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        z_qubits: Vec<usize>,
        strategy: &str,
    ) -> PyResult<(f64, f64, usize, usize, usize)> {
        match self.device {
            #[cfg(feature = "vulkan")]
            Device::Vulkan => Err(to_py_err(core_bridge::VULKAN_UNSUPPORTED_OPERATION)),
            Device::Cpu => Err(to_py_err(CoreError::UnsupportedCapability(
                "Metal reduction strategies require the metal device",
            ))),
            Device::Metal => {
                #[cfg(not(feature = "metal"))]
                {
                    let _ = (py, circuit, z_qubits, strategy);
                    Err(to_py_err(CoreError::DeviceUnavailable("metal")))
                }
                #[cfg(feature = "metal")]
                {
                    let strategy = request_bridge::parse_metal_reduction_strategy(strategy)
                        .map_err(to_py_err)?;
                    let result = py
                        .detach(|| {
                            core_bridge::single_term_z_expectation_with_strategy(
                                &circuit.inner,
                                &z_qubits,
                                strategy,
                            )
                        })
                        .map_err(to_py_err)?;
                    Ok(result_bridge::scalar_reduction_with_metrics(result))
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda => Err(to_py_err(CoreError::UnsupportedCapability(
                core_bridge::CUDA_UNSUPPORTED_OPERATION,
            ))),
        }
    }

    fn multi_term_z_expectations(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        z_qubit_terms: Vec<Vec<usize>>,
    ) -> PyResult<(Vec<f64>, f64, usize)> {
        let result = py
            .detach(|| {
                core_bridge::multi_term_z_expectations(
                    self.device,
                    self.precision,
                    &circuit.inner,
                    &z_qubit_terms,
                )
            })
            .map_err(to_py_err)?;
        let (values, transfer_seconds, transfer_bytes, _, _) = result_bridge::reduction(result);
        Ok((values, transfer_seconds, transfer_bytes))
    }

    fn _multi_term_z_expectations_with_strategy(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        z_qubit_terms: Vec<Vec<usize>>,
        strategy: &str,
    ) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        match self.device {
            #[cfg(feature = "vulkan")]
            Device::Vulkan => Err(to_py_err(core_bridge::VULKAN_UNSUPPORTED_OPERATION)),
            Device::Cpu => Err(to_py_err(CoreError::UnsupportedCapability(
                "Metal reduction strategies require the metal device",
            ))),
            Device::Metal => {
                #[cfg(not(feature = "metal"))]
                {
                    let _ = (py, circuit, z_qubit_terms, strategy);
                    Err(to_py_err(CoreError::DeviceUnavailable("metal")))
                }
                #[cfg(feature = "metal")]
                {
                    let strategy = request_bridge::parse_metal_reduction_strategy(strategy)
                        .map_err(to_py_err)?;
                    let result = py
                        .detach(|| {
                            core_bridge::multi_term_z_expectations_with_strategy(
                                &circuit.inner,
                                &z_qubit_terms,
                                strategy,
                            )
                        })
                        .map_err(to_py_err)?;
                    Ok(result_bridge::reduction(result))
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda => Err(to_py_err(CoreError::UnsupportedCapability(
                core_bridge::CUDA_UNSUPPORTED_OPERATION,
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        circuit,
        initial_state_kind,
        basis_index,
        state32=None,
        state64=None,
        gate_fusion=true,
    ))]
    fn run_no_readback(
        &self,
        py: Python<'_>,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        gate_fusion: bool,
    ) -> PyResult<()> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        py.detach(|| {
            core_bridge::run_no_readback(
                self.device,
                self.precision,
                &circuit.inner,
                &initial_state,
                gate_fusion,
            )
        })
        .map_err(to_py_err)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        circuit,
        initial_state_kind,
        basis_index,
        state32=None,
        state64=None,
        gate_fusion=true,
    ))]
    fn prepare_state(
        &self,
        circuit: &NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        gate_fusion: bool,
    ) -> PyResult<NativePreparedState> {
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        core_bridge::prepare_state(
            self.device,
            self.precision,
            &circuit.inner,
            &initial_state,
            gate_fusion,
        )
        .map(NativePreparedState::new)
        .map_err(to_py_err)
    }

    /// Prepare one vector against a private parameterized plan.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        circuit,
        values,
        initial_state_kind="zero",
        basis_index=0,
        state32=None,
        state64=None,
        gate_fusion=true,
    ))]
    fn prepare_parametric(
        &self,
        circuit: &NativeParametricCircuit,
        values: Vec<f64>,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<PyReadonlyArray1<'_, num_complex::Complex64>>,
        gate_fusion: bool,
    ) -> PyResult<NativePreparedState> {
        // Keep the same validation-before-state-preparation boundary as
        // `run_parametric`; a failed vector must not create a prepared state.
        let concrete = parametric_bridge::bind(circuit, &values).map_err(to_py_err)?;
        let initial_state = request_bridge::prepare_initial_state(
            concrete.inner.n_qubits(),
            self.precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        parametric_bridge::prepare(
            self.device,
            self.precision,
            &concrete,
            &initial_state,
            gate_fusion,
        )
        .map_err(to_py_err)
    }
}
