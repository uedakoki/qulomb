use pyo3::prelude::*;
use qulomb_core::simulator::{PreparedReductionResult, PreparedState};

use super::{error::to_py_err, request as request_bridge};

/// Opaque private handle for a backend-owned prepared state.
///
/// This class is intentionally not constructed by Python callers.  It is
/// returned only by the private simulator preparation bridge and is kept out
/// of the public ``qulomb`` facade.
#[pyclass]
pub(crate) struct NativePreparedState {
    state: PreparedState,
}

impl NativePreparedState {
    pub(super) fn new(state: PreparedState) -> Self {
        Self { state }
    }
}

fn reduction_payload(result: PreparedReductionResult) -> (Vec<f64>, f64, usize, usize, usize) {
    (
        result.values,
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
        result.reduction_dispatch_count,
        result.temporary_buffer_bytes,
    )
}

#[pymethods]
impl NativePreparedState {
    #[pyo3(signature = (simulator, circuit, initial_state_kind, basis_index, state32=None, state64=None))]
    fn prepare_overlap_bra(
        &self,
        simulator: &super::NativeSimulator,
        circuit: &crate::circuit::NativeCircuit,
        initial_state_kind: &str,
        basis_index: usize,
        state32: Option<numpy::PyReadonlyArray1<'_, num_complex::Complex32>>,
        state64: Option<numpy::PyReadonlyArray1<'_, num_complex::Complex64>>,
    ) -> PyResult<Self> {
        let precision = simulator.precision;
        let initial_state = request_bridge::prepare_initial_state(
            circuit.inner.n_qubits(),
            precision,
            initial_state_kind,
            basis_index,
            state32,
            state64,
        )
        .map_err(to_py_err)?;
        let options = qulomb_core::simulator::cpu::RunOptions {
            precision,
            initial_state: initial_state.as_borrowed(),
        };
        self.state
            .prepare_overlap_bra(&circuit.inner, options)
            .map(Self::new)
            .map_err(to_py_err)
    }

    fn inner_product(&mut self, bra: &Self) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        self.state
            .inner_product(&bra.state)
            .map(reduction_payload)
            .map_err(to_py_err)
    }

    fn single_term_z_expectation(
        &mut self,
        z_qubits: Vec<usize>,
    ) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        self.state
            .single_term_z_expectation(&z_qubits)
            .map(reduction_payload)
            .map_err(to_py_err)
    }

    fn multi_term_z_expectations(
        &mut self,
        z_qubit_terms: Vec<Vec<usize>>,
    ) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        self.state
            .multi_term_z_expectations(&z_qubit_terms)
            .map(reduction_payload)
            .map_err(to_py_err)
    }

    fn general_pauli_expectations(
        &mut self,
        terms: Vec<Vec<(String, usize)>>,
    ) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        let terms = request_bridge::parse_pauli_terms(terms).map_err(to_py_err)?;
        self.state
            .general_pauli_expectations(&terms)
            .map(reduction_payload)
            .map_err(to_py_err)
    }

    fn marginal_probabilities(
        &mut self,
        subset: Vec<isize>,
    ) -> PyResult<(Vec<f64>, f64, usize, usize, usize)> {
        self.state
            .marginal_probabilities(&subset)
            .map(reduction_payload)
            .map_err(to_py_err)
    }

    fn run_no_readback(&mut self) -> PyResult<()> {
        self.state.run_no_readback().map_err(to_py_err)
    }

    fn close(&mut self) -> PyResult<()> {
        self.state.dispose().map_err(to_py_err)
    }

    fn dispose(&mut self) -> PyResult<()> {
        self.close()
    }

    fn accounting(&self) -> PyResult<(usize, usize, usize, usize, usize, usize, f64)> {
        let accounting = self.state.accounting().map_err(to_py_err)?;
        Ok((
            accounting.required_bytes,
            accounting.persistent_bytes,
            accounting.temporary_bytes,
            accounting.estimated_peak_bytes,
            accounting.estimated_readback_bytes,
            accounting.actual_readback_bytes,
            accounting.host_device_transfer_seconds,
        ))
    }
}
