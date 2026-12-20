//! Prepared-state lifecycle and reduction/output ownership.
//!
//! This module is the sole owner of the live/closed boundary for
//! prepared state handles. Concrete CPU and Metal adapters provide execution,
//! while lifecycle accounting and output transfer updates remain here.

use std::sync::Arc;

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Pauli,
    statevector::{ResourceEstimate, StateVector},
};

use super::{
    cpu,
    plan::{ExecutionPlan, HostPlan},
};

/// Opaque backend-owned state prepared for repeated internal operations.
///
/// This boundary is intentionally hidden from the public Python/QURI API. A
/// prepared state owns the immutable circuit snapshot and backend state until
/// it is explicitly closed (or dropped).
#[doc(hidden)]
pub struct PreparedState {
    #[allow(dead_code)]
    pub(super) host: Option<Arc<HostPlan>>,
    pub(super) backend: Option<PreparedBackend>,
    pub(super) accounting: PreparedStateAccounting,
}

#[derive(Debug)]
pub(crate) enum PreparedBackend {
    #[allow(dead_code)]
    Cpu(StateVector),
    #[cfg(feature = "cuda")]
    Cuda(crate::simulator::runtime::PreparedCudaState),
    #[cfg(feature = "metal")]
    Metal(crate::simulator::metal::PreparedMetalState),
}

/// Resource and readback accounting for a prepared state.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PreparedStateAccounting {
    /// Largest individual allocation required during preparation.
    pub required_bytes: usize,
    /// Bytes retained by the prepared state and its immutable circuit snapshot.
    pub persistent_bytes: usize,
    /// Temporary bytes live at the preparation/operation peak.
    pub temporary_bytes: usize,
    /// Estimated peak bytes across preparation and operation lifetimes.
    pub estimated_peak_bytes: usize,
    /// Estimated host readback bytes for this no-readback boundary.
    pub estimated_readback_bytes: usize,
    /// Actual host readback bytes performed so far.
    pub actual_readback_bytes: usize,
    /// Host/device transfer time accumulated by this boundary.
    pub host_device_transfer_seconds: f64,
}

/// Result returned by an internal reduction over a prepared state.
#[doc(hidden)]
#[derive(Debug, PartialEq)]
pub struct PreparedReductionResult {
    /// Unweighted expectations in input order.
    pub values: Vec<f64>,
    /// Time spent copying the reduction payload from device to host.
    pub host_device_transfer_seconds: f64,
    /// Bytes copied from device to host for this operation.
    pub host_device_transfer_bytes: usize,
    /// Reduction-pass dispatches performed by this operation.
    pub reduction_dispatch_count: usize,
    /// Logical peak bytes of concurrently live reduction buffers.
    pub temporary_buffer_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct PreparedReductionAccountingUpdate {
    estimated_readback_bytes: usize,
    actual_readback_bytes: usize,
}

impl PreparedState {
    pub(super) fn new_cpu(
        host: Arc<HostPlan>,
        state: StateVector,
        accounting: PreparedStateAccounting,
    ) -> Self {
        Self {
            host: Some(host),
            backend: Some(PreparedBackend::Cpu(state)),
            accounting,
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn new_metal(
        host: Arc<HostPlan>,
        state: crate::simulator::metal::PreparedMetalState,
        accounting: PreparedStateAccounting,
    ) -> Self {
        Self {
            host: Some(host),
            backend: Some(PreparedBackend::Metal(state)),
            accounting,
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn new_cuda(
        host: Arc<HostPlan>,
        state: crate::simulator::runtime::PreparedCudaState,
        accounting: PreparedStateAccounting,
    ) -> Self {
        Self {
            host: Some(host),
            backend: Some(PreparedBackend::Cuda(state)),
            accounting,
        }
    }

    fn closed_error() -> CoreError {
        CoreError::InvalidInput("prepared state is already disposed")
    }

    fn ensure_live(&self) -> Result<(&Circuit, &PreparedBackend), CoreError> {
        match (
            self.host.as_deref().map(HostPlan::circuit),
            self.backend.as_ref(),
        ) {
            (Some(circuit), Some(backend)) => Ok((circuit, backend)),
            _ => Err(Self::closed_error()),
        }
    }

    fn preflight_reduction_accounting(
        &self,
        value_count: usize,
    ) -> Result<PreparedReductionAccountingUpdate, CoreError> {
        let payload_bytes = value_count.checked_mul(std::mem::size_of::<f32>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "prepared reduction payload length * scalar bytes",
            },
        )?;
        let estimated_readback_bytes = self
            .accounting
            .estimated_readback_bytes
            .checked_add(payload_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared reduction estimated readback bytes",
            })?;
        let actual_readback_bytes = self
            .accounting
            .actual_readback_bytes
            .checked_add(payload_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared reduction actual readback bytes",
            })?;
        Ok(PreparedReductionAccountingUpdate {
            estimated_readback_bytes,
            actual_readback_bytes,
        })
    }

    fn commit_reduction_accounting(
        &mut self,
        update: PreparedReductionAccountingUpdate,
        result: Result<PreparedReductionResult, CoreError>,
    ) -> Result<PreparedReductionResult, CoreError> {
        let result = result?;
        self.accounting.estimated_readback_bytes = update.estimated_readback_bytes;
        self.accounting.actual_readback_bytes = update.actual_readback_bytes;
        self.accounting.host_device_transfer_seconds += result.host_device_transfer_seconds;
        Ok(result)
    }

    /// Evaluate one Z-only term; an empty term returns the retained state norm squared.
    #[doc(hidden)]
    pub fn single_term_z_expectation(
        &mut self,
        z_qubits: &[usize],
    ) -> Result<PreparedReductionResult, CoreError> {
        let (circuit, backend) = self.ensure_live()?;
        cpu::validate_z_qubits(circuit.n_qubits(), z_qubits, true)?;
        let accounting = self.preflight_reduction_accounting(1)?;
        let result = match backend {
            PreparedBackend::Cpu(state) => cpu::prepared_single_term_z_expectation(state, z_qubits),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(state) => {
                state.single_term_z_expectation(circuit.n_qubits(), z_qubits)
            }
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => {
                state.single_term_z_expectation(circuit.n_qubits(), z_qubits)
            }
        };
        self.commit_reduction_accounting(accounting, result)
    }

    /// Evaluate Z-only terms in input order against the retained backend state.
    #[doc(hidden)]
    pub fn multi_term_z_expectations(
        &mut self,
        z_qubit_terms: &[Vec<usize>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let (circuit, backend) = self.ensure_live()?;
        cpu::validate_z_terms(circuit.n_qubits(), z_qubit_terms, true)?;
        let accounting = self.preflight_reduction_accounting(z_qubit_terms.len())?;
        let result = match backend {
            PreparedBackend::Cpu(state) => {
                cpu::prepared_multi_term_z_expectations(state, z_qubit_terms)
            }
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(state) => {
                state.multi_term_z_expectations(circuit.n_qubits(), z_qubit_terms)
            }
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => {
                state.multi_term_z_expectations(circuit.n_qubits(), z_qubit_terms)
            }
        };
        self.commit_reduction_accounting(accounting, result)
    }

    /// Evaluate General Pauli terms in input order against the retained backend state.
    /// Empty terms evaluate the raw identity expectation (norm squared).
    #[doc(hidden)]
    pub fn general_pauli_expectations(
        &mut self,
        terms: &[Vec<(Pauli, usize)>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let (circuit, backend) = self.ensure_live()?;
        cpu::validate_general_pauli_terms(circuit.n_qubits(), terms, true)?;
        let accounting = self.preflight_reduction_accounting(terms.len())?;
        let result = match backend {
            PreparedBackend::Cpu(state) => cpu::prepared_general_pauli_expectations(state, terms),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(state) => {
                state.general_pauli_expectations(circuit.n_qubits(), terms)
            }
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => {
                state.general_pauli_expectations(circuit.n_qubits(), terms)
            }
        };
        self.commit_reduction_accounting(accounting, result)
    }

    /// Evaluate the selected-qubit marginal probability vector against the
    /// retained backend state.
    #[doc(hidden)]
    pub fn marginal_probabilities(
        &mut self,
        subset: &[isize],
    ) -> Result<PreparedReductionResult, CoreError> {
        let (circuit, backend) = self.ensure_live()?;
        let subset = cpu::validate_marginal_subset(circuit.n_qubits(), subset)?;
        let output_count = cpu::marginal_output_len(subset.len())?;
        output_count.checked_mul(std::mem::size_of::<f32>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "marginal output length * scalar bytes",
            },
        )?;
        let accounting = self.preflight_reduction_accounting(output_count)?;
        let result = match backend {
            PreparedBackend::Cpu(state) => cpu::prepared_marginal_probabilities(state, &subset),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(_) => Err(CoreError::UnsupportedCapability(
                "prepared CUDA marginal probabilities are not supported",
            )),
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => state.marginal_probabilities(output_count, &subset),
        };
        self.commit_reduction_accounting(accounting, result)
    }

    /// Execute a supported operation without materializing a host result.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidInput`] if this state has already been
    /// closed. On Metal, returns [`CoreError::BackendExecutionFailed`] if
    /// backend synchronization fails.
    pub fn run_no_readback(&self) -> Result<(), CoreError> {
        let (_, backend) = self.ensure_live()?;
        match backend {
            PreparedBackend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(state) => state.synchronize(),
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => state.synchronize(),
        }
    }

    fn dispose_with(
        &mut self,
        release: impl FnOnce(PreparedBackend) -> Result<(), CoreError>,
    ) -> Result<(), CoreError> {
        let backend = self.backend.take();
        drop(self.host.take());
        match backend {
            Some(backend) => release(backend),
            None => Ok(()),
        }
    }

    /// Explicitly release backend resources and dispose this handle.
    ///
    /// Disposal is idempotent. Once the backend is detached, a synchronization
    /// failure still leaves this handle disposed and a later call is a no-op.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::BackendExecutionFailed`] if backend synchronization
    /// fails while disposing the state.
    #[doc(hidden)]
    pub fn dispose(&mut self) -> Result<(), CoreError> {
        self.dispose_with(|backend| match backend {
            PreparedBackend::Cpu(_) => Ok(()),
            #[cfg(feature = "cuda")]
            PreparedBackend::Cuda(state) => state.close(),
            #[cfg(feature = "metal")]
            PreparedBackend::Metal(state) => state.close(),
        })
    }

    /// Return immutable accounting for this handle. No host readback occurs.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidInput`] if this state has already been
    /// disposed.
    pub fn accounting(&self) -> Result<PreparedStateAccounting, CoreError> {
        self.ensure_live()?;
        Ok(self.accounting)
    }
}

impl Drop for PreparedState {
    fn drop(&mut self) {
        if let Some(backend) = self.backend.take() {
            match backend {
                PreparedBackend::Cpu(_) => {}
                #[cfg(feature = "cuda")]
                PreparedBackend::Cuda(state) => state.best_effort_close(),
                #[cfg(feature = "metal")]
                PreparedBackend::Metal(state) => state.best_effort_close(),
            }
        }
        drop(self.host.take());
    }
}

pub(crate) fn prepared_state_accounting(
    plan: &ExecutionPlan<'_>,
) -> Result<PreparedStateAccounting, CoreError> {
    let state =
        ResourceEstimate::for_statevector(plan.circuit().n_qubits(), plan.options().precision)?;
    let snapshot_bytes = plan.circuit().snapshot_storage_bytes()?;
    let persistent_bytes = state.persistent_bytes().checked_add(snapshot_bytes).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "prepared state persistent bytes",
        },
    )?;
    let temporary_bytes = plan.resource_estimate().temporary_bytes();
    let estimated_peak_bytes = persistent_bytes
        .checked_add(temporary_bytes)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "prepared state persistent bytes + temporary bytes",
        })?
        .max(plan.resource_estimate().estimated_peak_bytes());
    Ok(PreparedStateAccounting {
        required_bytes: state.single_allocation_bytes().max(snapshot_bytes),
        persistent_bytes,
        temporary_bytes,
        estimated_peak_bytes,
        estimated_readback_bytes: 0,
        actual_readback_bytes: 0,
        host_device_transfer_seconds: 0.0,
    })
}

#[cfg(test)]
mod lifecycle_tests {
    use std::sync::Arc;

    use super::*;
    use crate::{
        circuit::CircuitBuilder,
        simulator::{ExecutionPlan, InitialState, PlanBackendKind},
        statevector::Precision,
    };

    #[test]
    fn readback_overflow_leaves_room_for_one_result() -> Result<(), CoreError> {
        let circuit = CircuitBuilder::new(1)?.build()?;
        let mut prepared = cpu::prepare_state(
            &circuit,
            super::super::RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            true,
        )?;
        prepared.accounting.actual_readback_bytes = usize::MAX - 4;
        let before = prepared.accounting()?;
        assert_eq!(
            prepared.multi_term_z_expectations(&[vec![0], vec![]]),
            Err(CoreError::ResourceSizeOverflow {
                operation: "prepared reduction actual readback bytes",
            })
        );
        assert_eq!(prepared.accounting()?, before);
        assert_eq!(prepared.single_term_z_expectation(&[0])?.values, [1.0]);
        assert_eq!(
            prepared.accounting()?,
            PreparedStateAccounting {
                estimated_readback_bytes: 4,
                actual_readback_bytes: usize::MAX,
                ..before
            }
        );
        Ok(())
    }

    #[test]
    fn dispose_releases_snapshot_after_cache_replacement() -> Result<(), CoreError> {
        let circuit = CircuitBuilder::new(1)?.build()?;
        let mut prepared = cpu::prepare_state(
            &circuit,
            super::super::RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            true,
        )?;
        let Some(host) = prepared.host.as_ref() else {
            return Err(CoreError::InvalidInput(
                "prepared state is already disposed",
            ));
        };
        let snapshot = Arc::downgrade(host);

        ExecutionPlan::new(
            &circuit,
            super::super::RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::CpuDirect,
            &[],
        )?;
        assert!(snapshot.upgrade().is_some());

        prepared.dispose()?;
        assert!(prepared.host.is_none());
        assert!(snapshot.upgrade().is_none());
        Ok(())
    }

    #[test]
    fn prepared_state_reuses_cached_host_snapshot_identity() -> Result<(), CoreError> {
        let circuit = CircuitBuilder::new(1)?.build()?;
        let options = super::super::RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        };
        let prepared = cpu::prepare_state(&circuit, options, true)?;
        let prepared_host = Arc::clone(prepared.host.as_ref().ok_or(CoreError::InvalidInput(
            "prepared state is already disposed",
        ))?);
        let (prepared_circuit, _) = prepared.ensure_live()?;

        let cached_plan =
            ExecutionPlan::new(&circuit, options, PlanBackendKind::CpuSequential, &[])?;
        assert!(Arc::ptr_eq(&prepared_host, &cached_plan.host));
        assert!(std::ptr::eq(prepared_circuit, cached_plan.circuit()));
        Ok(())
    }

    #[test]
    fn dispose_failure_leaves_handle_closed_and_releases_snapshot() -> Result<(), CoreError> {
        let circuit = CircuitBuilder::new(1)?.build()?;
        let mut prepared = cpu::prepare_state(
            &circuit,
            super::super::RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            true,
        )?;
        let Some(host) = prepared.host.as_ref() else {
            return Err(CoreError::InvalidInput(
                "prepared state is already disposed",
            ));
        };
        let snapshot = Arc::downgrade(host);
        let accounting_before = prepared.accounting;
        drop(circuit);

        let error = match prepared.dispose_with(|backend| {
            assert!(snapshot.upgrade().is_none());
            drop(backend);
            Err(CoreError::BackendExecutionFailed(
                "injected close synchronization failure".to_owned(),
            ))
        }) {
            Err(error) => error,
            Ok(()) => {
                panic!("injected close synchronization failure unexpectedly succeeded")
            }
        };

        assert_eq!(
            error,
            CoreError::BackendExecutionFailed("injected close synchronization failure".to_owned())
        );
        assert!(prepared.backend.is_none());
        assert!(prepared.host.is_none());
        assert!(snapshot.upgrade().is_none());
        assert_eq!(prepared.accounting, accounting_before);
        assert_eq!(
            prepared.single_term_z_expectation(&[0]),
            Err(CoreError::InvalidInput(
                "prepared state is already disposed"
            ))
        );
        assert_eq!(
            prepared.accounting(),
            Err(CoreError::InvalidInput(
                "prepared state is already disposed"
            ))
        );
        prepared.dispose()?;
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(prepared))).is_ok());
        Ok(())
    }
}
