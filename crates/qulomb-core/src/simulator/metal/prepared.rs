//! Metal-specific prepared-state adapter.
//!
//! The common [`crate::simulator::PreparedState`] owns the public internal
//! lifecycle, accounting, and output contract.  This module owns only the
//! backend handles and the adapter that creates, synchronizes, and releases
//! them.  Reduction callbacks are implemented by `reduction.rs`, so preparing
//! a state does not make this module responsible for reduction algorithms.

use super::{
    device::sync_client,
    execution::{execute_plan_to_device, DeviceExecution},
};
use crate::simulator::{prepared_state_accounting, ExecutionPlan, PlanBackendKind};
use crate::{
    circuit::Circuit,
    error::CoreError,
    simulator::{PlanReadback, PreparedState, RunOptions},
};

use cubecl::prelude::*;

/// Backend-owned Metal state retained by [`PreparedState`].
#[doc(hidden)]
pub(crate) struct PreparedMetalState {
    pub(super) client: Client,
    #[allow(dead_code)]
    pub(super) re_handle: cubecl::server::Handle,
    #[allow(dead_code)]
    pub(super) im_handle: cubecl::server::Handle,
    pub(super) len: usize,
}

impl std::fmt::Debug for PreparedMetalState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedMetalState")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PreparedMetalState {
    /// Synchronize queued backend work without materializing a host result.
    pub(crate) fn synchronize(&self) -> Result<(), CoreError> {
        sync_client(&self.client, &[&self.re_handle, &self.im_handle])
    }

    /// Synchronize and release this backend state.
    pub(crate) fn close(self) -> Result<(), CoreError> {
        synchronize_then_release(self, Self::synchronize)
    }

    /// Best-effort release used by the common prepared-state `Drop` path.
    pub(crate) fn best_effort_close(self) {
        best_effort_release(self, Self::close);
    }
}

fn synchronize_then_release<T>(
    state: T,
    synchronize: impl FnOnce(&T) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    let result = synchronize(&state);
    drop(state);
    result
}

fn best_effort_release<T>(state: T, release: impl FnOnce(T) -> Result<(), CoreError>) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = release(state);
    }));
}

/// Prepare a Metal-owned state for repeated internal no-readback operations.
///
/// Preparation performs validation, initial-state injection, circuit snapshot,
/// device allocation, and one circuit dispatch. The returned handle retains
/// only device-resident state; later operations synchronize without readback.
#[doc(hidden)]
pub fn prepare_state(
    circuit: &Circuit,
    options: RunOptions<'_>,
    gate_fusion: bool,
) -> Result<PreparedState, CoreError> {
    let backend = if gate_fusion {
        PlanBackendKind::MetalFused
    } else {
        PlanBackendKind::MetalDirect
    };
    let plan =
        ExecutionPlan::new_with_readback(circuit, options, backend, &[], PlanReadback::NoReadback)?;
    let accounting = prepared_state_accounting(&plan)?;
    let execution = execute_plan_to_device(&plan)?;
    sync_client(
        &execution.client,
        &[&execution.re_handle, &execution.im_handle],
    )?;
    let DeviceExecution {
        state: _,
        client,
        re_handle,
        im_handle,
        len,
        kernel_dispatch_count: _,
    } = execution;
    let host = plan.into_host();
    Ok(PreparedState::new_metal(
        host,
        PreparedMetalState {
            client,
            re_handle,
            im_handle,
            len,
        },
        accounting,
    ))
}

#[cfg(test)]
mod tests {
    use std::{cell::Cell, rc::Rc};

    use super::*;

    struct DropProbe(Rc<Cell<bool>>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.set(true);
        }
    }

    #[test]
    fn synchronization_failure_releases_backend_owner_before_returning() {
        let dropped = Rc::new(Cell::new(false));
        let error = match synchronize_then_release(DropProbe(Rc::clone(&dropped)), |_| {
            Err(CoreError::BackendExecutionFailed(
                "injected Metal close synchronization failure".to_owned(),
            ))
        }) {
            Err(error) => error,
            Ok(()) => {
                panic!("injected Metal close synchronization failure unexpectedly succeeded")
            }
        };

        assert!(dropped.get());
        assert_eq!(
            error,
            CoreError::BackendExecutionFailed(
                "injected Metal close synchronization failure".to_owned()
            )
        );
    }

    #[test]
    fn best_effort_cleanup_contains_sync_panic() {
        let dropped = Rc::new(Cell::new(false));
        let state = DropProbe(Rc::clone(&dropped));

        best_effort_release(state, |_| panic!("injected sync panic"));
        assert!(dropped.get());
    }
}
