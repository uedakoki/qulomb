//! Metal runtime lifecycle boundary.
//!
//! This module normalizes allocation, dispatch, synchronization, and readback
//! failures while preserving the public no-fallback error categories.

use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::error::CoreError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MetalExecutionPhase {
    Allocation,
    Dispatch,
    Synchronization,
    Readback,
    Validation,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct MetalExecutionPhaseRecord {
    phase: MetalExecutionPhase,
}

impl MetalExecutionPhaseRecord {
    pub(super) const fn new() -> Self {
        Self {
            phase: MetalExecutionPhase::Allocation,
        }
    }

    pub(super) fn enter(&mut self, phase: MetalExecutionPhase) {
        self.phase = phase;
    }

    fn map_error(&self, error: CoreError) -> CoreError {
        match error {
            CoreError::BackendExecutionFailed(detail) => CoreError::BackendExecutionFailed(
                format!("metal {:?} phase failed: {detail}", self.phase),
            ),
            other => other,
        }
    }

    pub(super) fn map_result<T>(&self, result: Result<T, CoreError>) -> Result<T, CoreError> {
        result.map_err(|error| self.map_error(error))
    }
}

pub(super) fn map_lifecycle_work_result<T>(
    result: Result<T, CoreError>,
    lifecycle: Option<&MetalExecutionPhaseRecord>,
) -> Result<T, CoreError> {
    match result {
        Ok(value) => Ok(value),
        Err(error) => Err(match lifecycle {
            Some(record) => record.map_error(error),
            None => error,
        }),
    }
}

pub(super) fn enter_lifecycle_allocation(lifecycle: &mut Option<&mut MetalExecutionPhaseRecord>) {
    if let Some(record) = lifecycle.as_deref_mut() {
        record.enter(MetalExecutionPhase::Allocation);
    }
}

pub(super) fn launch_kernel<T, F>(message: &'static str, launch: F) -> Result<T, CoreError>
where
    F: FnOnce() -> T,
{
    catch_unwind(AssertUnwindSafe(launch)).map_err(|_| backend_panic_error(message))
}

pub(super) fn backend_panic_error(message: &'static str) -> CoreError {
    CoreError::BackendExecutionFailed(message.to_owned())
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::error::CoreErrorCode;

    #[test]
    fn execution_phase_failures_have_deterministic_backend_mapping() {
        let mut lifecycle = MetalExecutionPhaseRecord::new();
        for (phase, label) in [
            (MetalExecutionPhase::Allocation, "Allocation"),
            (MetalExecutionPhase::Dispatch, "Dispatch"),
            (MetalExecutionPhase::Synchronization, "Synchronization"),
            (MetalExecutionPhase::Readback, "Readback"),
            (MetalExecutionPhase::Validation, "Validation"),
        ] {
            lifecycle.enter(phase);
            let error = map_lifecycle_work_result::<()>(
                Err(CoreError::BackendExecutionFailed(
                    "synthetic phase failure".to_owned(),
                )),
                Some(&lifecycle),
            )
            .unwrap_err();
            assert_eq!(
                error,
                CoreError::BackendExecutionFailed(format!(
                    "metal {label} phase failed: synthetic phase failure"
                ))
            );
        }
    }

    #[test]
    fn allocation_failure_is_mapped_before_dispatch_boundary() {
        let mut record = MetalExecutionPhaseRecord::new();
        record.enter(MetalExecutionPhase::Dispatch);
        let mut lifecycle = Some(&mut record);
        enter_lifecycle_allocation(&mut lifecycle);

        let error = map_lifecycle_work_result::<()>(
            Err(CoreError::BackendExecutionFailed(
                "synthetic allocation failure".to_owned(),
            )),
            lifecycle.as_deref(),
        )
        .unwrap_err();
        assert_eq!(
            error,
            CoreError::BackendExecutionFailed(
                "metal Allocation phase failed: synthetic allocation failure".to_owned()
            )
        );
    }

    #[test]
    fn launch_panic_is_mapped_to_backend_execution_error() {
        let error = launch_kernel("metal injected launch failed", || {
            panic!("injected launch panic")
        })
        .unwrap_err();
        assert_eq!(
            error,
            CoreError::BackendExecutionFailed("metal injected launch failed".to_owned())
        );
    }

    #[test]
    fn panic_categories_follow_operation_boundaries() {
        assert_eq!(
            super::super::device::client_initialization_panic_error().code(),
            CoreErrorCode::DeviceUnavailable
        );
        for message in [
            "metal buffer creation failed",
            "metal empty buffer creation failed",
            "metal synchronization failed",
            "metal readback failed",
        ] {
            let error = backend_panic_error(message);
            assert_eq!(error.code(), CoreErrorCode::BackendExecutionFailed);
            assert_eq!(error, CoreError::BackendExecutionFailed(message.to_owned()));
        }
    }
}
