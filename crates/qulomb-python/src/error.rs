use pyo3::prelude::*;
use qulomb_core::error::{CoreError, CoreErrorCode};

fn category_for_core_code(code: CoreErrorCode) -> &'static str {
    match code {
        CoreErrorCode::InvalidInput => "invalid",
        CoreErrorCode::UnsupportedCapability => "unsupported",
        CoreErrorCode::ResourceLimitExceeded | CoreErrorCode::ResourceAllocationFailed => {
            "resource"
        }
        CoreErrorCode::DeviceUnavailable => "device",
        CoreErrorCode::BackendExecutionFailed => "runtime",
    }
}

fn public_error_message(err: &CoreError) -> String {
    match err {
        // Allocator and backend diagnostics may contain platform-specific or
        // untrusted text. Keep public messages deterministic and expose only
        // stable structured metadata.
        CoreError::ResourceAllocationFailed {
            requested_bytes, ..
        } => format!("resource allocation failed for {requested_bytes} bytes"),
        CoreError::BackendExecutionFailed(_) | CoreError::CompactNativeCounts(_) => {
            "backend execution failed".to_owned()
        }
        _ => err.to_string(),
    }
}

fn attach_py_error_metadata(
    py_err: &PyErr,
    error_code: &'static str,
    category: &'static str,
    message: &str,
    capability_code: Option<&'static str>,
    requested_bytes: Option<usize>,
    limit_bytes: Option<usize>,
) {
    // Exception attributes are best-effort metadata. A foreign exception
    // implementation may reject assignment; preserve the original exception.
    let _ = Python::attach(|py| {
        let value = py_err.value(py);
        value.setattr("error_code", error_code)?;
        value.setattr("category", category)?;
        value.setattr("message", message)?;
        if let Some(capability_code) = capability_code {
            value.setattr("capability_code", capability_code)?;
        }
        if let Some(requested_bytes) = requested_bytes {
            value.setattr("requested_bytes", requested_bytes)?;
        }
        if let Some(limit_bytes) = limit_bytes {
            value.setattr("limit_bytes", limit_bytes)?;
        }
        Ok::<(), PyErr>(())
    });
}

pub(crate) fn to_py_err(err: CoreError) -> PyErr {
    let code = err.code();
    let error_code = code.as_str();
    let category = category_for_core_code(code);
    let capability_code = match &err {
        CoreError::UnsupportedCapabilityWithCode { code, .. } => Some(code.as_str()),
        _ => None,
    };
    let (requested_bytes, limit_bytes) = match &err {
        CoreError::ResourceLimitExceeded {
            requested_bytes,
            limit_bytes,
        } => (Some(*requested_bytes), Some(*limit_bytes)),
        CoreError::ResourceAllocationFailed {
            requested_bytes, ..
        } => (Some(*requested_bytes), None),
        _ => (None, None),
    };
    let message = public_error_message(&err);
    let message_attr = message.clone();
    let py_err = match err {
        CoreError::DeviceUnavailable(_)
        | CoreError::BackendExecutionFailed(_)
        | CoreError::CompactNativeCounts(_)
        | CoreError::ResourceLimitExceeded { .. }
        | CoreError::ResourceAllocationFailed { .. } => {
            pyo3::exceptions::PyRuntimeError::new_err(message)
        }
        CoreError::UnsupportedCapability(_)
        | CoreError::UnsupportedCapabilityWithCode { .. }
        | CoreError::UnsupportedPrecision(_)
        | CoreError::UnsupportedDevice(_)
        | CoreError::InvalidInput(_)
        | CoreError::InvalidQubitCount
        | CoreError::QubitCountTooLarge(_)
        | CoreError::ResourceSizeOverflow { .. }
        | CoreError::QubitIndexTooLarge(_)
        | CoreError::QubitOutOfRange(_)
        | CoreError::BasisIndexOutOfRange { .. }
        | CoreError::InvalidCnot
        | CoreError::InvalidCz
        | CoreError::InvalidSwap
        | CoreError::InvalidToffoli
        | CoreError::InvalidGateParameter(_)
        | CoreError::InvalidUnitaryMatrix(_) => pyo3::exceptions::PyValueError::new_err(message),
    };
    attach_py_error_metadata(
        &py_err,
        error_code,
        category,
        &message_attr,
        capability_code,
        requested_bytes,
        limit_bytes,
    );
    py_err
}
