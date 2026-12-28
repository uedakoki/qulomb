use numpy::{IntoPyArray, PyArray1, ToPyArray};
use pyo3::prelude::*;
use qulomb_core::{
    error::CoreError, simulator::compact_counts::decode_dense_sample_counts, statevector::Precision,
};

use crate::statevector::NativeStateVector;

use super::core::{
    CompactSampleCountsCoreResult, DenseSampleCountsCoreResult, IdealCountsCoreResult,
    ProbabilityCoreResult, ProbabilityValues, ReductionCoreResult, ScalarReductionCoreResult,
    StateVectorCoreResult,
};

#[cfg(feature = "metal")]
use super::core::StrategyScalarReductionCoreResult;

/// Host-side result of decoding a compact native-counts payload.
pub(super) struct CompactSampleCountsResult {
    pub(super) counts: Vec<u32>,
    pub(super) host_device_transfer_seconds: f64,
    pub(super) host_device_transfer_bytes: usize,
    pub(super) payload_bytes: usize,
    pub(super) encode_seconds: f64,
    pub(super) decode_seconds: f64,
}

pub(super) fn statevector(result: StateVectorCoreResult) -> Result<NativeStateVector, CoreError> {
    NativeStateVector::try_new(
        result.device,
        result.state,
        result.host_device_transfer_seconds,
        result.kernel_dispatch_count,
    )
}

pub(super) fn probabilities<'py>(
    py: Python<'py>,
    result: ProbabilityCoreResult,
) -> (Bound<'py, PyAny>, f64) {
    let values = match result.probabilities {
        ProbabilityValues::F32(values) => values.into_pyarray(py).into_any(),
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        ProbabilityValues::F64(values) => values.into_pyarray(py).into_any(),
    };
    (values, result.host_device_transfer_seconds)
}

pub(super) fn dense_sample_counts<'py>(
    py: Python<'py>,
    result: DenseSampleCountsCoreResult,
) -> (Bound<'py, PyArray1<u32>>, f64, usize) {
    (
        result.counts.into_pyarray(py),
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
    )
}

pub(super) fn decode_compact_sample_counts(
    result: CompactSampleCountsCoreResult,
    n_qubits: usize,
    precision: Precision,
    shots: usize,
) -> Result<CompactSampleCountsResult, CoreError> {
    let payload_bytes = result.payload.len();
    let decode_started = std::time::Instant::now();
    let counts = decode_dense_sample_counts(&result.payload, n_qubits, precision, shots)?;
    Ok(CompactSampleCountsResult {
        counts,
        host_device_transfer_seconds: result.host_device_transfer_seconds,
        host_device_transfer_bytes: result.host_device_transfer_bytes,
        payload_bytes,
        encode_seconds: result.encode_seconds,
        decode_seconds: decode_started.elapsed().as_secs_f64(),
    })
}

pub(super) fn compact_sample_counts<'py>(
    py: Python<'py>,
    result: CompactSampleCountsResult,
) -> (Bound<'py, PyArray1<u32>>, f64, usize) {
    (
        result.counts.into_pyarray(py),
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
    )
}

pub(super) fn compact_sample_counts_details<'py>(
    py: Python<'py>,
    result: CompactSampleCountsResult,
) -> (Bound<'py, PyArray1<u32>>, f64, usize, usize, f64, f64) {
    (
        result.counts.into_pyarray(py),
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
        result.payload_bytes,
        result.encode_seconds,
        result.decode_seconds,
    )
}

pub(super) fn ideal_counts<'py>(
    py: Python<'py>,
    result: IdealCountsCoreResult,
) -> (Bound<'py, PyArray1<f32>>, f64, usize) {
    (
        result.weighted_counts.to_pyarray(py),
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
    )
}

pub(super) fn scalar_reduction(result: ScalarReductionCoreResult) -> (f64, f64, usize) {
    (
        result.value,
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
    )
}

#[cfg(feature = "metal")]
pub(super) fn scalar_reduction_with_metrics(
    result: StrategyScalarReductionCoreResult,
) -> (f64, f64, usize, usize, usize) {
    (
        result.value,
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
        result.reduction_dispatch_count,
        result.temporary_buffer_bytes,
    )
}

pub(super) fn reduction(result: ReductionCoreResult) -> (Vec<f64>, f64, usize, usize, usize) {
    (
        result.values,
        result.host_device_transfer_seconds,
        result.host_device_transfer_bytes,
        result.reduction_dispatch_count,
        result.temporary_buffer_bytes,
    )
}
