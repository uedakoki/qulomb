//! Immutable execution planning and snapshot construction.
//!
//! This module is the canonical owner of run input validation, planning, and
//! the immutable execution snapshot consumed by backend adapters.

use std::sync::Arc;

#[cfg(feature = "cuda")]
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(test)]
use std::cell::Cell;

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, MatrixPrecision},
    statevector::{state_len, try_reserve_vec, Precision, ResourceEstimate, StateVector},
};

use super::{
    dispatch::{PlanBackend, PlanBackendKind},
    fusion::{
        lower_operations, lowered_storage_summary, plan_operations, planned_storage_summary,
        planning_metrics, CpuDiagonalCapability, LoweredOperation, LoweringCapability,
        MetalF32DiagonalCapability, PlanningMetrics, StorageAllocationSummary,
    },
    reduction::CompensatedSum,
    resource::{
        device_lifetime_groups, readback_host_lifetime, validate_extra_device_allocations,
        DeviceAllocationMember, HostAllocationMember, MetalShotLayout, PlanReadback,
    },
};

#[cfg(feature = "cuda")]
use super::fusion::NoDiagonalCapability;

#[cfg(test)]
thread_local! {
    static INJECT_HOST_PLAN_BUILD_FAILURE: Cell<bool> = const { Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn inject_host_plan_build_failure() {
    INJECT_HOST_PLAN_BUILD_FAILURE.with(|failure| failure.set(true));
}

#[cfg(test)]
fn take_injected_host_plan_build_failure() -> bool {
    INJECT_HOST_PLAN_BUILD_FAILURE.with(|failure| failure.replace(false))
}

/// Run-scoped initial state for simulator execution.
#[derive(Debug, Clone, Copy)]
pub enum InitialState<'a> {
    /// The default `|0...0>` state.
    Zero,
    /// A little-endian computational basis index.
    Basis(usize),
    /// Single precision statevector parts. Values are copied before execution.
    F32StateVector {
        /// Real amplitudes.
        re: &'a [f32],
        /// Imaginary amplitudes.
        im: &'a [f32],
    },
    /// Double precision statevector parts. Values are copied before execution.
    F64StateVector {
        /// Real amplitudes.
        re: &'a [f64],
        /// Imaginary amplitudes.
        im: &'a [f64],
    },
}

/// Simulator execution options.
#[derive(Debug, Clone, Copy)]
pub struct RunOptions<'a> {
    /// Execution precision.
    pub precision: Precision,
    /// Run-scoped initial state.
    pub initial_state: InitialState<'a>,
}

/// Initial-state input whose shape, precision, finiteness, and norm have been
/// verified by [`ExecutionPlan::new`].  Keeping this descriptor in the plan
/// prevents execution backends from repeating a full amplitude scan.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ValidatedInitialState<'a> {
    Zero,
    Basis(usize),
    F32StateVector { re: &'a [f32], im: &'a [f32] },
    F64StateVector { re: &'a [f64], im: &'a [f64] },
}

impl<'a> ValidatedInitialState<'a> {
    pub(super) fn validate(
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        len: usize,
    ) -> Result<Self, CoreError> {
        let state = match options.initial_state {
            InitialState::Zero => Self::Zero,
            InitialState::Basis(index) => {
                if index >= len {
                    return Err(CoreError::BasisIndexOutOfRange {
                        index,
                        state_len: len,
                    });
                }
                Self::Basis(index)
            }
            InitialState::F32StateVector { re, im } => {
                validate_statevector_f32(re, im, len)?;
                if options.precision != Precision::F32 {
                    return Err(CoreError::UnsupportedCapability(
                        "initial_state dtype must match precision",
                    ));
                }
                Self::F32StateVector { re, im }
            }
            InitialState::F64StateVector { re, im } => {
                validate_statevector_f64(re, im, len)?;
                if options.precision != Precision::F64 {
                    return Err(CoreError::UnsupportedCapability(
                        "initial_state dtype must match precision",
                    ));
                }
                Self::F64StateVector { re, im }
            }
        };
        backend.validate_precision(options.precision)?;
        Ok(state)
    }

    pub(crate) fn materialize(
        self,
        len: usize,
        precision: Precision,
    ) -> Result<StateVector, CoreError> {
        match self {
            Self::Zero => StateVector::try_zero_with_validated_len(len, precision),
            Self::Basis(index) => StateVector::try_basis_with_validated_len(len, index, precision),
            Self::F32StateVector { re, im } => StateVector::try_from_validated_f32_parts(re, im),
            Self::F64StateVector { re, im } => StateVector::try_from_validated_f64_parts(re, im),
        }
    }
}

fn validate_statevector_f32(re: &[f32], im: &[f32], len: usize) -> Result<(), CoreError> {
    if re.len() != im.len() {
        return Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)",
        ));
    }
    validate_interleaved_f32(re.iter().copied().zip(im.iter().copied()), len)
}

fn validate_interleaved_f32<I>(values: I, len: usize) -> Result<(), CoreError>
where
    I: ExactSizeIterator<Item = (f32, f32)>,
{
    if values.len() != len {
        return Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)",
        ));
    }
    let mut norm = CompensatedSum::default();
    for (re, im) in values {
        if !re.is_finite() || !im.is_finite() {
            return Err(CoreError::InvalidInput(
                "initial_state values must be finite",
            ));
        }
        norm.add(f64::from(re) * f64::from(re) + f64::from(im) * f64::from(im));
    }
    if (norm.finish() - 1.0).abs() > 1e-5 {
        return Err(CoreError::InvalidInput("initial_state must be normalized"));
    }
    Ok(())
}

fn validate_statevector_f64(re: &[f64], im: &[f64], len: usize) -> Result<(), CoreError> {
    if re.len() != im.len() {
        return Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)",
        ));
    }
    validate_interleaved_f64(re.iter().copied().zip(im.iter().copied()), len)
}

fn validate_interleaved_f64<I>(values: I, len: usize) -> Result<(), CoreError>
where
    I: ExactSizeIterator<Item = (f64, f64)>,
{
    if values.len() != len {
        return Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)",
        ));
    }
    let mut norm = CompensatedSum::default();
    let mut exceeds_norm_bound = false;
    for (re, im) in values {
        if !re.is_finite() || !im.is_finite() {
            return Err(CoreError::InvalidInput(
                "initial_state values must be finite",
            ));
        }
        if !exceeds_norm_bound {
            // A component above 2 alone excludes normalization. Do not square it,
            // but keep checking values so a later non-finite component wins.
            if let Some(contribution) = bounded_norm_contribution_f64(re, im) {
                norm.add(contribution);
            } else {
                exceeds_norm_bound = true;
            }
        }
    }
    if exceeds_norm_bound || (norm.finish() - 1.0).abs() > 1e-12 {
        return Err(CoreError::InvalidInput("initial_state must be normalized"));
    }
    Ok(())
}

// The caller checks that both components are finite first.
fn bounded_norm_contribution_f64(re: f64, im: f64) -> Option<f64> {
    if re.abs() <= 2.0 && im.abs() <= 2.0 {
        Some(re * re + im * im)
    } else {
        None
    }
}

#[cfg(kani)]
#[kani::proof]
fn f64_bounded_norm_contribution_is_nonnegative_and_finite() {
    let re: f64 = kani::any();
    let im: f64 = kani::any();
    kani::assume(re.is_finite() && im.is_finite());
    let absolute_bits = |value: f64| value.to_bits() & (u64::MAX >> 1);
    let bound = 0x4000_0000_0000_0000; // binary64 encoding of 2
    let within_bound = absolute_bits(re).max(absolute_bits(im)) <= bound;
    let contribution = bounded_norm_contribution_f64(re, im);
    assert_eq!(contribution.is_some(), within_bound);
    if let Some(contribution) = contribution {
        assert!((0.0..=8.0).contains(&contribution));
    }
    kani::cover!(absolute_bits(re) == bound && absolute_bits(im) == bound);
    kani::cover!(!within_bound);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(36)] // For comparing validation messages.
fn f64_initial_state_rejects_overflowing_squares_in_input_order() {
    let bits: u64 = kani::any();
    let exponent = (bits >> 52) & 0x7ff;
    // All finite binary64 amplitudes with magnitude at least 2^512.
    kani::assume((1535..2047).contains(&exponent));
    let large = f64::from_bits(bits);
    let trailing = if kani::any() { 0.0 } else { f64::NAN };
    let outside_shape: bool = kani::any();
    let expected = if outside_shape {
        "initial_state shape must be (2**n,)"
    } else if trailing.is_nan() {
        "initial_state values must be finite"
    } else {
        "initial_state must be normalized"
    };
    let values = [(large, 0.0), (trailing, 0.0)];
    let len = if outside_shape { 1 } else { 2 };
    kani::cover!(exponent == 1535 && !outside_shape && trailing == 0.0);
    kani::cover!(!outside_shape && trailing.is_nan());
    kani::cover!(outside_shape && trailing.is_nan());
    assert_eq!(
        validate_interleaved_f64(values.into_iter(), len),
        Err(CoreError::InvalidInput(expected)),
    );
}

/// Validate an interleaved single-precision statevector before ownership
/// transfer into the structure-of-arrays execution representation.
///
/// The iterator must expose each amplitude as `(real, imaginary)`.  The
/// statevector cardinality is derived from `n_qubits` by the core, so callers
/// do not need to duplicate width or allocation-size arithmetic.
///
/// # Errors
///
/// Returns [`CoreError`] when the width is not representable, the iterator
/// cardinality is wrong, an amplitude is non-finite, or the statevector is
/// not normalized.
#[doc(hidden)]
pub fn validate_interleaved_statevector_f32<I>(values: I, n_qubits: usize) -> Result<(), CoreError>
where
    I: ExactSizeIterator<Item = (f32, f32)>,
{
    let len = state_len(n_qubits)?;
    validate_interleaved_f32(values, len)
}

/// Validate an interleaved double-precision statevector before ownership
/// transfer into the structure-of-arrays execution representation.
///
/// The iterator must expose each amplitude as `(real, imaginary)`.  The
/// statevector cardinality is derived from `n_qubits` by the core, so callers
/// do not need to duplicate width or allocation-size arithmetic.
///
/// # Errors
///
/// Returns [`CoreError`] when the width is not representable, the iterator
/// cardinality is wrong, an amplitude is non-finite, or the statevector is
/// not normalized.
#[doc(hidden)]
pub fn validate_interleaved_statevector_f64<I>(values: I, n_qubits: usize) -> Result<(), CoreError>
where
    I: ExactSizeIterator<Item = (f64, f64)>,
{
    let len = state_len(n_qubits)?;
    validate_interleaved_f64(values, len)
}

/// Output shape that can affect the host-plan contract without carrying any
/// per-call payload sizes into the cache key.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum HostPlanOutputMode {
    NoReadback,
    StateVector,
    Buffer,
}

/// Static host-planning identity.  Initial-state contents, shots, operators,
/// and per-call allocation sizes deliberately do not participate in this key.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) struct HostPlanKey {
    pub(crate) backend: PlanBackendKind,
    pub(crate) precision: Precision,
    pub(crate) fusion: bool,
    pub(crate) lowering: Option<LoweringCapability>,
    pub(crate) static_capability: StaticCapability,
    pub(crate) output_mode: HostPlanOutputMode,
    pub(crate) pre_dispatch_outputs: bool,
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(crate) enum StaticCapability {
    None,
    CpuDiagonal,
    MetalF32Diagonal,
}

pub(crate) fn host_plan_key(
    backend: PlanBackendKind,
    precision: Precision,
    readback: PlanReadback,
    pre_dispatch_outputs: bool,
) -> HostPlanKey {
    host_plan_key_with_fusion(backend, precision, readback, pre_dispatch_outputs, None)
}

fn host_plan_key_with_fusion(
    backend: PlanBackendKind,
    precision: Precision,
    readback: PlanReadback,
    pre_dispatch_outputs: bool,
    fusion_override: Option<bool>,
) -> HostPlanKey {
    let (default_fusion, lowering, static_capability) = match backend {
        PlanBackendKind::CpuSequential => (
            true,
            Some(LoweringCapability::SequentialSingleQubit),
            StaticCapability::CpuDiagonal,
        ),
        PlanBackendKind::CpuSequentialF64 => (
            true,
            Some(LoweringCapability::SequentialSingleQubitF64),
            StaticCapability::CpuDiagonal,
        ),
        #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
        PlanBackendKind::Gpu(_) => (
            false,
            fusion_override
                .filter(|enabled| *enabled)
                .map(|_| match precision {
                    Precision::F32 => LoweringCapability::SequentialSingleQubit,
                    Precision::F64 => LoweringCapability::SequentialSingleQubitF64,
                }),
            StaticCapability::CpuDiagonal,
        ),
        PlanBackendKind::CpuDirect => (false, None, StaticCapability::None),
        #[cfg(all(feature = "vulkan", target_os = "linux"))]
        PlanBackendKind::VulkanDirect => (false, None, StaticCapability::None),
        #[cfg(feature = "cuda")]
        PlanBackendKind::CudaDirect => (false, None, StaticCapability::None),
        PlanBackendKind::MetalFused => (
            true,
            Some(LoweringCapability::FusedSingleQubitRun),
            StaticCapability::MetalF32Diagonal,
        ),
        PlanBackendKind::MetalDirect | PlanBackendKind::MetalShots => {
            (false, None, StaticCapability::None)
        }
    };
    let output_mode = match readback {
        PlanReadback::NoReadback => HostPlanOutputMode::NoReadback,
        PlanReadback::StateVector => HostPlanOutputMode::StateVector,
        PlanReadback::Buffer { .. } => HostPlanOutputMode::Buffer,
    };
    let fusion = fusion_override.unwrap_or(default_fusion);
    #[cfg(feature = "cuda")]
    let lowering = if fusion && backend == PlanBackendKind::CudaDirect {
        Some(LoweringCapability::FusedSingleQubitRun)
    } else {
        lowering
    };
    HostPlanKey {
        backend,
        precision,
        fusion,
        lowering,
        static_capability,
        output_mode,
        pre_dispatch_outputs,
    }
}

/// Immutable static host planning result shared by run-scoped plans.
///
/// The owned circuit is a fresh snapshot, so this value never points back to
/// the caller circuit that stores it in its one-entry cache.
#[derive(Debug)]
pub(crate) struct HostPlan {
    key: HostPlanKey,
    circuit: Circuit,
    backend: PlanBackend,
    planning_metrics: Option<PlanningMetrics>,
    snapshot_bytes: usize,
    planned_storage: StorageAllocationSummary,
    lowered_storage: StorageAllocationSummary,
    diagonal_gate_count: usize,
    diagonal_descriptor_bytes: usize,
    diagonal_phase_bytes: usize,
    fused_scratch_bytes: usize,
    unitary_conversion_bytes: usize,
    unitary_staging_bytes: usize,
    unitary_matrix_bytes: usize,
    unitary_target_bytes: usize,
    cpu_gate_scratch: StorageAllocationSummary,
    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    gate_device_bytes: usize,
    #[cfg(feature = "cuda")]
    cuda_fused_operations: Option<Vec<LoweredOperation>>,
}

fn largest_unitary(circuit: &Circuit, generic_arity: usize) -> Option<(usize, bool)> {
    circuit
        .gates()
        .iter()
        .filter_map(|gate| match gate {
            Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= generic_arity => Some((
                unitary.targets().len(),
                unitary.precision() == MatrixPrecision::F64,
            )),
            _ => None,
        })
        .max()
}

pub(super) fn cpu_gate_scratch(
    circuit: &Circuit,
    backend: &PlanBackend,
    precision: Precision,
) -> Result<StorageAllocationSummary, CoreError> {
    Ok(gate_scratch(circuit, backend, precision)?.0)
}

// The execution peak includes host staging. Only the second value counts
// against the GPU's memory budget.
pub(super) fn gate_scratch(
    circuit: &Circuit,
    backend: &PlanBackend,
    precision: Precision,
) -> Result<(StorageAllocationSummary, usize), CoreError> {
    const OVERFLOW: CoreError = CoreError::ResourceSizeOverflow {
        operation: "gate buffers",
    };
    let operations = match backend {
        PlanBackend::CpuSequential(operations) => operations.as_slice(),
        #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
        PlanBackend::Gpu(ops) => ops.as_deref().unwrap_or_default(),
        PlanBackend::CpuDirect => &[],
        _ => return Ok((StorageAllocationSummary::default(), 0)),
    };
    if circuit.gates().is_empty() {
        return Ok((StorageAllocationSummary::default(), 0));
    }
    let scalar = precision.scalar_bytes();
    let max_run = operations
        .iter()
        .filter_map(|op| match op {
            LoweredOperation::DiagonalRun(run) => Some(run.gates().len()),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    // Each diagonal run owns the descriptors and both phase planes on the
    // host and in the runtime. Only one run is encoded at a time.
    let selectors = max_run.checked_mul(7 * size_of::<u32>()).ok_or(OVERFLOW)?;
    let phase = max_run.checked_mul(4 * scalar).ok_or(OVERFLOW)?;
    let diagonal = selectors
        .checked_add(phase)
        .and_then(|n| n.checked_add(phase))
        .and_then(|n| n.checked_mul(2))
        .ok_or(OVERFLOW)?;
    let mut largest = selectors.max(phase);
    let mut unitary = 0;
    let mut device_bytes = diagonal / 2;
    // Widths one and two are passed as scalars. Wider matrices use two
    // uploaded planes, one reusable conversion plane, and two pairs of masks.
    if let Some((arity, _)) = largest_unitary(circuit, 3) {
        let pair =
            ResourceEstimate::for_statevector(circuit.n_qubits(), precision)?.persistent_bytes();
        let dim = state_len(arity)?;
        let matrix = dim
            .checked_mul(dim)
            .and_then(|n| n.checked_mul(scalar))
            .ok_or(OVERFLOW)?;
        let mask = arity.checked_mul(size_of::<u32>()).ok_or(OVERFLOW)?;
        unitary = matrix
            .checked_mul(3)
            .and_then(|n| n.checked_add(mask.checked_mul(4)?))
            .and_then(|n| n.checked_add(pair))
            .ok_or(OVERFLOW)?;
        // The conversion plane and one copy of each mask stay on the host.
        device_bytes = device_bytes.max(unitary - matrix - 2 * mask);
        largest = largest.max(matrix).max(mask);
    }
    Ok((
        StorageAllocationSummary {
            total_bytes: diagonal.max(unitary),
            largest_bytes: largest,
        },
        device_bytes,
    ))
}

// Only the requested capacities are known before building the snapshot.
// A successful reservation can still increase the actual lifetime sum.
fn validate_metal_shot_peak(circuit: &Circuit) -> Result<(), CoreError> {
    let len = state_len(circuit.n_qubits())? as u128;
    let pair = len * 2 * size_of::<f32>() as u128;
    let mut peak = circuit.snapshot_required_bytes()? as u128 + 2 * pair;
    let mut device = 4;
    let mut host = 2;
    if let Some((arity, convert)) = largest_unitary(circuit, 1) {
        let plane = super::resource::unitary_plane_bytes(arity)? as u128;
        device += 6;
        host += 2 * u128::from(convert);
        peak += pair
            + (2 + 2 * u128::from(convert)) * plane
            + arity as u128
                * (4 * size_of::<u32>() + size_of::<crate::statevector::LogicalIndexLanes>())
                    as u128;
    }
    peak += device * size_of::<DeviceAllocationMember>() as u128
        + host * size_of::<HostAllocationMember>() as u128;
    usize::try_from(peak)
        .map(|_| ())
        .map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "Metal shot minimum execution peak",
        })
}

impl HostPlan {
    pub(crate) fn build(source: &Circuit, key: HostPlanKey) -> Result<Self, CoreError> {
        #[cfg(test)]
        if take_injected_host_plan_build_failure() {
            return Err(CoreError::ResourceAllocationFailed {
                requested_bytes: 0,
                message: "injected host plan build failure".to_owned(),
            });
        }
        let circuit = source.try_snapshot()?;
        let mut observed_planning_metrics = None;
        #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
        let (backend, mut planned_storage) = match key.backend {
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            PlanBackendKind::Gpu(_) => {
                if let Some(capability) = key.lowering {
                    let planned = plan_operations(&circuit, &CpuDiagonalCapability)?;
                    observed_planning_metrics = Some(planning_metrics(&planned));
                    let storage = planned_storage_summary(&planned)?;
                    (
                        PlanBackend::Gpu(Some(lower_operations(&planned, capability)?)),
                        storage,
                    )
                } else {
                    (PlanBackend::Gpu(None), StorageAllocationSummary::default())
                }
            }
            PlanBackendKind::CpuDirect => {
                (PlanBackend::CpuDirect, StorageAllocationSummary::default())
            }
            #[cfg(feature = "cuda")]
            PlanBackendKind::CudaDirect => {
                (PlanBackend::CudaDirect, StorageAllocationSummary::default())
            }
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            PlanBackendKind::VulkanDirect => (
                PlanBackend::VulkanDirect,
                StorageAllocationSummary::default(),
            ),
            PlanBackendKind::MetalDirect => (
                PlanBackend::MetalDirect,
                StorageAllocationSummary::default(),
            ),
            PlanBackendKind::MetalShots => {
                (PlanBackend::MetalShots, StorageAllocationSummary::default())
            }
            PlanBackendKind::CpuSequential
            | PlanBackendKind::CpuSequentialF64
            | PlanBackendKind::MetalFused => {
                let capability = match key.backend {
                    PlanBackendKind::CpuSequential => LoweringCapability::SequentialSingleQubit,
                    PlanBackendKind::CpuSequentialF64 => {
                        LoweringCapability::SequentialSingleQubitF64
                    }
                    PlanBackendKind::MetalFused => LoweringCapability::FusedSingleQubitRun,
                    _ => unreachable!(),
                };
                let planned = match key.backend {
                    PlanBackendKind::CpuSequential | PlanBackendKind::CpuSequentialF64 => {
                        plan_operations(&circuit, &CpuDiagonalCapability)?
                    }
                    PlanBackendKind::MetalFused => {
                        plan_operations(&circuit, &MetalF32DiagonalCapability)?
                    }
                    _ => unreachable!(),
                };
                observed_planning_metrics = Some(planning_metrics(&planned));
                let planned_storage = planned_storage_summary(&planned)?;
                let lowered = lower_operations(&planned, capability)?;
                match key.backend {
                    PlanBackendKind::CpuSequential | PlanBackendKind::CpuSequentialF64 => {
                        (PlanBackend::CpuSequential(lowered), planned_storage)
                    }
                    PlanBackendKind::MetalFused => {
                        (PlanBackend::MetalFused(lowered), planned_storage)
                    }
                    _ => unreachable!(),
                }
            }
        };
        #[cfg(feature = "cuda")]
        let cuda_fused_operations = if key.backend == PlanBackendKind::CudaDirect && key.fusion {
            let (lowered, planned) = lower_cuda_fused_operations(&circuit)?;
            planned_storage = planned;
            Some(lowered)
        } else {
            None
        };
        let lowered_storage = match &backend {
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            PlanBackend::Gpu(ops) => ops
                .as_ref()
                .map(lowered_storage_summary)
                .transpose()?
                .unwrap_or_default(),
            PlanBackend::CpuSequential(ops) | PlanBackend::MetalFused(ops) => {
                lowered_storage_summary(ops)?
            }
            PlanBackend::CpuDirect | PlanBackend::MetalDirect | PlanBackend::MetalShots => {
                StorageAllocationSummary::default()
            }
            #[cfg(all(feature = "vulkan", target_os = "linux"))]
            PlanBackend::VulkanDirect => StorageAllocationSummary::default(),
            #[cfg(feature = "cuda")]
            PlanBackend::CudaDirect => cuda_fused_operations
                .as_ref()
                .map(lowered_storage_summary)
                .transpose()?
                .unwrap_or_default(),
        };
        let diagonal_gate_count = match &backend {
            PlanBackend::MetalFused(operations) => operations
                .iter()
                .filter_map(|operation| match operation {
                    LoweredOperation::DiagonalRun(run) => Some(run.gates().len()),
                    _ => None,
                })
                .try_fold(0usize, |count: usize, run_len| {
                    count
                        .checked_add(run_len)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "Metal diagonal gate count",
                        })
                })?,
            _ => 0,
        };
        let diagonal_descriptor_bytes = diagonal_gate_count
            .checked_mul(7)
            .and_then(|count: usize| count.checked_mul(std::mem::size_of::<u32>()))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal diagonal descriptor bytes",
            })?;
        let diagonal_phase_bytes = diagonal_gate_count
            .checked_mul(4)
            .and_then(|count: usize| count.checked_mul(std::mem::size_of::<f32>()))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "Metal diagonal phase bytes",
            })?;
        let fused_scratch_bytes = if matches!(
            &backend,
            PlanBackend::MetalFused(operations)
                if operations.iter().any(|operation| matches!(
                    operation,
                    LoweredOperation::FusedSingleQubitRun(run)
                        if run.target_matrices().len() >= 2
                ))
        ) {
            ResourceEstimate::for_statevector(circuit.n_qubits(), key.precision)?
                .single_allocation_bytes()
        } else {
            0
        };
        let generic_arity = match backend {
            PlanBackend::MetalShots => 1,
            #[cfg(feature = "cuda")]
            PlanBackend::CudaDirect => 2,
            PlanBackend::MetalDirect | PlanBackend::MetalFused(_) => 3,
            _ => usize::MAX,
        };
        // Each additional target quadruples each device plane, exceeding
        // even a smaller gate's two extra conversion planes. Break ties by
        // storage precision so sequential gates never stack their uploads.
        let largest = largest_unitary(&circuit, generic_arity);
        let mut unitary_matrix_bytes = 0;
        let mut unitary_target_bytes = 0;
        let mut unitary_conversion_bytes = 0;
        let mut unitary_staging_bytes = 0;
        if let Some((arity, convert)) = largest {
            unitary_matrix_bytes = super::resource::unitary_plane_bytes(arity)?;
            unitary_target_bytes =
                arity
                    .checked_mul(size_of::<u32>())
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "unitary target mask bytes",
                    })?;
            if convert {
                unitary_conversion_bytes = unitary_matrix_bytes;
            }
            unitary_staging_bytes = match backend {
                #[cfg(feature = "cuda")]
                PlanBackend::CudaDirect => {
                    super::resource::cuda_unitary_staging_bytes(arity, unitary_matrix_bytes)?
                }
                _ => arity
                    .checked_mul(
                        2 * size_of::<u32>() + size_of::<crate::statevector::LogicalIndexLanes>(),
                    )
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "Metal unitary host masks and lanes",
                    })?,
            };
        }
        let (cpu_gate_scratch, gate_device_bytes) =
            gate_scratch(&circuit, &backend, key.precision)?;
        #[cfg(not(any(feature = "cuda", all(feature = "vulkan", target_os = "linux"))))]
        let _ = gate_device_bytes;
        let snapshot_bytes = circuit.snapshot_storage_bytes()?;
        #[cfg(test)]
        source.record_host_plan_build();
        Ok(Self {
            key,
            circuit,
            backend,
            planning_metrics: observed_planning_metrics,
            snapshot_bytes,
            planned_storage,
            lowered_storage,
            diagonal_gate_count,
            diagonal_descriptor_bytes,
            diagonal_phase_bytes,
            fused_scratch_bytes,
            unitary_conversion_bytes,
            unitary_staging_bytes,
            unitary_matrix_bytes,
            unitary_target_bytes,
            cpu_gate_scratch,
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            gate_device_bytes,
            #[cfg(feature = "cuda")]
            cuda_fused_operations,
        })
    }

    pub(crate) const fn key(&self) -> HostPlanKey {
        self.key
    }

    pub(super) fn circuit(&self) -> &Circuit {
        &self.circuit
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_fused_operations(&self) -> Option<&[LoweredOperation]> {
        self.cuda_fused_operations.as_deref()
    }
}

#[cfg(feature = "cuda")]
fn lower_cuda_fused_operations(
    circuit: &Circuit,
) -> Result<(Vec<LoweredOperation>, StorageAllocationSummary), CoreError> {
    let requested_bytes = circuit
        .gates()
        .len()
        .checked_mul(std::mem::size_of::<Gate>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA fused gate snapshot",
        })?;
    match catch_unwind(AssertUnwindSafe(|| {
        let planned = plan_operations(circuit, &NoDiagonalCapability)?;
        let planned_storage = planned_storage_summary(&planned)?;
        let lowered = lower_operations(&planned, LoweringCapability::FusedSingleQubitRun)?;
        Ok((lowered, planned_storage))
    })) {
        Ok(result) => result,
        Err(_) => Err(CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: "CUDA fusion planning panicked during host allocation".to_owned(),
        }),
    }
}

/// Immutable, run-scoped execution snapshot.
///
/// Construction is the only place where the circuit is copied, fusion is
/// planned/lowered, and the resource estimate is computed. Backends consume
/// this value without re-reading the caller's circuit.
#[derive(Debug)]
pub(crate) struct ExecutionPlan<'a> {
    pub(super) host: Arc<HostPlan>,
    pub(super) options: RunOptions<'a>,
    pub(super) initial_state: ValidatedInitialState<'a>,
    pub(super) resource_estimate: ResourceEstimate,
    #[allow(dead_code)]
    pub(super) host_allocations: Vec<HostAllocationMember>,
    pub(super) device_allocations: Vec<DeviceAllocationMember>,
}

impl<'a> ExecutionPlan<'a> {
    pub(super) fn new_cpu_pauli(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        terms: usize,
        scalar: bool,
    ) -> Result<Self, CoreError> {
        let output =
            terms
                .checked_mul(size_of::<f64>())
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "reduction output length * element size",
                })?;
        let masks =
            terms
                .checked_mul(size_of::<[u32; 5]>())
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "CPU Pauli mask bytes",
                })?;
        // Batch results are reserved on the host before gate execution. The
        // scalar path keeps its host mask and result on the stack.
        let host_output = (!scalar).then_some(DeviceAllocationMember::Output(output));
        let reduction = StorageAllocationSummary {
            total_bytes: output
                .checked_add(masks)
                .and_then(|n| n.checked_add(if scalar { 0 } else { masks }))
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "CPU Pauli reduction buffers",
                })?,
            largest_bytes: output.max(masks),
        };
        Self::new_with_readback_and_output_phase_and_fusion(
            circuit,
            options,
            backend,
            host_output.as_slice(),
            PlanReadback::NoReadback,
            false,
            None,
            reduction,
        )
    }

    pub(crate) fn new_metal_shots(
        circuit: &Circuit,
        shots: usize,
        precision: Precision,
    ) -> Result<Self, CoreError> {
        let max_targets = circuit
            .gates()
            .iter()
            .filter_map(|gate| match gate {
                Gate::Measurement { targets, .. } => Some(targets.len()),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let layout =
            MetalShotLayout::checked(circuit.n_qubits(), circuit.n_clbits(), shots, max_targets)?;
        validate_metal_shot_peak(circuit)?;
        if shots != 0 {
            u32::try_from(
                circuit
                    .gates()
                    .iter()
                    .filter(|gate| matches!(gate, Gate::Measurement { .. }))
                    .count()
                    .saturating_sub(1),
            )
            .map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "measurement ordinal conversion",
            })?;
        }
        PlanBackendKind::MetalShots.validate_precision(precision)?;
        // The generated measurement kernel consumes u32 destination descriptors.
        // Reject an unrepresentable destination before any device allocation.
        // Zero shots do not create measurement descriptors.
        if shots != 0 {
            let measurements = circuit.gates().iter().filter_map(|gate| match gate {
                Gate::Measurement { cbits, .. } => Some(cbits),
                _ => None,
            });
            for cbits in measurements {
                for &cbit in cbits {
                    MetalShotLayout::classical_descriptor(cbit)?;
                }
            }
            if max_targets != 0 {
                layout.validate_measurement_indices()?;
            }
        }
        Self::new_with_readback(
            circuit,
            RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            PlanBackendKind::MetalShots,
            &[],
            PlanReadback::NoReadback,
        )
    }

    #[cfg(test)]
    pub(crate) fn new(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
    ) -> Result<Self, CoreError> {
        Self::new_with_readback(
            circuit,
            options,
            backend,
            extra_device_allocations,
            PlanReadback::NoReadback,
        )
    }

    pub(crate) fn new_with_readback(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
        readback: PlanReadback,
    ) -> Result<Self, CoreError> {
        Self::new_with_readback_and_output_phase(
            circuit,
            options,
            backend,
            extra_device_allocations,
            readback,
            false,
            None,
        )
    }

    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    pub(crate) fn new_with_readback_and_fusion(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
        readback: PlanReadback,
        gate_fusion: bool,
    ) -> Result<Self, CoreError> {
        Self::new_with_readback_and_output_phase_and_fusion(
            circuit,
            options,
            backend,
            extra_device_allocations,
            readback,
            false,
            Some(gate_fusion),
            StorageAllocationSummary::default(),
        )
    }

    /// Construct a plan whose extra output buffers are allocated before the
    /// circuit dispatch.  This is an opt-in phase contract for execution
    /// paths that reserve their payload buffers in the shared allocation
    /// closure; ordinary plans continue to account outputs in their later
    /// reduction/readback lifetime only.
    pub(crate) fn new_with_readback_and_pre_dispatch_outputs(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
        readback: PlanReadback,
    ) -> Result<Self, CoreError> {
        Self::new_with_readback_and_output_phase(
            circuit,
            options,
            backend,
            extra_device_allocations,
            readback,
            true,
            None,
        )
    }

    fn new_with_readback_and_output_phase(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
        readback: PlanReadback,
        pre_dispatch_outputs: bool,
        fusion_override: Option<bool>,
    ) -> Result<Self, CoreError> {
        Self::new_with_readback_and_output_phase_and_fusion(
            circuit,
            options,
            backend,
            extra_device_allocations,
            readback,
            pre_dispatch_outputs,
            fusion_override,
            StorageAllocationSummary::default(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_with_readback_and_output_phase_and_fusion(
        circuit: &Circuit,
        options: RunOptions<'a>,
        backend: PlanBackendKind,
        extra_device_allocations: &[DeviceAllocationMember],
        readback: PlanReadback,
        pre_dispatch_outputs: bool,
        fusion_override: Option<bool>,
        cpu_reduction: StorageAllocationSummary,
    ) -> Result<Self, CoreError> {
        // This is the single semantic validation/capability boundary.  It
        // precedes every snapshot, planner, and backend/device allocation.
        circuit.validate()?;
        let len = state_len(circuit.n_qubits())?;
        let initial_state = ValidatedInitialState::validate(options, backend, len)?;
        validate_gate_capabilities(circuit, backend)?;
        validate_extra_device_allocations(backend, extra_device_allocations)?;
        let host_key = match fusion_override {
            Some(gate_fusion) => host_plan_key_with_fusion(
                backend,
                options.precision,
                readback,
                pre_dispatch_outputs,
                Some(gate_fusion),
            ),
            None => host_plan_key(backend, options.precision, readback, pre_dispatch_outputs),
        };
        let host = circuit.host_plan(host_key)?;
        let circuit = &host.circuit;
        let backend = &host.backend;
        let planned_storage = host.planned_storage;
        let lowered_storage = host.lowered_storage;
        let diagonal_gate_count = host.diagonal_gate_count;
        let diagonal_descriptor_bytes = host.diagonal_descriptor_bytes;
        let diagonal_phase_bytes = host.diagonal_phase_bytes;
        let fused_scratch_bytes = host.fused_scratch_bytes;
        let unitary_conversion_bytes = host.unitary_conversion_bytes;
        let unitary_matrix_bytes = host.unitary_matrix_bytes;
        let unitary_target_bytes = host.unitary_target_bytes;
        let snapshot_bytes = host.snapshot_bytes;
        let unitary_device_allocations = if unitary_matrix_bytes != 0 {
            let state_bytes =
                ResourceEstimate::for_statevector(circuit.n_qubits(), options.precision)?
                    .single_allocation_bytes();
            Some([
                DeviceAllocationMember::UnitaryScratchReal(state_bytes),
                DeviceAllocationMember::UnitaryScratchImaginary(state_bytes),
                DeviceAllocationMember::UnitaryMatrixReal(unitary_matrix_bytes),
                DeviceAllocationMember::UnitaryMatrixImaginary(unitary_matrix_bytes),
                DeviceAllocationMember::UnitaryTargetMasksLow(unitary_target_bytes),
                DeviceAllocationMember::UnitaryTargetMasksHigh(unitary_target_bytes),
            ])
        } else {
            None
        };
        let unitary_extra = unitary_device_allocations
            .as_ref()
            .map_or(0, |allocations| allocations.len());
        let diagonal_extra = usize::from(diagonal_gate_count != 0) * 3;
        let device_allocation_count = extra_device_allocations
            .len()
            .checked_add(4)
            .and_then(|count| count.checked_add(unitary_extra))
            .and_then(|count| count.checked_add(diagonal_extra))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "device allocation count",
            })?;
        let mut device_allocations =
            try_reserve_vec::<DeviceAllocationMember>(device_allocation_count)?;
        if backend.uses_device_allocations() {
            let state_bytes =
                ResourceEstimate::for_statevector(circuit.n_qubits(), options.precision)?
                    .single_allocation_bytes();
            device_allocations.push(DeviceAllocationMember::StateReal(state_bytes));
            device_allocations.push(DeviceAllocationMember::StateImaginary(state_bytes));
            if fused_scratch_bytes != 0 {
                device_allocations.push(DeviceAllocationMember::FusedScratchReal(
                    fused_scratch_bytes,
                ));
                device_allocations.push(DeviceAllocationMember::FusedScratchImaginary(
                    fused_scratch_bytes,
                ));
            }
            if let Some(unitary_device_allocations) = unitary_device_allocations {
                device_allocations.extend(unitary_device_allocations);
            }
            if diagonal_gate_count != 0 {
                device_allocations.push(DeviceAllocationMember::DiagonalDescriptors(
                    diagonal_descriptor_bytes,
                ));
                device_allocations.push(DeviceAllocationMember::DiagonalPhaseReal(
                    diagonal_phase_bytes,
                ));
                device_allocations.push(DeviceAllocationMember::DiagonalPhaseImaginary(
                    diagonal_phase_bytes,
                ));
            }
            device_allocations.extend_from_slice(extra_device_allocations);
        }
        let cpu_output_count = if matches!(
            backend,
            PlanBackend::CpuSequential(_) | PlanBackend::CpuDirect
        ) {
            extra_device_allocations
                .iter()
                .filter(|member| matches!(member, DeviceAllocationMember::Output(_)))
                .count()
        } else {
            0
        };
        let readback_allocation_count = match readback {
            PlanReadback::Buffer { .. } => 2,
            PlanReadback::NoReadback | PlanReadback::StateVector => 0,
        };
        let host_allocation_count = cpu_output_count
            .checked_add(readback_allocation_count)
            .and_then(|count| count.checked_add(usize::from(unitary_conversion_bytes != 0) * 2))
            .and_then(|count| count.checked_add(2))
            .and_then(|count| count.checked_add(usize::from(diagonal_gate_count != 0) * 3))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "host allocation count",
            })?;
        let mut host_allocations = try_reserve_vec::<HostAllocationMember>(host_allocation_count)?;
        host_allocations.push(HostAllocationMember::CircuitSnapshot(snapshot_bytes));
        if lowered_storage.total_bytes != 0 {
            host_allocations.push(HostAllocationMember::LoweredOperations(
                lowered_storage.total_bytes,
            ));
        }
        if diagonal_gate_count != 0 {
            host_allocations.push(HostAllocationMember::DiagonalDescriptorsUpload(
                diagonal_descriptor_bytes,
            ));
            host_allocations.push(HostAllocationMember::DiagonalPhaseRealUpload(
                diagonal_phase_bytes,
            ));
            host_allocations.push(HostAllocationMember::DiagonalPhaseImaginaryUpload(
                diagonal_phase_bytes,
            ));
        }
        if matches!(
            backend,
            PlanBackend::CpuSequential(_) | PlanBackend::CpuDirect
        ) {
            for member in extra_device_allocations {
                if let DeviceAllocationMember::Output(bytes) = member {
                    host_allocations.push(HostAllocationMember::Output(*bytes));
                }
            }
        }
        if unitary_conversion_bytes != 0 {
            host_allocations.push(HostAllocationMember::UnitaryHostConversionReal(
                unitary_conversion_bytes,
            ));
            host_allocations.push(HostAllocationMember::UnitaryHostConversionImaginary(
                unitary_conversion_bytes,
            ));
        }
        if let PlanReadback::Buffer {
            raw_bytes,
            final_vec_bytes,
        } = readback
        {
            host_allocations.push(HostAllocationMember::ReadbackBytes(raw_bytes));
            host_allocations.push(HostAllocationMember::ReturnedVec(final_vec_bytes));
        }
        let device_descriptor_storage = device_allocations
            .capacity()
            .checked_mul(std::mem::size_of::<DeviceAllocationMember>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "device allocation descriptor storage",
            })?;
        let host_descriptor_storage = host_allocations
            .capacity()
            .checked_mul(std::mem::size_of::<HostAllocationMember>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "host allocation descriptor storage",
            })?;
        let descriptor_storage = device_descriptor_storage
            .checked_add(host_descriptor_storage)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "plan allocation descriptor storage",
            })?;
        let host_payload_storage = host_allocations
            .iter()
            .filter_map(|member| match member {
                HostAllocationMember::CircuitSnapshot(bytes)
                | HostAllocationMember::LoweredOperations(bytes)
                | HostAllocationMember::UnitaryHostConversionReal(bytes)
                | HostAllocationMember::UnitaryHostConversionImaginary(bytes)
                | HostAllocationMember::DiagonalDescriptorsUpload(bytes)
                | HostAllocationMember::DiagonalPhaseRealUpload(bytes)
                | HostAllocationMember::DiagonalPhaseImaginaryUpload(bytes) => Some(*bytes),
                HostAllocationMember::Output(_)
                | HostAllocationMember::ReadbackBytes(_)
                | HostAllocationMember::ReturnedVec(_) => None,
            })
            .try_fold(0usize, |sum, bytes| {
                sum.checked_add(bytes)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "plan host payload storage sum",
                    })
            })?;
        let plan_host = host_payload_storage.checked_add(descriptor_storage).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "plan host allocation sum",
            },
        )?;
        let planner_construction_total = snapshot_bytes
            .checked_add(planned_storage.total_bytes)
            .and_then(|sum| sum.checked_add(lowered_storage.total_bytes))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "construction allocation peak sum",
            })?;
        let construction_total = planner_construction_total.max(plan_host);
        let construction_largest = snapshot_bytes
            .max(planned_storage.largest_bytes)
            .max(lowered_storage.largest_bytes)
            .max(device_descriptor_storage)
            .max(host_descriptor_storage)
            .max(
                host_allocations
                    .iter()
                    .filter_map(|member| match member {
                        HostAllocationMember::UnitaryHostConversionReal(bytes)
                        | HostAllocationMember::UnitaryHostConversionImaginary(bytes)
                        | HostAllocationMember::DiagonalDescriptorsUpload(bytes)
                        | HostAllocationMember::DiagonalPhaseRealUpload(bytes)
                        | HostAllocationMember::DiagonalPhaseImaginaryUpload(bytes) => Some(*bytes),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0),
            );
        let (device_state, scratch, output, reduction_peak) =
            device_lifetime_groups(&device_allocations)?;
        // The plan remains live while gates are dispatched, but is dropped by
        // `execute_plan_to_device` before reduction/readback starts.
        let gate_workspace = match backend {
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            PlanBackend::Gpu(_) => host.cpu_gate_scratch.total_bytes,
            _ => scratch,
        };
        let gate_phase = plan_host
            .checked_add(device_state)
            .and_then(|sum| sum.checked_add(gate_workspace))
            .and_then(|sum| sum.checked_add(host.unitary_staging_bytes))
            .and_then(|sum| sum.checked_add(if pre_dispatch_outputs { output } else { 0 }))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "device gate lifetime sum",
            })?;
        let reduction_phase = device_state
            .checked_add(output)
            .and_then(|sum| sum.checked_add(reduction_peak.0))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "device reduction lifetime sum",
            })?;
        let (host_output, host_output_largest) = host_allocations
            .iter()
            .filter_map(|member| match member {
                HostAllocationMember::Output(bytes) => Some(*bytes),
                _ => None,
            })
            .try_fold((0usize, 0usize), |(sum, largest), bytes| {
                sum.checked_add(bytes).map(|sum| (sum, largest.max(bytes)))
            })
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "host output lifetime sum",
            })?;
        let cpu_output_phase = if matches!(
            backend,
            PlanBackend::CpuSequential(_) | PlanBackend::CpuDirect
        ) {
            // Gates and reductions upload separate copies of the host state,
            // but never at the same time. CPU readback aliases the pool buffer.
            let resident = if circuit.gates().is_empty() && cpu_reduction.total_bytes == 0 {
                0
            } else {
                ResourceEstimate::for_statevector(circuit.n_qubits(), options.precision)?
                    .persistent_bytes()
            };
            let cpu_scratch = host
                .cpu_gate_scratch
                .total_bytes
                .max(cpu_reduction.total_bytes);
            plan_host
                .checked_add(host_output)
                .and_then(|sum| sum.checked_add(resident))
                .and_then(|sum| sum.checked_add(cpu_scratch))
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "CPU plan and output lifetime sum",
                })?
        } else {
            0
        };
        // Readback keeps the device state/output handles alive while the raw
        // `Bytes` payload and final returned `Vec` coexist. This is distinct
        // from reduction, whose temporary buffers have been dropped before
        // the transfer.
        let (readback_host, readback_largest) =
            readback_host_lifetime(circuit.n_qubits(), options.precision, readback)?;
        let readback_phase = device_state
            .checked_add(output)
            .and_then(|sum| sum.checked_add(readback_host))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "device readback lifetime sum",
            })?;
        let temporary_peak = gate_phase
            .max(reduction_phase)
            .max(readback_phase)
            .max(cpu_output_phase);
        let temporary_largest = device_allocations
            .iter()
            .map(|member| member.bytes())
            .fold(host_output_largest, usize::max)
            .max(reduction_peak.1)
            .max(readback_largest)
            .max(host.cpu_gate_scratch.largest_bytes)
            .max(cpu_reduction.largest_bytes)
            .max(
                host_allocations
                    .iter()
                    .filter_map(|member| match member {
                        HostAllocationMember::UnitaryHostConversionReal(bytes)
                        | HostAllocationMember::UnitaryHostConversionImaginary(bytes)
                        | HostAllocationMember::DiagonalDescriptorsUpload(bytes)
                        | HostAllocationMember::DiagonalPhaseRealUpload(bytes)
                        | HostAllocationMember::DiagonalPhaseImaginaryUpload(bytes) => Some(*bytes),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0),
            );
        let resource_estimate = ResourceEstimate::for_statevector_with_lifetime_summaries(
            circuit.n_qubits(),
            options.precision,
            (0, 0),
            (construction_total, construction_largest),
            (temporary_peak, temporary_largest),
        )?;
        Ok(Self {
            host,
            options,
            initial_state,
            resource_estimate,
            host_allocations,
            device_allocations,
        })
    }

    pub(crate) fn circuit(&self) -> &Circuit {
        self.host.circuit()
    }

    pub(crate) fn into_host(self) -> Arc<HostPlan> {
        self.host
    }
    pub(crate) fn options(&self) -> RunOptions<'a> {
        self.options
    }
    pub(crate) fn initial_state(&self) -> ValidatedInitialState<'a> {
        self.initial_state
    }
    pub(crate) fn backend(&self) -> &PlanBackend {
        &self.host.backend
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn cuda_fused_operations(&self) -> Option<&[LoweredOperation]> {
        self.host.cuda_fused_operations()
    }
    pub(crate) fn resource_estimate(&self) -> ResourceEstimate {
        self.resource_estimate
    }
    #[allow(dead_code)]
    pub(crate) fn planning_metrics(&self) -> Option<PlanningMetrics> {
        self.host.planning_metrics
    }
    #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
    pub(super) fn gate_device_storage(&self) -> (usize, usize) {
        (
            self.host.cpu_gate_scratch.largest_bytes,
            self.host.gate_device_bytes,
        )
    }

    pub(crate) fn device_allocations(&self) -> &[DeviceAllocationMember] {
        &self.device_allocations
    }
    #[cfg(test)]
    pub(crate) fn host_allocations(&self) -> &[HostAllocationMember] {
        &self.host_allocations
    }
}

/// Reject gate variants without a backend execution path before taking a
/// circuit snapshot or reserving any plan/resource storage.  This preserves
/// the invalid → unsupported → capability → resource precedence and prevents
/// an unsupported gate from reaching state materialization or dispatch.
fn validate_gate_capabilities(
    circuit: &Circuit,
    backend: PlanBackendKind,
) -> Result<(), CoreError> {
    #[cfg(all(feature = "vulkan", target_os = "linux"))]
    if backend == PlanBackendKind::VulkanDirect {
        super::vulkan::validate_gate_capabilities(circuit)?;
    }
    if backend != PlanBackendKind::MetalShots
        && circuit
            .gates()
            .iter()
            .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Err(CoreError::UnsupportedCapability(
            "measurement requires run_shots",
        ));
    }
    #[cfg(feature = "metal")]
    if matches!(
        backend,
        PlanBackendKind::MetalDirect | PlanBackendKind::MetalFused | PlanBackendKind::MetalShots
    ) {
        for gate in circuit.gates() {
            if let Gate::UnitaryMatrix(unitary) = gate {
                unitary.validate_f32_execution_coefficients()?;
            }
        }
    }
    Ok(())
}
