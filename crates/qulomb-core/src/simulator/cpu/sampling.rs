//! CPU stochastic sampling and shot-resource accounting.
//!
//! This module owns repeated-shot execution, terminal dense and compact
//! samplers, their fallible resource accounting, and the seeded pseudo-random
//! number generation used by the CPU sampling paths.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    statevector::{
        state_len, try_reserve_vec, Precision, ResourceEstimate, StateVector, StateVectorParts,
        StateVectorPartsMut,
    },
};
use std::{
    mem::size_of,
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use super::super::compact_counts::encode_dense_sample_counts;
use super::{
    apply_gate_f32, apply_gate_f64,
    measurement::{
        collapse_measurement_f32, collapse_measurement_f64, measurement_outcome_count,
        sample_measurement_f32, sample_measurement_f64, select_measurement_outcome,
        write_measurement_outcome,
    },
    sequence::try_gates,
    RunOptions,
};

/// Sparse classical counts returned by CPU shot execution.
pub type ShotCounts = Vec<(Vec<u64>, usize)>;

static RNG_NONCE: AtomicU64 = AtomicU64::new(0);

const MAX_NATIVE_SAMPLE_SHOTS: usize = u32::MAX as usize;

/// Result of a CPU native stochastic sampler execution.
#[derive(Debug)]
pub struct CpuSampleCountsResult {
    /// Dense counts indexed by little-endian computational-basis state.
    pub counts: Vec<u32>,
    /// CPU sampling does not cross a host/device boundary.
    pub host_device_transfer_seconds: f64,
    /// CPU sampling does not cross a host/device boundary.
    pub host_device_transfer_bytes: usize,
}

/// Result of a CPU sampler compact-payload execution.
#[doc(hidden)]
#[derive(Debug)]
pub struct CpuCompactSampleCountsResult {
    /// Frozen C1 compact terminal native-counts payload.
    pub payload: Vec<u8>,
    /// Number of canonical nonzero rows retained in `payload`.
    pub payload_entry_count: usize,
    /// Time spent encoding the C1 payload on the host CPU producer.
    pub encode_seconds: f64,
    /// CPU sampling does not cross a host/device boundary.
    pub host_device_transfer_seconds: f64,
    /// CPU sampling does not cross a host/device boundary.
    pub host_device_transfer_bytes: usize,
}

#[derive(Debug, Clone, Copy)]
struct ShotResourceEstimate {
    required_state_bytes: usize,
    persistent_bytes: usize,
    temporary_bytes: usize,
    estimated_peak_bytes: usize,
    single_allocation_bytes: usize,
}

impl ShotResourceEstimate {
    fn checked(
        n_qubits: usize,
        precision: Precision,
        circuit_snapshot_bytes: usize,
        probability_scratch_bytes: usize,
        classical_scratch_bytes: usize,
        sparse_counts_bytes: usize,
    ) -> Result<Self, CoreError> {
        let state = ResourceEstimate::for_statevector(n_qubits, precision)?;
        let required_state_bytes = state.persistent_bytes();
        let persistent_bytes = circuit_snapshot_bytes
            .checked_add(sparse_counts_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot persistent allocation sum",
            })?;
        let temporary_bytes = required_state_bytes
            .checked_add(probability_scratch_bytes)
            .and_then(|sum| sum.checked_add(classical_scratch_bytes))
            .and_then(|sum| sum.checked_add(size_of::<u64>()))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot temporary allocation sum",
            })?;
        let estimated_peak_bytes = persistent_bytes.checked_add(temporary_bytes).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "shot persistent bytes + temporary bytes",
            },
        )?;
        let estimate = Self {
            required_state_bytes,
            persistent_bytes,
            temporary_bytes,
            estimated_peak_bytes,
            single_allocation_bytes: state
                .single_allocation_bytes()
                .max(circuit_snapshot_bytes)
                .max(probability_scratch_bytes)
                .max(classical_scratch_bytes)
                .max(sparse_counts_bytes),
        };
        estimate.validate()?;
        Ok(estimate)
    }

    fn validate(self) -> Result<(), CoreError> {
        if self.required_state_bytes > self.temporary_bytes
            || self.persistent_bytes > self.estimated_peak_bytes
            || self.single_allocation_bytes > self.estimated_peak_bytes
            || self.persistent_bytes.checked_add(self.temporary_bytes)
                != Some(self.estimated_peak_bytes)
        {
            return Err(CoreError::BackendExecutionFailed(
                "shot resource accounting invariants are inconsistent".to_owned(),
            ));
        }
        Ok(())
    }
}

fn shot_classical_limb_count(n_clbits: usize) -> Option<usize> {
    n_clbits
        .checked_add(u64::BITS as usize - 1)
        .map(|rounded| rounded / u64::BITS as usize)
}

// Both precisions use the same execution order. The state operations stay
// precision-specific and each failed operation aborts before the next one.
macro_rules! execute_shot_gates {
    (
        $gates:expr, $measurement:path, $re:ident, $im:ident, $probabilities:expr, $rng:expr, $classical:expr;
        $sample:ident, $collapse:ident, $apply:ident
    ) => {
        try_gates($gates, &mut |gate| {
            if let $measurement { targets, cbits } = gate {
                let outcome = $sample($re, $im, targets, $probabilities, $rng)?;
                $collapse($re, $im, targets, outcome)?;
                write_measurement_outcome($classical, cbits, outcome)?;
            } else {
                $apply($re, $im, gate)?;
            }
            Ok(())
        })?;
    };
}

// A failed shot (including a failed count update) stops the whole call.
fn try_each_shot<E>(shots: usize, shot: &mut impl FnMut() -> Result<(), E>) -> Result<(), E> {
    let mut completed = 0;
    while completed < shots {
        shot()?;
        completed += 1;
    }
    Ok(())
}

/// Execute repeated CPU shots with mid-circuit measurement and sparse classical counts.
///
/// # Errors
///
/// Returns an error when circuit validation, checked resource planning,
/// allocation, or shot execution fails.
pub fn run_shots(
    circuit: &Circuit,
    shots: usize,
    precision: Precision,
    seed: Option<u64>,
) -> Result<ShotCounts, CoreError> {
    if shots == 0 {
        return Ok(Vec::new());
    }

    let state_length = state_len(circuit.n_qubits())?;
    let limb_count =
        shot_classical_limb_count(circuit.n_clbits()).ok_or(CoreError::ResourceSizeOverflow {
            operation: "classical register width",
        })?;
    let classical_scratch_bytes =
        limb_count
            .checked_mul(size_of::<u64>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "classical register limb storage",
            })?;
    let probability_count = circuit
        .gates()
        .iter()
        .filter_map(|gate| match gate {
            Gate::Measurement { targets, .. } => Some(targets.len()),
            _ => None,
        })
        .try_fold(0usize, |largest, target_count| {
            measurement_outcome_count(target_count).map(|count| largest.max(count))
        })?;
    let probability_scratch_bytes =
        probability_count
            .checked_mul(size_of::<f64>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "measurement probability scratch storage",
            })?;
    let snapshot_required_bytes = circuit.snapshot_required_bytes()?;
    ShotResourceEstimate::checked(
        circuit.n_qubits(),
        precision,
        snapshot_required_bytes,
        probability_scratch_bytes,
        classical_scratch_bytes,
        0,
    )?;

    let circuit = circuit.try_snapshot()?;
    let snapshot_storage_bytes = circuit.snapshot_storage_bytes()?;
    let mut resource_estimate = ShotResourceEstimate::checked(
        circuit.n_qubits(),
        precision,
        snapshot_storage_bytes,
        probability_scratch_bytes,
        classical_scratch_bytes,
        0,
    )?;
    let mut probabilities = try_reserve_vec::<f64>(probability_count)?;
    probabilities.resize(probability_count, 0.0);
    let mut rng = initialize_rng(seed)?;
    let mut counts = ShotCounts::new();

    try_each_shot(shots, &mut || {
        let mut classical = try_reserve_vec::<u64>(limb_count)?;
        classical.resize(limb_count, 0);
        let mut state = StateVector::try_zero_with_validated_len(state_length, precision)?;
        match precision {
            Precision::F32 => {
                let StateVectorPartsMut::F32 { re, im } = state.parts_mut() else {
                    return Err(CoreError::BackendExecutionFailed(
                        "f32 shot state materialized with the wrong precision".to_owned(),
                    ));
                };
                execute_shot_gates!(
                    circuit.gates(), Gate::Measurement, re, im, &mut probabilities, &mut rng, &mut classical;
                    sample_measurement_f32, collapse_measurement_f32, apply_gate_f32
                );
            }
            Precision::F64 => {
                let StateVectorPartsMut::F64 { re, im } = state.parts_mut() else {
                    return Err(CoreError::BackendExecutionFailed(
                        "f64 shot state materialized with the wrong precision".to_owned(),
                    ));
                };
                execute_shot_gates!(
                    circuit.gates(), Gate::Measurement, re, im, &mut probabilities, &mut rng, &mut classical;
                    sample_measurement_f64, collapse_measurement_f64, apply_gate_f64
                );
            }
        }
        resource_estimate = increment_sparse_count(
            &mut counts,
            classical,
            circuit.n_qubits(),
            precision,
            snapshot_storage_bytes,
            probability_scratch_bytes,
            classical_scratch_bytes,
            resource_estimate,
        )?;
        Ok(())
    })?;
    resource_estimate.validate()?;
    Ok(counts)
}

/// Execute `circuit` with the CPU native standard sampler and return dense
/// stochastic counts.
///
/// The requested shot count must fit in a `u32` counter.  Statevector and
/// dense-counts sizes are otherwise governed by checked host representability
/// and fallible allocation.  A statevector is materialized once, then each
/// shot is sampled independently from its computational-basis probabilities.
/// Unlike [`run_shots`], this is a terminal sampler and therefore does not
/// support mid-circuit measurement.
///
/// # Errors
///
/// Returns an error when the shot-count limit is exceeded, statevector or
/// dense-counts sizing is not representable, statevector validation/execution
/// fails, or a checked allocation fails.
pub fn sample_counts_with_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
) -> Result<CpuSampleCountsResult, CoreError> {
    sample_counts_with_options_and_metrics(
        circuit,
        shots,
        seed,
        RunOptions {
            precision: Precision::F32,
            initial_state: super::InitialState::Zero,
        },
    )
}

/// Execute the CPU terminal sampler with run-scoped precision and initial state.
#[doc(hidden)]
pub fn sample_counts_with_options_and_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
    options: RunOptions<'_>,
) -> Result<CpuSampleCountsResult, CoreError> {
    if shots > MAX_NATIVE_SAMPLE_SHOTS {
        return Err(CoreError::UnsupportedCapability(
            "native sampler counts require shots <= u32::MAX",
        ));
    }
    let state_length = state_len(circuit.n_qubits())?;

    let mut counts = try_reserve_vec::<u32>(state_length)?;
    counts.resize(state_length, 0);
    if shots == 0 {
        return Ok(CpuSampleCountsResult {
            counts,
            host_device_transfer_seconds: 0.0,
            host_device_transfer_bytes: 0,
        });
    }

    let state = super::execution::run_with_options(circuit, options)?;
    let mut probabilities = try_reserve_vec::<f64>(state_length)?;
    probabilities.resize(state_length, 0.0);
    match state.parts() {
        StateVectorParts::F32 { re, im } => {
            for ((probability, re), im) in probabilities.iter_mut().zip(re).zip(im) {
                *probability = f64::from(*re) * f64::from(*re) + f64::from(*im) * f64::from(*im);
            }
        }
        StateVectorParts::F64 { re, im } => {
            for ((probability, re), im) in probabilities.iter_mut().zip(re).zip(im) {
                *probability = *re * *re + *im * *im;
            }
        }
    }

    let mut rng = u64::from(seed);
    try_each_shot(shots, &mut || {
        let basis = select_measurement_outcome(&probabilities, &mut rng)?;
        increment_terminal_basis_count(&mut counts, basis)
    })?;

    Ok(CpuSampleCountsResult {
        counts,
        host_device_transfer_seconds: 0.0,
        host_device_transfer_bytes: 0,
    })
}

fn increment_terminal_basis_count(counts: &mut [u32], basis: usize) -> Result<(), CoreError> {
    let Some(count) = counts.get_mut(basis) else {
        return Err(CoreError::BackendExecutionFailed(
            "native sampler selected a basis outside the counts payload".to_owned(),
        ));
    };
    let Some(next) = count.checked_add(1) else {
        return Err(CoreError::BackendExecutionFailed(
            "native sampler count overflowed u32".to_owned(),
        ));
    };
    *count = next;
    Ok(())
}

/// Execute the CPU terminal sampler and encode its result as compact counts.
///
/// The established dense sampler remains independently callable.  This
/// producer is intentionally a separate result boundary so selection can make
/// an explicit pre-dispatch compact-versus-dense decision.
#[doc(hidden)]
pub fn sample_compact_counts_with_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
) -> Result<CpuCompactSampleCountsResult, CoreError> {
    sample_compact_counts_with_options_and_metrics(
        circuit,
        shots,
        seed,
        RunOptions {
            precision: Precision::F32,
            initial_state: super::InitialState::Zero,
        },
    )
}

/// Execute the CPU terminal sampler and encode its result as compact counts.
#[doc(hidden)]
pub fn sample_compact_counts_with_options_and_metrics(
    circuit: &Circuit,
    shots: usize,
    seed: u32,
    options: RunOptions<'_>,
) -> Result<CpuCompactSampleCountsResult, CoreError> {
    let result = sample_counts_with_options_and_metrics(circuit, shots, seed, options)?;
    let payload_entry_count = result.counts.iter().filter(|&&count| count != 0).count();
    let encode_started = Instant::now();
    let payload =
        encode_dense_sample_counts(circuit.n_qubits(), options.precision, shots, &result.counts)?;
    Ok(CpuCompactSampleCountsResult {
        payload,
        payload_entry_count,
        encode_seconds: encode_started.elapsed().as_secs_f64(),
        host_device_transfer_seconds: result.host_device_transfer_seconds,
        host_device_transfer_bytes: result.host_device_transfer_bytes,
    })
}

/// Generate the initial state for the CPU sampling pseudo-random generator.
pub(crate) fn initialize_rng(seed: Option<u64>) -> Result<u64, CoreError> {
    if let Some(seed) = seed {
        return Ok(seed);
    }
    let elapsed = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|_| {
        CoreError::BackendExecutionFailed("system clock is before the UNIX epoch".to_owned())
    })?;
    let nanos = elapsed.as_nanos();
    let folded_time = nanos as u64 ^ (nanos >> u64::BITS) as u64;
    let nonce = RNG_NONCE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    Ok(folded_time ^ nonce.rotate_left(17) ^ u64::from(std::process::id()))
}

fn advance_rng(seed: u64) -> u64 {
    seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1)
}

pub(crate) fn next_random(state: &mut u64) -> f64 {
    *state = advance_rng(*state);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

enum CountUpdate {
    Missing,
    Incremented,
    Overflow,
}

fn update_existing_count<K: PartialEq>(counts: &mut [(K, usize)], key: &K) -> CountUpdate {
    let mut row = 0;
    while row < counts.len() {
        if counts[row].0 == *key {
            let Some(next) = counts[row].1.checked_add(1) else {
                return CountUpdate::Overflow;
            };
            counts[row].1 = next;
            return CountUpdate::Incremented;
        }
        row += 1;
    }
    CountUpdate::Missing
}

#[allow(clippy::too_many_arguments)]
fn increment_sparse_count(
    counts: &mut ShotCounts,
    classical: Vec<u64>,
    n_qubits: usize,
    precision: Precision,
    snapshot_storage_bytes: usize,
    probability_scratch_bytes: usize,
    classical_scratch_bytes: usize,
    current_estimate: ShotResourceEstimate,
) -> Result<ShotResourceEstimate, CoreError> {
    match update_existing_count(counts, &classical) {
        CountUpdate::Incremented => return Ok(current_estimate),
        CountUpdate::Overflow => {
            return Err(CoreError::BackendExecutionFailed(
                "shot count overflowed usize".to_owned(),
            ));
        }
        CountUpdate::Missing => {}
    }

    let requested_entries = counts
        .len()
        .checked_add(1)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "sparse count entry count",
        })?;
    let requested_bytes = requested_entries
        .checked_mul(size_of::<(Vec<u64>, usize)>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "sparse count entry storage",
        })?;
    counts
        .try_reserve_exact(1)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes,
            message: error.to_string(),
        })?;

    let descriptor_bytes = counts
        .capacity()
        .checked_mul(size_of::<(Vec<u64>, usize)>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "sparse count descriptor storage",
        })?;
    let key_bytes = counts
        .iter()
        .map(|(key, _)| key.capacity())
        .chain(std::iter::once(classical.capacity()))
        .try_fold(0usize, |limbs, capacity| limbs.checked_add(capacity))
        .and_then(|limbs| limbs.checked_mul(size_of::<u64>()))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "sparse count key storage",
        })?;
    let sparse_counts_bytes =
        descriptor_bytes
            .checked_add(key_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "sparse count persistent storage",
            })?;
    let next_estimate = ShotResourceEstimate::checked(
        n_qubits,
        precision,
        snapshot_storage_bytes,
        probability_scratch_bytes,
        classical_scratch_bytes,
        sparse_counts_bytes,
    )?;
    counts.push((classical, 1));
    Ok(next_estimate)
}

#[test]
fn next_random_excludes_one_at_maximum_state() {
    // The next state is u64::MAX, which rounds to 2^64 if cast before shifting.
    let mut state = 0x7ed0_20f1_9ac3_aeb6;
    assert_eq!(next_random(&mut state), 1.0 - f64::EPSILON / 2.0);
}
