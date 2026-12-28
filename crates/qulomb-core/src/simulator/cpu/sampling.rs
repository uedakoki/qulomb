//! CPU stochastic sampling and shot-resource accounting.
//!
//! This module owns repeated-shot execution, terminal dense and compact
//! samplers, their fallible resource accounting, and the seeded pseudo-random
//! number generation used by the CPU sampling paths.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    simulator::{
        dispatch::PlanBackend, fusion::StorageAllocationSummary, plan::cpu_gate_scratch,
        runtime::host,
    },
    statevector::{state_len, try_reserve_vec, Precision, ResourceEstimate},
};
use std::{
    mem::size_of,
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use super::super::compact_counts::encode_dense_sample_counts_with_entry_count;
use super::{
    launch_f32, launch_f64,
    measurement::{
        measurement_outcome_count, select_measurement_outcome, write_measurement_outcome, Shot,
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
struct ShotScratch {
    probability_count: usize,
    target_count: usize,
    classical_bytes: usize,
    gate: StorageAllocationSummary,
}

impl ShotScratch {
    fn for_circuit(
        circuit: &Circuit,
        precision: Precision,
        classical_bytes: usize,
    ) -> Result<Self, CoreError> {
        let width = circuit
            .gates()
            .iter()
            .filter_map(|gate| match gate {
                Gate::Measurement { targets, .. } => Some(targets.len()),
                _ => None,
            })
            .max();
        Ok(Self {
            probability_count: width
                .map(measurement_outcome_count)
                .transpose()?
                .unwrap_or(0),
            target_count: width.unwrap_or(0),
            classical_bytes,
            gate: cpu_gate_scratch(circuit, &PlanBackend::CpuDirect, precision)?,
        })
    }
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
        scratch: ShotScratch,
        sparse_counts_bytes: usize,
    ) -> Result<Self, CoreError> {
        let state = ResourceEstimate::for_statevector(n_qubits, precision)?;
        let required_state_bytes = state.persistent_bytes();
        let persistent_bytes = circuit_snapshot_bytes
            .checked_add(sparse_counts_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot persistent allocation sum",
            })?;
        let probability_bytes = scratch
            .probability_count
            .checked_mul(size_of::<f64>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "measurement probability scratch storage",
            })?;
        let target_bytes = scratch.target_count.checked_mul(size_of::<u32>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "measurement target storage",
            },
        )?;
        // The host probability vector lives across all gates. A marginal launch
        // also owns an f64 output and both the host and runtime target arrays.
        // Collapse reuses the runtime targets and needs only one f64 for norm.
        // Gate scratch and measurement buffers are never live together.
        let measurement_bytes = target_bytes
            .checked_mul(2)
            .and_then(|sum| sum.checked_add(probability_bytes))
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "shot temporary allocation sum",
            })?;
        let temporary_bytes = required_state_bytes
            .checked_add(probability_bytes)
            .and_then(|sum| sum.checked_add(scratch.classical_bytes))
            .and_then(|sum| sum.checked_add(size_of::<u64>()))
            .and_then(|sum| sum.checked_add(measurement_bytes.max(scratch.gate.total_bytes)))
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
                .max(probability_bytes)
                .max(target_bytes)
                .max(scratch.gate.largest_bytes)
                .max(scratch.classical_bytes)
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
        $gates:expr, $measurement:path, $state:expr, $probabilities:expr, $rng:expr, $classical:expr;
        $sample:path, $collapse:path, $apply:path
    ) => {
        try_gates($gates, &mut |gate| {
            if let $measurement { targets, cbits } = gate {
                let (outcome, descriptor) = $sample($state, targets, $probabilities, $rng)?;
                $collapse($state, descriptor, outcome)?;
                write_measurement_outcome($classical, cbits, outcome)?;
            } else {
                $apply($state, gate)?;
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
    let scratch = ShotScratch::for_circuit(circuit, precision, classical_scratch_bytes)?;
    let snapshot_required_bytes = circuit.snapshot_required_bytes()?;
    ShotResourceEstimate::checked(
        circuit.n_qubits(),
        precision,
        snapshot_required_bytes,
        scratch,
        0,
    )?;

    let circuit = circuit.try_snapshot()?;
    let snapshot_storage_bytes = circuit.snapshot_storage_bytes()?;
    let mut resource_estimate = ShotResourceEstimate::checked(
        circuit.n_qubits(),
        precision,
        snapshot_storage_bytes,
        scratch,
        0,
    )?;
    let mut probabilities = try_reserve_vec::<f64>(scratch.probability_count)?;
    probabilities.resize(scratch.probability_count, 0.0);
    let mut rng = initialize_rng(seed)?;
    let mut counts = ShotCounts::new();

    host::with_client(|client| {
        let mut record = |classical| {
            resource_estimate = increment_sparse_count(
                &mut counts,
                classical,
                circuit.n_qubits(),
                precision,
                snapshot_storage_bytes,
                scratch,
                resource_estimate,
            )?;
            Ok(())
        };
        macro_rules! run_typed {
            ($scalar:ty, $launch:path) => {{
                let mut state = Shot::<$scalar>::new(client, state_length)?;
                let apply = |s: &mut Shot<'_, $scalar>, gate: &Gate| s.apply(gate, $launch);
                try_each_shot(shots, &mut || {
                    let mut classical = try_reserve_vec::<u64>(limb_count)?;
                    classical.resize(limb_count, 0);
                    state.initialize()?;
                    execute_shot_gates!(
                        circuit.gates(), Gate::Measurement, &mut state, &mut probabilities,
                        &mut rng, &mut classical; Shot::sample, Shot::collapse, apply
                    );
                    state.finish()?;
                    record(classical)
                })
            }};
        }
        match precision {
            Precision::F32 => run_typed!(f32, launch_f32),
            Precision::F64 => run_typed!(f64, launch_f64),
        }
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
    let probabilities = super::reduction::probabilities(&state)?;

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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(64)]
fn terminal_dense_basis_update_is_checked_and_local() {
    let before: [u32; 2] = kani::any();
    let basis: usize = kani::any();
    let mut after = before;
    let outcome = increment_terminal_basis_count(&mut after, basis);

    if basis >= before.len() || before[basis] == u32::MAX {
        assert!(matches!(outcome, Err(CoreError::BackendExecutionFailed(_))));
        assert_eq!(before, after);
    } else {
        assert!(outcome.is_ok());
        assert_eq!(after[basis], before[basis] + 1);
        assert_eq!(after[1 - basis], before[1 - basis]);
    }
    kani::cover!(basis >= before.len());
    kani::cover!(basis < before.len() && before[basis] == u32::MAX);
    kani::cover!(basis == 1 && before[1] < u32::MAX);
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
    let encode_started = Instant::now();
    let (payload, payload_entry_count) = encode_dense_sample_counts_with_entry_count(
        circuit.n_qubits(),
        options.precision,
        shots,
        &result.counts,
    )?;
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

fn increment_sparse_count(
    counts: &mut ShotCounts,
    classical: Vec<u64>,
    n_qubits: usize,
    precision: Precision,
    snapshot_storage_bytes: usize,
    scratch: ShotScratch,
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
        scratch,
        sparse_counts_bytes,
    )?;
    counts.push((classical, 1));
    Ok(next_estimate)
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(2)]
fn shot_classical_storage_covers_exact_valid_positions() {
    let width: usize = kani::any();
    let result = shot_classical_limb_count(width);

    if width > usize::MAX - 63 {
        assert_eq!(result, None);
        kani::cover!(width == usize::MAX);
    } else {
        let words = result.unwrap();
        assert_eq!(words, (width >> 6) + usize::from(width & 63 != 0));

        let cbit: usize = kani::any();
        if cbit < width {
            assert!((cbit / 64) < words);
            assert!(cbit % 64 < u64::BITS as usize);
        }
        kani::cover!(width == 0 && words == 0);
        kani::cover!(width == 65 && cbit == 64 && words == 2);
        kani::cover!(width == usize::MAX - 63);
    }
}

#[cfg(kani)]
#[kani::proof]
fn next_random_stays_on_half_open_grid() {
    const GRID_SIZE: u64 = 1 << 53;
    let mut state = kani::any();
    let draw = next_random(&mut state);
    let tick = state / 2048;
    assert!(draw >= 0.0 && draw < 1.0);
    assert!(draw * GRID_SIZE as f64 == tick as f64);
    kani::cover!(tick == 0);
    kani::cover!(tick == GRID_SIZE - 1);
}

#[test]
fn next_random_excludes_one_at_maximum_state() {
    // The next state is u64::MAX, which rounds to 2^64 if cast before shifting.
    let mut state = 0x7ed0_20f1_9ac3_aeb6;
    assert_eq!(next_random(&mut state), 1.0 - f64::EPSILON / 2.0);
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(20)]
fn sparse_counts_actual_insert_or_increment() {
    let [a, b, c, d, e, f]: [u64; 6] = kani::any();
    let key1 = vec![a, b];
    let key2 = vec![c, d];
    let observed = vec![e, f];
    let same1 = a == e && b == f;
    let same2 = c == e && d == f;
    kani::assume(a != c || b != d);
    let previous1: u32 = kani::any();
    let previous2: u32 = kani::any();
    kani::assume(previous1 > 0 && previous2 > 0);
    let previous1 = previous1 as usize;
    let previous2 = previous2 as usize;
    let mut rows = vec![(key1, previous1), (key2, previous2)];
    let precision = if kani::any() {
        Precision::F32
    } else {
        Precision::F64
    };
    let scratch = ShotScratch {
        probability_count: 2,
        target_count: 1,
        classical_bytes: 16,
        gate: StorageAllocationSummary::default(),
    };
    let estimate = ShotResourceEstimate::checked(1, precision, 0, scratch, 96).unwrap();
    let next =
        increment_sparse_count(&mut rows, observed, 1, precision, 0, scratch, estimate).unwrap();
    assert_eq!(next.temporary_bytes, estimate.temporary_bytes);
    assert_eq!(rows.len(), if same1 || same2 { 2 } else { 3 });
    assert_eq!(rows[0].0.as_slice(), &[a, b]);
    assert_eq!(rows[1].0.as_slice(), &[c, d]);
    assert_eq!(rows[0].1, previous1 + usize::from(same1));
    assert_eq!(rows[1].1, previous2 + usize::from(same2));
    if !same1 && !same2 {
        assert_eq!(rows[2].0.as_slice(), &[e, f]);
        assert_eq!(rows[2].1, 1);
    }
    let sum: usize = rows.iter().map(|(_, count)| count).sum();
    assert_eq!(sum, previous1 + previous2 + 1);
    assert!(next.validate().is_ok());
    kani::cover!(same1);
    kani::cover!(same2);
    kani::cover!(!same1 && !same2);
}

#[cfg(kani)]
mod shot_control_proof {
    use super::{try_gates, write_measurement_outcome, CoreError};

    // Same fields and gate alternatives relevant to the control skeleton,
    // with fixed payloads to avoid modeling allocator and unrelated ProbeGate variants.
    enum ProbeGate {
        Measurement {
            targets: [usize; 1],
            cbits: [usize; 1],
        },
        X {
            target: usize,
        },
    }

    struct Script {
        fail_at: usize,
        phase: u8,
        outcomes: u8,
        events: u64,
    }

    impl Script {
        fn event(&mut self, step: usize, tag: u8) {
            self.events = self.events * 16 + ((4 * step) as u64) + u64::from(tag);
        }
    }

    fn sample(
        script: &mut Script,
        targets: &[usize],
        _: &mut (),
        rng: &mut u64,
    ) -> Result<(usize, usize), CoreError> {
        let step = targets[0];
        script.event(step, 1);
        *rng += 1;
        if step == script.fail_at && script.phase == 0 {
            Err(CoreError::InvalidQubitCount)
        } else {
            Ok((((script.outcomes >> step) & 1) as usize, step))
        }
    }

    fn collapse(script: &mut Script, step: usize, _: usize) -> Result<(), CoreError> {
        script.event(step, 2);
        if step == script.fail_at && script.phase == 1 {
            Err(CoreError::QubitOutOfRange(step))
        } else {
            Ok(())
        }
    }

    fn apply(script: &mut Script, gate: &ProbeGate) -> Result<(), CoreError> {
        let ProbeGate::X { target } = gate else {
            unreachable!("the probe only uses X and measurement");
        };
        script.event(*target, 3);
        if *target == script.fail_at && script.phase < 3 {
            Err(CoreError::UnsupportedCapability("shot proof gate failure"))
        } else {
            Ok(())
        }
    }

    fn execute(
        gates: &[ProbeGate],
        script: &mut Script,
        prob: &mut (),
        rng: &mut u64,
        classical: &mut [u64],
    ) -> Result<(), CoreError> {
        execute_shot_gates!(gates, ProbeGate::Measurement, script, prob, rng, classical; sample, collapse, apply);
        Ok(())
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn actual_shot_gate_control_stops_at_first_error() {
        let length: usize = usize::from(kani::any::<u8>() & 3);
        let fail_at: usize = usize::from(kani::any::<u8>() & 3);
        let phase: u8 = kani::any::<u8>() & 3;
        let operations: u8 = kani::any();
        let outcomes: u8 = kani::any();
        let [initial_low, initial_high] = kani::any();
        let mut classical: [u64; 2] = [initial_low, initial_high];
        let make_gate = |step: usize| {
            if operations & (1 << step) != 0 {
                let destination = if step == fail_at && phase == 2 {
                    128
                } else if step == 1 {
                    64
                } else {
                    0
                };
                ProbeGate::Measurement {
                    targets: [step],
                    cbits: [destination],
                }
            } else {
                ProbeGate::X { target: step }
            }
        };
        let gates = [make_gate(0), make_gate(1), make_gate(2)];
        let mut script = Script {
            outcomes,
            fail_at,
            phase,
            events: 0,
        };
        let mut rng_count = 0;
        let actual = execute(
            &gates[..length],
            &mut script,
            &mut (),
            &mut rng_count,
            &mut classical,
        );

        let failure = fail_at < length && phase != 3;
        let failed_measurement = operations & (1 << fail_at) != 0;
        let mut events = 0;
        let mut calls = 0;
        let mut expected = [initial_low, initial_high];
        for step in 0..length {
            let is_measurement = operations & (1 << step) != 0;
            let before_failure = !failure || step < fail_at;
            let on_failure = failure && step == fail_at;
            let code = (step as u64) * 4;
            if is_measurement && (before_failure || on_failure) {
                events = events * 16 + code + 1;
                calls += 1;
            }
            if is_measurement && (before_failure || (on_failure && phase > 0)) {
                events = events * 16 + code + 2;
            }
            if !is_measurement && (before_failure || on_failure) {
                events = events * 16 + code + 3;
            }
            if is_measurement && before_failure {
                let limb = usize::from(step == 1);
                // The reference replaces the least significant digit arithmetically.
                expected[limb] = (expected[limb] / 2) * 2 + u64::from((outcomes >> step) % 2);
            }
        }
        assert_eq!(script.events, events);
        assert_eq!(rng_count, calls);
        assert_eq!(classical[0], expected[0]);
        assert_eq!(classical[1], expected[1]);

        if !failure {
            assert!(actual.is_ok());
        } else if !failed_measurement {
            assert!(matches!(actual, Err(CoreError::UnsupportedCapability(_))));
        } else {
            assert!(match phase {
                0 => matches!(actual, Err(CoreError::InvalidQubitCount)),
                1 => matches!(actual, Err(CoreError::QubitOutOfRange(step)) if step == fail_at),
                2 => matches!(actual, Err(CoreError::BackendExecutionFailed(_))),
                _ => false,
            });
        }
        kani::cover!(length == 0);
        kani::cover!(length == 3 && !failure && operations & 7 == 7);
        kani::cover!(length == 3 && fail_at == 1 && phase == 0 && failed_measurement);
        kani::cover!(length == 3 && fail_at == 1 && phase == 1 && failed_measurement);
        kani::cover!(length == 3 && fail_at == 1 && phase == 2 && failed_measurement);
        kani::cover!(length == 3 && fail_at == 1 && phase == 1 && !failed_measurement);
    }
}

#[cfg(all(kani, target_pointer_width = "64"))]
#[kani::proof]
#[kani::unwind(42)]
fn shot_resources_from_independent_lifetime_byte_sums() {
    let width: usize = kani::any();
    let [snapshot, outcomes, targets, classical, rows, gate, largest]: [usize; 7] = kani::any();
    kani::assume(largest <= gate);
    let scratch = ShotScratch {
        probability_count: outcomes,
        target_count: targets,
        classical_bytes: classical,
        gate: StorageAllocationSummary {
            total_bytes: gate,
            largest_bytes: largest,
        },
    };
    let (precision, scalar): (Precision, u128) = if kani::any() {
        (Precision::F32, 4)
    } else {
        (Precision::F64, 8)
    };
    let actual = ShotResourceEstimate::checked(width, precision, snapshot, scratch, rows);
    if width >= 64 {
        assert!(matches!(actual, Err(CoreError::QubitCountTooLarge(n)) if n == width));
        kani::cover!(width == usize::MAX);
        return;
    }
    let lane = scalar * (1u128 << width);
    let state = lane * 2;
    let persistent = snapshot as u128 + rows as u128;
    let probability = 8 * outcomes as u128;
    let target = 4 * targets as u128;
    let base = state + probability + classical as u128 + 8;
    let sampling_peak = base + probability + target + target;
    let gate_peak = base + gate as u128;
    let temporary = sampling_peak.max(gate_peak);
    let max = usize::MAX as u128;
    let overflow = if lane > max {
        Some("state_len * scalar_bytes")
    } else if state > max {
        Some("state_len * logical_element_bytes")
    } else if persistent > max {
        Some("shot persistent allocation sum")
    } else if probability > max {
        Some("measurement probability scratch storage")
    } else if target > max {
        Some("measurement target storage")
    } else if temporary > max {
        Some("shot temporary allocation sum")
    } else if persistent + temporary > max {
        Some("shot persistent bytes + temporary bytes")
    } else {
        None
    };
    kani::cover!(lane <= max && state > max);
    kani::cover!(state <= max && persistent > max && temporary > max);
    kani::cover!(state <= max && persistent <= max && probability > max);
    kani::cover!(state <= max && persistent <= max && probability <= max && target > max);
    kani::cover!(
        state <= max && persistent <= max && base <= max && sampling_peak > max && gate_peak <= max
    );
    kani::cover!(state <= max && persistent <= max && sampling_peak <= max && gate_peak > max);
    kani::cover!(
        state <= max && persistent <= max && temporary <= max && persistent + temporary > max
    );
    if let Some(wanted) = overflow {
        assert!(
            matches!(actual, Err(CoreError::ResourceSizeOverflow { operation }) if operation == wanted)
        );
    } else {
        let a = actual.unwrap();
        let allocations = [
            lane,
            snapshot as u128,
            probability,
            target,
            largest as u128,
            classical as u128,
            rows as u128,
        ];
        assert_eq!(a.required_state_bytes as u128, state);
        assert_eq!(a.persistent_bytes as u128, persistent);
        assert_eq!(a.temporary_bytes as u128, temporary);
        assert_eq!(a.estimated_peak_bytes as u128, persistent + temporary);
        assert_eq!(
            a.single_allocation_bytes as u128,
            allocations.into_iter().max().unwrap()
        );
        assert!(a.validate().is_ok());
        kani::cover!(
            rows > snapshot
                && rows > classical
                && rows > largest
                && rows as u128 > lane.max(probability).max(target)
        );
        kani::cover!(sampling_peak > gate_peak && probability == a.single_allocation_bytes as u128);
        kani::cover!(gate_peak > sampling_peak && largest == a.single_allocation_bytes);
    }
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(17)] // Compare two u64 values bytewise and exit memcmp.
fn cpu_shot_basis_initialization_matches_one_qubit() {
    use crate::kernels::measurement::initialize_amplitude;
    let mut re32 = [f32::NAN; 2];
    let mut im32 = [f32::NAN; 2];
    let mut re64 = [f64::NAN; 2];
    let mut im64 = [f64::NAN; 2];
    for index in 0..2 {
        initialize_amplitude(&mut re32, &mut im32, index, 2);
        initialize_amplitude(&mut re64, &mut im64, index, 2);
    }
    assert_eq!(re32.map(f32::to_bits), [1.0f32.to_bits(), 0]);
    assert_eq!(im32.map(f32::to_bits), [0; 2]);
    assert_eq!(re64.map(f64::to_bits), [1.0f64.to_bits(), 0]);
    assert_eq!(im64.map(f64::to_bits), [0; 2]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::CircuitBuilder;

    #[test]
    fn shot_scratch_counts_host_and_runtime_measurement_buffers() -> Result<(), CoreError> {
        let mut builder = CircuitBuilder::new_with_clbits(3, 3)?;
        builder.measure(vec![2, 0, 1], vec![0, 1, 2])?;
        builder.measure(vec![0], vec![0])?;
        let circuit = builder.build()?;
        for precision in [Precision::F32, Precision::F64] {
            let scratch = ShotScratch::for_circuit(&circuit, precision, 8)?;
            let estimate = ShotResourceEstimate::checked(3, precision, 0, scratch, 0)?;
            let state = 2 * 8 * precision.scalar_bytes();
            let probabilities = 8 * size_of::<f64>();
            let indices = 3 * size_of::<u32>();
            assert_eq!(
                estimate.temporary_bytes,
                state + 2 * probabilities + 2 * indices + 8 + 8
            );
            assert_eq!(estimate.single_allocation_bytes, probabilities);
        }
        Ok(())
    }

    #[test]
    fn shot_scratch_keeps_host_probabilities_during_wide_unitaries() -> Result<(), CoreError> {
        let mut builder = CircuitBuilder::new_with_clbits(3, 1)?;
        let mut identity = [0.0; 64];
        for i in 0..8 {
            identity[9 * i] = 1.0;
        }
        builder.unitary_matrix(&[2, 1, 0], &identity, &[0.0; 64])?;
        builder.measure(vec![1], vec![0])?;
        let circuit = builder.build()?;
        for precision in [Precision::F32, Precision::F64] {
            let scratch = ShotScratch::for_circuit(&circuit, precision, 8)?;
            let estimate = ShotResourceEstimate::checked(3, precision, 0, scratch, 0)?;
            let state = 2 * 8 * precision.scalar_bytes();
            let matrix = 64 * precision.scalar_bytes();
            let masks = 4 * 3 * size_of::<u32>();
            assert_eq!(
                estimate.temporary_bytes,
                2 * state + 3 * matrix + masks + 2 * size_of::<f64>() + 8 + 8
            );
            assert_eq!(estimate.single_allocation_bytes, matrix);
        }
        Ok(())
    }

    #[test]
    fn seeded_measurements_keep_cpu_draw_order_across_shots() -> Result<(), CoreError> {
        let mut builder = CircuitBuilder::new_with_clbits(1, 2)?;
        builder.h(0)?;
        builder.measure(vec![0], vec![0])?;
        builder.h(0)?;
        builder.measure(vec![0], vec![1])?;
        let circuit = builder.build()?;
        // Each draw consumes the high bit of the next CPU LCG word.
        let expected = vec![(vec![0], 6), (vec![2], 7), (vec![3], 13), (vec![1], 6)];
        for precision in [Precision::F32, Precision::F64] {
            assert_eq!(run_shots(&circuit, 32, precision, Some(7))?, expected);
        }
        Ok(())
    }
}
