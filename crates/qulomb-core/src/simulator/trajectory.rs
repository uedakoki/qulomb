//! QURI-independent stochastic trajectories for native bridges.
//!
//! Each shot starts from the caller's pure initial state. Ordered Kraus
//! applications select and normalize one branch on the selected backend.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    simulator::{
        cpu::{apply_gate_f32, apply_gate_f64, initialize_rng, next_random},
        density::{validate_kraus_channel_values, KrausChannel},
        plan::ValidatedInitialState,
        reduction::CompensatedSum,
        InitialState, PlanBackendKind, RunOptions,
    },
    statevector::{state_len, try_reserve_vec, Precision, StateVector, StateVectorPartsMut},
};
use std::mem::size_of;

/// Apply a QURI-independent Kraus channel after the given number of gates.
///
/// Applications at the same boundary are applied in request order.
#[derive(Debug, Clone, Copy)]
pub struct StochasticApplication<'a> {
    after_gate: usize,
    channel: &'a KrausChannel,
}

impl<'a> StochasticApplication<'a> {
    /// Schedule `channel` after `after_gate` circuit gates.
    #[must_use]
    pub const fn new(after_gate: usize, channel: &'a KrausChannel) -> Self {
        Self {
            after_gate,
            channel,
        }
    }

    /// Return the number of preceding circuit gates.
    #[must_use]
    pub const fn after_gate(self) -> usize {
        self.after_gate
    }

    /// Return the applied channel.
    #[must_use]
    pub const fn channel(self) -> &'a KrausChannel {
        self.channel
    }
}

/// QURI-independent input for native stochastic trajectory sampling.
pub struct StochasticRequest<'a> {
    /// Immutable circuit to execute for each shot.
    pub circuit: &'a Circuit,
    /// CPU precision and run-scoped pure initial state.
    pub options: RunOptions<'a>,
    /// Ordered Kraus applications at circuit gate boundaries.
    pub applications: &'a [StochasticApplication<'a>],
    /// Requested number of shots, checked against the host index width.
    pub shots: u64,
    /// Optional seed; equal seeds reproduce the same request on the same backend.
    pub seed: Option<u64>,
}

/// Sparse, state-index-ordered terminal outcome counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StochasticResult {
    counts: Vec<(u64, u64)>,
}

impl StochasticResult {
    #[cfg(any(feature = "metal", feature = "cuda"))]
    pub(super) fn from_counts(counts: Vec<(u64, u64)>) -> Self {
        Self { counts }
    }

    /// Return nonzero counts by little-endian computational basis index.
    #[must_use]
    pub fn counts(&self) -> &[(u64, u64)] {
        &self.counts
    }

    /// Consume the result and return its count buffer.
    #[must_use]
    pub fn into_counts(self) -> Vec<(u64, u64)> {
        self.counts
    }
}

/// Execute independent CPU trajectories and aggregate terminal outcomes.
///
/// Zero shots return an empty result before validating or allocating from the
/// circuit, state, applications, or random source. Positive shot requests
/// validate every non-unitary payload at the selected precision.
///
/// # Errors
///
/// Returns an error for an unrepresentable shot count, invalid circuit or
/// initial state, invalid channel payload or ordering, unsupported
/// mid-circuit measurement, checked-size overflow, allocation failure, or
/// invalid runtime probabilities.
pub fn run_cpu(request: StochasticRequest<'_>) -> Result<StochasticResult, CoreError> {
    if request.shots == 0 {
        return Ok(StochasticResult { counts: Vec::new() });
    }
    let shots = usize::try_from(request.shots).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "trajectory shot count conversion",
    })?;

    let len = validate_request(&request, PlanBackendKind::CpuDirect)?;

    let max_operator_count = request
        .applications
        .iter()
        .map(|application| application.channel.operators().len())
        .max()
        .unwrap_or(0);
    let max_count_entries = shots.min(len);
    let state_bytes = len
        .checked_mul(request.options.precision.logical_element_bytes())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "trajectory statevector bytes",
        })?;
    let probability_bytes =
        checked_bytes::<f64>(max_operator_count, "trajectory branch probabilities")?;
    let result_bytes = checked_bytes::<(u64, u64)>(max_count_entries, "trajectory result counts")?;
    state_bytes
        .checked_mul(2)
        .and_then(|bytes| bytes.checked_add(probability_bytes))
        .and_then(|bytes| bytes.checked_add(result_bytes))
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "trajectory peak bytes",
        })?;

    let mut state = StateVector::try_zero_with_validated_len(len, request.options.precision)?;
    let mut scratch = StateVector::try_zero_with_validated_len(len, request.options.precision)?;
    let mut branch_probabilities = try_reserve_vec::<f64>(max_operator_count)?;
    branch_probabilities.resize(max_operator_count, 0.0);
    let mut counts = Vec::new();
    let mut rng = initialize_rng(request.seed)?;

    for _ in 0..shots {
        initialize_state(&mut state, request.options.initial_state)?;
        let mut application_index = 0usize;
        for boundary in 0..=request.circuit.gates().len() {
            while let Some(application) = request.applications.get(application_index) {
                if application.after_gate != boundary {
                    break;
                }
                apply_channel(
                    &mut state,
                    &mut scratch,
                    &mut branch_probabilities,
                    application.channel,
                    request.options.precision,
                    &mut rng,
                )?;
                application_index += 1;
            }
            if let Some(gate) = request.circuit.gates().get(boundary) {
                match state.parts_mut() {
                    StateVectorPartsMut::F32 { re, im } => apply_gate_f32(re, im, gate)?,
                    StateVectorPartsMut::F64 { re, im } => apply_gate_f64(re, im, gate)?,
                }
            }
        }
        let outcome = terminal_outcome(&state, &mut rng)?;
        increment_count(&mut counts, outcome)?;
    }
    Ok(StochasticResult { counts })
}

/// Execute an explicit CUDA f32 trajectory request for native bridges.
///
/// The function is hidden from generated documentation because CUDA remains an
/// opt-in backend, while the native Python bridge must cross the crate boundary.
/// It never falls back to CPU or Metal.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn run_cuda(request: StochasticRequest<'_>) -> Result<StochasticResult, CoreError> {
    crate::simulator::runtime::run_cuda_trajectory(request)
}

/// Validate shared trajectory inputs before backend allocation or execution.
pub(super) fn validate_request(
    request: &StochasticRequest<'_>,
    backend: PlanBackendKind,
) -> Result<usize, CoreError> {
    request.circuit.validate()?;
    let len = state_len(request.circuit.n_qubits())?;
    ValidatedInitialState::validate(request.options, backend, len)?;
    validate_applications(request, request.circuit.n_qubits())?;
    if request
        .circuit
        .gates()
        .iter()
        .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Err(CoreError::UnsupportedCapability(
            "stochastic trajectories do not support mid-circuit measurement",
        ));
    }
    Ok(len)
}

fn validate_applications(
    request: &StochasticRequest<'_>,
    n_qubits: usize,
) -> Result<(), CoreError> {
    let mut previous_boundary = 0;
    for application in request.applications {
        if application.after_gate > request.circuit.gates().len() {
            return Err(CoreError::InvalidInput(
                "stochastic application boundary exceeds circuit gate count",
            ));
        }
        if application.after_gate < previous_boundary {
            return Err(CoreError::InvalidInput(
                "stochastic applications must be ordered by gate boundary",
            ));
        }
        previous_boundary = application.after_gate;
        let channel = application.channel;
        validate_kraus_channel_values(
            n_qubits,
            channel.targets(),
            channel.operators().len(),
            channel.dimension(),
            request.options.precision,
            |operator, row, column| {
                let index = row * channel.dimension() + column;
                (
                    channel.operators()[operator].real()[index],
                    channel.operators()[operator].imaginary()[index],
                )
            },
        )?;
    }
    Ok(())
}

fn initialize_state(state: &mut StateVector, initial: InitialState<'_>) -> Result<(), CoreError> {
    match state.parts_mut() {
        StateVectorPartsMut::F32 { re, im } => {
            re.fill(0.0);
            im.fill(0.0);
            match initial {
                InitialState::Zero => re[0] = 1.0,
                InitialState::Basis(index) => re[index] = 1.0,
                InitialState::F32StateVector {
                    re: source_re,
                    im: source_im,
                } => {
                    re.copy_from_slice(source_re);
                    im.copy_from_slice(source_im);
                }
                InitialState::F64StateVector { .. } => {
                    return Err(CoreError::BackendExecutionFailed(
                        "validated f32 trajectory has f64 initial state".to_owned(),
                    ));
                }
            }
        }
        StateVectorPartsMut::F64 { re, im } => {
            re.fill(0.0);
            im.fill(0.0);
            match initial {
                InitialState::Zero => re[0] = 1.0,
                InitialState::Basis(index) => re[index] = 1.0,
                InitialState::F64StateVector {
                    re: source_re,
                    im: source_im,
                } => {
                    re.copy_from_slice(source_re);
                    im.copy_from_slice(source_im);
                }
                InitialState::F32StateVector { .. } => {
                    return Err(CoreError::BackendExecutionFailed(
                        "validated f64 trajectory has f32 initial state".to_owned(),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn apply_channel(
    state: &mut StateVector,
    scratch: &mut StateVector,
    probabilities: &mut [f64],
    channel: &KrausChannel,
    precision: Precision,
    rng: &mut u64,
) -> Result<(), CoreError> {
    let operator_count = channel.operators().len();
    let probabilities = probabilities.get_mut(..operator_count).ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "trajectory branch probability scratch is smaller than planned".to_owned(),
        )
    })?;
    match (precision, state.parts_mut(), scratch.parts_mut()) {
        (
            Precision::F32,
            StateVectorPartsMut::F32 { re, im },
            StateVectorPartsMut::F32 {
                re: out_re,
                im: out_im,
            },
        ) => {
            for (operator, probability) in probabilities.iter_mut().enumerate() {
                *probability = apply_kraus_f32(re, im, out_re, out_im, channel, operator)?;
            }
        }
        (
            Precision::F64,
            StateVectorPartsMut::F64 { re, im },
            StateVectorPartsMut::F64 {
                re: out_re,
                im: out_im,
            },
        ) => {
            for (operator, probability) in probabilities.iter_mut().enumerate() {
                *probability = apply_kraus_f64(re, im, out_re, out_im, channel, operator)?;
            }
        }
        _ => {
            return Err(CoreError::BackendExecutionFailed(
                "trajectory state precision changed during execution".to_owned(),
            ));
        }
    }
    let selected = select_branch(probabilities, rng)?;
    match (precision, state.parts_mut(), scratch.parts_mut()) {
        (
            Precision::F32,
            StateVectorPartsMut::F32 { re, im },
            StateVectorPartsMut::F32 {
                re: out_re,
                im: out_im,
            },
        ) => {
            let norm = apply_kraus_f32(re, im, out_re, out_im, channel, selected)?;
            normalize_f32(out_re, out_im, norm)?;
            re.copy_from_slice(out_re);
            im.copy_from_slice(out_im);
        }
        (
            Precision::F64,
            StateVectorPartsMut::F64 { re, im },
            StateVectorPartsMut::F64 {
                re: out_re,
                im: out_im,
            },
        ) => {
            let norm = apply_kraus_f64(re, im, out_re, out_im, channel, selected)?;
            normalize_f64(out_re, out_im, norm)?;
            re.copy_from_slice(out_re);
            im.copy_from_slice(out_im);
        }
        _ => {
            return Err(CoreError::BackendExecutionFailed(
                "trajectory state precision changed during execution".to_owned(),
            ));
        }
    }
    Ok(())
}

fn apply_kraus_f32(
    re: &[f32],
    im: &[f32],
    out_re: &mut [f32],
    out_im: &mut [f32],
    channel: &KrausChannel,
    operator_index: usize,
) -> Result<f64, CoreError> {
    out_re.fill(0.0);
    out_im.fill(0.0);
    let operator = &channel.operators()[operator_index];
    let targets = channel.targets();
    let dimension = channel.dimension();
    let mut norm = CompensatedSum::default();
    for base in 0..re.len() {
        if targets
            .iter()
            .any(|target| (base & (1usize << target)) != 0)
        {
            continue;
        }
        for row in 0..dimension {
            let mut result_re = 0.0f32;
            let mut result_im = 0.0f32;
            for column in 0..dimension {
                let input_index = local_state_index(base, column, targets);
                let matrix_index = row * dimension + column;
                let matrix_re = operator.real()[matrix_index] as f32;
                let matrix_im = operator.imaginary()[matrix_index] as f32;
                result_re += matrix_re * re[input_index] - matrix_im * im[input_index];
                result_im += matrix_re * im[input_index] + matrix_im * re[input_index];
            }
            let output_index = local_state_index(base, row, targets);
            out_re[output_index] = result_re;
            out_im[output_index] = result_im;
            norm.add(
                f64::from(result_re) * f64::from(result_re)
                    + f64::from(result_im) * f64::from(result_im),
            );
        }
    }
    let norm = norm.finish();
    if !norm.is_finite() || norm < 0.0 {
        return Err(invalid_branch_probability());
    }
    Ok(norm)
}

fn apply_kraus_f64(
    re: &[f64],
    im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    channel: &KrausChannel,
    operator_index: usize,
) -> Result<f64, CoreError> {
    out_re.fill(0.0);
    out_im.fill(0.0);
    let operator = &channel.operators()[operator_index];
    let targets = channel.targets();
    let dimension = channel.dimension();
    let mut norm = CompensatedSum::default();
    for base in 0..re.len() {
        if targets
            .iter()
            .any(|target| (base & (1usize << target)) != 0)
        {
            continue;
        }
        for row in 0..dimension {
            let mut result_re = 0.0;
            let mut result_im = 0.0;
            for column in 0..dimension {
                let input_index = local_state_index(base, column, targets);
                let matrix_index = row * dimension + column;
                let matrix_re = operator.real()[matrix_index];
                let matrix_im = operator.imaginary()[matrix_index];
                result_re += matrix_re * re[input_index] - matrix_im * im[input_index];
                result_im += matrix_re * im[input_index] + matrix_im * re[input_index];
            }
            let output_index = local_state_index(base, row, targets);
            out_re[output_index] = result_re;
            out_im[output_index] = result_im;
            norm.add(result_re * result_re + result_im * result_im);
        }
    }
    let norm = norm.finish();
    if !norm.is_finite() || norm < 0.0 {
        return Err(invalid_branch_probability());
    }
    Ok(norm)
}

fn local_state_index(base: usize, local: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(base, |index, (bit, target)| {
            index | (((local >> bit) & 1) << target)
        })
}

fn normalize_f32(re: &mut [f32], im: &mut [f32], norm: f64) -> Result<(), CoreError> {
    if !norm.is_finite() || norm <= 0.0 {
        return Err(invalid_branch_probability());
    }
    let scale = norm.sqrt().recip();
    for (real, imaginary) in re.iter_mut().zip(im) {
        *real = (f64::from(*real) * scale) as f32;
        *imaginary = (f64::from(*imaginary) * scale) as f32;
    }
    Ok(())
}

fn normalize_f64(re: &mut [f64], im: &mut [f64], norm: f64) -> Result<(), CoreError> {
    if !norm.is_finite() || norm <= 0.0 {
        return Err(invalid_branch_probability());
    }
    let scale = norm.sqrt().recip();
    for (real, imaginary) in re.iter_mut().zip(im) {
        *real *= scale;
        *imaginary *= scale;
    }
    Ok(())
}

pub(super) fn select_branch(probabilities: &[f64], rng: &mut u64) -> Result<usize, CoreError> {
    let mut total = CompensatedSum::default();
    for &probability in probabilities {
        if !probability.is_finite() || probability < 0.0 {
            return Err(invalid_branch_probability());
        }
        total.add(probability);
    }
    let total = total.finish();
    if !total.is_finite() || total <= 0.0 {
        return Err(invalid_branch_probability());
    }
    let mut threshold = next_random(rng) * total;
    let mut last_positive = None;
    for (branch, probability) in probabilities.iter().copied().enumerate() {
        if probability > 0.0 {
            last_positive = Some(branch);
            if threshold < probability {
                return Ok(branch);
            }
        }
        threshold -= probability;
    }
    last_positive.ok_or_else(invalid_branch_probability)
}

fn sample_terminal_f32(re: &[f32], im: &[f32], rng: &mut u64) -> Result<usize, CoreError> {
    sample_terminal(re.len(), rng, |index| {
        f64::from(re[index]) * f64::from(re[index]) + f64::from(im[index]) * f64::from(im[index])
    })
}

fn sample_terminal_f64(re: &[f64], im: &[f64], rng: &mut u64) -> Result<usize, CoreError> {
    sample_terminal(re.len(), rng, |index| {
        re[index] * re[index] + im[index] * im[index]
    })
}

fn sample_terminal(
    len: usize,
    rng: &mut u64,
    mut probability: impl FnMut(usize) -> f64,
) -> Result<usize, CoreError> {
    let mut total = CompensatedSum::default();
    for index in 0..len {
        let value = probability(index);
        if !value.is_finite() || value < 0.0 {
            return Err(CoreError::BackendExecutionFailed(
                "trajectory terminal probabilities are invalid".to_owned(),
            ));
        }
        total.add(value);
    }
    let total = total.finish();
    if !total.is_finite() || total <= 0.0 {
        return Err(CoreError::BackendExecutionFailed(
            "trajectory terminal probability mass is not positive and finite".to_owned(),
        ));
    }
    let mut threshold = next_random(rng) * total;
    let mut last_positive = None;
    for index in 0..len {
        let value = probability(index);
        if value > 0.0 {
            last_positive = Some(index);
            if threshold < value {
                return Ok(index);
            }
        }
        threshold -= value;
    }
    last_positive.ok_or_else(|| {
        CoreError::BackendExecutionFailed(
            "trajectory terminal distribution has no positive outcome".to_owned(),
        )
    })
}

fn terminal_outcome(state: &StateVector, rng: &mut u64) -> Result<u64, CoreError> {
    let outcome = match state.parts() {
        crate::statevector::StateVectorParts::F32 { re, im } => sample_terminal_f32(re, im, rng)?,
        crate::statevector::StateVectorParts::F64 { re, im } => sample_terminal_f64(re, im, rng)?,
    };
    u64::try_from(outcome).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "trajectory terminal basis index conversion",
    })
}

fn increment_count(counts: &mut Vec<(u64, u64)>, outcome: u64) -> Result<(), CoreError> {
    match counts.binary_search_by_key(&outcome, |(index, _)| *index) {
        Ok(position) => {
            counts[position].1 = counts[position].1.checked_add(1).ok_or_else(|| {
                CoreError::BackendExecutionFailed("trajectory count overflowed u64".to_owned())
            })?;
        }
        Err(position) => {
            let requested_entries =
                counts
                    .len()
                    .checked_add(1)
                    .ok_or(CoreError::ResourceSizeOverflow {
                        operation: "trajectory result entry count",
                    })?;
            let requested_bytes =
                checked_bytes::<(u64, u64)>(requested_entries, "trajectory result counts")?;
            counts
                .try_reserve_exact(1)
                .map_err(|error| CoreError::ResourceAllocationFailed {
                    requested_bytes,
                    message: error.to_string(),
                })?;
            counts.insert(position, (outcome, 1));
        }
    }
    Ok(())
}

fn checked_bytes<T>(len: usize, operation: &'static str) -> Result<usize, CoreError> {
    len.checked_mul(size_of::<T>())
        .ok_or(CoreError::ResourceSizeOverflow { operation })
}

fn invalid_branch_probability() -> CoreError {
    CoreError::BackendExecutionFailed(
        "trajectory branch probability mass is zero or invalid".to_owned(),
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::{circuit::CircuitBuilder, simulator::density::KrausOperator};

    #[test]
    fn applies_single_branch_before_first_gate_for_one_cpu_shot() {
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let x = KrausOperator::new(vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]).unwrap();
        let channel = KrausChannel::new(vec![0], vec![x]).unwrap();
        let applications = [StochasticApplication::new(0, &channel)];
        let result = run_cpu(StochasticRequest {
            circuit: &circuit,
            options: RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            applications: &applications,
            shots: 1,
            seed: Some(7),
        })
        .unwrap();

        assert_eq!(result.counts(), &[(1, 1)]);
    }

    #[test]
    fn preserves_same_boundary_application_order() {
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let x = KrausChannel::new(
            vec![0],
            vec![KrausOperator::new(vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]).unwrap()],
        )
        .unwrap();
        let reset = KrausChannel::new(
            vec![0],
            vec![
                KrausOperator::new(vec![1.0, 0.0, 0.0, 0.0], vec![0.0; 4]).unwrap(),
                KrausOperator::new(vec![0.0, 1.0, 0.0, 0.0], vec![0.0; 4]).unwrap(),
            ],
        )
        .unwrap();
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        };
        let x_then_reset = [
            StochasticApplication::new(0, &x),
            StochasticApplication::new(0, &reset),
        ];
        let reset_then_x = [
            StochasticApplication::new(0, &reset),
            StochasticApplication::new(0, &x),
        ];

        let first = run_cpu(StochasticRequest {
            circuit: &circuit,
            options,
            applications: &x_then_reset,
            shots: 1,
            seed: Some(19),
        })
        .unwrap();
        let second = run_cpu(StochasticRequest {
            circuit: &circuit,
            options,
            applications: &reset_then_x,
            shots: 1,
            seed: Some(19),
        })
        .unwrap();

        assert_eq!(first.counts(), &[(0, 1)]);
        assert_eq!(second.counts(), &[(1, 1)]);
    }

    #[test]
    fn samples_branches_and_restarts_each_f32_and_f64_shot() {
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let channel = amplitude_damping(0.25);
        let applications = [StochasticApplication::new(0, &channel)];
        let shots = 2048;
        for precision in [Precision::F32, Precision::F64] {
            let request = || StochasticRequest {
                circuit: &circuit,
                options: RunOptions {
                    precision,
                    initial_state: InitialState::Basis(1),
                },
                applications: &applications,
                shots,
                seed: Some(43),
            };
            let result = run_cpu(request()).unwrap();
            assert_eq!(
                result.counts().iter().map(|(_, count)| count).sum::<u64>(),
                shots
            );
            let reset_count = result
                .counts()
                .iter()
                .find_map(|(index, count)| (*index == 0).then_some(*count))
                .unwrap_or(0);
            assert!(
                (400..=624).contains(&reset_count),
                "precision={precision:?}, count={reset_count}"
            );
            assert_eq!(run_cpu(request()).unwrap(), result);
        }
    }

    #[test]
    fn zero_shots_return_before_channel_validation() {
        let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
        let non_trace_preserving = KrausChannel::new(
            vec![0],
            vec![KrausOperator::new(vec![0.5, 0.0, 0.0, 0.5], vec![0.0; 4]).unwrap()],
        )
        .unwrap();
        let applications = [StochasticApplication::new(2, &non_trace_preserving)];

        let result = run_cpu(StochasticRequest {
            circuit: &circuit,
            options: RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            applications: &applications,
            shots: 0,
            seed: None,
        })
        .unwrap();

        assert!(result.counts().is_empty());
    }

    #[test]
    fn rejects_invalid_target_and_out_of_order_applications() {
        let mut builder = CircuitBuilder::new(1).unwrap();
        builder.h(0).unwrap();
        let circuit = builder.build().unwrap();
        let x = KrausChannel::new(
            vec![0],
            vec![KrausOperator::new(vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]).unwrap()],
        )
        .unwrap();
        let out_of_range = KrausChannel::new(
            vec![1],
            vec![KrausOperator::new(vec![1.0, 0.0, 0.0, 1.0], vec![0.0; 4]).unwrap()],
        )
        .unwrap();
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        };
        let bad_target = [StochasticApplication::new(0, &out_of_range)];
        assert_eq!(
            run_cpu(StochasticRequest {
                circuit: &circuit,
                options,
                applications: &bad_target,
                shots: 1,
                seed: Some(3),
            }),
            Err(CoreError::QubitOutOfRange(1))
        );

        let bad_order = [
            StochasticApplication::new(1, &x),
            StochasticApplication::new(0, &x),
        ];
        assert_eq!(
            run_cpu(StochasticRequest {
                circuit: &circuit,
                options,
                applications: &bad_order,
                shots: 1,
                seed: Some(3),
            }),
            Err(CoreError::InvalidInput(
                "stochastic applications must be ordered by gate boundary"
            ))
        );
    }

    fn amplitude_damping(probability: f64) -> KrausChannel {
        let no_jump = KrausOperator::new(
            vec![1.0, 0.0, 0.0, (1.0 - probability).sqrt()],
            vec![0.0; 4],
        )
        .unwrap();
        let jump =
            KrausOperator::new(vec![0.0, probability.sqrt(), 0.0, 0.0], vec![0.0; 4]).unwrap();
        KrausChannel::new(vec![0], vec![no_jump, jump]).unwrap()
    }
}
