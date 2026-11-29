//! CPU execution for exact mixed-state requests.
//!
//! This module accepts QURI-neutral Kraus operators and a gate-boundary
//! schedule. It keeps the density matrix private and returns only requested
//! reductions.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, Pauli},
    simulator::{InitialState, RunOptions},
    statevector::{state_len, try_reserve_vec, LogicalIndexLanes, Precision},
};

/// One row-major complex matrix used in a Kraus representation.
///
/// Real and imaginary components are supplied separately as f64; the matrix
/// dimension is checked when the operator is added to a `KrausChannel`.
#[derive(Debug, Clone, PartialEq)]
pub struct KrausOperator {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl KrausOperator {
    /// Create a Kraus matrix from row-major real and imaginary components.
    ///
    /// # Errors
    ///
    /// Returns `CoreError::InvalidInput` when the parts have different lengths,
    /// are empty, do not form a square matrix, or contain non-finite values.
    pub fn new(re: Vec<f64>, im: Vec<f64>) -> Result<Self, CoreError> {
        if re.is_empty() || re.len() != im.len() || square_dimension(re.len()).is_none() {
            return Err(CoreError::InvalidInput(
                "Kraus matrix parts must have equal non-empty square shapes",
            ));
        }
        if re.iter().chain(&im).any(|value| !value.is_finite()) {
            return Err(CoreError::InvalidInput(
                "Kraus matrix values must be finite",
            ));
        }
        Ok(Self { re, im })
    }

    /// Return the row-major real matrix components.
    #[must_use]
    pub fn real(&self) -> &[f64] {
        &self.re
    }

    /// Return the row-major imaginary matrix components.
    #[must_use]
    pub fn imaginary(&self) -> &[f64] {
        &self.im
    }
}

/// A channel represented by generic Kraus matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct KrausChannel {
    targets: Vec<usize>,
    operators: Vec<KrausOperator>,
    dimension: usize,
}

impl KrausChannel {
    /// Create a channel acting on targets in the supplied order.
    ///
    /// Local matrix basis bit i corresponds to targets[i]. Matrices are
    /// row-major and must have shape `2^targets.len()` × `2^targets.len()`.
    /// Trace preservation is validated by `run_cpu` after conversion to the
    /// selected precision.
    ///
    /// # Errors
    ///
    /// Returns `CoreError::InvalidInput` when targets are empty or repeated,
    /// operators are empty or have the wrong shape.
    pub fn new(targets: Vec<usize>, operators: Vec<KrausOperator>) -> Result<Self, CoreError> {
        if targets.is_empty() {
            return Err(CoreError::InvalidInput(
                "Kraus channel requires at least one target",
            ));
        }
        for (index, target) in targets.iter().enumerate() {
            if targets[..index].contains(target) {
                return Err(CoreError::InvalidInput(
                    "Kraus channel targets must be unique",
                ));
            }
        }
        if operators.is_empty() {
            return Err(CoreError::InvalidInput(
                "Kraus channel requires at least one operator",
            ));
        }
        let dimension = state_len(targets.len())?;
        let matrix_len =
            dimension
                .checked_mul(dimension)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "Kraus matrix dimension squared",
                })?;
        if operators
            .iter()
            .any(|operator| operator.re.len() != matrix_len || operator.im.len() != matrix_len)
        {
            return Err(CoreError::InvalidInput(
                "Kraus matrix shape must match the channel target count",
            ));
        }
        Ok(Self {
            targets,
            operators,
            dimension,
        })
    }

    /// Return channel targets in local matrix bit order.
    #[must_use]
    pub fn targets(&self) -> &[usize] {
        &self.targets
    }

    /// Return the channel's Kraus operators in summation order.
    #[must_use]
    pub fn operators(&self) -> &[KrausOperator] {
        &self.operators
    }

    /// Return the local matrix dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }
}

/// Apply a channel after the given number of circuit gates have executed.
#[derive(Debug, Clone, Copy)]
pub struct DensityChannelApplication<'a> {
    after_gate: usize,
    channel: &'a KrausChannel,
}

impl<'a> DensityChannelApplication<'a> {
    /// Schedule a channel after `after_gate` circuit gates.
    ///
    /// Zero applies before the first gate; a value equal to the circuit gate
    /// count applies after the final gate. Applications at the same boundary
    /// run in slice order.
    #[must_use]
    pub const fn new(after_gate: usize, channel: &'a KrausChannel) -> Self {
        Self {
            after_gate,
            channel,
        }
    }

    /// Return the number of circuit gates preceding this application.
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

/// Reductions to compute from a density-matrix execution.
#[derive(Debug, Clone, Copy)]
pub enum DensityOutputRequest<'a> {
    /// Return all computational-basis diagonal probabilities.
    DiagonalProbabilities,
    /// Return expectations for the supplied Pauli terms. An empty term is identity.
    PauliExpectations(&'a [Vec<(Pauli, usize)>]),
    /// Return both diagonal probabilities and Pauli expectations.
    ProbabilitiesAndPauliExpectations(&'a [Vec<(Pauli, usize)>]),
}

/// Results requested from a density-matrix execution.
///
/// The full density matrix remains private and is never read back.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityResult {
    trace: f64,
    probabilities: Option<Vec<f64>>,
    pauli_expectations: Vec<f64>,
}

impl DensityResult {
    pub(crate) fn from_parts(
        trace: f64,
        probabilities: Option<Vec<f64>>,
        pauli_expectations: Vec<f64>,
    ) -> Self {
        Self {
            trace,
            probabilities,
            pauli_expectations,
        }
    }

    /// Return the final density-matrix trace.
    #[must_use]
    pub const fn trace(&self) -> f64 {
        self.trace
    }

    /// Return the computational-basis diagonal probabilities when requested.
    #[must_use]
    pub fn diagonal_probabilities(&self) -> Option<&[f64]> {
        self.probabilities.as_deref()
    }

    /// Return Pauli expectations in the request order.
    #[must_use]
    pub fn pauli_expectations(&self) -> &[f64] {
        &self.pauli_expectations
    }

    /// Consume the result and return its output buffers for ownership transfer.
    #[must_use]
    pub fn into_parts(self) -> (f64, Option<Vec<f64>>, Vec<f64>) {
        (self.trace, self.probabilities, self.pauli_expectations)
    }
}

/// QURI-independent input for exact CPU density-matrix execution.
pub struct DensityRequest<'a> {
    /// Immutable circuit to execute.
    pub circuit: &'a Circuit,
    /// CPU precision and run-scoped pure initial state.
    pub options: RunOptions<'a>,
    /// Ordered Kraus channel applications at circuit gate boundaries.
    pub channel_applications: &'a [DensityChannelApplication<'a>],
    /// Reductions to return without exposing the density matrix.
    pub output: DensityOutputRequest<'a>,
    /// Optional maximum estimated live bytes; None has no caller budget.
    pub max_memory_bytes: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct DensityResourceEstimate {
    matrix_elements: usize,
    peak_bytes: usize,
    channel_scratch_elements: usize,
}

struct F32Matrix {
    re: Vec<f32>,
    im: Vec<f32>,
}

struct F64Matrix {
    re: Vec<f64>,
    im: Vec<f64>,
}

struct Sum {
    value: f64,
    correction: f64,
}

impl Sum {
    fn new() -> Self {
        Self {
            value: 0.0,
            correction: 0.0,
        }
    }

    fn add(&mut self, value: f64) {
        let next = self.value + value;
        if self.value.abs() >= value.abs() {
            self.correction += (self.value - next) + value;
        } else {
            self.correction += (value - next) + self.value;
        }
        self.value = next;
    }

    fn finish(self) -> f64 {
        self.value + self.correction
    }
}

/// Execute a density request exactly on the CPU using the requested precision.
///
/// This path performs the deterministic sum `Σ KρK†`; it does not sample
/// trajectories or construct a public mixed-state value. Kraus completeness
/// uses absolute tolerance 1e-5 for f32 and 1e-10 for f64 after precision
/// conversion.
///
/// # Errors
///
/// Returns a core error for invalid input, unsupported mid-circuit
/// measurement, checked-size overflow, a caller memory limit, allocation
/// failure, or runtime execution failure.
pub fn run_cpu(request: DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    validate_density_request(&request)?;
    validate_cpu_density_support(&request)?;
    let len = state_len(request.circuit.n_qubits())?;
    let estimate = estimate_resources(&request, len)?;
    if let Some(limit_bytes) = request.max_memory_bytes {
        if estimate.peak_bytes > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: estimate.peak_bytes,
                limit_bytes,
            });
        }
    }

    match request.options.precision {
        Precision::F32 => run_f32(&request, len, estimate),
        Precision::F64 => run_f64(&request, len, estimate),
    }
}

/// Execute an exact density request on the explicit CUDA f32 backend.
///
/// CUDA keeps the full density matrix on the device and reads back only the
/// trace and reductions requested by the caller. It does not fall back to a
/// different backend.
///
/// # Errors
///
/// Returns a core error for malformed input, unsupported precision or gates,
/// checked-size overflow, a caller or device resource limit, unavailable CUDA,
/// allocation failure, or runtime execution failure.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn run_cuda(request: DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    validate_density_request(&request)?;
    if request.options.precision != Precision::F32 {
        return Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: cuda does not support f64",
        ));
    }
    crate::simulator::runtime::run_cuda_density(request)
}

/// Validate density request inputs without allocating execution or output buffers.
///
/// This checks initial-state shape and normalization, precision-specific Kraus
/// trace preservation, channel placement and targets, and requested Pauli
/// terms. It does not estimate memory or reject backend-specific capabilities.
///
/// # Errors
///
/// Returns the core validation error for malformed request values.
pub fn validate_density_request(request: &DensityRequest<'_>) -> Result<(), CoreError> {
    let len = state_len(request.circuit.n_qubits())?;
    validate_initial_state(request.options, request.circuit.n_qubits(), len)?;

    let mut previous_boundary = 0;
    for application in request.channel_applications {
        if application.after_gate > request.circuit.gates().len() {
            return Err(CoreError::InvalidInput(
                "density channel boundary exceeds circuit gate count",
            ));
        }
        if application.after_gate < previous_boundary {
            return Err(CoreError::InvalidInput(
                "density channel applications must be ordered by gate boundary",
            ));
        }
        previous_boundary = application.after_gate;
        validate_kraus_channel_values(
            request.circuit.n_qubits(),
            &application.channel.targets,
            application.channel.operators.len(),
            application.channel.dimension,
            request.options.precision,
            |operator, row, column| {
                let index = row * application.channel.dimension + column;
                (
                    application.channel.operators[operator].re[index],
                    application.channel.operators[operator].im[index],
                )
            },
        )?;
    }

    let terms = match request.output {
        DensityOutputRequest::DiagonalProbabilities => None,
        DensityOutputRequest::PauliExpectations(terms)
        | DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => Some(terms),
    };
    if let Some(terms) = terms {
        for term in terms {
            let mut seen = 0usize;
            for &(_, qubit) in term {
                if qubit >= request.circuit.n_qubits() {
                    return Err(CoreError::QubitOutOfRange(qubit));
                }
                let mask = 1usize
                    .checked_shl(u32::try_from(qubit).unwrap_or(u32::MAX))
                    .ok_or(CoreError::QubitIndexTooLarge(qubit))?;
                if seen & mask != 0 {
                    return Err(CoreError::InvalidInput(
                        "density Pauli terms require unique qubits",
                    ));
                }
                seen |= mask;
            }
        }
    }

    Ok(())
}

/// Validate a borrowed Kraus channel without copying its matrix payload.
///
/// The callback returns the real and imaginary components for one row-major
/// element. It can read strided or interleaved external storage directly; the
/// callback is called repeatedly while checking trace preservation. Local
/// matrix bit `i` corresponds to `targets[i]`.
///
/// # Errors
///
/// Returns a core error for invalid targets, dimensions, values, or a channel
/// that is not trace-preserving after conversion to `precision`.
pub fn validate_kraus_channel_values<F>(
    n_qubits: usize,
    targets: &[usize],
    operator_count: usize,
    matrix_dimension: usize,
    precision: Precision,
    mut value: F,
) -> Result<(), CoreError>
where
    F: FnMut(usize, usize, usize) -> (f64, f64),
{
    if targets.is_empty() {
        return Err(CoreError::InvalidInput(
            "Kraus channel requires at least one target",
        ));
    }
    for (index, &target) in targets.iter().enumerate() {
        if target >= n_qubits {
            return Err(CoreError::QubitOutOfRange(target));
        }
        if targets[..index].contains(&target) {
            return Err(CoreError::InvalidInput(
                "Kraus channel targets must be unique",
            ));
        }
    }
    if operator_count == 0 {
        return Err(CoreError::InvalidInput(
            "Kraus channel requires at least one operator",
        ));
    }
    let expected_dimension = state_len(targets.len())?;
    if matrix_dimension != expected_dimension {
        return Err(CoreError::InvalidInput(
            "Kraus matrix shape must match the channel target count",
        ));
    }
    matrix_dimension
        .checked_mul(matrix_dimension)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "Kraus matrix dimension squared",
        })?;

    // Check every element up front, including whether finite f64 payloads
    // remain finite in f32. This keeps malformed input separate from TP math.
    for operator in 0..operator_count {
        for row in 0..matrix_dimension {
            for column in 0..matrix_dimension {
                let (real, imaginary) = value(operator, row, column);
                if !real.is_finite() || !imaginary.is_finite() {
                    return Err(CoreError::InvalidInput(
                        "Kraus matrix values must be finite",
                    ));
                }
                if precision == Precision::F32
                    && (!(real as f32).is_finite() || !(imaginary as f32).is_finite())
                {
                    return Err(CoreError::InvalidInput(
                        "Kraus matrix values must be finite at the requested precision",
                    ));
                }
            }
        }
    }

    let tolerance = match precision {
        Precision::F32 => 1.0e-5,
        Precision::F64 => 1.0e-10,
    };
    for row in 0..matrix_dimension {
        for column in 0..matrix_dimension {
            let mut real_sum = Sum::new();
            let mut imaginary_sum = Sum::new();
            for operator in 0..operator_count {
                for inner in 0..matrix_dimension {
                    let (left_re, left_im) = value(operator, inner, row);
                    let (right_re, right_im) = value(operator, inner, column);
                    let (left_re, left_im, right_re, right_im) = match precision {
                        Precision::F32 => (
                            f64::from(left_re as f32),
                            f64::from(left_im as f32),
                            f64::from(right_re as f32),
                            f64::from(right_im as f32),
                        ),
                        Precision::F64 => (left_re, left_im, right_re, right_im),
                    };
                    real_sum.add(left_re * right_re + left_im * right_im);
                    imaginary_sum.add(left_re * right_im - left_im * right_re);
                }
            }
            let real = real_sum.finish();
            let imaginary = imaginary_sum.finish();
            let expected = if row == column { 1.0 } else { 0.0 };
            if !real.is_finite()
                || !imaginary.is_finite()
                || (real - expected).abs() > tolerance
                || imaginary.abs() > tolerance
            {
                return Err(CoreError::InvalidInput(
                    "Kraus operators must be trace-preserving at the requested precision",
                ));
            }
        }
    }
    Ok(())
}

fn validate_cpu_density_support(request: &DensityRequest<'_>) -> Result<(), CoreError> {
    if request
        .circuit
        .gates()
        .iter()
        .any(|gate| matches!(gate, Gate::Measurement { .. }))
    {
        return Err(CoreError::UnsupportedCapability(
            "density execution does not support mid-circuit measurement",
        ));
    }
    Ok(())
}

fn validate_initial_state(
    options: RunOptions<'_>,
    n_qubits: usize,
    len: usize,
) -> Result<(), CoreError> {
    match options.initial_state {
        InitialState::Zero => {}
        InitialState::Basis(index) => {
            if index >= len {
                return Err(CoreError::BasisIndexOutOfRange {
                    index,
                    state_len: len,
                });
            }
        }
        InitialState::F32StateVector { re, im } => {
            if re.len() != im.len() {
                return Err(CoreError::InvalidInput(
                    "initial_state real and imaginary parts must have equal lengths",
                ));
            }
            super::validate_interleaved_statevector_f32(
                re.iter().copied().zip(im.iter().copied()),
                n_qubits,
            )?;
            if options.precision != Precision::F32 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
        }
        InitialState::F64StateVector { re, im } => {
            if re.len() != im.len() {
                return Err(CoreError::InvalidInput(
                    "initial_state real and imaginary parts must have equal lengths",
                ));
            }
            super::validate_interleaved_statevector_f64(
                re.iter().copied().zip(im.iter().copied()),
                n_qubits,
            )?;
            if options.precision != Precision::F64 {
                return Err(CoreError::UnsupportedCapability(
                    "initial_state dtype must match precision",
                ));
            }
        }
    }
    Ok(())
}

fn estimate_resources(
    request: &DensityRequest<'_>,
    len: usize,
) -> Result<DensityResourceEstimate, CoreError> {
    let max_channel_arity = request
        .channel_applications
        .iter()
        .map(|application| application.channel.targets.len())
        .max()
        .unwrap_or(0);
    let (probability_count, expectation_count) = match request.output {
        DensityOutputRequest::DiagonalProbabilities => (len, 0),
        DensityOutputRequest::PauliExpectations(terms) => (0, terms.len()),
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => (len, terms.len()),
    };
    estimate_density_resources(
        request.circuit,
        request.options.precision,
        max_channel_arity,
        probability_count,
        expectation_count,
        len,
    )
}

/// Estimate the CPU density execution's peak live bytes from request metadata.
///
/// A `max_channel_arity` of zero means there are no channel applications.
/// Output counts are the lengths of the requested `f64` buffers. This does
/// not inspect or allocate initial-state or Kraus payloads, so a bridge can
/// combine the returned peak with its own copy overhead before copying them.
///
/// # Errors
///
/// Returns a core error if any size calculation overflows or the requested
/// density/channel dimensions exceed the host index contract.
pub fn estimate_cpu_peak_bytes(
    circuit: &Circuit,
    precision: Precision,
    max_channel_arity: usize,
    probability_count: usize,
    expectation_count: usize,
) -> Result<usize, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    Ok(estimate_density_resources(
        circuit,
        precision,
        max_channel_arity,
        probability_count,
        expectation_count,
        len,
    )?
    .peak_bytes)
}

/// Estimate peak owned bytes for the native Metal density path.
///
/// `channel_shapes` contains `(target_arity, operator_count)` for each
/// application. The estimate includes the two complex-f32 density buffers,
/// one reusable matrix workspace, the largest sequential gate or channel
/// upload with its owned host staging data, a nonzero initial-state upload
/// when requested, GPU reduction and output buffers, and host result/readback
/// storage. It excludes borrowed circuit, initial-state, and Kraus input
/// storage, plus copies owned by a language bridge. Device-specific
/// per-allocation limits are checked by the Metal runner after this aggregate
/// estimate and before allocation.
///
/// # Errors
///
/// Returns a core error if a size calculation overflows or a channel shape is
/// invalid.
pub fn estimate_metal_density_peak_bytes(
    circuit: &Circuit,
    channel_shapes: &[(usize, usize)],
    has_initial_state_vector: bool,
    probability_count: usize,
    expectation_count: usize,
) -> Result<usize, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let matrix_bytes = checked_density_product(
        &[len, len, 2 * std::mem::size_of::<f32>()],
        "Metal density matrix bytes",
    )?;
    let matrix_and_workspace = checked_density_product(
        &[matrix_bytes, 2],
        "Metal density state and workspace bytes",
    )?;

    let mut gate_dispatch_bytes = 0usize;
    for gate in circuit.gates() {
        match gate {
            Gate::UnitaryMatrix(unitary) => {
                let arity = unitary.targets().len();
                let dimension = state_len(arity)?;
                let matrix_upload = checked_density_product(
                    &[dimension, dimension, 2 * std::mem::size_of::<f32>()],
                    "Metal density unitary matrix upload bytes",
                )?;
                let targets_upload = checked_density_product(
                    &[arity, 2 * std::mem::size_of::<u32>()],
                    "Metal density unitary target upload bytes",
                )?;
                let gate_transfer_bytes = checked_sum(
                    &[matrix_upload, targets_upload],
                    "Metal density unitary upload bytes",
                )?;
                let host_and_device_upload = checked_density_product(
                    &[gate_transfer_bytes, 2],
                    "Metal density unitary host and device upload peak",
                )?;
                let address_lanes = checked_density_product(
                    &[arity, std::mem::size_of::<LogicalIndexLanes>()],
                    "Metal density unitary address lane bytes",
                )?;
                gate_dispatch_bytes = gate_dispatch_bytes.max(checked_sum(
                    &[host_and_device_upload, address_lanes],
                    "Metal density unitary dispatch peak bytes",
                )?);
            }
            Gate::PauliRotation { targets, .. } => {
                let address_lanes = checked_density_product(
                    &[targets.len(), std::mem::size_of::<LogicalIndexLanes>()],
                    "Metal density Pauli rotation address lane bytes",
                )?;
                gate_dispatch_bytes = gate_dispatch_bytes.max(address_lanes);
            }
            _ => {}
        }
    }

    let mut channel_upload_bytes = 0usize;
    for &(arity, operator_count) in channel_shapes {
        if arity == 0 || operator_count == 0 {
            return Err(CoreError::InvalidInput(
                "Metal density channel shape must be non-empty",
            ));
        }
        let dimension = state_len(arity)?;
        let matrix_upload = checked_density_product(
            &[
                dimension,
                dimension,
                operator_count,
                2 * std::mem::size_of::<f32>(),
            ],
            "Metal density Kraus upload bytes",
        )?;
        let targets_upload = checked_density_product(
            &[arity, std::mem::size_of::<u32>()],
            "Metal density channel target upload bytes",
        )?;
        let channel_transfer_bytes = checked_sum(
            &[matrix_upload, targets_upload],
            "Metal density channel upload bytes",
        )?;
        channel_upload_bytes = channel_upload_bytes.max(checked_density_product(
            &[channel_transfer_bytes, 2],
            "Metal density channel host and device upload peak",
        )?);
    }

    let initial_state_upload = if has_initial_state_vector {
        let device_upload_bytes = checked_density_product(
            &[len, 2 * std::mem::size_of::<f32>()],
            "Metal density initial-state upload bytes",
        )?;
        checked_density_product(
            &[device_upload_bytes, 2],
            "Metal density initial-state host and device upload peak",
        )?
    } else {
        0
    };
    let host_expectation_bytes = checked_density_product(
        &[expectation_count, std::mem::size_of::<f64>()],
        "Metal density host expectation storage bytes",
    )?;
    let initialization_peak = checked_sum(
        &[
            matrix_and_workspace,
            initial_state_upload,
            host_expectation_bytes,
        ],
        "Metal density initialization peak bytes",
    )?;
    let execution_peak = checked_sum(
        &[
            matrix_and_workspace,
            gate_dispatch_bytes.max(channel_upload_bytes),
            host_expectation_bytes,
        ],
        "Metal density execution peak bytes",
    )?;

    let final_matrix_bytes = matrix_bytes;
    let reduction_bytes = checked_density_product(
        &[len, std::mem::size_of::<f32>()],
        "Metal density reduction workspace bytes",
    )?;
    let probability_device_bytes = checked_density_product(
        &[probability_count, std::mem::size_of::<f32>()],
        "Metal density probability output bytes",
    )?;
    let expectation_device_bytes = checked_density_product(
        &[expectation_count, std::mem::size_of::<f32>()],
        "Metal density expectation output bytes",
    )?;
    let device_output_bytes = checked_sum(
        &[
            probability_device_bytes,
            expectation_device_bytes,
            std::mem::size_of::<f32>(),
        ],
        "Metal density device output bytes",
    )?;
    let probability_host_bytes = checked_density_product(
        &[probability_count, std::mem::size_of::<f64>()],
        "Metal density probability readback bytes",
    )?;
    let expectation_host_bytes = checked_density_product(
        &[expectation_count, std::mem::size_of::<f64>()],
        "Metal density expectation readback bytes",
    )?;
    let host_output_bytes = checked_sum(
        &[
            probability_host_bytes,
            expectation_host_bytes,
            std::mem::size_of::<f64>(),
        ],
        "Metal density host output bytes",
    )?;
    let readback_count = checked_sum(
        &[probability_count, expectation_count, 1],
        "Metal density readback count",
    )?;
    let readback_bytes = checked_density_product(
        &[readback_count, std::mem::size_of::<f32>()],
        "Metal density readback staging bytes",
    )?;
    let output_peak = checked_sum(
        &[
            final_matrix_bytes,
            reduction_bytes,
            device_output_bytes,
            host_output_bytes,
            readback_bytes,
        ],
        "Metal density output peak",
    )?;

    Ok(initialization_peak.max(execution_peak).max(output_peak))
}

/// Estimate peak owned bytes for the native CUDA density path.
///
/// `channel_shapes` contains `(target_arity, operator_count)` for each
/// application. The estimate includes the density and gate workspaces, the
/// largest sequential upload (including host staging), a nonzero initial
/// state upload when requested, device reduction/output buffers, and host
/// results/readback staging. It excludes borrowed request payloads. Per-buffer
/// CUDA allocation limits are checked by the runner after client initialization.
///
/// # Errors
///
/// Returns a core error if size arithmetic overflows or a channel shape is
/// invalid.
pub fn estimate_cuda_density_peak_bytes(
    circuit: &Circuit,
    channel_shapes: &[(usize, usize)],
    has_initial_state_vector: bool,
    probability_count: usize,
    expectation_count: usize,
) -> Result<usize, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let matrix_len = checked_density_product(&[len, len], "CUDA density matrix element count")?;
    let matrix_bytes = checked_density_product(
        &[matrix_len, 2, std::mem::size_of::<f32>()],
        "CUDA density matrix bytes",
    )?;
    let state_and_workspace_bytes =
        checked_density_product(&[matrix_bytes, 2], "CUDA density state and workspace bytes")?;

    let mut gate_upload_peak = 0usize;
    for gate in circuit.gates() {
        if let Gate::UnitaryMatrix(unitary) = gate {
            let arity = unitary.targets().len();
            let dimension = state_len(arity)?;
            let elements = checked_density_product(
                &[dimension, dimension],
                "CUDA density unitary matrix elements",
            )?;
            let device_matrix = checked_density_product(
                &[elements, 2, std::mem::size_of::<f32>()],
                "CUDA density unitary matrix bytes",
            )?;
            let mask_bytes = checked_density_product(
                &[arity, std::mem::size_of::<u32>(), 2],
                "CUDA density unitary target mask bytes",
            )?;
            // Each gate execution keeps the shifted targets and logical target
            // masks alive while matrix and low/high mask upload staging is built.
            let matrix_staging = checked_density_product(
                &[elements, std::mem::size_of::<f32>()],
                "CUDA density unitary matrix staging bytes",
            )?;
            let target_staging = checked_density_product(
                &[arity, std::mem::size_of::<usize>(), 2],
                "CUDA density unitary host target masks",
            )?;
            let mask_lane_staging = checked_density_product(
                &[arity, std::mem::size_of::<u32>(), 2],
                "CUDA density unitary host mask lanes",
            )?;
            let matrix_upload_staging = checked_sum(
                &[matrix_staging, target_staging, mask_lane_staging],
                "CUDA density unitary matrix upload staging",
            )?;
            let mask_upload_bytes = checked_density_product(
                &[arity, std::mem::size_of::<u32>()],
                "CUDA density unitary mask upload bytes",
            )?;
            let mask_upload_staging = checked_sum(
                &[target_staging, mask_lane_staging, mask_upload_bytes],
                "CUDA density unitary mask upload staging",
            )?;
            let host_staging = matrix_upload_staging.max(mask_upload_staging);
            gate_upload_peak = gate_upload_peak.max(checked_sum(
                &[device_matrix, mask_bytes, host_staging],
                "CUDA density unitary upload peak",
            )?);
        }
    }

    let mut channel_upload_peak = 0usize;
    for &(arity, operator_count) in channel_shapes {
        if arity == 0 || operator_count == 0 {
            return Err(CoreError::InvalidInput(
                "CUDA density channel shape must be non-empty",
            ));
        }
        let dimension = state_len(arity)?;
        let elements = checked_density_product(
            &[dimension, dimension, operator_count],
            "CUDA density Kraus matrix elements",
        )?;
        let device_matrix = checked_density_product(
            &[elements, 2, std::mem::size_of::<f32>()],
            "CUDA density Kraus matrix bytes",
        )?;
        let target_bytes = checked_density_product(
            &[arity, std::mem::size_of::<u32>()],
            "CUDA density channel target bytes",
        )?;
        let matrix_staging = checked_density_product(
            &[elements, std::mem::size_of::<f32>()],
            "CUDA density Kraus host staging bytes",
        )?;
        channel_upload_peak = channel_upload_peak.max(checked_sum(
            &[device_matrix, target_bytes, matrix_staging],
            "CUDA density channel upload peak",
        )?);
    }

    // Initial-state upload staging can coexist with both device state planes;
    // keep the bound conservative for the active f32 path.
    let initial_upload_peak = if has_initial_state_vector {
        checked_density_product(
            &[len, 4, std::mem::size_of::<f32>()],
            "CUDA density initial state upload peak",
        )?
    } else {
        0
    };
    let host_expectations = checked_density_product(
        &[expectation_count, std::mem::size_of::<f64>()],
        "CUDA density host expectation bytes",
    )?;
    let initialization_peak = checked_sum(
        &[
            state_and_workspace_bytes,
            initial_upload_peak,
            host_expectations,
        ],
        "CUDA density initialization peak",
    )?;
    let execution_peak = checked_sum(
        &[
            state_and_workspace_bytes,
            gate_upload_peak.max(channel_upload_peak),
            host_expectations,
        ],
        "CUDA density execution peak",
    )?;

    let contribution_bytes = checked_density_product(
        &[len, std::mem::size_of::<f32>()],
        "CUDA density reduction bytes",
    )?;
    let scalar_count = checked_sum(&[expectation_count, 1], "CUDA density scalar count")?;
    let scalar_bytes = checked_density_product(
        &[scalar_count, std::mem::size_of::<f32>()],
        "CUDA density scalar output bytes",
    )?;
    let probability_device_bytes = checked_density_product(
        &[probability_count, std::mem::size_of::<f32>()],
        "CUDA density probability output bytes",
    )?;
    let probability_host_bytes = checked_density_product(
        &[probability_count, std::mem::size_of::<f64>()],
        "CUDA density host probability bytes",
    )?;
    let expectation_host_bytes = checked_density_product(
        &[expectation_count, std::mem::size_of::<f64>()],
        "CUDA density host expectation output bytes",
    )?;
    let result_host_bytes = checked_sum(
        &[
            probability_host_bytes,
            expectation_host_bytes,
            std::mem::size_of::<f64>(),
        ],
        "CUDA density host result bytes",
    )?;
    let readback_bytes = checked_density_product(
        &[
            scalar_count.max(probability_count),
            std::mem::size_of::<f32>(),
        ],
        "CUDA density readback staging bytes",
    )?;
    let output_peak = checked_sum(
        &[
            matrix_bytes,
            contribution_bytes,
            scalar_bytes,
            probability_device_bytes,
            result_host_bytes,
            readback_bytes,
        ],
        "CUDA density output peak",
    )?;

    Ok(initialization_peak.max(execution_peak).max(output_peak))
}

fn estimate_density_resources(
    circuit: &Circuit,
    precision: Precision,
    max_channel_arity: usize,
    probability_count: usize,
    expectation_count: usize,
    len: usize,
) -> Result<DensityResourceEstimate, CoreError> {
    let matrix_elements = len
        .checked_mul(len)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density matrix element count",
        })?;
    let scalar_bytes = precision.scalar_bytes();
    let complex_bytes = scalar_bytes
        .checked_mul(2)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density complex element size",
        })?;
    let matrix_bytes =
        matrix_elements
            .checked_mul(complex_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "density matrix element count * complex element bytes",
            })?;

    let mut gate_vector_bytes = 0usize;
    let mut unitary_scratch_bytes = 0usize;
    if !circuit.gates().is_empty() {
        gate_vector_bytes =
            len.checked_mul(complex_bytes)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "density gate vector length * complex element bytes",
                })?;
        for gate in circuit.gates() {
            if let Gate::UnitaryMatrix(unitary) = gate {
                let local_len = state_len(unitary.targets().len())?;
                let local_bytes = local_len.checked_mul(complex_bytes).ok_or(
                    CoreError::ResourceSizeOverflow {
                        operation: "density unitary workspace length * complex element bytes",
                    },
                )?;
                unitary_scratch_bytes = unitary_scratch_bytes.max(local_bytes);
            }
        }
    }

    let channel_scratch_elements = if max_channel_arity == 0 {
        0
    } else {
        let dimension = state_len(max_channel_arity)?;
        dimension
            .checked_mul(dimension)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "density channel local matrix element count",
            })?
    };
    let channel_scratch_bytes = channel_scratch_elements.checked_mul(complex_bytes).ok_or(
        CoreError::ResourceSizeOverflow {
            operation: "density channel local matrix elements * complex element bytes",
        },
    )?;

    let channel_destination_bytes = if max_channel_arity == 0 {
        0
    } else {
        matrix_bytes
    };
    let execution_peak = checked_sum(
        &[
            matrix_bytes,
            channel_destination_bytes,
            channel_scratch_bytes,
            gate_vector_bytes,
            unitary_scratch_bytes,
        ],
        "density execution peak allocation sum",
    )?;

    let output_bytes = requested_output_bytes(probability_count, expectation_count)?;
    let output_peak =
        matrix_bytes
            .checked_add(output_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "density persistent matrix bytes + output bytes",
            })?;

    Ok(DensityResourceEstimate {
        matrix_elements,
        peak_bytes: execution_peak.max(output_peak),
        channel_scratch_elements,
    })
}

fn requested_output_bytes(
    probability_count: usize,
    expectation_count: usize,
) -> Result<usize, CoreError> {
    let probability_bytes = probability_count
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density probability output length * element size",
        })?;
    let expectation_bytes = expectation_count
        .checked_mul(std::mem::size_of::<f64>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density expectation output length * element size",
        })?;
    probability_bytes
        .checked_add(expectation_bytes)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "density output allocation sum",
        })
}

fn run_f32(
    request: &DensityRequest<'_>,
    len: usize,
    estimate: DensityResourceEstimate,
) -> Result<DensityResult, CoreError> {
    let mut state = F32Matrix {
        re: zeroed_vec(estimate.matrix_elements)?,
        im: zeroed_vec(estimate.matrix_elements)?,
    };
    initialize_f32(&mut state, request.options.initial_state, len);

    let has_channels = !request.channel_applications.is_empty();
    let mut spare = if has_channels {
        Some(F32Matrix {
            re: zeroed_vec(estimate.matrix_elements)?,
            im: zeroed_vec(estimate.matrix_elements)?,
        })
    } else {
        None
    };
    let mut channel_work = if has_channels {
        Some((
            zeroed_vec(estimate.channel_scratch_elements)?,
            zeroed_vec(estimate.channel_scratch_elements)?,
        ))
    } else {
        None
    };
    let mut gate_work = if request.circuit.gates().is_empty() {
        None
    } else {
        Some((zeroed_vec(len)?, zeroed_vec(len)?))
    };

    let gates = request.circuit.gates();
    let mut application_index = 0usize;
    for boundary in 0..=gates.len() {
        while application_index < request.channel_applications.len()
            && request.channel_applications[application_index].after_gate == boundary
        {
            let (channel_re, channel_im) = channel_work.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed("density channel workspace is missing".to_owned())
            })?;
            let destination = spare.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed(
                    "density channel destination is missing".to_owned(),
                )
            })?;
            apply_channel_f32(
                &state,
                destination,
                channel_re,
                channel_im,
                len,
                request.channel_applications[application_index].channel,
            );
            std::mem::swap(&mut state, destination);
            application_index += 1;
        }

        if let Some(gate) = gates.get(boundary) {
            let (work_re, work_im) = gate_work.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed("density gate workspace is missing".to_owned())
            })?;
            apply_gate_density_f32(&mut state, work_re, work_im, len, gate)?;
        }
    }

    drop(spare);
    drop(channel_work);
    drop(gate_work);
    result_f32(state, request.output, len)
}

fn run_f64(
    request: &DensityRequest<'_>,
    len: usize,
    estimate: DensityResourceEstimate,
) -> Result<DensityResult, CoreError> {
    let mut state = F64Matrix {
        re: zeroed_vec(estimate.matrix_elements)?,
        im: zeroed_vec(estimate.matrix_elements)?,
    };
    initialize_f64(&mut state, request.options.initial_state, len);

    let has_channels = !request.channel_applications.is_empty();
    let mut spare = if has_channels {
        Some(F64Matrix {
            re: zeroed_vec(estimate.matrix_elements)?,
            im: zeroed_vec(estimate.matrix_elements)?,
        })
    } else {
        None
    };
    let mut channel_work = if has_channels {
        Some((
            zeroed_vec(estimate.channel_scratch_elements)?,
            zeroed_vec(estimate.channel_scratch_elements)?,
        ))
    } else {
        None
    };
    let mut gate_work = if request.circuit.gates().is_empty() {
        None
    } else {
        Some((zeroed_vec(len)?, zeroed_vec(len)?))
    };

    let gates = request.circuit.gates();
    let mut application_index = 0usize;
    for boundary in 0..=gates.len() {
        while application_index < request.channel_applications.len()
            && request.channel_applications[application_index].after_gate == boundary
        {
            let (channel_re, channel_im) = channel_work.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed("density channel workspace is missing".to_owned())
            })?;
            let destination = spare.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed(
                    "density channel destination is missing".to_owned(),
                )
            })?;
            apply_channel_f64(
                &state,
                destination,
                channel_re,
                channel_im,
                len,
                request.channel_applications[application_index].channel,
            );
            std::mem::swap(&mut state, destination);
            application_index += 1;
        }

        if let Some(gate) = gates.get(boundary) {
            let (work_re, work_im) = gate_work.as_mut().ok_or_else(|| {
                CoreError::BackendExecutionFailed("density gate workspace is missing".to_owned())
            })?;
            apply_gate_density_f64(&mut state, work_re, work_im, len, gate)?;
        }
    }

    drop(spare);
    drop(channel_work);
    drop(gate_work);
    result_f64(state, request.output, len)
}

fn initialize_f32(matrix: &mut F32Matrix, initial: InitialState<'_>, len: usize) {
    match initial {
        InitialState::Zero => matrix.re[0] = 1.0,
        InitialState::Basis(index) => matrix.re[index * len + index] = 1.0,
        InitialState::F32StateVector { re, im } => {
            for row in 0..len {
                for column in 0..len {
                    let offset = row * len + column;
                    matrix.re[offset] = re[row] * re[column] + im[row] * im[column];
                    matrix.im[offset] = im[row] * re[column] - re[row] * im[column];
                }
            }
        }
        InitialState::F64StateVector { re, im } => {
            for row in 0..len {
                for column in 0..len {
                    let offset = row * len + column;
                    let row_re = re[row] as f32;
                    let row_im = im[row] as f32;
                    let col_re = re[column] as f32;
                    let col_im = im[column] as f32;
                    matrix.re[offset] = row_re * col_re + row_im * col_im;
                    matrix.im[offset] = row_im * col_re - row_re * col_im;
                }
            }
        }
    }
}

fn initialize_f64(matrix: &mut F64Matrix, initial: InitialState<'_>, len: usize) {
    match initial {
        InitialState::Zero => matrix.re[0] = 1.0,
        InitialState::Basis(index) => matrix.re[index * len + index] = 1.0,
        InitialState::F32StateVector { re, im } => {
            for row in 0..len {
                for column in 0..len {
                    let offset = row * len + column;
                    let row_re = f64::from(re[row]);
                    let row_im = f64::from(im[row]);
                    let col_re = f64::from(re[column]);
                    let col_im = f64::from(im[column]);
                    matrix.re[offset] = row_re * col_re + row_im * col_im;
                    matrix.im[offset] = row_im * col_re - row_re * col_im;
                }
            }
        }
        InitialState::F64StateVector { re, im } => {
            for row in 0..len {
                for column in 0..len {
                    let offset = row * len + column;
                    matrix.re[offset] = re[row] * re[column] + im[row] * im[column];
                    matrix.im[offset] = im[row] * re[column] - re[row] * im[column];
                }
            }
        }
    }
}

fn apply_gate_density_f32(
    matrix: &mut F32Matrix,
    work_re: &mut [f32],
    work_im: &mut [f32],
    len: usize,
    gate: &Gate,
) -> Result<(), CoreError> {
    for column in 0..len {
        for row in 0..len {
            let offset = row * len + column;
            work_re[row] = matrix.re[offset];
            work_im[row] = matrix.im[offset];
        }
        super::cpu::apply_gate_f32(work_re, work_im, gate)?;
        for row in 0..len {
            let offset = row * len + column;
            matrix.re[offset] = work_re[row];
            matrix.im[offset] = work_im[row];
        }
    }

    for row in 0..len {
        for column in 0..len {
            let offset = row * len + column;
            work_re[column] = matrix.re[offset];
            work_im[column] = -matrix.im[offset];
        }
        super::cpu::apply_gate_f32(work_re, work_im, gate)?;
        for column in 0..len {
            let offset = row * len + column;
            matrix.re[offset] = work_re[column];
            matrix.im[offset] = -work_im[column];
        }
    }
    Ok(())
}

fn apply_gate_density_f64(
    matrix: &mut F64Matrix,
    work_re: &mut [f64],
    work_im: &mut [f64],
    len: usize,
    gate: &Gate,
) -> Result<(), CoreError> {
    for column in 0..len {
        for row in 0..len {
            let offset = row * len + column;
            work_re[row] = matrix.re[offset];
            work_im[row] = matrix.im[offset];
        }
        super::cpu::apply_gate_f64(work_re, work_im, gate)?;
        for row in 0..len {
            let offset = row * len + column;
            matrix.re[offset] = work_re[row];
            matrix.im[offset] = work_im[row];
        }
    }

    for row in 0..len {
        for column in 0..len {
            let offset = row * len + column;
            work_re[column] = matrix.re[offset];
            work_im[column] = -matrix.im[offset];
        }
        super::cpu::apply_gate_f64(work_re, work_im, gate)?;
        for column in 0..len {
            let offset = row * len + column;
            matrix.re[offset] = work_re[column];
            matrix.im[offset] = -work_im[column];
        }
    }
    Ok(())
}

fn apply_channel_f32(
    source: &F32Matrix,
    destination: &mut F32Matrix,
    work_re: &mut [f32],
    work_im: &mut [f32],
    len: usize,
    channel: &KrausChannel,
) {
    destination.re.fill(0.0);
    destination.im.fill(0.0);
    let targets = &channel.targets;
    let dimension = channel.dimension;
    for row_base in 0..len {
        if targets.iter().any(|&target| (row_base >> target) & 1 != 0) {
            continue;
        }
        for column_base in 0..len {
            if targets
                .iter()
                .any(|&target| (column_base >> target) & 1 != 0)
            {
                continue;
            }
            for operator in &channel.operators {
                for local_row in 0..dimension {
                    for local_column in 0..dimension {
                        let mut value_re = 0.0f32;
                        let mut value_im = 0.0f32;
                        for local_inner in 0..dimension {
                            let row = embed_local(row_base, local_inner, targets);
                            let column = embed_local(column_base, local_column, targets);
                            let matrix_index = local_row * dimension + local_inner;
                            let state_index = row * len + column;
                            let k_re = operator.re[matrix_index] as f32;
                            let k_im = operator.im[matrix_index] as f32;
                            value_re +=
                                k_re * source.re[state_index] - k_im * source.im[state_index];
                            value_im +=
                                k_re * source.im[state_index] + k_im * source.re[state_index];
                        }
                        let local_index = local_row * dimension + local_column;
                        work_re[local_index] = value_re;
                        work_im[local_index] = value_im;
                    }
                }

                for local_row in 0..dimension {
                    let row = embed_local(row_base, local_row, targets);
                    for local_column in 0..dimension {
                        let column = embed_local(column_base, local_column, targets);
                        let mut value_re = 0.0f32;
                        let mut value_im = 0.0f32;
                        for local_inner in 0..dimension {
                            let work_index = local_row * dimension + local_inner;
                            let operator_index = local_column * dimension + local_inner;
                            let k_re = operator.re[operator_index] as f32;
                            let k_im = operator.im[operator_index] as f32;
                            value_re += work_re[work_index] * k_re + work_im[work_index] * k_im;
                            value_im += work_im[work_index] * k_re - work_re[work_index] * k_im;
                        }
                        let state_index = row * len + column;
                        destination.re[state_index] += value_re;
                        destination.im[state_index] += value_im;
                    }
                }
            }
        }
    }
}

fn apply_channel_f64(
    source: &F64Matrix,
    destination: &mut F64Matrix,
    work_re: &mut [f64],
    work_im: &mut [f64],
    len: usize,
    channel: &KrausChannel,
) {
    destination.re.fill(0.0);
    destination.im.fill(0.0);
    let targets = &channel.targets;
    let dimension = channel.dimension;
    for row_base in 0..len {
        if targets.iter().any(|&target| (row_base >> target) & 1 != 0) {
            continue;
        }
        for column_base in 0..len {
            if targets
                .iter()
                .any(|&target| (column_base >> target) & 1 != 0)
            {
                continue;
            }
            for operator in &channel.operators {
                for local_row in 0..dimension {
                    for local_column in 0..dimension {
                        let mut value_re = 0.0f64;
                        let mut value_im = 0.0f64;
                        for local_inner in 0..dimension {
                            let row = embed_local(row_base, local_inner, targets);
                            let column = embed_local(column_base, local_column, targets);
                            let matrix_index = local_row * dimension + local_inner;
                            let state_index = row * len + column;
                            let k_re = operator.re[matrix_index];
                            let k_im = operator.im[matrix_index];
                            value_re +=
                                k_re * source.re[state_index] - k_im * source.im[state_index];
                            value_im +=
                                k_re * source.im[state_index] + k_im * source.re[state_index];
                        }
                        let local_index = local_row * dimension + local_column;
                        work_re[local_index] = value_re;
                        work_im[local_index] = value_im;
                    }
                }

                for local_row in 0..dimension {
                    let row = embed_local(row_base, local_row, targets);
                    for local_column in 0..dimension {
                        let column = embed_local(column_base, local_column, targets);
                        let mut value_re = 0.0f64;
                        let mut value_im = 0.0f64;
                        for local_inner in 0..dimension {
                            let work_index = local_row * dimension + local_inner;
                            let operator_index = local_column * dimension + local_inner;
                            let k_re = operator.re[operator_index];
                            let k_im = operator.im[operator_index];
                            value_re += work_re[work_index] * k_re + work_im[work_index] * k_im;
                            value_im += work_im[work_index] * k_re - work_re[work_index] * k_im;
                        }
                        let state_index = row * len + column;
                        destination.re[state_index] += value_re;
                        destination.im[state_index] += value_im;
                    }
                }
            }
        }
    }
}

fn embed_local(base: usize, local: usize, targets: &[usize]) -> usize {
    targets
        .iter()
        .enumerate()
        .fold(base, |index, (bit, target)| {
            if (local >> bit) & 1 == 1 {
                index | (1usize << target)
            } else {
                index
            }
        })
}

fn result_f32(
    matrix: F32Matrix,
    output: DensityOutputRequest<'_>,
    len: usize,
) -> Result<DensityResult, CoreError> {
    let trace = trace_f32(&matrix, len)?;
    let (want_probabilities, terms) = output_parts(output);
    let probabilities = if want_probabilities {
        Some(probabilities_f32(&matrix, len)?)
    } else {
        None
    };
    let mut expectations = try_reserve_vec::<f64>(terms.map_or(0, <[Vec<(Pauli, usize)>]>::len))?;
    if let Some(terms) = terms {
        expectations.extend(terms.iter().map(|term| expectation_f32(&matrix, len, term)));
    }
    validate_expectations(&expectations)?;
    Ok(DensityResult {
        trace,
        probabilities,
        pauli_expectations: expectations,
    })
}

fn result_f64(
    matrix: F64Matrix,
    output: DensityOutputRequest<'_>,
    len: usize,
) -> Result<DensityResult, CoreError> {
    let trace = trace_f64(&matrix, len)?;
    let (want_probabilities, terms) = output_parts(output);
    let probabilities = if want_probabilities {
        Some(probabilities_f64(&matrix, len)?)
    } else {
        None
    };
    let mut expectations = try_reserve_vec::<f64>(terms.map_or(0, <[Vec<(Pauli, usize)>]>::len))?;
    if let Some(terms) = terms {
        expectations.extend(terms.iter().map(|term| expectation_f64(&matrix, len, term)));
    }
    validate_expectations(&expectations)?;
    Ok(DensityResult {
        trace,
        probabilities,
        pauli_expectations: expectations,
    })
}

type PauliTerms<'a> = &'a [Vec<(Pauli, usize)>];

fn output_parts<'a>(output: DensityOutputRequest<'a>) -> (bool, Option<PauliTerms<'a>>) {
    match output {
        DensityOutputRequest::DiagonalProbabilities => (true, None),
        DensityOutputRequest::PauliExpectations(terms) => (false, Some(terms)),
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => (true, Some(terms)),
    }
}

fn trace_f32(matrix: &F32Matrix, len: usize) -> Result<f64, CoreError> {
    let mut sum = Sum::new();
    for basis in 0..len {
        sum.add(f64::from(matrix.re[basis * len + basis]));
    }
    finite_runtime_value(sum.finish(), "density trace")
}

fn trace_f64(matrix: &F64Matrix, len: usize) -> Result<f64, CoreError> {
    let mut sum = Sum::new();
    for basis in 0..len {
        sum.add(matrix.re[basis * len + basis]);
    }
    finite_runtime_value(sum.finish(), "density trace")
}

fn probabilities_f32(matrix: &F32Matrix, len: usize) -> Result<Vec<f64>, CoreError> {
    let mut output = try_reserve_vec::<f64>(len)?;
    let tolerance = 32.0 * f64::from(f32::EPSILON);
    for basis in 0..len {
        let value = f64::from(matrix.re[basis * len + basis]);
        if !value.is_finite() || value < -tolerance {
            return Err(CoreError::BackendExecutionFailed(
                "density matrix produced an invalid diagonal probability".to_owned(),
            ));
        }
        output.push(value.max(0.0));
    }
    Ok(output)
}

fn probabilities_f64(matrix: &F64Matrix, len: usize) -> Result<Vec<f64>, CoreError> {
    let mut output = try_reserve_vec::<f64>(len)?;
    let tolerance = 64.0 * f64::EPSILON;
    for basis in 0..len {
        let value = matrix.re[basis * len + basis];
        if !value.is_finite() || value < -tolerance {
            return Err(CoreError::BackendExecutionFailed(
                "density matrix produced an invalid diagonal probability".to_owned(),
            ));
        }
        output.push(value.max(0.0));
    }
    Ok(output)
}

fn expectation_f32(matrix: &F32Matrix, len: usize, term: &[(Pauli, usize)]) -> f64 {
    let mut expectation = Sum::new();
    for basis in 0..len {
        let (target, phase_re, phase_im) = pauli_target_phase(basis, term);
        let offset = basis * len + target;
        let value_re = f64::from(matrix.re[offset]);
        let value_im = f64::from(matrix.im[offset]);
        expectation.add(phase_re * value_re - phase_im * value_im);
    }
    expectation.finish()
}

fn expectation_f64(matrix: &F64Matrix, len: usize, term: &[(Pauli, usize)]) -> f64 {
    let mut expectation = Sum::new();
    for basis in 0..len {
        let (target, phase_re, phase_im) = pauli_target_phase(basis, term);
        let offset = basis * len + target;
        expectation.add(phase_re * matrix.re[offset] - phase_im * matrix.im[offset]);
    }
    expectation.finish()
}

fn validate_expectations(expectations: &[f64]) -> Result<(), CoreError> {
    if expectations.iter().any(|value| !value.is_finite()) {
        return Err(CoreError::BackendExecutionFailed(
            "density matrix produced a non-finite Pauli expectation".to_owned(),
        ));
    }
    Ok(())
}

fn pauli_target_phase(basis: usize, term: &[(Pauli, usize)]) -> (usize, f64, f64) {
    let mut target = basis;
    let mut phase_re = 1.0;
    let mut phase_im = 0.0;
    for &(pauli, qubit) in term {
        let bit = (basis >> qubit) & 1;
        match pauli {
            Pauli::X => target ^= 1usize << qubit,
            Pauli::Y => {
                target ^= 1usize << qubit;
                let sign = if bit == 0 { 1.0 } else { -1.0 };
                let next_re = -phase_im * sign;
                let next_im = phase_re * sign;
                phase_re = next_re;
                phase_im = next_im;
            }
            Pauli::Z => {
                if bit == 1 {
                    phase_re = -phase_re;
                    phase_im = -phase_im;
                }
            }
        }
    }
    (target, phase_re, phase_im)
}

fn square_dimension(elements: usize) -> Option<usize> {
    let dimension = elements.isqrt();
    (elements != 0 && dimension * dimension == elements).then_some(dimension)
}

fn zeroed_vec<T: Default + Clone>(len: usize) -> Result<Vec<T>, CoreError> {
    let mut values = try_reserve_vec::<T>(len)?;
    values.resize(len, T::default());
    Ok(values)
}

fn checked_density_product(values: &[usize], operation: &'static str) -> Result<usize, CoreError> {
    values.iter().try_fold(1usize, |product, value| {
        product
            .checked_mul(*value)
            .ok_or(CoreError::ResourceSizeOverflow { operation })
    })
}

fn checked_sum(values: &[usize], operation: &'static str) -> Result<usize, CoreError> {
    values.iter().try_fold(0usize, |sum, value| {
        sum.checked_add(*value)
            .ok_or(CoreError::ResourceSizeOverflow { operation })
    })
}

fn finite_runtime_value(value: f64, name: &'static str) -> Result<f64, CoreError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CoreError::BackendExecutionFailed(format!(
            "{name} is not finite"
        )))
    }
}
