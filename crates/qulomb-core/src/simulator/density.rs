//! CPU and GPU execution for exact mixed-state requests.
//!
//! This module accepts QURI-neutral Kraus operators and a gate-boundary
//! schedule. It keeps the density matrix private and returns only requested
//! reductions.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, Pauli},
    simulator::{cpu::complex_mul_f64, reduction::CompensatedSum, InitialState, RunOptions},
    statevector::{state_len, try_reserve_vec, LogicalIndexLanes, Precision},
};

mod cube;

// One ordered stream per density evaluation or trajectory shot. The caller
// validates nondecreasing boundaries in 0..=gates.len() before allocation.
pub(super) enum Scheduled<'a, G, A> {
    Gate(&'a G),
    Channel(&'a A),
}

pub(super) fn try_schedule<G, A, E>(
    gates: &[G],
    applications: &[A],
    after_gate: impl Fn(&A) -> usize,
    perform: &mut impl FnMut(Scheduled<'_, G, A>) -> Result<(), E>,
) -> Result<(), E> {
    let mut gate = 0;
    let mut app = 0;
    loop {
        if app < applications.len() && after_gate(&applications[app]) == gate {
            perform(Scheduled::Channel(&applications[app]))?;
            app += 1;
        } else if gate < gates.len() {
            perform(Scheduled::Gate(&gates[gate]))?;
            gate += 1;
        } else {
            return Ok(());
        }
    }
}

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

/// QURI-independent input for exact density-matrix execution.
pub struct DensityRequest<'a> {
    /// Immutable circuit to execute.
    pub circuit: &'a Circuit,
    /// Requested precision and run-scoped pure initial state.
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

    cube::execute(&request, len, estimate)
}

/// Execute a validated density schedule on CUDA without backend fallback.
///
/// # Errors
///
/// Rejects invalid inputs, unavailable capabilities, resource exhaustion and device failures.
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub fn run_cuda(request: DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    validate_density_request(&request)?;
    match request.options.precision {
        Precision::F32 => super::runtime::run_cuda_density(request),
        Precision::F64 => run_gpu(super::gpu::Gpu::Cuda, &request),
    }
}

/// Execute a density schedule on the selected physical Vulkan device.
///
/// # Errors
///
/// Rejects invalid inputs, unavailable capabilities, resource exhaustion and device failures.
#[cfg(feature = "vulkan")]
#[doc(hidden)]
pub fn run_vulkan(request: DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    validate_density_request(&request)?;
    #[cfg(target_os = "linux")]
    {
        run_gpu(super::gpu::Gpu::Vulkan, &request)
    }
    #[cfg(not(target_os = "linux"))]
    Err(CoreError::UnsupportedCapability(
        "vulkan is supported only on linux",
    ))
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
fn run_gpu(gpu: super::gpu::Gpu, request: &DensityRequest<'_>) -> Result<DensityResult, CoreError> {
    use super::{
        gpu::check_grid,
        runtime::{catch_stage, LifecycleStage},
    };

    validate_cpu_density_support(request)?;
    let len = state_len(request.circuit.n_qubits())?;
    let precision = request.options.precision;
    let estimate = estimate_resources(request, len)?;
    let peak = gpu_peak(estimate.peak_bytes, len, precision)?;
    if let Some(limit_bytes) = request.max_memory_bytes {
        if peak > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: peak,
                limit_bytes,
            });
        }
    }
    // Every local coefficient plane, mask and row fits in a full matrix plane.
    let cells = estimate.matrix_elements;
    let plane = cells * precision.scalar_bytes();
    if cells > 1 << 30 {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: plane,
            limit_bytes: (1usize << 30).saturating_mul(precision.scalar_bytes()),
        });
    }
    let (client, limit) = gpu.client(precision)?;
    if plane > limit {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: plane,
            limit_bytes: limit,
        });
    }
    let memory = &client.properties().memory;
    if let Some(limit_bytes) = memory.max_memory().and_then(|n| usize::try_from(n).ok()) {
        if peak > limit_bytes {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: peak,
                limit_bytes,
            });
        }
    }
    check_grid(&client, cells, precision.scalar_bytes())?;
    check_grid(&client, len, precision.scalar_bytes())?;
    catch_stage(gpu.name(), LifecycleStage::Launch, || {
        Ok(cube::execute_gpu(&client, request, len, estimate))
    })?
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
    try_each_gram_pair(matrix_dimension, matrix_dimension, &mut |row, column| {
        let mut real_sum = CompensatedSum::default();
        let mut imaginary_sum = CompensatedSum::default();
        try_each_gram_pair(operator_count, matrix_dimension, &mut |operator, inner| {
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
            let (real, imaginary) = complex_mul_f64((left_re, -left_im), (right_re, right_im));
            real_sum.add(real);
            imaginary_sum.add(imaginary);
            Ok(())
        })?;
        if gram_entry_is_accepted(
            real_sum.finish(),
            imaginary_sum.finish(),
            row == column,
            tolerance,
        ) {
            Ok(())
        } else {
            Err(CoreError::InvalidInput(
                "Kraus operators must be trace-preserving at the requested precision",
            ))
        }
    })
}

fn try_each_gram_pair<E>(
    rows: usize,
    columns: usize,
    visit: &mut impl FnMut(usize, usize) -> Result<(), E>,
) -> Result<(), E> {
    if columns == 0 {
        return Ok(());
    }
    let mut row = 0;
    let mut column = 0;
    while row < rows {
        visit(row, column)?;
        column += 1;
        if column == columns {
            row += 1;
            column = 0;
        }
    }
    Ok(())
}

fn gram_entry_is_accepted(real: f64, imaginary: f64, diagonal: bool, tolerance: f64) -> bool {
    let expected = if diagonal { 1.0 } else { 0.0 };
    if !real.is_finite()
        || !imaginary.is_finite()
        || (real - expected).abs() > tolerance
        || imaginary.abs() > tolerance
    {
        return false;
    }
    true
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
/// The estimate includes `CubeCL` buffers, conversion and reduction storage, and
/// the requested `f64` outputs. It excludes runtime-internal transfer staging
/// and allocator overhead. The bridge can add its own input copies without
/// allocating or inspecting any initial-state or Kraus payloads here.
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

/// Estimate live bytes for the shared Vulkan and CUDA f64 density kernels.
///
/// # Errors
///
/// Returns a resource error if any matrix, upload or readback size overflows.
pub fn estimate_gpu_density_peak_bytes(
    circuit: &Circuit,
    precision: Precision,
    max_channel_arity: usize,
    probability_count: usize,
    expectation_count: usize,
) -> Result<usize, CoreError> {
    let len = state_len(circuit.n_qubits())?;
    let estimate = estimate_density_resources(
        circuit,
        precision,
        max_channel_arity,
        probability_count,
        expectation_count,
        len,
    )?;
    gpu_peak(estimate.peak_bytes, len, precision)
}

fn gpu_peak(peak: usize, len: usize, precision: Precision) -> Result<usize, CoreError> {
    // Device readback can allocate a separate row while the host destination
    // and device row are still live. A scalar reduction needs one extra slot.
    let staging = checked_density_product(&[len, precision.scalar_bytes()], "GPU density staging")?;
    checked_sum(
        &[peak, staging, precision.scalar_bytes()],
        "GPU density peak",
    )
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

    let gate_upload_peak =
        super::resource::cuda_unitary_upload_peak(circuit.gates(), circuit.n_qubits())?;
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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(7)]
fn cuda_density_peak_reuses_upload_space() {
    let circuit = crate::circuit::CircuitBuilder::new(2)
        .unwrap()
        .build()
        .unwrap();
    let channels: bool = kani::any();
    let expectations: usize = kani::any();
    kani::assume(expectations <= 32);
    let peak = if channels {
        estimate_cuda_density_peak_bytes(&circuit, &[(1, 1), (1, 2)], true, 4, expectations)
    } else {
        estimate_cuda_density_peak_bytes(&circuit, &[], true, 4, expectations)
    }
    .unwrap();

    // Two 128-byte planes; sequential uploads need 52 and 100 bytes, not 152.
    let initialization = 320 + 8 * expectations;
    let execution = 256 + 8 * expectations + if channels { 100 } else { 0 };
    let output = 204 + 12 * expectations + 4 * (expectations + 1).max(4);
    assert_eq!(peak, initialization.max(execution).max(output));

    kani::cover!(!channels && expectations == 0 && peak == 320);
    kani::cover!(channels && expectations == 0 && peak == 356);
    kani::cover!(channels && expectations == 32 && peak == 720);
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

    // Only wide unitaries need an out-of-place gate launch. Their upload
    // retains two coefficient planes, one conversion plane and the low/high
    // target masks on both host and device.
    let mut gate_bytes = 0;
    for gate in circuit.gates() {
        if let Gate::UnitaryMatrix(unitary) = gate {
            let arity = unitary.targets().len();
            if arity > 2 {
                let dim = state_len(arity)?;
                let coefficients = checked_density_product(
                    &[dim, dim, scalar_bytes, 3],
                    "density unitary coefficient upload bytes",
                )?;
                let masks = checked_density_product(
                    &[arity, size_of::<u32>(), 4],
                    "density unitary address masks",
                )?;
                gate_bytes = gate_bytes.max(checked_sum(
                    &[matrix_bytes, coefficients, masks],
                    "density unitary dispatch bytes",
                )?);
            }
        }
    }
    // Stream one operator at a time. Its two uploaded planes coexist with
    // one conversion plane and the device target list. The host target list
    // is released before conversion starts.
    let channel_scratch_elements = if max_channel_arity == 0 {
        0
    } else {
        let dimension = state_len(max_channel_arity)?;
        checked_density_product(
            &[dimension, dimension],
            "density channel local matrix element count",
        )?
    };
    let channel_upload = checked_sum(
        &[
            checked_density_product(
                &[channel_scratch_elements, scalar_bytes, 3],
                "density channel coefficient upload bytes",
            )?,
            checked_density_product(
                &[max_channel_arity, size_of::<u32>()],
                "density channel target bytes",
            )?,
        ],
        "density channel upload bytes",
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
            gate_bytes.max(channel_upload),
        ],
        "density execution peak allocation sum",
    )?;

    // CPU readback borrows the CubeCL row. The row and the host reduction
    // vector also bound the two initial-state planes, and the channel
    // destination is no longer live.
    let row_bytes = checked_density_product(
        &[len, scalar_bytes, 2],
        "density diagonal and Pauli readback bytes",
    )?;
    let output_bytes = requested_output_bytes(probability_count, expectation_count)?;
    let output_peak = checked_sum(
        &[matrix_bytes, row_bytes, output_bytes],
        "density output peak allocation sum",
    )?;

    Ok(DensityResourceEstimate {
        matrix_elements,
        peak_bytes: execution_peak.max(output_peak),
        channel_scratch_elements,
    })
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(6)]
fn cpu_density_peak_keeps_phases_separate() {
    let circuit = crate::circuit::CircuitBuilder::new(2)
        .unwrap()
        .build()
        .unwrap();
    let (precision, bytes) = if kani::any() {
        (Precision::F32, 8)
    } else {
        (Precision::F64, 16)
    };
    let [arity, expectations]: [usize; 2] = kani::any();
    kani::assume(arity <= 2 && expectations <= 127);
    let probabilities = if kani::any() { 4 } else { 0 };
    let peak =
        estimate_cpu_peak_bytes(&circuit, precision, arity, probabilities, expectations).unwrap();

    // A channel adds the destination, three scalar coefficient planes and
    // an uploaded u32 per target. Row readback reuses that phase's storage.
    let execution = [16, 32 + 6, 32 + 24][arity] * bytes + 4 * arity;
    let output = (16 + 4) * bytes + 8 * (probabilities + expectations);
    if execution > output {
        assert_eq!(peak, execution);
    } else {
        assert_eq!(peak, output);
    }
    kani::cover!(arity == 0);
    kani::cover!(arity == 2 && execution > output);
    kani::cover!(arity == 1 && output > execution);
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

pub(super) fn embed_local(base: usize, local: usize, targets: &[usize]) -> usize {
    let mut index = base;
    let mut bit = 0;
    while bit < targets.len() {
        if (local >> bit) & 1 == 1 {
            index |= 1usize << targets[bit];
        }
        bit += 1;
    }
    index
}

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(4)]
fn embed_local_preserves_target_order() {
    let [a, b, c, base, local]: [usize; 5] = kani::any();
    kani::assume(a < 6 && b < 6 && c < 6 && a != b && a != c && b != c);
    let mask = (1 << a) | (1 << b) | (1 << c);
    kani::assume(base < 64 && base & mask == 0 && local < 8);

    let index = embed_local(base, local, &[a, b, c]);
    assert!(index < 64);
    assert!((index >> a) & 1 == local & 1);
    assert!((index >> b) & 1 == (local >> 1) & 1);
    assert!((index >> c) & 1 == (local >> 2) & 1);
    assert!(index & !mask == base);
    kani::cover!(a == 4 && b == 0 && c == 2 && base == 2 && local == 1 && index == 18);
}

type PauliTerms<'a> = &'a [Vec<(Pauli, usize)>];

#[cfg(any(feature = "metal", feature = "cuda"))]
pub(super) fn channel_shapes(
    request: &DensityRequest<'_>,
) -> Result<Vec<(usize, usize)>, CoreError> {
    let mut shapes = try_reserve_vec(request.channel_applications.len())?;
    shapes.extend(request.channel_applications.iter().map(|application| {
        (
            application.channel().targets().len(),
            application.channel().operators().len(),
        )
    }));
    Ok(shapes)
}

pub(super) fn output_parts<'a>(output: DensityOutputRequest<'a>) -> (bool, Option<PauliTerms<'a>>) {
    match output {
        DensityOutputRequest::DiagonalProbabilities => (true, None),
        DensityOutputRequest::PauliExpectations(terms) => (false, Some(terms)),
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(terms) => (true, Some(terms)),
    }
}

fn validate_expectations(expectations: &[f64]) -> Result<(), CoreError> {
    if expectations.iter().any(|value| !value.is_finite()) {
        return Err(CoreError::BackendExecutionFailed(
            "density matrix produced a non-finite Pauli expectation".to_owned(),
        ));
    }
    Ok(())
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

#[cfg(all(test, feature = "vulkan", target_os = "linux"))]
#[test]
fn vulkan_density_checks_precision_budget_before_device_lookup() -> Result<(), CoreError> {
    let circuit = crate::circuit::CircuitBuilder::new(1)?.build()?;
    let channel = KrausChannel::new(
        vec![0],
        vec![KrausOperator::new(vec![1., 0., 0., 1.], vec![0.; 4])?],
    )?;
    let applications = [DensityChannelApplication::new(0, &channel)];
    for precision in [Precision::F32, Precision::F64] {
        // Four matrix planes, three streamed coefficient planes, one target,
        // one readback row and a scalar slot.
        let required = (4 * 4 + 3 * 4 + 2 + 1) * precision.scalar_bytes() + size_of::<u32>();
        assert_eq!(
            estimate_gpu_density_peak_bytes(&circuit, precision, 1, 2, 0)?,
            required
        );
        let request = DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            channel_applications: &applications,
            output: DensityOutputRequest::DiagonalProbabilities,
            max_memory_bytes: Some(required - 1),
        };
        assert_eq!(
            run_vulkan(request),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: required,
                limit_bytes: required - 1,
            })
        );
    }
    Ok(())
}
