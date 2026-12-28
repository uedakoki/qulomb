//! Row-major density execution with a caller-selected `CubeCL` client.

use super::{
    finite_runtime_value, output_parts, try_schedule, validate_expectations, zeroed_vec,
    DensityRequest, DensityResourceEstimate, DensityResult, KrausChannel, Scheduled,
};
use crate::{
    error::CoreError,
    gate::Gate,
    kernels::density::{
        conjugate_density_imaginary_kernel, density_diagonal_kernel,
        density_pauli_contributions_kernel, initialize_density_kernel, kraus_density_kernel,
        pure_state_density_kernel,
    },
    simulator::{
        cpu::{launch_f32_with_offset, launch_f64_with_offset},
        reduction::CompensatedSum,
        runtime::{gate_grid, host, pauli::pauli_masks},
        InitialState,
    },
    statevector::{try_reserve_vec, Precision},
};
use cubecl::{prelude::*, server::Handle};

type LaunchGate =
    fn(&Client, &mut Handle, &mut Handle, usize, &Gate, usize) -> Result<(), CoreError>;

pub(super) fn execute(
    request: &DensityRequest<'_>,
    len: usize,
    estimate: DensityResourceEstimate,
) -> Result<DensityResult, CoreError> {
    host::with_client(|client| match request.options.precision {
        Precision::F32 => run::<f32>(
            client,
            request,
            len,
            estimate,
            launch_f32_with_offset,
            |x| x as f32,
        ),
        Precision::F64 => run::<f64>(
            client,
            request,
            len,
            estimate,
            launch_f64_with_offset,
            |x| x,
        ),
    })
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
pub(super) fn execute_gpu(
    client: &Client,
    request: &DensityRequest<'_>,
    len: usize,
    estimate: DensityResourceEstimate,
) -> Result<DensityResult, CoreError> {
    match request.options.precision {
        Precision::F32 => run::<f32>(
            client,
            request,
            len,
            estimate,
            launch_f32_with_offset,
            |x| x as f32,
        ),
        Precision::F64 => run::<f64>(
            client,
            request,
            len,
            estimate,
            launch_f64_with_offset,
            |x| x,
        ),
    }
}

struct Matrix {
    re: Handle,
    im: Handle,
    len: usize,
    cells: usize,
}

fn run<F: Float + CubeElement + Default + Into<f64>>(
    client: &Client,
    request: &DensityRequest<'_>,
    len: usize,
    estimate: DensityResourceEstimate,
    gate: LaunchGate,
    cast: fn(f64) -> F,
) -> Result<DensityResult, CoreError> {
    let cells = estimate.matrix_elements;
    let allocate = || -> Result<Matrix, CoreError> {
        let bytes = cells * size_of::<F>();
        Ok(Matrix {
            re: host::empty(client, bytes)?,
            im: host::empty(client, bytes)?,
            len,
            cells,
        })
    };
    let mut state = allocate()?;
    state.initialize::<F>(client, request.options.initial_state)?;
    let mut spare = (estimate.channel_scratch_elements != 0)
        .then(allocate)
        .transpose()?;
    try_schedule(
        request.circuit.gates(),
        request.channel_applications,
        |a| a.after_gate(),
        &mut |step| match step {
            Scheduled::Channel(application) => {
                let destination = spare.as_mut().ok_or_else(|| {
                    CoreError::BackendExecutionFailed(
                        "density channel destination is missing".to_owned(),
                    )
                })?;
                state.apply_channel(client, application.channel(), destination, cast)?;
                std::mem::swap(&mut state, destination);
                Ok(())
            }
            Scheduled::Gate(Gate::GlobalPhase { .. }) => Ok(()),
            Scheduled::Gate(operation) => {
                // Row-major storage puts the row qubits above the column qubits.
                for offset in [request.circuit.n_qubits(), 0] {
                    gate(
                        client,
                        &mut state.re,
                        &mut state.im,
                        cells,
                        operation,
                        offset,
                    )?;
                    state.conjugate::<F>(client)?;
                    if matches!(operation, Gate::UnitaryMatrix(u) if u.targets().len() > 2) {
                        // Release the old planes before allocating the next gate output.
                        host::sync(client, &[&state.re, &state.im])?;
                    }
                }
                Ok(())
            }
        },
    )?;
    drop(spare);
    state.result::<F>(client, request)
}

fn grid(client: &Client, work: usize) -> Result<(CubeCount, CubeDim, AddressType), CoreError> {
    let address = if host::is_cpu(client) {
        AddressType::U64
    } else {
        AddressType::U32
    };
    gate_grid(client, work, address).map_err(CoreError::BackendExecutionFailed)
}

impl Matrix {
    fn initialize<F: Float>(
        &self,
        client: &Client,
        initial: InitialState<'_>,
    ) -> Result<(), CoreError> {
        let (count, dim, address) = grid(client, self.cells)?;
        let (re, im) = match initial {
            InitialState::Zero | InitialState::Basis(_) => {
                let basis = if let InitialState::Basis(index) = initial {
                    index
                } else {
                    0
                };
                // SAFETY: Both planes have len² entries, and each lane writes one cell.
                unsafe {
                    initialize_density_kernel::launch_unchecked::<F>(
                        client,
                        count,
                        dim,
                        address,
                        BufferArg::from_raw_parts(self.re.clone(), self.cells),
                        BufferArg::from_raw_parts(self.im.clone(), self.cells),
                        self.len,
                        basis,
                        1,
                    );
                }
                return Ok(());
            }
            InitialState::F32StateVector { re, im } => {
                (host::upload(client, re)?, host::upload(client, im)?)
            }
            InitialState::F64StateVector { re, im } => {
                (host::upload(client, re)?, host::upload(client, im)?)
            }
        };
        // SAFETY: Validation guarantees the input planes have length len and precision F.
        // Both outputs are distinct from them and cover the full outer product.
        unsafe {
            pure_state_density_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(re, self.len),
                BufferArg::from_raw_parts(im, self.len),
                BufferArg::from_raw_parts(self.re.clone(), self.cells),
                BufferArg::from_raw_parts(self.im.clone(), self.cells),
                self.len,
            );
        }
        // The input planes must expire before the channel workspace is allocated.
        host::sync(client, &[&self.re, &self.im])
    }

    fn conjugate<F: Float>(&self, client: &Client) -> Result<(), CoreError> {
        let (count, dim, address) = grid(client, self.cells)?;
        // SAFETY: Each lane negates its own cell of the imaginary plane.
        unsafe {
            conjugate_density_imaginary_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.im.clone(), self.cells),
                self.cells,
            );
        }
        Ok(())
    }

    fn apply_channel<F: Float + CubeElement>(
        &self,
        client: &Client,
        channel: &KrausChannel,
        destination: &Self,
        cast: fn(f64) -> F,
    ) -> Result<(), CoreError> {
        let arity = channel.targets().len();
        let targets = {
            let mut indices = try_reserve_vec::<u32>(arity)?;
            for &target in channel.targets() {
                indices
                    .push(u32::try_from(target).map_err(|_| CoreError::QubitOutOfRange(target))?);
            }
            host::upload(client, &indices)?
        };
        let dimension = channel.dimension();
        let elements = dimension * dimension;
        let mut converted = try_reserve_vec::<F>(elements)?;
        let mut upload = |values: &[f64]| {
            converted.clear();
            converted.extend(values.iter().copied().map(cast));
            host::upload(client, &converted)
        };
        // Stream one operator at a time so the workspace is independent of their count.
        for (index, operator) in channel.operators().iter().enumerate() {
            let re = upload(operator.real())?;
            let im = upload(operator.imaginary())?;
            let (count, dim, address) = grid(client, self.cells)?;
            // SAFETY: Each validated operator has dimension² entries. The destination
            // is separate and initialized by the first operator before accumulation.
            unsafe {
                kraus_density_kernel::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    address,
                    BufferArg::from_raw_parts(self.re.clone(), self.cells),
                    BufferArg::from_raw_parts(self.im.clone(), self.cells),
                    BufferArg::from_raw_parts(destination.re.clone(), self.cells),
                    BufferArg::from_raw_parts(destination.im.clone(), self.cells),
                    BufferArg::from_raw_parts(targets.clone(), arity),
                    BufferArg::from_raw_parts(re, elements),
                    BufferArg::from_raw_parts(im, elements),
                    self.len,
                    arity,
                    dimension,
                    1,
                    index != 0,
                );
            }
            // Bound the queued coefficient buffers to one operator.
            host::sync(client, &[&destination.re, &destination.im])?;
        }
        Ok(())
    }

    fn result<F: Float + CubeElement + Default + Into<f64>>(
        &self,
        client: &Client,
        request: &DensityRequest<'_>,
    ) -> Result<DensityResult, CoreError> {
        let len = self.len;
        let (want_probabilities, terms) = output_parts(request.output);
        let terms = terms.unwrap_or_default();
        let mut probabilities = want_probabilities
            .then(|| try_reserve_vec::<f64>(len))
            .transpose()?;
        let mut expectations = try_reserve_vec::<f64>(terms.len())?;
        let row = host::empty(client, len * size_of::<F>())?;
        let (count, dim, address) = grid(client, len)?;
        // SAFETY: The diagonal has len cells in the validated len² real plane.
        unsafe {
            density_diagonal_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.re.clone(), self.cells),
                BufferArg::from_raw_parts(row.clone(), len),
                len,
            );
        }
        let mut values = zeroed_vec::<F>(len)?;
        host::read_into(client, row.clone(), &mut values)?;
        let trace = finite_runtime_value(sum(&values), "density trace")?;
        if let Some(output) = &mut probabilities {
            let tolerance = match request.options.precision {
                Precision::F32 => 32.0 * f64::from(f32::EPSILON),
                Precision::F64 => 64.0 * f64::EPSILON,
            };
            for &entry in &values {
                let value: f64 = entry.into();
                if !value.is_finite() || value < -tolerance {
                    return Err(CoreError::BackendExecutionFailed(
                        "density matrix produced an invalid diagonal probability".to_owned(),
                    ));
                }
                output.push(value.max(0.0));
            }
        }
        for term in terms {
            let (flip, parity, phase) = pauli_masks(request.circuit.n_qubits(), term)?;
            let (count, dim, address) = grid(client, len)?;
            // SAFETY: Valid Pauli masks keep the XOR column below len and each
            // lane owns one scalar in the reusable contribution buffer.
            unsafe {
                density_pauli_contributions_kernel::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    address,
                    BufferArg::from_raw_parts(self.re.clone(), self.cells),
                    BufferArg::from_raw_parts(self.im.clone(), self.cells),
                    BufferArg::from_raw_parts(row.clone(), len),
                    flip as u32,
                    (flip >> 32) as u32,
                    parity as u32,
                    (parity >> 32) as u32,
                    phase,
                    len,
                );
            }
            #[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
            if !host::is_cpu(client) {
                expectations.push(device_sum::<F>(client, &row, len)?);
                continue;
            }
            host::read_into(client, row.clone(), &mut values)?;
            expectations.push(sum(&values));
        }
        validate_expectations(&expectations)?;
        Ok(DensityResult::from_parts(
            trace,
            probabilities,
            expectations,
        ))
    }
}

fn sum<F: Copy + Into<f64>>(values: &[F]) -> f64 {
    let mut total = CompensatedSum::default();
    for &value in values {
        total.add(value.into());
    }
    total.finish()
}

#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "linux")))]
fn device_sum<F: Float + CubeElement + Default + Into<f64>>(
    client: &Client,
    row: &Handle,
    len: usize,
) -> Result<f64, CoreError> {
    use crate::kernels::pauli_expectation::folded::finish_serial;

    let output = host::empty(client, size_of::<F>())?;
    // SAFETY: One invocation reduces the entire nonempty power-of-two row
    // in place, writing only slot zero of the separate scalar buffer.
    unsafe {
        finish_serial::launch_unchecked::<F>(
            client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            AddressType::U32,
            BufferArg::from_raw_parts(row.clone(), len),
            BufferArg::from_raw_parts(output.clone(), 1),
            len,
            len,
            0,
            0,
            0,
            0,
        );
    }
    let mut value = [F::default()];
    host::read_into(client, output, &mut value)?;
    Ok(value[0].into())
}
