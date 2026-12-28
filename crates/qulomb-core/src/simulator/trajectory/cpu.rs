//! CPU trajectories use the same state updates as the GPU adapters. Branch
//! weights retain the CPU's ordered, compensated binary64 reduction.

use cubecl::{prelude::*, server::Handle};

use super::{
    checked_bytes, increment_count, invalid_branch_probability, sample_terminal,
    select_and_collapse, select_branch, BranchVisit, PreparedChannel, PreparedOperator,
    StochasticRequest, StochasticResult,
};
use crate::{
    error::CoreError,
    gate::Gate,
    kernels::trajectory::{
        apply_kraus_statevector_kernel, normalize_trajectory_state_kernel,
        restore_trajectory_state_kernel,
    },
    simulator::{
        cpu::initialize_rng,
        density::{embed_local, try_schedule, KrausChannel, Scheduled},
        reduction::CompensatedSum,
        runtime::{gate_grid, host},
    },
    statevector::try_reserve_vec,
};

struct Planes {
    re: Handle,
    im: Handle,
}

impl Planes {
    fn empty(client: &Client, bytes: usize) -> Result<Self, CoreError> {
        Ok(Self {
            re: host::empty(client, bytes)?,
            im: host::empty(client, bytes)?,
        })
    }
}

struct Shot<'a, F> {
    client: &'a Client,
    state: Planes,
    scratch: Planes,
    re: &'a mut [F],
    im: &'a mut [F],
}

pub(super) fn run<F: Float + CubeElement + Into<f64>>(
    client: &Client,
    request: &StochasticRequest<'_>,
    shots: usize,
    (re, im): (&mut [F], &mut [F]),
    probabilities: &mut [f64],
    gate: impl Fn(&Client, &mut Handle, &mut Handle, usize, &Gate) -> Result<(), CoreError>,
    convert: fn(f64) -> F,
) -> Result<StochasticResult, CoreError> {
    let len = re.len();
    let bytes = checked_bytes::<F>(len, "trajectory state plane bytes")?;
    let initial = Planes {
        re: host::upload(client, re)?,
        im: host::upload(client, im)?,
    };
    let mut shot = Shot {
        client,
        state: Planes::empty(client, bytes)?,
        scratch: Planes::empty(client, bytes)?,
        re,
        im,
    };
    let mut prepared = try_reserve_vec(request.applications.len())?;
    for application in request.applications {
        let channel = prepare_channel(client, application.channel(), convert)?;
        prepared.push((application, channel));
    }
    let mut counts = Vec::new();
    let mut rng = initialize_rng(request.seed)?;
    for _ in 0..shots {
        shot.restore(&initial)?;
        try_schedule(
            request.circuit.gates(),
            &prepared,
            |(application, _)| application.after_gate(),
            &mut |step| match step {
                Scheduled::Channel((application, channel)) => shot.apply_channel(
                    channel,
                    application.channel().targets(),
                    probabilities,
                    &mut rng,
                ),
                Scheduled::Gate(operation) => gate(
                    client,
                    &mut shot.state.re,
                    &mut shot.state.im,
                    len,
                    operation,
                ),
            },
        )?;
        let outcome = shot.terminal_outcome(&mut rng)?;
        increment_count(&mut counts, outcome)?;
    }
    Ok(StochasticResult { counts })
}

pub(super) fn prepare_channel<F: CubeElement>(
    client: &Client,
    channel: &KrausChannel,
    convert: fn(f64) -> F,
) -> Result<PreparedChannel, CoreError> {
    let mut targets = try_reserve_vec(channel.targets().len())?;
    for &target in channel.targets() {
        targets.push(
            u32::try_from(target).map_err(|_| CoreError::ResourceSizeOverflow {
                operation: "trajectory target conversion",
            })?,
        );
    }
    let mut operators = try_reserve_vec(channel.operators().len())?;
    let upload = |source: &[f64]| {
        let mut values = try_reserve_vec(source.len())?;
        values.extend(source.iter().copied().map(convert));
        host::upload(client, &values)
    };
    for operator in channel.operators() {
        operators.push(PreparedOperator {
            real: upload(operator.real())?,
            imaginary: upload(operator.imaginary())?,
        });
    }
    Ok(PreparedChannel {
        targets: host::upload(client, &targets)?,
        target_count: targets.len(),
        dimension: channel.dimension(),
        operators,
    })
}

impl<F: Float + CubeElement + Into<f64>> Shot<'_, F> {
    fn grid(&self, matrix_len: usize) -> Result<(CubeCount, CubeDim, AddressType), CoreError> {
        let len = self.re.len();
        let address = if u32::try_from(len.max(matrix_len)).is_ok() {
            AddressType::U32
        } else {
            AddressType::U64
        };
        gate_grid(self.client, len, address).map_err(CoreError::BackendExecutionFailed)
    }

    fn restore(&mut self, initial: &Planes) -> Result<(), CoreError> {
        let len = self.re.len();
        let (count, dim, address) = self.grid(0)?;
        // SAFETY: all four planes are disjoint and hold exactly len elements of F.
        unsafe {
            restore_trajectory_state_kernel::launch_unchecked::<F>(
                self.client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(initial.re.clone(), len),
                BufferArg::from_raw_parts(initial.im.clone(), len),
                BufferArg::from_raw_parts(self.state.re.clone(), len),
                BufferArg::from_raw_parts(self.state.im.clone(), len),
                len,
            );
        }
        Ok(())
    }

    fn apply_channel(
        &mut self,
        channel: &PreparedChannel,
        targets: &[usize],
        probabilities: &mut [f64],
        rng: &mut u64,
    ) -> Result<(), CoreError> {
        let weights = probabilities
            .get_mut(..channel.operators.len())
            .ok_or_else(|| {
                CoreError::BackendExecutionFailed(
                    "trajectory branch probability scratch is smaller than planned".to_owned(),
                )
            })?;
        select_and_collapse(
            weights,
            |weights| select_branch(weights, rng),
            &mut |visit| {
                let (index, collapse) = match visit {
                    BranchVisit::Weight(index) => (index, false),
                    BranchVisit::Collapse(index) => (index, true),
                };
                let norm = self.apply_kraus(channel, &channel.operators[index], targets)?;
                if collapse {
                    self.normalize(norm)?;
                    std::mem::swap(&mut self.state, &mut self.scratch);
                }
                Ok(norm)
            },
        )
    }

    fn apply_kraus(
        &mut self,
        channel: &PreparedChannel,
        operator: &PreparedOperator,
        targets: &[usize],
    ) -> Result<f64, CoreError> {
        let len = self.re.len();
        let dimension = channel.dimension;
        let matrix_len =
            dimension
                .checked_mul(dimension)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "trajectory Kraus matrix element count",
                })?;
        let (count, dim, address) = self.grid(matrix_len)?;
        // SAFETY: the channel validates unique in-range targets and square matrices.
        // Every work item writes one index of the separate candidate state.
        unsafe {
            apply_kraus_statevector_kernel::launch_unchecked::<F>(
                self.client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.state.re.clone(), len),
                BufferArg::from_raw_parts(self.state.im.clone(), len),
                BufferArg::from_raw_parts(self.scratch.re.clone(), len),
                BufferArg::from_raw_parts(self.scratch.im.clone(), len),
                BufferArg::from_raw_parts(operator.real.clone(), matrix_len),
                BufferArg::from_raw_parts(operator.imaginary.clone(), matrix_len),
                BufferArg::from_raw_parts(channel.targets.clone(), channel.target_count),
                len,
                dimension,
                channel.target_count,
            );
        }
        host::read_into(self.client, self.scratch.re.clone(), self.re)?;
        host::read_into(self.client, self.scratch.im.clone(), self.im)?;
        let mut norm = CompensatedSum::default();
        let mask = targets
            .iter()
            .fold(0usize, |mask, &bit| mask | (1usize << bit));
        for base in 0..len {
            if base & mask == 0 {
                for row in 0..dimension {
                    norm.add(self.probability(embed_local(base, row, targets)));
                }
            }
        }
        let norm = norm.finish();
        if !norm.is_finite() || norm < 0.0 {
            return Err(invalid_branch_probability());
        }
        Ok(norm)
    }

    fn probability(&self, index: usize) -> f64 {
        let real: f64 = self.re[index].into();
        let imaginary: f64 = self.im[index].into();
        real * real + imaginary * imaginary
    }

    fn normalize(&mut self, norm: f64) -> Result<(), CoreError> {
        if !norm.is_finite() || norm <= 0.0 {
            return Err(invalid_branch_probability());
        }
        let len = self.re.len();
        let (count, dim, address) = self.grid(0)?;
        // SAFETY: every lane scales its own amplitude in the two disjoint scratch planes.
        unsafe {
            normalize_trajectory_state_kernel::launch_unchecked::<F, f64>(
                self.client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.scratch.re.clone(), len),
                BufferArg::from_raw_parts(self.scratch.im.clone(), len),
                len,
                norm.sqrt().recip(),
            );
        }
        Ok(())
    }

    fn terminal_outcome(&mut self, rng: &mut u64) -> Result<u64, CoreError> {
        host::read_into(self.client, self.state.re.clone(), self.re)?;
        host::read_into(self.client, self.state.im.clone(), self.im)?;
        let outcome = sample_terminal(self.re.len(), rng, |index| self.probability(index))?;
        u64::try_from(outcome).map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "trajectory terminal basis index conversion",
        })
    }
}
