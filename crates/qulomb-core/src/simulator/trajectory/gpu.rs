//! Typed trajectory reductions on the selected device.
use super::{
    checked_bytes, cpu::prepare_channel, increment_count, invalid_branch_probability,
    select_and_collapse, select_branch, validate_request, BranchVisit, PreparedChannel,
    PreparedOperator, StochasticRequest, StochasticResult,
};
use crate::{
    error::CoreError,
    gate::Gate,
    kernels::trajectory::{
        apply_kraus_statevector_kernel, normalize_trajectory_state_kernel,
        restore_trajectory_state_kernel,
    },
    simulator::{
        cpu::{initialize_rng, kernels::Amplitude, launch_f32, launch_f64, next_random},
        density::{try_schedule, Scheduled},
        gpu::{check_capacity, check_grid, Gpu},
        plan,
        runtime::{catch_stage, gate_grid, host, LifecycleStage},
        PlanBackend, PlanBackendKind,
    },
    statevector::{try_reserve_vec, StateVector, StateVectorPartsMut},
};
use cubecl::{prelude::*, server::Handle};

fn preflight(gpu: Gpu, request: &StochasticRequest<'_>, len: usize) -> Result<Client, CoreError> {
    const OVERFLOW: CoreError = CoreError::ResourceSizeOverflow {
        operation: "GPU trajectory workspace",
    };
    let precision = request.options.precision;
    let scalar = precision.scalar_bytes();
    let plane = len.checked_mul(scalar).ok_or(OVERFLOW)?;
    if len > 1 << 30 {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: plane,
            limit_bytes: (1usize << 30).saturating_mul(scalar),
        });
    }
    let (gates, gate_bytes) =
        plan::gate_scratch(request.circuit, &PlanBackend::Gpu(None), precision)?;
    let mut largest = gates.largest_bytes.max(plane * 2);
    // The active pair coexists with the initial and candidate pairs, tree and outcome.
    let mut scratch = plane
        .checked_mul(6)
        .and_then(|n| n.checked_add(gate_bytes))
        .ok_or(OVERFLOW)?;
    for application in request.applications {
        let channel = application.channel();
        let targets = size_of::<u32>() * channel.targets().len();
        let elements = channel
            .dimension()
            .checked_mul(channel.dimension())
            .ok_or(OVERFLOW)?;
        let matrix = elements.checked_mul(scalar).ok_or(OVERFLOW)?;
        if elements > u32::MAX as usize {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: matrix,
                limit_bytes: (u32::MAX as usize).saturating_mul(scalar),
            });
        }
        largest = largest.max(matrix).max(targets);
        scratch = matrix
            .checked_mul(2)
            .and_then(|n| n.checked_mul(channel.operators().len()))
            .and_then(|n| n.checked_add(targets))
            .and_then(|n| n.checked_add(scratch))
            .ok_or(OVERFLOW)?;
    }
    let (client, limit) = gpu.client(precision)?;
    if largest > limit {
        return Err(CoreError::ResourceLimitExceeded {
            requested_bytes: largest,
            limit_bytes: limit,
        });
    }
    check_capacity(
        plane,
        scratch,
        size_of::<u32>(),
        client.properties().memory.max_memory(),
    )?;
    check_grid(&client, len, scalar)?;
    Ok(client)
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn leaves<F: Float>(re: &[F], im: &[F], nodes: &mut [F], len: usize) {
    let i = ABSOLUTE_POS;
    if i < len {
        nodes[len + i] = re[i] * re[i] + im[i] * im[i];
        if i == 0usize {
            nodes[0] = F::new(0.0f32);
        }
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn level<F: Float>(nodes: &mut [F], width: usize) {
    let i = ABSOLUTE_POS;
    if i < width {
        let parent = width + i;
        nodes[parent] = nodes[parent * 2usize] + nodes[parent * 2usize + 1usize];
    }
}

#[cube(launch_unchecked, address_type = "dynamic")]
fn sample<F: Float + LaunchArg>(nodes: &[F], output: &mut [u32], len: usize, draw: F) {
    let total = nodes[1];
    let zero = F::new(0.0f32);
    if !(total > zero && total <= F::max_value()) {
        output[0] = len as u32;
        terminate!();
    }
    let mut threshold = draw * total;
    let mut node = 1usize;
    while node < len {
        let left = node * 2usize;
        let weight = nodes[left];
        if weight <= zero || (nodes[left + 1usize] > zero && threshold >= weight) {
            threshold -= weight;
            node = left + 1usize;
        } else {
            node = left;
        }
    }
    output[0] = (node - len) as u32;
}

struct Tree {
    nodes: Handle,
    outcome: Handle,
    len: usize,
}

impl Tree {
    fn new(client: &Client, len: usize, bytes: usize) -> Result<Self, CoreError> {
        Ok(Self {
            nodes: host::empty(client, 2 * bytes)?,
            outcome: host::empty(client, size_of::<u32>())?,
            len,
        })
    }

    fn reduce<F: Amplitude>(
        &self,
        client: &Client,
        re: &Handle,
        im: &Handle,
    ) -> Result<(), CoreError> {
        let len = self.len;
        let grid =
            |n| gate_grid(client, n, AddressType::U32).map_err(CoreError::BackendExecutionFailed);
        let (count, dim, address) = grid(len)?;
        // SAFETY: each leaf owns one slot in the second half. Each level
        // writes disjoint parents after both child slots have been produced.
        unsafe {
            leaves::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(re.clone(), len),
                BufferArg::from_raw_parts(im.clone(), len),
                BufferArg::from_raw_parts(self.nodes.clone(), 2 * len),
                len,
            );
            let mut width = len / 2;
            while width > 0 {
                let (count, dim, address) = grid(width)?;
                level::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    address,
                    BufferArg::from_raw_parts(self.nodes.clone(), 2 * len),
                    width,
                );
                width /= 2;
            }
        }
        Ok(())
    }

    fn mass<F: Amplitude + Into<f64>>(&self, client: &Client) -> Result<f64, CoreError> {
        let mut prefix = [F::coefficient(0.0); 2];
        let trim = (self.len - 1) * 2 * size_of::<F>();
        host::read_into(
            client,
            self.nodes.clone().offset_end(trim as u64),
            &mut prefix,
        )?;
        Ok(prefix[1].into())
    }

    fn sample<F: Amplitude>(&self, client: &Client, threshold: F) -> Result<u64, CoreError> {
        // SAFETY: a single lane descends the completed tree and writes one u32.
        unsafe {
            sample::launch_unchecked::<F>(
                client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(1),
                AddressType::U32,
                BufferArg::from_raw_parts(self.nodes.clone(), 2 * self.len),
                BufferArg::from_raw_parts(self.outcome.clone(), 1),
                self.len,
                threshold,
            );
        }
        let mut output = [0u32];
        host::read_into(client, self.outcome.clone(), &mut output)?;
        if output[0] as usize >= self.len {
            return Err(super::invalid_branch_probability());
        }
        Ok(u64::from(output[0]))
    }
}

pub(super) fn run(gpu: Gpu, request: StochasticRequest<'_>) -> Result<StochasticResult, CoreError> {
    if request.shots == 0 {
        return Ok(StochasticResult { counts: Vec::new() });
    }
    let shots = usize::try_from(request.shots).map_err(|_| CoreError::ResourceSizeOverflow {
        operation: "trajectory shot count conversion",
    })?;
    let len = validate_request(&request, PlanBackendKind::Gpu(gpu))?;
    let client = preflight(gpu, &request, len)?;
    let mut state = StateVector::try_zero_with_validated_len(len, request.options.precision)?;
    super::initialize_state(&mut state, request.options.initial_state)?;
    catch_stage(gpu.name(), LifecycleStage::Launch, || {
        Ok(match state.parts_mut() {
            StateVectorPartsMut::F32 { re, im } => {
                execute(&client, &request, shots, (re, im), launch_f32)
            }
            StateVectorPartsMut::F64 { re, im } => {
                execute(&client, &request, shots, (re, im), launch_f64)
            }
        })
    })?
}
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

struct Shot<'a> {
    client: &'a Client,
    state: Planes,
    scratch: Planes,
    tree: Tree,
}

fn execute<F: Amplitude + Into<f64>>(
    client: &Client,
    request: &StochasticRequest<'_>,
    shots: usize,
    (re, im): (&mut [F], &mut [F]),
    gate: impl Fn(&Client, &mut Handle, &mut Handle, usize, &Gate) -> Result<(), CoreError>,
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
        tree: Tree::new(client, len, bytes)?,
    };
    let mut prepared = try_reserve_vec(request.applications.len())?;
    for application in request.applications {
        let channel = prepare_channel(client, application.channel(), F::coefficient)?;
        prepared.push((application, channel));
    }
    let max_ops = prepared
        .iter()
        .map(|(_, channel)| channel.operators.len())
        .max()
        .unwrap_or(0);
    let mut probabilities = try_reserve_vec(max_ops)?;
    probabilities.resize(max_ops, 0.0);
    let mut counts = try_reserve_vec(len.min(shots))?;
    let mut rng = initialize_rng(request.seed)?;
    for _ in 0..shots {
        shot.restore::<F>(&initial)?;
        try_schedule(
            request.circuit.gates(),
            &prepared,
            |(application, _)| application.after_gate(),
            &mut |step| match step {
                Scheduled::Channel((_, channel)) => {
                    shot.apply_channel::<F>(channel, &mut probabilities, &mut rng)
                }
                Scheduled::Gate(operation) => gate(
                    client,
                    &mut shot.state.re,
                    &mut shot.state.im,
                    len,
                    operation,
                ),
            },
        )?;
        shot.tree
            .reduce::<F>(client, &shot.state.re, &shot.state.im)?;
        let outcome = shot
            .tree
            .sample(client, F::coefficient(next_random(&mut rng)))?;
        increment_count(&mut counts, outcome)?;
    }
    Ok(StochasticResult { counts })
}

impl Shot<'_> {
    fn grid(&self) -> Result<(CubeCount, CubeDim, AddressType), CoreError> {
        gate_grid(self.client, self.tree.len, AddressType::U32)
            .map_err(CoreError::BackendExecutionFailed)
    }
    fn restore<F: Amplitude>(&mut self, initial: &Planes) -> Result<(), CoreError> {
        let len = self.tree.len;
        let (count, dim, address) = self.grid()?;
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

    fn apply_channel<F: Amplitude + Into<f64>>(
        &mut self,
        channel: &PreparedChannel,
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
                let norm = self.apply_kraus::<F>(channel, &channel.operators[index])?;
                if collapse {
                    self.normalize::<F>(norm)?;
                    std::mem::swap(&mut self.state, &mut self.scratch);
                }
                Ok(norm)
            },
        )
    }

    fn apply_kraus<F: Amplitude + Into<f64>>(
        &mut self,
        channel: &PreparedChannel,
        operator: &PreparedOperator,
    ) -> Result<f64, CoreError> {
        let len = self.tree.len;
        let dimension = channel.dimension;
        let matrix_len =
            dimension
                .checked_mul(dimension)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "trajectory Kraus matrix element count",
                })?;
        let (count, dim, address) = self.grid()?;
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
        self.tree
            .reduce::<F>(self.client, &self.scratch.re, &self.scratch.im)?;
        self.tree.mass::<F>(self.client)
    }
    fn normalize<F: Amplitude>(&mut self, norm: f64) -> Result<(), CoreError> {
        if !norm.is_finite() || norm <= 0.0 {
            return Err(invalid_branch_probability());
        }
        let len = self.tree.len;
        let (count, dim, address) = self.grid()?;
        // SAFETY: every lane scales its own amplitude in the two disjoint scratch planes.
        unsafe {
            normalize_trajectory_state_kernel::launch_unchecked::<F, F>(
                self.client,
                count,
                dim,
                address,
                BufferArg::from_raw_parts(self.scratch.re.clone(), len),
                BufferArg::from_raw_parts(self.scratch.im.clone(), len),
                len,
                F::coefficient(norm.sqrt().recip()),
            );
        }
        Ok(())
    }
}
