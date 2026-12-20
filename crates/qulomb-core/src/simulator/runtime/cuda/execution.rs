//! Private CUDA execution orchestration and result/readback handling.

use crate::simulator::wide_measurement::{WideShot, WideTree};
use crate::{
    error::CoreError,
    gate::Gate,
    simulator::{fusion::LoweredOperation, Pauli, PreparedReductionResult},
    statevector::{logical_qubit_mask, try_reserve_vec},
};

use crate::simulator::resource::measurement_outcome_words;

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use super::{
    catch_stage, kernels, resource, CudaContext, CudaDispatch, CudaF32ExecutionRequest,
    LifecycleStage, BASELINE_ATOL, BASELINE_RTOL, BASELINE_TOLERANCE, H_AMPLITUDE,
    ONE_QUBIT_STATE_LEN, TWO_QUBIT_STATE_LEN,
};

static CUDA_SHOT_RNG_NONCE: AtomicU64 = AtomicU64::new(0);

struct CudaShotMeasurement {
    targets: cubecl::server::Handle,
    cbits: cubecl::server::Handle,
    target_count: usize,
    outcome_count: usize,
}

struct CudaShotMeasurementInput {
    targets: Vec<u8>,
    cbits: Vec<u8>,
    target_count: usize,
    outcome_count: usize,
    descriptor_bytes: usize,
}

struct CudaShotLayout {
    state_len: usize,
    state_bytes: usize,
    probability_bytes: usize,
    outcome_bytes: usize,
    classical_words: usize,
    classical_bytes: usize,
    classical_limbs: usize,
    measurements: Vec<CudaShotMeasurementInput>,
    device_measurements: Vec<CudaShotMeasurement>,
    needs_unitary_scratch: bool,
}

impl CudaDispatch {
    /// Execute the private one-qubit baseline.
    pub(super) fn run_h_baseline(self) -> Result<CudaExecutionResult, CoreError> {
        let context = self.initialize_client()?;
        self.run_h_baseline_with_context(&context)
    }

    /// Execute both minimum baselines on one initialized client.
    pub(super) fn run_baseline_probes(
        self,
    ) -> Result<(CudaExecutionResult, CudaExecutionResult), CoreError> {
        let context = self.initialize_client()?;
        let h = self.run_h_baseline_with_context(&context)?;
        let cnot = self.run_cnot_baseline_with_context(&context)?;
        Ok((h, cnot))
    }

    /// Execute validated f32 gate IR entirely on one CUDA client.
    ///
    /// Host memory is used only to upload the supplied input and to validate
    /// device readback. There is no alternate backend or host-computed path.
    pub(in crate::simulator::runtime) fn run_f32(
        self,
        request: CudaF32ExecutionRequest<'_>,
    ) -> Result<CudaExecutionResult, CoreError> {
        let state = self.execute_to_device(request)?;
        readback_state(&state.context, state.buffers, state.len, "CUDA execution")
    }

    /// Execute validated CUDA f32 work and materialize only its probability vector.
    pub(in crate::simulator::runtime) fn run_probabilities_f32(
        self,
        request: CudaF32ExecutionRequest<'_>,
    ) -> Result<(Vec<f32>, f64, usize), CoreError> {
        let state = self.execute_to_device(request)?;
        let output_bytes = state.len.checked_mul(std::mem::size_of::<f32>()).ok_or(
            CoreError::ResourceSizeOverflow {
                operation: "CUDA probability vector length * scalar bytes",
            },
        )?;
        let output = resource::catch_resource_stage(output_bytes, || {
            resource::allocate_empty(&state.context, output_bytes)
        })?;
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_probabilities(&state.context, &state.buffers, &output, state.len)
        })?;
        sync_client(&state.context, &[&output])?;

        catch_stage("cuda", LifecycleStage::Readback, || {
            let transfer_started = Instant::now();
            let readback = state
                .context
                .client()
                .read_one(output)
                .map_err(|error| error.to_string())?;
            let transfer_seconds = transfer_started.elapsed().as_secs_f64();
            let transfer_bytes = readback.len();
            let probabilities = decode_f32_readback(
                &readback,
                state.len,
                "CUDA probability execution",
                "probabilities",
            )?;
            Ok((probabilities, transfer_seconds, transfer_bytes))
        })
    }

    /// Execute repeated f32 trajectories on CUDA while reusing one state buffer.
    pub(in crate::simulator::runtime) fn run_shots(
        self,
        circuit: &crate::circuit::Circuit,
        shots: usize,
        precision: crate::statevector::Precision,
        seed: Option<u64>,
    ) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
        run_cuda_shots(self, circuit, shots, precision, seed)
    }

    /// Execute validated CUDA f32 work and retain its device state for later
    /// internal reductions.  No statevector readback occurs on this path.
    pub(in crate::simulator::runtime) fn prepare_f32(
        self,
        request: CudaF32ExecutionRequest<'_>,
    ) -> Result<PreparedCudaState, CoreError> {
        self.execute_to_device(request)
    }

    fn execute_to_device(
        self,
        request: CudaF32ExecutionRequest<'_>,
    ) -> Result<PreparedCudaState, CoreError> {
        let len = preflight_f32_request(&request)?;
        let context = self.initialize_client()?;
        preflight_device_allocations(&context, len, request.gates)?;
        let mut buffers =
            resource::catch_resource_stage(resource::state_buffers_bytes(len)?, || {
                resource::CudaStateBuffers::initialize_from_parts(
                    &context,
                    request.real,
                    request.imag,
                )
            })?;
        let mut scratch = if request.gates.iter().any(
            |gate| matches!(gate, Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= 2),
        ) {
            Some(resource::catch_resource_stage(
                resource::state_buffers_bytes(len)?,
                || resource::CudaStateBuffers::allocate_empty(&context, len),
            )?)
        } else {
            None
        };

        if let Some(operations) = request.fused_operations {
            for operation in operations {
                match operation {
                    LoweredOperation::FusedSingleQubitRun(run) => {
                        for target_matrix in run.target_matrices() {
                            catch_stage("cuda", LifecycleStage::Launch, || {
                                kernels::launch_single_qubit(
                                    &context,
                                    &buffers,
                                    len,
                                    target_matrix.target,
                                    target_matrix.matrix,
                                )
                            })?;
                        }
                    }
                    LoweredOperation::GenericBarrier(barrier) => {
                        kernels::execute_prepared_gate(
                            &context,
                            &mut buffers,
                            len,
                            barrier.gate(),
                            &mut scratch,
                        )?;
                    }
                    LoweredOperation::SingleQubitMatrix(_) => {
                        return Err(CoreError::BackendExecutionFailed(
                            "CUDA fused lowering unexpectedly expanded a single-qubit run"
                                .to_owned(),
                        ));
                    }
                    LoweredOperation::DiagonalRun(_) | LoweredOperation::SingleQubitGate(_) => {
                        unreachable!("CUDA capability profile does not lower this operation")
                    }
                }
            }
        } else {
            for gate in request.gates {
                kernels::execute_prepared_gate(&context, &mut buffers, len, gate, &mut scratch)?;
            }
        }

        sync_client(&context, &[&buffers.real, &buffers.imag])?;
        Ok(PreparedCudaState {
            context,
            buffers,
            len,
        })
    }

    fn run_h_baseline_with_context(
        self,
        context: &CudaContext,
    ) -> Result<CudaExecutionResult, CoreError> {
        let buffers = resource::catch_resource_stage(
            resource::state_buffers_bytes(ONE_QUBIT_STATE_LEN)?,
            || resource::CudaStateBuffers::initialize_zero(context, ONE_QUBIT_STATE_LEN),
        )?;

        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_h(context, &buffers, ONE_QUBIT_STATE_LEN)
        })?;

        sync_client(context, &[&buffers.real, &buffers.imag])?;
        let state = readback_statevector(context, buffers, ONE_QUBIT_STATE_LEN, "CUDA H baseline")?;
        catch_stage("cuda", LifecycleStage::Readback, || {
            state.validate_h_baseline()?;
            Ok(CudaExecutionResult::completed(state))
        })
    }

    /// Execute the private two-qubit baseline, synchronizing before readback.
    pub(super) fn run_cnot_baseline(self) -> Result<CudaExecutionResult, CoreError> {
        let context = self.initialize_client()?;
        self.run_cnot_baseline_with_context(&context)
    }

    fn run_cnot_baseline_with_context(
        self,
        context: &CudaContext,
    ) -> Result<CudaExecutionResult, CoreError> {
        let buffers = resource::catch_resource_stage(
            resource::state_buffers_bytes(TWO_QUBIT_STATE_LEN)?,
            || resource::CudaStateBuffers::initialize_zero(context, TWO_QUBIT_STATE_LEN),
        )?;

        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_h(context, &buffers, TWO_QUBIT_STATE_LEN)?;
            kernels::launch_cnot(context, &buffers);
            Ok(())
        })?;

        sync_client(context, &[&buffers.real, &buffers.imag])?;
        let state =
            readback_statevector(context, buffers, TWO_QUBIT_STATE_LEN, "CUDA CNOT baseline")?;
        catch_stage("cuda", LifecycleStage::Readback, || {
            state.validate_cnot_baseline()?;
            Ok(CudaExecutionResult::completed(state))
        })
    }
}

fn run_cuda_shots(
    dispatch: CudaDispatch,
    source: &crate::circuit::Circuit,
    shots: usize,
    precision: crate::statevector::Precision,
    seed: Option<u64>,
) -> Result<crate::simulator::cpu::ShotCounts, CoreError> {
    if shots == 0 {
        return Ok(Vec::new());
    }

    let mut layout = preflight_cuda_shots(
        source.n_qubits(),
        source.n_clbits(),
        source.gates(),
        shots,
        precision,
    )?;
    if layout.measurements.is_empty() {
        return Ok(vec![(Vec::new(), shots)]);
    }

    let circuit = source.try_snapshot()?;
    let context = dispatch.initialize_client()?;
    preflight_shot_device_allocations(&context, &layout, circuit.gates())?;

    let max_outcomes = layout.probability_bytes / size_of::<f32>();
    let largest_wide = WideTree::checked(1, max_outcomes)?;
    if let Some(tree) = &largest_wide {
        resource::preflight_allocation(tree.bytes(), resource::max_allocation_bytes(&context)?)?;
        tree.check_launch_sizes(|work, operands| {
            kernels::wide_geometry(&context, work, operands.max(max_outcomes)).map(|_| ())
        })?;
    }
    let wide_storage = largest_wide
        .as_ref()
        .map(|tree| {
            resource::catch_resource_stage(tree.bytes(), || {
                resource::allocate_empty(&context, tree.bytes())
            })
        })
        .transpose()?;
    let mut buffers = resource::catch_resource_stage(layout.state_bytes, || {
        resource::CudaStateBuffers::allocate_empty(&context, layout.state_len)
    })?;
    let mut scratch = if layout.needs_unitary_scratch {
        Some(resource::catch_resource_stage(layout.state_bytes, || {
            resource::CudaStateBuffers::allocate_empty(&context, layout.state_len)
        })?)
    } else {
        None
    };
    let probabilities = resource::catch_resource_stage(layout.probability_bytes, || {
        resource::allocate_empty(&context, layout.probability_bytes)
    })?;
    let outcomes = resource::catch_resource_stage(layout.outcome_bytes, || {
        resource::allocate_empty(&context, layout.outcome_bytes)
    })?;
    let classical = resource::catch_resource_stage(layout.classical_bytes, || {
        resource::allocate_empty(&context, layout.classical_bytes)
    })?;
    let status = resource::catch_resource_stage(std::mem::size_of::<u32>(), || {
        resource::allocate_empty(&context, std::mem::size_of::<u32>())
    })?;

    layout.upload_measurements(&context)?;
    let actual_seed = cuda_shot_seed(seed)?;
    let mut counts: crate::simulator::cpu::ShotCounts = Vec::new();
    for shot in 0..shots {
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_initialize_shot(
                &context,
                &buffers,
                &classical,
                &status,
                layout.state_len,
                layout.classical_words,
            )
        })?;
        let mut measurement_ordinal = 0usize;
        for gate in circuit.gates() {
            if matches!(gate, Gate::Measurement { .. }) {
                let measurement = layout
                    .device_measurements
                    .get(measurement_ordinal)
                    .ok_or_else(|| {
                        CoreError::BackendExecutionFailed(
                            "CUDA shot measurement descriptors are incomplete".to_owned(),
                        )
                    })?;
                catch_stage("cuda", LifecycleStage::Launch, || {
                    if let Some(tree) = WideTree::checked(1, measurement.outcome_count)
                        .map_err(|e| e.to_string())?
                    {
                        let tree_handle = wide_storage
                            .as_ref()
                            .ok_or("CUDA wide shot storage missing")?;
                        let shot_offset = u32::try_from(shot).map_err(|e| e.to_string())?;
                        let ordinal =
                            u32::try_from(measurement_ordinal).map_err(|e| e.to_string())?;
                        WideShot {
                            real: &buffers.real,
                            imaginary: &buffers.imag,
                            bins: &probabilities,
                            tree_handle,
                            selected: &outcomes,
                            classical: &classical,
                            status: &status,
                            targets: &measurement.targets,
                            cbits: &measurement.cbits,
                            row_stride: layout.state_len,
                            state_len: layout.state_len,
                            target_count: measurement.target_count,
                            outcomes: measurement.outcome_count,
                            classical_words: layout.classical_words,
                            seed: actual_seed,
                            shot_offset,
                            ordinal,
                        }
                        .enqueue(context.client(), &tree, |work, operands| {
                            kernels::wide_geometry(&context, work, operands)
                        })
                        .map_err(|e| e.to_string())?;
                    } else {
                        kernels::launch_measurement_probabilities(
                            &context,
                            &buffers,
                            &probabilities,
                            &measurement.targets,
                            layout.state_len,
                            measurement.target_count,
                            measurement.outcome_count,
                        )?;
                        kernels::launch_measurement_sample_write(
                            &context,
                            &probabilities,
                            &outcomes,
                            &classical,
                            &status,
                            &measurement.targets,
                            &measurement.cbits,
                            measurement.target_count,
                            measurement.outcome_count,
                            layout.classical_words,
                            actual_seed,
                            shot,
                            measurement_ordinal,
                        )?;
                    }
                    kernels::launch_measurement_collapse(
                        &context,
                        &buffers,
                        &outcomes,
                        &probabilities,
                        &measurement.targets,
                        layout.state_len,
                        measurement.target_count,
                        measurement.outcome_count,
                    )
                })?;
                measurement_ordinal =
                    measurement_ordinal
                        .checked_add(1)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "CUDA measurement ordinal",
                        })?;
            } else {
                kernels::execute_prepared_gate(
                    &context,
                    &mut buffers,
                    layout.state_len,
                    gate,
                    &mut scratch,
                )?;
            }
        }

        sync_client(
            &context,
            &[&status, &classical, &buffers.real, &buffers.imag],
        )?;
        let status_value = read_u32_buffer(&context, &status, 1, "CUDA shot status")?[0];
        if status_value != 0 {
            return Err(cuda_measurement_status_error(status_value));
        }
        let words = read_u32_buffer(
            &context,
            &classical,
            layout.classical_words,
            "CUDA shot classical register",
        )?;
        let mut key = try_reserve_vec::<u64>(layout.classical_limbs)?;
        for limb in 0..layout.classical_limbs {
            let word = limb.checked_mul(2).ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA classical register limb index",
            })?;
            let next_word = word.checked_add(1).ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA classical register limb index",
            })?;
            let low = words.get(word).copied().unwrap_or(0);
            let high = words.get(next_word).copied().unwrap_or(0);
            key.push(u64::from(low) | (u64::from(high) << 32));
        }
        if let Some((_, count)) = counts.iter_mut().find(|(observed, _)| observed == &key) {
            *count = count.checked_add(1).ok_or_else(|| {
                CoreError::BackendExecutionFailed("CUDA shot count overflowed usize".to_owned())
            })?;
        } else {
            let requested_bytes = counts
                .len()
                .checked_add(1)
                .and_then(|entries| entries.checked_mul(std::mem::size_of::<(Vec<u64>, usize)>()))
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "CUDA sparse shot count entries",
                })?;
            counts
                .try_reserve_exact(1)
                .map_err(|error| CoreError::ResourceAllocationFailed {
                    requested_bytes,
                    message: error.to_string(),
                })?;
            counts.push((key, 1));
        }
    }
    Ok(counts)
}

impl CudaShotLayout {
    fn upload_measurements(&mut self, context: &CudaContext) -> Result<(), CoreError> {
        for input in &self.measurements {
            let targets = resource::catch_resource_stage(input.descriptor_bytes, || {
                let handle = context.client().create_from_slice(&input.targets);
                resource::ensure_buffer_registered(context, handle.clone())?;
                Ok(handle)
            })?;
            let cbits = resource::catch_resource_stage(input.descriptor_bytes, || {
                let handle = context.client().create_from_slice(&input.cbits);
                resource::ensure_buffer_registered(context, handle.clone())?;
                Ok(handle)
            })?;
            self.device_measurements.push(CudaShotMeasurement {
                targets,
                cbits,
                target_count: input.target_count,
                outcome_count: input.outcome_count,
            });
        }
        Ok(())
    }
}

// Both measurement kernels encode the zero-based RNG ordinal as u32.
fn validate_measurement_count(count: usize) -> Result<(), CoreError> {
    u32::try_from(count.saturating_sub(1))
        .map(|_| ())
        .map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "CUDA measurement RNG ordinal range",
        })
}

fn preflight_cuda_shots(
    n_qubits: usize,
    n_clbits: usize,
    gates: &[Gate],
    shots: usize,
    precision: crate::statevector::Precision,
) -> Result<CudaShotLayout, CoreError> {
    // Validate the entire immutable request before reserving descriptor storage.
    let mut measurement_count = 0usize;
    let mut max_outcome_count = 0usize;
    let mut needs_unitary_scratch = false;
    let mut unsupported = None;

    for gate in gates {
        match gate {
            Gate::Measurement { targets, cbits } => {
                validate_shot_measurement(n_qubits, n_clbits, targets, cbits)?;
                measurement_count =
                    measurement_count
                        .checked_add(1)
                        .ok_or(CoreError::ResourceSizeOverflow {
                            operation: "CUDA measurement count",
                        })?;
                let outcome_count = 1usize.checked_shl(targets.len() as u32).ok_or(
                    CoreError::ResourceSizeOverflow {
                        operation: "CUDA measurement outcome count",
                    },
                )?;
                max_outcome_count = max_outcome_count.max(outcome_count);
                if targets.iter().any(|&t| u32::try_from(t).is_err()) {
                    unsupported.get_or_insert(CoreError::UnsupportedCapability(
                        "CUDA measurement target indices must fit in u32",
                    ));
                } else if cbits.iter().any(|&c| u32::try_from(c).is_err()) {
                    unsupported.get_or_insert(CoreError::UnsupportedCapability(
                        "CUDA measurement classical indices must fit in u32",
                    ));
                }
            }
            _ => match preflight_gate(n_qubits, gate) {
                Ok(()) => {
                    needs_unitary_scratch |= matches!(
                        gate,
                        Gate::UnitaryMatrix(unitary) if unitary.targets().len() >= 2
                    );
                }
                Err(error)
                    if error.code() == crate::error::CoreErrorCode::UnsupportedCapability =>
                {
                    if unsupported.is_none() {
                        unsupported = Some(error);
                    }
                }
                Err(error) => return Err(error),
            },
        }
    }
    if shots > 0 {
        u32::try_from(shots - 1).map_err(|_| CoreError::ResourceSizeOverflow {
            operation: "CUDA shot RNG index range",
        })?;
    }

    validate_measurement_count(measurement_count)?;
    let state_len = crate::statevector::state_len(n_qubits)?;
    let state_bytes = resource::state_buffers_bytes(state_len)?;
    let classical_words = if measurement_count == 0 {
        0
    } else {
        n_clbits
            .checked_add(31)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA classical register word count",
            })?
            / 32
    };
    let classical_limbs = if measurement_count == 0 {
        0
    } else {
        n_clbits
            .checked_add(63)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA classical register limb count",
            })?
            / 64
    };
    let classical_bytes = classical_words
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "CUDA classical register bytes",
        })?;
    let probability_count = max_outcome_count.max(1);
    let probability_bytes = resource::state_component_bytes(probability_count)?;
    let outcome_bytes = measurement_outcome_words(probability_count) * std::mem::size_of::<u32>();
    if measurement_count != 0 && needs_unitary_scratch {
        crate::simulator::resource::cuda_unitary_upload_peak(gates, 0)?;
    }
    if let Some(error) = unsupported {
        return Err(error);
    }
    if precision != crate::statevector::Precision::F32 {
        return Err(CoreError::UnsupportedCapability(
            "cuda shot execution supports only f32",
        ));
    }

    let mut measurements = Vec::new();
    for gate in gates {
        let Gate::Measurement { targets, cbits } = gate else {
            continue;
        };
        // The first pass bounded the width below usize::BITS and checked both index lists.
        let outcome_count = 1usize << targets.len();
        let descriptor_bytes = targets.len() * std::mem::size_of::<u32>();
        let mut target_values = try_reserve_vec::<u8>(descriptor_bytes)?;
        let mut cbit_values = try_reserve_vec::<u8>(descriptor_bytes)?;
        for &target in targets {
            let value = u32::try_from(target).map_err(|_| {
                CoreError::UnsupportedCapability("CUDA measurement target indices must fit in u32")
            })?;
            target_values.extend_from_slice(&value.to_le_bytes());
        }
        for &cbit in cbits {
            let value = u32::try_from(cbit).map_err(|_| {
                CoreError::UnsupportedCapability(
                    "CUDA measurement classical indices must fit in u32",
                )
            })?;
            cbit_values.extend_from_slice(&value.to_le_bytes());
        }
        measurements
            .try_reserve_exact(1)
            .map_err(|error| CoreError::ResourceAllocationFailed {
                requested_bytes: measurements
                    .len()
                    .checked_add(1)
                    .and_then(|entries| {
                        entries.checked_mul(std::mem::size_of::<CudaShotMeasurementInput>())
                    })
                    .unwrap_or(usize::MAX),
                message: error.to_string(),
            })?;
        measurements.push(CudaShotMeasurementInput {
            targets: target_values,
            cbits: cbit_values,
            target_count: targets.len(),
            outcome_count,
            descriptor_bytes,
        });
    }
    let mut device_measurements = Vec::new();
    device_measurements
        .try_reserve_exact(measurement_count)
        .map_err(|error| CoreError::ResourceAllocationFailed {
            requested_bytes: measurement_count
                .saturating_mul(std::mem::size_of::<CudaShotMeasurement>()),
            message: error.to_string(),
        })?;
    Ok(CudaShotLayout {
        state_len,
        state_bytes,
        probability_bytes,
        outcome_bytes,
        classical_words,
        classical_bytes,
        classical_limbs,
        measurements,
        device_measurements,
        needs_unitary_scratch,
    })
}

fn validate_shot_measurement(
    n_qubits: usize,
    n_clbits: usize,
    targets: &[usize],
    cbits: &[usize],
) -> Result<(), CoreError> {
    if targets.is_empty() || targets.len() != cbits.len() {
        return Err(CoreError::InvalidInput(
            "measurement targets and cbits must be non-empty and have equal length",
        ));
    }
    for (index, (&target, &cbit)) in targets.iter().zip(cbits).enumerate() {
        if targets[..index].contains(&target) || cbits[..index].contains(&cbit) {
            return Err(CoreError::InvalidInput(
                "measurement targets and cbits must be unique",
            ));
        }
        validate_target(n_qubits, target)?;
        if cbit >= n_clbits {
            return Err(CoreError::InvalidInput(
                "measurement classical bit out of range",
            ));
        }
    }
    if targets.len() >= usize::BITS as usize {
        return Err(CoreError::ResourceSizeOverflow {
            operation: "measurement outcome width",
        });
    }
    Ok(())
}

fn preflight_shot_device_allocations(
    context: &CudaContext,
    layout: &CudaShotLayout,
    gates: &[Gate],
) -> Result<(), CoreError> {
    let limit_bytes = resource::max_allocation_bytes(context)?;
    for bytes in [
        resource::state_component_bytes(layout.state_len)?,
        layout.probability_bytes,
        layout.outcome_bytes,
        layout.classical_bytes,
        std::mem::size_of::<u32>(),
    ] {
        resource::preflight_allocation(bytes, limit_bytes)?;
    }
    for measurement in &layout.measurements {
        resource::preflight_allocation(measurement.descriptor_bytes, limit_bytes)?;
    }
    for gate in gates {
        let Gate::UnitaryMatrix(unitary) = gate else {
            continue;
        };
        if unitary.targets().len() >= 2 {
            for bytes in resource::unitary_resource_allocation_bytes(unitary.targets().len())? {
                resource::preflight_allocation(bytes, limit_bytes)?;
            }
        }
    }
    // CubeCL's unchecked elemwise helper narrows the number of workgroups.
    // Check the same launch extents before allocation; vendor limits and
    // allocation diagnostics retain their existing, separate meanings.
    kernels::preflight_shot_grid(context, layout.state_len.max(layout.classical_words).max(1))?;
    kernels::preflight_shot_grid(context, layout.state_len)?;
    kernels::preflight_shot_grid(context, 1)?;
    for measurement in &layout.measurements {
        kernels::preflight_shot_grid(context, measurement.outcome_count)?;
    }
    Ok(())
}

fn cuda_shot_seed(seed: Option<u64>) -> Result<u64, CoreError> {
    if let Some(seed) = seed {
        return Ok(seed);
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| {
            CoreError::BackendExecutionFailed("system clock is before the UNIX epoch".to_owned())
        })?
        .as_nanos();
    let folded_time = nanos as u64 ^ (nanos >> u64::BITS) as u64;
    let nonce = CUDA_SHOT_RNG_NONCE.fetch_add(0x9e37_79b9_7f4a_7c15, Ordering::Relaxed);
    Ok(folded_time ^ nonce.rotate_left(17) ^ u64::from(std::process::id()))
}

fn read_u32_buffer(
    context: &CudaContext,
    handle: &cubecl::server::Handle,
    count: usize,
    readback_context: &'static str,
) -> Result<Vec<u32>, CoreError> {
    let expected_bytes =
        count
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "CUDA compact shot readback bytes",
            })?;
    let bytes = catch_stage("cuda", LifecycleStage::Readback, || {
        context
            .client()
            .read_one(handle.clone())
            .map_err(|error| error.to_string())
    })?;
    if bytes.len() != expected_bytes {
        return Err(CoreError::BackendExecutionFailed(format!(
            "{readback_context} has an inconsistent byte length"
        )));
    }
    let mut values = try_reserve_vec::<u32>(count)?;
    values.extend(
        bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
    );
    Ok(values)
}

fn cuda_measurement_status_error(status: u32) -> CoreError {
    let message = match status {
        1 => "CUDA measurement reported an invalid probability",
        5 => "CUDA measurement reported non-finite or non-positive probability mass",
        6 => "CUDA measurement did not select a positive-probability outcome",
        7 => "CUDA measurement selected an invalid collapse norm",
        _ => "CUDA shot execution reported an unknown measurement status",
    };
    CoreError::BackendExecutionFailed(message.to_owned())
}

pub(super) fn preflight_device_allocations(
    context: &CudaContext,
    len: usize,
    gates: &[Gate],
) -> Result<(), CoreError> {
    let limit_bytes = resource::max_allocation_bytes(context)?;
    let state_bytes = resource::state_component_bytes(len)?;
    resource::preflight_allocation(state_bytes, limit_bytes)?;
    for gate in gates {
        let Gate::UnitaryMatrix(unitary) = gate else {
            continue;
        };
        let arity = unitary.targets().len();
        if arity < 2 {
            continue;
        }
        for bytes in resource::unitary_resource_allocation_bytes(arity)? {
            resource::preflight_allocation(bytes, limit_bytes)?;
        }
    }
    Ok(())
}

/// Backend-owned CUDA state retained by the common prepared-state owner.
pub(crate) struct PreparedCudaState {
    pub(super) context: CudaContext,
    pub(super) buffers: resource::CudaStateBuffers,
    pub(super) len: usize,
}

impl std::fmt::Debug for PreparedCudaState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PreparedCudaState")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl PreparedCudaState {
    /// Synchronize queued CUDA work without materializing a host result.
    pub(crate) fn synchronize(&self) -> Result<(), CoreError> {
        sync_client(&self.context, &[&self.buffers.real, &self.buffers.imag])
    }

    /// Synchronize and release the retained CUDA state.
    pub(crate) fn close(self) -> Result<(), CoreError> {
        let result = self.synchronize();
        drop(self);
        result
    }

    /// Best-effort cleanup used by the common prepared-state `Drop` path.
    pub(crate) fn best_effort_close(self) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = self.close();
        }));
    }

    /// Evaluate General Pauli terms from this retained CUDA state.
    pub(crate) fn general_pauli_expectations(
        &self,
        n_qubits: usize,
        terms: &[Vec<(Pauli, usize)>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let masks = general_pauli_masks(n_qubits, terms)?;
        prepared_pairwise_expectations(self, &masks, "prepared CUDA General Pauli expectations")
    }

    /// Evaluate Z-only terms from this retained CUDA state.
    pub(crate) fn single_term_z_expectation(
        &self,
        n_qubits: usize,
        z_qubits: &[usize],
    ) -> Result<PreparedReductionResult, CoreError> {
        let mask = z_qubit_parity_mask(n_qubits, z_qubits)?;
        prepared_pairwise_expectations(self, &[mask], "prepared CUDA expectation scalar")
    }

    /// Evaluate multiple Z-only terms from this retained CUDA state.
    pub(crate) fn multi_term_z_expectations(
        &self,
        n_qubits: usize,
        z_qubit_terms: &[Vec<usize>],
    ) -> Result<PreparedReductionResult, CoreError> {
        let masks = z_qubit_terms
            .iter()
            .map(|z_qubits| z_qubit_parity_mask(n_qubits, z_qubits))
            .collect::<Result<Vec<_>, _>>()?;
        prepared_pairwise_expectations(self, &masks, "prepared CUDA Z expectations")
    }
}

struct CudaReductionResult {
    scalar_handle: cubecl::server::Handle,
    dispatch_count: usize,
}

fn prepared_pairwise_expectations<T>(
    state: &PreparedCudaState,
    terms: &[T],
    readback_context: &'static str,
) -> Result<PreparedReductionResult, CoreError>
where
    T: Copy + Into<CudaReductionTerm>,
{
    if terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "prepared CUDA reduction requires at least one term",
        ));
    }
    let expectation_count = terms.len();
    let scalar_bytes = std::mem::size_of::<f32>();
    let output_bytes =
        expectation_count
            .checked_mul(scalar_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA expectation count * scalar bytes",
            })?;
    let contribution_bytes =
        state
            .len
            .checked_mul(scalar_bytes)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA reduction contribution length * scalar bytes",
            })?;
    let (dispatches_per_term, reduction_dispatch_count) =
        checked_prepared_pairwise_dispatch_count(state.len, expectation_count)?;
    let mut values = try_reserve_vec::<f64>(expectation_count)?;

    let output_handle = resource::catch_resource_stage(output_bytes, || {
        resource::allocate_empty(&state.context, output_bytes)
    })?;
    for (output_index, term) in terms.iter().enumerate() {
        let reduction = reduce_term(state, *term, contribution_bytes)?;
        if reduction.dispatch_count != dispatches_per_term {
            return Err(CoreError::BackendExecutionFailed(
                "prepared CUDA pairwise reduction dispatch count violated its preflight".to_owned(),
            ));
        }
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_copy_expectation_scalar(
                &state.context,
                &reduction.scalar_handle,
                &output_handle,
                output_index,
            )
        })?;
    }

    sync_client(&state.context, &[&output_handle])?;
    let transfer_started = Instant::now();
    let readback = catch_stage("cuda", LifecycleStage::Readback, || {
        state
            .context
            .client()
            .read_one(output_handle.clone())
            .map_err(|error| error.to_string())
    })?;
    let host_device_transfer_seconds = transfer_started.elapsed().as_secs_f64();
    let host_device_transfer_bytes = readback.len();
    let values_readback = decode_f32_readback(
        &readback,
        expectation_count,
        readback_context,
        "expectations",
    )
    .map_err(|detail| CoreError::BackendExecutionFailed(detail.to_owned()))?;
    values.extend(values_readback.into_iter().map(f64::from));
    Ok(PreparedReductionResult {
        values,
        host_device_transfer_seconds,
        host_device_transfer_bytes,
        reduction_dispatch_count,
        temporary_buffer_bytes: contribution_bytes,
    })
}

fn reduce_term<T: Copy + Into<CudaReductionTerm>>(
    state: &PreparedCudaState,
    term: T,
    contribution_bytes: usize,
) -> Result<CudaReductionResult, CoreError> {
    let contributions_handle = resource::catch_resource_stage(contribution_bytes, || {
        resource::allocate_empty(&state.context, contribution_bytes)
    })?;
    catch_stage("cuda", LifecycleStage::Launch, || {
        launch_reduction_contributions(state, &contributions_handle, term)
    })?;

    let mut dispatch_count = 0usize;
    let mut stride =
        state
            .len
            .checked_next_power_of_two()
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA pairwise padded reduction length",
            })?
            / 2;
    while stride > 0 {
        catch_stage("cuda", LifecycleStage::Launch, || {
            kernels::launch_pairwise_sum(&state.context, &contributions_handle, stride, state.len)
        })?;
        dispatch_count = dispatch_count
            .checked_add(1)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA reduction dispatch count",
            })?;
        stride /= 2;
    }
    Ok(CudaReductionResult {
        scalar_handle: contributions_handle,
        dispatch_count,
    })
}

#[derive(Clone, Copy)]
enum CudaReductionTerm {
    Z(u64),
    General {
        flip_mask: u64,
        parity_mask: u64,
        y_count_mod_four: usize,
    },
}

impl From<u64> for CudaReductionTerm {
    fn from(mask: u64) -> Self {
        Self::Z(mask)
    }
}

impl From<(u64, u64, usize)> for CudaReductionTerm {
    fn from((flip_mask, parity_mask, y_count_mod_four): (u64, u64, usize)) -> Self {
        Self::General {
            flip_mask,
            parity_mask,
            y_count_mod_four,
        }
    }
}

fn launch_reduction_contributions<T: Into<CudaReductionTerm> + Copy>(
    state: &PreparedCudaState,
    contributions_handle: &cubecl::server::Handle,
    term: T,
) -> Result<(), String> {
    match term.into() {
        CudaReductionTerm::Z(parity_mask) => kernels::launch_z_expectation_contributions(
            &state.context,
            &state.buffers.real,
            &state.buffers.imag,
            contributions_handle,
            parity_mask,
            state.len,
        ),
        CudaReductionTerm::General {
            flip_mask,
            parity_mask,
            y_count_mod_four,
        } => kernels::launch_general_pauli_expectation_contributions(
            &state.context,
            &state.buffers.real,
            &state.buffers.imag,
            contributions_handle,
            flip_mask,
            parity_mask,
            y_count_mod_four,
            state.len,
        ),
    }
}

fn checked_prepared_pairwise_dispatch_count(
    state_len: usize,
    term_count: usize,
) -> Result<(usize, usize), CoreError> {
    let mut stride =
        state_len
            .checked_next_power_of_two()
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA pairwise padded reduction length",
            })?
            / 2;
    let mut dispatches_per_term = 0usize;
    while stride > 0 {
        dispatches_per_term =
            dispatches_per_term
                .checked_add(1)
                .ok_or(CoreError::ResourceSizeOverflow {
                    operation: "prepared CUDA dispatches per term",
                })?;
        stride /= 2;
    }
    let total_dispatches =
        term_count
            .checked_mul(dispatches_per_term)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "prepared CUDA reduction dispatch count",
            })?;
    Ok((dispatches_per_term, total_dispatches))
}

fn z_qubit_parity_mask(n_qubits: usize, z_qubits: &[usize]) -> Result<u64, CoreError> {
    let mut mask = 0u64;
    for &qubit in z_qubits {
        if qubit >= n_qubits {
            return Err(CoreError::QubitOutOfRange(qubit));
        }
        let bit = logical_qubit_mask(qubit)?;
        if mask & bit != 0 {
            return Err(CoreError::UnsupportedCapability(
                "single_term_z_expectation requires unique Z qubits",
            ));
        }
        mask |= bit;
    }
    Ok(mask)
}

fn general_pauli_masks(
    n_qubits: usize,
    terms: &[Vec<(Pauli, usize)>],
) -> Result<Vec<(u64, u64, usize)>, CoreError> {
    if terms.is_empty() {
        return Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires at least one term",
        ));
    }
    let mut masks = try_reserve_vec::<(u64, u64, usize)>(terms.len())?;
    for term in terms {
        let mut seen = 0u64;
        let mut flip_mask = 0u64;
        let mut parity_mask = 0u64;
        let mut y_count = 0usize;
        for &(pauli, qubit) in term {
            if qubit >= n_qubits {
                return Err(CoreError::QubitOutOfRange(qubit));
            }
            let bit = logical_qubit_mask(qubit)?;
            if seen & bit != 0 {
                return Err(CoreError::UnsupportedCapability(
                    "general_pauli_expectations requires unique qubits within each term",
                ));
            }
            seen |= bit;
            match pauli {
                Pauli::X => flip_mask |= bit,
                Pauli::Y => {
                    flip_mask |= bit;
                    parity_mask |= bit;
                    y_count += 1;
                }
                Pauli::Z => parity_mask |= bit,
            }
        }
        masks.push((flip_mask, parity_mask, y_count % 4));
    }
    Ok(masks)
}

pub(crate) fn preflight_f32_request(
    request: &CudaF32ExecutionRequest<'_>,
) -> Result<usize, CoreError> {
    if request.n_qubits == 0 {
        return Err(CoreError::InvalidQubitCount);
    }
    let shift = u32::try_from(request.n_qubits)
        .ok()
        .filter(|shift| *shift < usize::BITS)
        .ok_or(CoreError::QubitCountTooLarge(request.n_qubits))?;
    let len = 1usize
        .checked_shl(shift)
        .ok_or(CoreError::QubitCountTooLarge(request.n_qubits))?;
    if request.real.len() != len || request.imag.len() != len {
        return Err(CoreError::InvalidInput(
            "cuda f32 statevector components must each have length 2**n_qubits",
        ));
    }
    validate_components(request.real, request.imag, "cuda f32 input statevector")?;
    validate_f32_gates(request.n_qubits, request.gates)?;
    Ok(len)
}

pub(crate) fn validate_f32_gates(n_qubits: usize, gates: &[Gate]) -> Result<(), CoreError> {
    for gate in gates {
        preflight_gate(n_qubits, gate)?;
    }
    Ok(())
}

pub(super) fn validate_f32_density_gates(n_qubits: usize, gates: &[Gate]) -> Result<(), CoreError> {
    for gate in gates {
        match gate {
            Gate::GlobalPhase { phi } => {
                if !phi.is_finite() {
                    return Err(CoreError::InvalidGateParameter("global phase"));
                }
            }
            Gate::Measurement { .. } => {
                return Err(CoreError::UnsupportedCapability(
                    "density execution does not support mid-circuit measurement",
                ));
            }
            _ => preflight_gate(n_qubits, gate)?,
        }
    }
    Ok(())
}

fn preflight_gate(n_qubits: usize, gate: &Gate) -> Result<(), CoreError> {
    validate_gate_parameters(gate)?;
    if let Gate::UnitaryMatrix(unitary) = gate {
        let targets = unitary.targets();
        if targets.is_empty() {
            return Err(CoreError::InvalidUnitaryMatrix(
                "unitary_matrix requires at least one target",
            ));
        }
        validate_distinct_targets(n_qubits, targets)?;
        return unitary.validate_f32_execution_coefficients();
    }
    if let Some((target, _)) = gate.single_qubit_matrix() {
        validate_target(n_qubits, target)?;
        return Ok(());
    }
    if let Some((targets, _)) = gate.two_qubit_matrix() {
        validate_distinct_targets(n_qubits, &targets)?;
        return Ok(());
    }
    match gate {
        Gate::GlobalPhase { .. } => Ok(()),
        Gate::Pauli { targets, .. } | Gate::PauliRotation { targets, .. } => {
            // Circuit construction already checks nonempty, equally sized, distinct factors.
            targets
                .iter()
                .try_for_each(|&target| validate_target(n_qubits, target))
        }
        Gate::Cnot { control, target } => validate_distinct_targets(n_qubits, &[*control, *target]),
        Gate::Cz { control, target } => validate_distinct_targets(n_qubits, &[*control, *target]),
        Gate::Swap { target1, target2 } => {
            validate_distinct_targets(n_qubits, &[*target1, *target2])
        }
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => validate_distinct_targets(n_qubits, &[*control1, *control2, *target]),
        Gate::MultiControlled {
            controls, target, ..
        } => {
            // Circuit construction already checks uniqueness, disjointness and
            // the unitary matrix. Preserve CUDA's pre-context qubit validation.
            for &control in controls {
                validate_target(n_qubits, control)?;
            }
            validate_target(n_qubits, *target)
        }
        Gate::UnitaryMatrix(_) => unreachable!("unitary matrices return above"),
        _ => Err(CoreError::UnsupportedCapability(
            "cuda gate is outside the f32 core parity contract",
        )),
    }
}

#[cfg(test)]
#[test]
fn cuda_pauli_preflight_preserves_target_and_angle_errors() -> Result<(), CoreError> {
    let pauli = Gate::pauli(vec![2, 0, 1], vec![Pauli::Y, Pauli::X, Pauli::Z])?;
    let rotation = Gate::pauli_rotation(vec![0, 2], vec![Pauli::Y, Pauli::X], f64::MAX)?;
    for gate in [pauli, rotation] {
        preflight_gate(3, &gate)?;
        assert_eq!(preflight_gate(2, &gate), Err(CoreError::QubitOutOfRange(2)));
    }
    preflight_gate(1, &Gate::global_phase(f64::MAX)?)?;
    for angle in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let rotation = Gate::PauliRotation {
            targets: vec![0],
            paulis: vec![Pauli::Y],
            angle,
        };
        assert_eq!(
            preflight_gate(1, &rotation),
            Err(CoreError::InvalidGateParameter("pauli_rotation angle"))
        );
        let phase = Gate::GlobalPhase { phi: angle };
        assert_eq!(
            preflight_gate(1, &phase),
            Err(CoreError::InvalidGateParameter("global_phase phi"))
        );
        assert_eq!(
            validate_f32_density_gates(1, &[phase]),
            Err(CoreError::InvalidGateParameter("global phase"))
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn cuda_multi_controlled_preflight_checks_control_and_target_before_context() {
    use crate::gate::SingleQubitMatrixF64;

    let matrix = SingleQubitMatrixF64 {
        re: [0.0, 1.0, 1.0, 0.0],
        im: [0.0; 4],
    };
    let valid = Gate::multi_controlled(vec![3, 0, 2], 1, matrix);
    assert_eq!(valid.and_then(|gate| preflight_gate(4, &gate)), Ok(()));
    let invalid_control = Gate::multi_controlled(vec![4, 0, 2], 1, matrix);
    assert_eq!(
        invalid_control.and_then(|gate| preflight_gate(4, &gate)),
        Err(CoreError::QubitOutOfRange(4))
    );
    let invalid_target = Gate::multi_controlled(vec![3, 0, 2], 5, matrix);
    assert_eq!(
        invalid_target.and_then(|gate| preflight_gate(4, &gate)),
        Err(CoreError::QubitOutOfRange(5))
    );
}

fn validate_gate_parameters(gate: &Gate) -> Result<(), CoreError> {
    let finite = |value: f64, name| {
        if value.is_finite() {
            Ok(())
        } else {
            Err(CoreError::InvalidGateParameter(name))
        }
    };
    match gate {
        Gate::GlobalPhase { phi } => finite(*phi, "global_phase phi"),
        Gate::PauliRotation { angle, .. } => finite(*angle, "pauli_rotation angle"),
        Gate::Rx { angle, .. } => finite(*angle, "rx angle"),
        Gate::Ry { angle, .. } => finite(*angle, "ry angle"),
        Gate::Rz { angle, .. } => finite(*angle, "rz angle"),
        Gate::U1 { lambda, .. } => finite(*lambda, "u1 lambda"),
        Gate::U2 { phi, lambda, .. } => {
            finite(*phi, "u2 phi")?;
            finite(*lambda, "u2 lambda")
        }
        Gate::U3 {
            theta, phi, lambda, ..
        } => {
            finite(*theta, "u3 theta")?;
            finite(*phi, "u3 phi")?;
            finite(*lambda, "u3 lambda")
        }
        _ => Ok(()),
    }
}

fn validate_target(n_qubits: usize, target: usize) -> Result<(), CoreError> {
    if target >= n_qubits {
        Err(CoreError::QubitOutOfRange(target))
    } else {
        Ok(())
    }
}

fn validate_distinct_targets(n_qubits: usize, targets: &[usize]) -> Result<(), CoreError> {
    for (index, &target) in targets.iter().enumerate() {
        validate_target(n_qubits, target)?;
        if targets[..index].contains(&target) {
            return Err(CoreError::InvalidInput(
                "cuda multi-qubit gate targets must be distinct",
            ));
        }
    }
    Ok(())
}

/// Return the lifecycle stage that a failed diagnostic probe reached.
pub(crate) fn probe_error_stage(error: &CoreError) -> &'static str {
    match error {
        CoreError::ResourceAllocationFailed { .. } => "resource",
        CoreError::DeviceUnavailable(_) => "pre_context",
        CoreError::BackendExecutionFailed(detail) if detail.contains(" launch stage failed") => {
            "launch"
        }
        CoreError::BackendExecutionFailed(detail)
            if detail.contains(" synchronization stage failed") =>
        {
            "synchronization"
        }
        CoreError::BackendExecutionFailed(detail) if detail.contains(" readback stage failed") => {
            "readback"
        }
        _ => "unknown",
    }
}

pub(super) fn sync_client(
    context: &CudaContext,
    outputs: &[&cubecl::server::Handle],
) -> Result<(), CoreError> {
    catch_stage("cuda", LifecycleStage::Synchronization, || {
        // Prepared states must report failed launches without copying buffers.
        cubecl::future::block_on(context.client().sync_buffers(outputs.iter().copied()))
            .map_err(|error| error.to_string())
    })
}

fn readback_state(
    context: &CudaContext,
    buffers: resource::CudaStateBuffers,
    len: usize,
    baseline: &'static str,
) -> Result<CudaExecutionResult, CoreError> {
    let state = readback_statevector(context, buffers, len, baseline)?;
    catch_stage("cuda", LifecycleStage::Readback, || {
        state.validate_normalized("CUDA execution")?;
        Ok(CudaExecutionResult::completed(state))
    })
}

fn readback_statevector(
    context: &CudaContext,
    buffers: resource::CudaStateBuffers,
    len: usize,
    baseline: &'static str,
) -> Result<CudaStatevector, CoreError> {
    catch_stage("cuda", LifecycleStage::Readback, || {
        let real = context
            .client()
            .read_one(buffers.real.clone())
            .map_err(|error| error.to_string())?;
        let imag = context
            .client()
            .read_one(buffers.imag.clone())
            .map_err(|error| error.to_string())?;
        CudaStatevector::from_readback(&real, &imag, len, baseline)
    })
}

/// Host-visible f32 statevector returned only by the private CUDA adapter.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CudaStatevector {
    real: Vec<f32>,
    imag: Vec<f32>,
}

impl CudaStatevector {
    fn from_readback(
        real: &[u8],
        imag: &[u8],
        expected_len: usize,
        baseline: &'static str,
    ) -> Result<Self, String> {
        Ok(Self {
            real: decode_f32_readback(real, expected_len, baseline, "real")?,
            imag: decode_f32_readback(imag, expected_len, baseline, "imag")?,
        })
    }

    pub(super) fn validate_h_baseline(&self) -> Result<(), String> {
        if self.real.len() != ONE_QUBIT_STATE_LEN || self.imag.len() != ONE_QUBIT_STATE_LEN {
            return Err(format!(
                "CUDA H baseline readback shape is [{}, {}], expected [2, 2]",
                self.real.len(),
                self.imag.len()
            ));
        }
        if self
            .real
            .iter()
            .chain(&self.imag)
            .any(|amplitude| !amplitude.is_finite())
        {
            return Err("CUDA H baseline readback contains a non-finite amplitude".to_owned());
        }
        let norm = self
            .real
            .iter()
            .chain(&self.imag)
            .map(|amplitude| amplitude * amplitude)
            .sum::<f32>();
        if (norm - 1.0).abs() > BASELINE_TOLERANCE {
            return Err(format!(
                "CUDA H baseline readback norm {norm} differs from 1 by more than {BASELINE_TOLERANCE}"
            ));
        }
        for (index, (&real, &imag)) in self.real.iter().zip(&self.imag).enumerate() {
            if !within_amplitude_tolerance(real, H_AMPLITUDE)
                || !within_amplitude_tolerance(imag, 0.0)
            {
                return Err(format!(
                    "CUDA H baseline amplitude {index} is {real}+{imag}i, expected {H_AMPLITUDE}+0i within {BASELINE_TOLERANCE}"
                ));
            }
        }
        Ok(())
    }

    fn validate_normalized(&self, context: &'static str) -> Result<(), String> {
        validate_components(&self.real, &self.imag, context).map_err(|error| error.to_string())
    }

    pub(super) fn validate_cnot_baseline(&self) -> Result<(), String> {
        if self.real.len() != TWO_QUBIT_STATE_LEN || self.imag.len() != TWO_QUBIT_STATE_LEN {
            return Err(format!(
                "CUDA CNOT baseline readback shape is [{}, {}], expected [4, 4]",
                self.real.len(),
                self.imag.len()
            ));
        }
        if self
            .real
            .iter()
            .chain(&self.imag)
            .any(|amplitude| !amplitude.is_finite())
        {
            return Err("CUDA CNOT baseline readback contains a non-finite amplitude".to_owned());
        }
        let norm = self
            .real
            .iter()
            .chain(&self.imag)
            .map(|amplitude| amplitude * amplitude)
            .sum::<f32>();
        if (norm - 1.0).abs() > BASELINE_TOLERANCE {
            return Err(format!(
                "CUDA CNOT baseline readback norm {norm} differs from 1 by more than {BASELINE_TOLERANCE}"
            ));
        }

        // Little-endian state index is q0 + 2*q1.
        let expected_real = [H_AMPLITUDE, 0.0, 0.0, H_AMPLITUDE];
        for (index, ((&real, &imag), expected)) in self
            .real
            .iter()
            .zip(&self.imag)
            .zip(expected_real)
            .enumerate()
        {
            if !within_amplitude_tolerance(real, expected) || !within_amplitude_tolerance(imag, 0.0)
            {
                return Err(format!(
                    "CUDA CNOT baseline amplitude {index} is {real}+{imag}i, expected {expected}+0i within {BASELINE_TOLERANCE}"
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn components(&self) -> (&[f32], &[f32]) {
        (&self.real, &self.imag)
    }

    #[cfg(test)]
    pub(super) fn from_parts(real: Vec<f32>, imag: Vec<f32>) -> Self {
        Self { real, imag }
    }
}

/// A successful CUDA run contains both runtime completion and validated
/// device payload.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CudaExecutionResult {
    runtime_completed: bool,
    observed_statevector: CudaStatevector,
}

impl CudaExecutionResult {
    pub(super) fn completed(observed_statevector: CudaStatevector) -> Self {
        Self {
            runtime_completed: true,
            observed_statevector,
        }
    }

    pub(crate) const fn runtime_completed(&self) -> bool {
        self.runtime_completed
    }

    pub(crate) fn observed_statevector(&self) -> &CudaStatevector {
        &self.observed_statevector
    }
}

pub(crate) fn decode_f32_readback(
    bytes: &[u8],
    expected_len: usize,
    baseline: &'static str,
    component: &'static str,
) -> Result<Vec<f32>, String> {
    let expected_bytes = expected_len * std::mem::size_of::<f32>();
    if bytes.len() != expected_bytes {
        return Err(format!(
            "{baseline} {component} readback returned {} bytes; expected {expected_bytes}",
            bytes.len()
        ));
    }
    bytes
        .chunks_exact(std::mem::size_of::<f32>())
        .map(|chunk| {
            let chunk: [u8; std::mem::size_of::<f32>()] = chunk
                .try_into()
                .map_err(|_| format!("{baseline} {component} readback f32 decoding failed"))?;
            Ok(f32::from_le_bytes(chunk))
        })
        .collect()
}

fn validate_components(real: &[f32], imag: &[f32], context: &'static str) -> Result<(), CoreError> {
    if real.len() != imag.len() {
        return Err(CoreError::InvalidInput(
            "cuda statevector real and imaginary component lengths differ",
        ));
    }
    if real.iter().chain(imag).any(|value| !value.is_finite()) {
        return Err(CoreError::InvalidInput(
            "cuda statevector amplitudes must be finite",
        ));
    }
    if !cuda_f32_norm_accepted(real.iter().chain(imag).copied()) {
        return Err(CoreError::InvalidInput(match context {
            "cuda f32 input statevector" => "cuda f32 input statevector must have norm one",
            _ => "cuda readback statevector must have norm one",
        }));
    }
    Ok(())
}

/// The CUDA preflight/readback mass predicate, in `SoA` order: all real
/// components, then all imaginary components. No cardinality check is made.
#[must_use]
pub fn cuda_f32_norm_accepted(values: impl Iterator<Item = f32>) -> bool {
    let norm = values.map(|value| value * value).sum::<f32>();
    within_amplitude_tolerance(norm, 1.0)
}

pub(crate) fn within_amplitude_tolerance(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= BASELINE_ATOL + BASELINE_RTOL * expected.abs()
}

pub(crate) fn statevector_ledger(state: &CudaStatevector) -> String {
    let (real, imag) = state.components();
    real.iter()
        .zip(imag)
        .map(|(real, imag)| format!("{real}+{imag}i"))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(all(test, target_pointer_width = "64"))]
mod shot_width_tests {
    #![allow(clippy::expect_used)]
    use super::*;
    use crate::{error::CoreErrorCode, statevector::Precision};

    fn measure(arity: usize) -> Gate {
        Gate::Measurement {
            targets: (0..arity).collect(),
            cbits: (64..64 + arity).collect(),
        }
    }

    #[test]
    fn cuda_shot_outcome_layout_uses_four_or_eight_bytes() {
        for (arities, expected) in [([1, 32], 4), ([32, 33], 8), ([33, 1], 8), ([60, 1], 8)] {
            let gates = arities.map(measure);
            let layout = preflight_cuda_shots(
                *arities.iter().max().expect("two arities"),
                128,
                &gates,
                1,
                Precision::F32,
            )
            .expect("checked host metadata only");
            assert_eq!(layout.outcome_bytes, expected);
            assert_eq!(layout.classical_words, 4);
            assert_eq!(layout.classical_limbs, 2);
            for (descriptor, arity) in layout.measurements.iter().zip(arities) {
                assert_eq!(descriptor.outcome_count, 1 << arity);
                assert_eq!(
                    measurement_outcome_words(descriptor.outcome_count),
                    if arity <= 32 { 1 } else { 2 }
                );
            }
        }
    }

    #[test]
    fn cuda_wide_shot_layout_preserves_input_errors() {
        let malformed = Gate::Measurement {
            targets: vec![0, 0],
            cbits: vec![0, 1],
        };
        assert!(matches!(
            preflight_cuda_shots(33, 128, &[measure(33), malformed], 1, Precision::F32),
            Err(error) if error.code() == CoreErrorCode::InvalidInput,
        ));
    }
}
