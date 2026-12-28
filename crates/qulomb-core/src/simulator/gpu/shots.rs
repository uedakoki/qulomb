//! Packed shot rows. Each measurement projects one target at a time, so
//! measuring k targets needs no auxiliary table of 2^k probabilities.
use super::{check_grid, Gpu};
use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::Gate,
    kernels::measurement::{amplitude_weight, initialize_amplitude, measurement_hash},
    simulator::{
        cpu::{self, kernels::Amplitude, ShotCounts},
        plan::gate_scratch,
        runtime::{catch_stage, gate_grid, host, LifecycleStage},
        PlanBackend,
    },
    statevector::{state_len, try_reserve_vec, Precision},
};
use cubecl::prelude::{Cast, *};

#[cube(launch_unchecked, address_type = "dynamic")]
fn initialize<F: Float>(
    re: &mut [F],
    im: &mut [F],
    records: &mut [u32],
    stride: usize,
    len: usize,
    entries: usize,
) {
    let i = ABSOLUTE_POS;
    if i < len {
        initialize_amplitude::<F>(re, im, i, stride);
    }
    if i < entries {
        records[i] = 0u32;
    }
}

// One invocation owns a row, including its trailing error word.
// CubeCL uses explicit buffer assignments and total - total to flag NaN and infinity.
#[cube(launch_unchecked, address_type = "dynamic")]
#[allow(clippy::eq_op, clippy::assign_op_pattern)]
fn measure<F: Float>(
    re: &mut [F],
    im: &mut [F],
    records: &mut [u32],
    stride: usize,
    words: usize,
    rows: usize,
    target: usize,
    cbit: usize,
    seed_low: u32,
    seed_high: u32,
    offset: u32,
    ordinal: u32,
) {
    let row = ABSOLUTE_POS;
    if row >= rows {
        terminate!();
    }
    let start = row * stride;
    let zero = F::new(0.0f32);
    let one = F::new(1.0f32);
    let mut p0 = zero;
    let mut p1 = zero;
    let mut e0 = zero;
    let mut e1 = zero;
    let mut i = 0usize;
    while i < stride {
        let weight = amplitude_weight::<F>(re[start + i], im[start + i]);
        if ((i >> target) & 1usize) == 0usize {
            let y = weight - e0;
            let next = p0 + y;
            e0 = (next - p0) - y;
            p0 = next;
        } else {
            let y = weight - e1;
            let next = p1 + y;
            e1 = (next - p1) - y;
            p1 = next;
        }
        i += 1usize;
    }
    let total = p0 + p1;
    if total <= zero || total - total != zero {
        records[row * words + words - 1usize] = 1u32;
        terminate!();
    }
    let random = measurement_hash(seed_low, seed_high, offset + u32::cast_from(row), ordinal);
    let mut uniform = F::cast_from(random) * F::new(2.328_306_4e-10_f32);
    if uniform >= one {
        uniform = F::new(0.999_999_94_f32);
    }
    let bit = p1 > zero && (p0 == zero || uniform * total >= p0);
    let word = row * words + cbit / 32usize;
    let mask = 1u32 << u32::cast_from(cbit % 32usize);
    let mut mass = p0;
    let mut selected = 0usize;
    records[word] = records[word] & (0xffff_ffffu32 ^ mask);
    if bit {
        mass = p1;
        selected = 1usize;
        records[word] = records[word] | mask;
    }
    let scale = one / mass.sqrt();
    let mut basis = 0usize;
    while basis < stride {
        let index = start + basis;
        if ((basis >> target) & 1usize) == selected {
            re[index] = re[index] * scale;
            im[index] = im[index] * scale;
        } else {
            re[index] = zero;
            im[index] = zero;
        }
        basis += 1usize;
    }
}

const OVERFLOW: CoreError = CoreError::ResourceSizeOverflow {
    operation: "GPU shot rows",
};

impl Gpu {
    pub(in crate::simulator) fn shots(
        self,
        circuit: &Circuit,
        shots: usize,
        precision: Precision,
        seed: Option<u64>,
    ) -> Result<ShotCounts, CoreError> {
        if shots == 0 {
            return Ok(Vec::new());
        }
        circuit.validate()?;
        let mut bits = 0u32;
        for gate in circuit.gates() {
            match gate {
                Gate::Measurement { targets, cbits } => {
                    bits = bits
                        .checked_add(u32::try_from(targets.len()).map_err(|_| OVERFLOW)?)
                        .ok_or(OVERFLOW)?;
                    for &cbit in cbits {
                        u32::try_from(cbit).map_err(|_| OVERFLOW)?;
                    }
                }
                Gate::UnitaryMatrix(u) if precision == Precision::F32 => {
                    u.validate_f32_execution_coefficients()?
                }
                _ => {}
            }
        }
        if bits == 0 {
            return Ok(vec![(Vec::new(), shots)]);
        }
        u32::try_from(shots - 1).map_err(|_| OVERFLOW)?;
        let stride = state_len(circuit.n_qubits())?;
        let plane = stride
            .checked_mul(precision.scalar_bytes())
            .ok_or(OVERFLOW)?;
        let words = circuit.n_clbits().div_ceil(32) + 1;
        let record = words.checked_mul(size_of::<u32>()).ok_or(OVERFLOW)?;
        let (scratch, device) = gate_scratch(circuit, &PlanBackend::Gpu(None), precision)?;
        let pair = plane.checked_mul(2).ok_or(OVERFLOW)?;
        let extra = if device == 0 { 0 } else { pair };
        let fixed = device - extra;
        let per_row = pair
            .checked_add(extra)
            .and_then(|v| v.checked_add(record))
            .ok_or(OVERFLOW)?;
        let minimum = fixed.checked_add(per_row).ok_or(OVERFLOW)?;
        let (client, limit) = self.client(precision)?;
        let largest = plane.max(record).max(scratch.largest_bytes);
        if largest > limit {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: largest,
                limit_bytes: limit,
            });
        }
        let budget = client
            .properties()
            .memory
            .max_memory()
            .and_then(|b| usize::try_from(b).ok())
            .unwrap_or(limit);
        if minimum > budget {
            return Err(CoreError::ResourceLimitExceeded {
                requested_bytes: minimum,
                limit_bytes: budget,
            });
        }
        let batch = shots
            .min(4096)
            .min(limit / plane.max(record))
            .min((budget - fixed) / per_row)
            .min((u32::MAX as usize) / stride.max(words));
        if batch == 0 {
            return Err(OVERFLOW);
        }
        check_grid(&client, batch * stride, precision.scalar_bytes())?;
        check_grid(&client, batch * words, size_of::<u32>())?;
        let run = Rows {
            client: &client,
            stride,
            words,
            seed: cpu::initialize_rng(seed)?,
        };
        let mut counts = Vec::new();
        for start in (0..shots).step_by(batch) {
            let n = batch.min(shots - start);
            catch_stage(self.name(), LifecycleStage::Launch, || {
                Ok(match precision {
                    Precision::F32 => run.execute::<f32>(circuit, start as u32, n, &mut counts),
                    Precision::F64 => run.execute::<f64>(circuit, start as u32, n, &mut counts),
                })
            })??;
        }
        Ok(counts)
    }
}

struct Rows<'a> {
    client: &'a Client,
    stride: usize,
    words: usize,
    seed: u64,
}

impl Rows<'_> {
    fn execute<F: Amplitude>(
        &self,
        circuit: &Circuit,
        offset: u32,
        n: usize,
        counts: &mut ShotCounts,
    ) -> Result<(), CoreError> {
        let Self {
            client,
            stride,
            words,
            seed,
        } = *self;
        let len = stride * n;
        let entries = words * n;
        let mut re = host::empty(client, len * size_of::<F>())?;
        let mut im = host::empty(client, len * size_of::<F>())?;
        let records = host::empty(client, entries * size_of::<u32>())?;
        let grid = |size| {
            gate_grid(client, size, AddressType::U32).map_err(CoreError::BackendExecutionFailed)
        };
        let (count, dim, addr) = grid(len.max(entries))?;
        // SAFETY: Both planes and the records are sized for exactly n validated rows.
        unsafe {
            initialize::launch_unchecked::<F>(
                client,
                count,
                dim,
                addr,
                BufferArg::from_raw_parts(re.clone(), len),
                BufferArg::from_raw_parts(im.clone(), len),
                BufferArg::from_raw_parts(records.clone(), entries),
                stride,
                len,
                entries,
            );
        }
        let mut ordinal = 0;
        for op in circuit.gates() {
            if let Gate::Measurement { targets, cbits } = op {
                for (&target, &cbit) in targets.iter().zip(cbits) {
                    let (count, dim, addr) = grid(n)?;
                    // SAFETY: Targets and destinations were validated before packing.
                    // The kernel bounds each invocation to its disjoint row.
                    unsafe {
                        measure::launch_unchecked::<F>(
                            client,
                            count,
                            dim,
                            addr,
                            BufferArg::from_raw_parts(re.clone(), len),
                            BufferArg::from_raw_parts(im.clone(), len),
                            BufferArg::from_raw_parts(records.clone(), entries),
                            stride,
                            words,
                            n,
                            target,
                            cbit,
                            seed as u32,
                            (seed >> 32) as u32,
                            offset,
                            ordinal,
                        );
                    }
                    ordinal += 1;
                }
            } else {
                cpu::kernels::launch::<F>(client, &mut re, &mut im, len, op, 0)?;
            }
        }
        cubecl::future::block_on(client.sync())
            .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
        let bytes = client
            .read_one(records)
            .map_err(|e| CoreError::BackendExecutionFailed(e.to_string()))?;
        if bytes.len() != entries * size_of::<u32>() {
            return Err(CoreError::BackendExecutionFailed(
                "invalid shot readback length".to_owned(),
            ));
        }
        for row in u32::from_bytes(&bytes).chunks_exact(words) {
            if row[words - 1] != 0 {
                return Err(CoreError::BackendExecutionFailed(
                    "invalid measurement norm".to_owned(),
                ));
            }
            let mut key = try_reserve_vec::<u64>((words - 1).div_ceil(2))?;
            for pair in row[..words - 1].chunks(2) {
                key.push(u64::from(pair[0]) | (u64::from(pair.get(1).copied().unwrap_or(0)) << 32));
            }
            if let Some((_, count)) = counts.iter_mut().find(|(k, _)| *k == key) {
                *count += 1;
            } else {
                counts
                    .try_reserve(1)
                    .map_err(|e| CoreError::ResourceAllocationFailed {
                        requested_bytes: (counts.len() + 1) * size_of::<(Vec<u64>, usize)>(),
                        message: e.to_string(),
                    })?;
                counts.push((key, 1));
            }
        }
        Ok(())
    }
}
