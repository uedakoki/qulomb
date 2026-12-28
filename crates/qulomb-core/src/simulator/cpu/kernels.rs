//! CPU execution of the shared `CubeCL` gate kernels.

#[cfg(kani)]
mod pauli;
#[cfg(any(test, kani))]
mod reference;

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, Pauli, SingleQubitMatrixF64, TwoQubitMatrixF64, ValidatedUnitary},
    kernels::{
        controlled::{apply_cnot_kernel, apply_cz_kernel, apply_toffoli_kernel},
        diagonal::{apply_diagonal_run_kernel, encode_diagonal_gate},
        multi_controlled::apply_multi_controlled_kernel,
        pauli_rotation::apply_pauli_rotation_kernel,
        single_qubit::apply_single_qubit_kernel,
        swap::apply_swap_kernel,
        two_qubit::apply_two_qubit_kernel,
        unitary::apply_unitary_kernel,
    },
    simulator::{
        fusion::LoweredOperation,
        runtime::{
            gate_grid, host,
            rotation::{launch_rotation_run, rotation_run},
        },
    },
    statevector::{
        logical_qubit_mask, state_len, try_reserve_vec, StateVector, StateVectorPartsMut,
    },
};
use cubecl::{prelude::*, server::Handle};

pub(in crate::simulator) trait Amplitude:
    Float + CubeElement + LaunchArg<RuntimeArg = Self>
{
    const FUSE_ROTATIONS: bool;
    fn coefficient(value: f64) -> Self;
}
impl Amplitude for f32 {
    const FUSE_ROTATIONS: bool = true;
    fn coefficient(value: f64) -> Self {
        value as f32
    }
}
impl Amplitude for f64 {
    const FUSE_ROTATIONS: bool = false;
    fn coefficient(value: f64) -> Self {
        value
    }
}

#[cfg(test)]
pub(in crate::simulator) fn complex_mul_f32(lhs: (f32, f32), rhs: (f32, f32)) -> (f32, f32) {
    (lhs.0 * rhs.0 - lhs.1 * rhs.1, lhs.0 * rhs.1 + lhs.1 * rhs.0)
}

pub(in crate::simulator) fn complex_mul_f64(lhs: (f64, f64), rhs: (f64, f64)) -> (f64, f64) {
    (lhs.0 * rhs.0 - lhs.1 * rhs.1, lhs.0 * rhs.1 + lhs.1 * rhs.0)
}

#[cfg(test)]
pub(super) fn z_parity_sign(index: usize, z_qubits: &[usize]) -> f64 {
    let mut parity = 0usize;
    for qubit in z_qubits {
        parity ^= (index >> qubit) & 1;
    }
    if parity == 0 {
        1.0
    } else {
        -1.0
    }
}

pub(super) fn run_f32(
    circuit: &Circuit,
    state: &mut StateVector,
    lowered_operations: Option<&[LoweredOperation]>,
) -> Result<(), CoreError> {
    let StateVectorPartsMut::F32 { re, im } = state.parts_mut() else {
        return Err(CoreError::BackendExecutionFailed(
            "f32 execution received non-f32 statevector".to_owned(),
        ));
    };
    run::<f32>(circuit, re, im, lowered_operations)
}

pub(super) fn run_f64(
    circuit: &Circuit,
    state: &mut StateVector,
    lowered_operations: Option<&[LoweredOperation]>,
) -> Result<(), CoreError> {
    let StateVectorPartsMut::F64 { re, im } = state.parts_mut() else {
        return Err(CoreError::BackendExecutionFailed(
            "f64 execution received non-f64 statevector".to_owned(),
        ));
    };
    run::<f64>(circuit, re, im, lowered_operations)
}

fn resident<F: Amplitude>(
    re: &mut [F],
    im: &mut [F],
    execute: impl FnOnce(&Client, &mut Handle, &mut Handle, usize) -> Result<(), CoreError>,
) -> Result<(), CoreError> {
    host::with_client(|client| {
        let mut real = host::upload(client, re)?;
        let mut imag = host::upload(client, im)?;
        execute(client, &mut real, &mut imag, re.len())?;
        host::read_into(client, real, re)?;
        host::read_into(client, imag, im)
    })
}

fn run<F: Amplitude>(
    circuit: &Circuit,
    re: &mut [F],
    im: &mut [F],
    lowered: Option<&[LoweredOperation]>,
) -> Result<(), CoreError> {
    if circuit.gates().is_empty() {
        return Ok(());
    }
    resident(re, im, |client, re, im, len| {
        use crate::simulator::runtime::{catch_stage, LifecycleStage};

        catch_stage("cpu", LifecycleStage::Launch, || {
            client
                .exclusive(|| launch_state::<F>(client, re, im, len, circuit, lowered))
                .map_err(|error| error.to_string())
        })?
    })
}

pub(in crate::simulator) fn launch_state<F: Amplitude>(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    circuit: &Circuit,
    lowered: Option<&[LoweredOperation]>,
) -> Result<(), CoreError> {
    let Some(mut remaining) = lowered else {
        return super::sequence::try_gates(circuit.gates(), &mut |gate| {
            launch::<F>(client, re, im, len, gate, 0)
        });
    };
    while let Some((operation, tail)) = remaining.split_first() {
        if F::FUSE_ROTATIONS {
            if let Some(run) = rotation_run(remaining, len) {
                launch_rotation_run(client, re, im, len, &run)
                    .map_err(CoreError::BackendExecutionFailed)?;
                remaining = &remaining[run.count..];
                continue;
            }
        }
        remaining = tail;
        match operation {
            LoweredOperation::DiagonalRun(run) => {
                launch_diagonal::<F>(client, re, im, len, run.gates())?
            }
            LoweredOperation::SingleQubitMatrix(target_matrix) => {
                let matrix = target_matrix.matrix;
                launch_single::<F>(
                    client,
                    re,
                    im,
                    len,
                    target_matrix.target,
                    SingleQubitMatrixF64 {
                        re: matrix.re.map(f64::from),
                        im: matrix.im.map(f64::from),
                    },
                )?;
            }
            LoweredOperation::SingleQubitGate(gate) => launch::<F>(client, re, im, len, gate, 0)?,
            LoweredOperation::GenericBarrier(barrier) => {
                launch::<F>(client, re, im, len, barrier.gate(), 0)?
            }
            LoweredOperation::FusedSingleQubitRun(_) => {
                unreachable!("sequential lowering expands fused runs")
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn apply_gate_f32(re: &mut [f32], im: &mut [f32], gate: &Gate) -> Result<(), CoreError> {
    resident(re, im, |client, re, im, len| {
        launch_f32(client, re, im, len, gate)
    })
}

#[cfg(test)]
pub(crate) fn apply_gate_f64(re: &mut [f64], im: &mut [f64], gate: &Gate) -> Result<(), CoreError> {
    resident(re, im, |client, re, im, len| {
        launch_f64(client, re, im, len, gate)
    })
}

pub(crate) fn launch_f32(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    gate: &Gate,
) -> Result<(), CoreError> {
    launch::<f32>(client, re, im, len, gate, 0)
}

pub(crate) fn launch_f64(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    gate: &Gate,
) -> Result<(), CoreError> {
    launch::<f64>(client, re, im, len, gate, 0)
}

pub(crate) fn launch_f32_with_offset(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    gate: &Gate,
    target_offset: usize,
) -> Result<(), CoreError> {
    launch::<f32>(client, re, im, len, gate, target_offset)
}

pub(crate) fn launch_f64_with_offset(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    gate: &Gate,
    target_offset: usize,
) -> Result<(), CoreError> {
    launch::<f64>(client, re, im, len, gate, target_offset)
}

fn grid(client: &Client, work: usize) -> Result<(CubeCount, CubeDim, AddressType), CoreError> {
    let address = if host::is_cpu(client) || work > (1 << 30) {
        AddressType::U64
    } else {
        AddressType::U32
    };
    gate_grid(client, work, address).map_err(CoreError::BackendExecutionFailed)
}

fn launch_single<F: Amplitude>(
    client: &Client,
    re: &Handle,
    im: &Handle,
    len: usize,
    target: usize,
    matrix: SingleQubitMatrixF64,
) -> Result<(), CoreError> {
    let stride = logical_qubit_mask(target)?;
    let pair_count = len / 2;
    let (count, dim, address) = grid(client, pair_count)?;
    let r = matrix.re.map(F::coefficient);
    let i = matrix.im.map(F::coefficient);
    // SAFETY: The validated target selects disjoint pairs within each state plane.
    unsafe {
        apply_single_qubit_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            address,
            BufferArg::from_raw_parts(re.clone(), len),
            BufferArg::from_raw_parts(im.clone(), len),
            stride as u32,
            (stride >> 32) as u32,
            pair_count,
            r[0],
            i[0],
            r[1],
            i[1],
            r[2],
            i[2],
            r[3],
            i[3],
        );
    }
    Ok(())
}

fn launch_two<F: Amplitude>(
    client: &Client,
    re: &Handle,
    im: &Handle,
    len: usize,
    targets: [usize; 2],
    matrix: TwoQubitMatrixF64,
) -> Result<(), CoreError> {
    let (count, dim, address) = grid(client, len)?;
    let r = matrix.re.map(F::coefficient);
    let i = matrix.im.map(F::coefficient);
    // SAFETY: Both targets are distinct and in range. Each owner writes one quartet.
    unsafe {
        apply_two_qubit_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            address,
            BufferArg::from_raw_parts(re.clone(), len),
            BufferArg::from_raw_parts(im.clone(), len),
            targets[0] as u32,
            0,
            targets[1] as u32,
            0,
            len,
            r[0],
            i[0],
            r[1],
            i[1],
            r[2],
            i[2],
            r[3],
            i[3],
            r[4],
            i[4],
            r[5],
            i[5],
            r[6],
            i[6],
            r[7],
            i[7],
            r[8],
            i[8],
            r[9],
            i[9],
            r[10],
            i[10],
            r[11],
            i[11],
            r[12],
            i[12],
            r[13],
            i[13],
            r[14],
            i[14],
            r[15],
            i[15],
        );
    }
    Ok(())
}

fn launch_diagonal<F: Amplitude>(
    client: &Client,
    re: &Handle,
    im: &Handle,
    len: usize,
    gates: &[Gate],
) -> Result<(), CoreError> {
    let elements = |width| {
        gates
            .len()
            .checked_mul(width)
            .ok_or(CoreError::ResourceSizeOverflow {
                operation: "diagonal payload elements",
            })
    };
    let mut descriptors = try_reserve_vec::<u32>(elements(7)?)?;
    let mut real = try_reserve_vec::<F>(elements(4)?)?;
    let mut imag = try_reserve_vec::<F>(elements(4)?)?;
    for gate in gates {
        encode_diagonal_gate(gate, &mut descriptors, &mut real, &mut imag)?;
    }
    let (count, dim, address) = grid(client, len)?;
    let selectors = host::upload(client, &descriptors)?;
    let phases_re = host::upload(client, &real)?;
    let phases_im = host::upload(client, &imag)?;
    // SAFETY: The encoder appends seven words and four phase pairs for each gate.
    unsafe {
        apply_diagonal_run_kernel::launch_unchecked::<F>(
            client,
            count,
            dim,
            address,
            BufferArg::from_raw_parts(re.clone(), len),
            BufferArg::from_raw_parts(im.clone(), len),
            BufferArg::from_raw_parts(selectors, descriptors.len()),
            BufferArg::from_raw_parts(phases_re, real.len()),
            BufferArg::from_raw_parts(phases_im, imag.len()),
            len,
            0,
            gates.len(),
        );
    }
    Ok(())
}

fn launch_unitary<F: Amplitude>(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    unitary: &ValidatedUnitary,
    target_offset: usize,
) -> Result<(), CoreError> {
    let targets = unitary.targets();
    let arity = targets.len();
    let dim = state_len(arity)?;
    let elements = dim
        .checked_mul(dim)
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "unitary matrix elements",
        })?;
    let bytes = len
        .checked_mul(size_of::<F>())
        .ok_or(CoreError::ResourceSizeOverflow {
            operation: "unitary output plane bytes",
        })?;
    let mut lows = try_reserve_vec::<u32>(arity)?;
    let mut highs = try_reserve_vec::<u32>(arity)?;
    for &target in targets {
        let bit = logical_qubit_mask(offset(target, target_offset, len)?)?;
        lows.push(bit as u32);
        highs.push((bit >> 32) as u32);
    }
    let mut converted = try_reserve_vec::<F>(elements)?;
    let mut upload = |imaginary: bool| {
        converted.clear();
        if let Some((real, imag)) = unitary.f64_parts() {
            let values = if imaginary { imag } else { real };
            converted.extend(values.iter().copied().map(F::coefficient));
        } else if let Some((real, imag)) = unitary.f32_parts() {
            let values = if imaginary { imag } else { real };
            converted.extend(values.iter().map(|&x| F::coefficient(f64::from(x))));
        } else {
            return Err(CoreError::BackendExecutionFailed(
                "missing unitary coefficients".to_owned(),
            ));
        }
        host::upload(client, &converted)
    };
    let coefficients_re = upload(false)?;
    let coefficients_im = upload(true)?;
    let mask_low = host::upload(client, &lows)?;
    let mask_high = host::upload(client, &highs)?;
    let out_re = host::empty(client, bytes)?;
    let out_im = host::empty(client, bytes)?;
    let (count, block, address) = grid(client, len)?;
    // SAFETY: Each output amplitude has one writer. Masks select distinct validated
    // targets and the immutable coefficients have exactly dim-by-dim elements.
    unsafe {
        apply_unitary_kernel::launch_unchecked::<F>(
            client,
            count,
            block,
            address,
            BufferArg::from_raw_parts(re.clone(), len),
            BufferArg::from_raw_parts(im.clone(), len),
            BufferArg::from_raw_parts(out_re.clone(), len),
            BufferArg::from_raw_parts(out_im.clone(), len),
            BufferArg::from_raw_parts(coefficients_re, elements),
            BufferArg::from_raw_parts(coefficients_im, elements),
            BufferArg::from_raw_parts(mask_low, arity),
            BufferArg::from_raw_parts(mask_high, arity),
            len,
            arity,
            dim,
        );
    }
    *re = out_re;
    *im = out_im;
    Ok(())
}

fn offset(target: usize, target_offset: usize, len: usize) -> Result<usize, CoreError> {
    let index = target
        .checked_add(target_offset)
        .ok_or(CoreError::QubitOutOfRange(target))?;
    if logical_qubit_mask(index)? >= len as u64 {
        return Err(CoreError::QubitOutOfRange(index));
    }
    Ok(index)
}

pub(in crate::simulator) fn launch<F: Amplitude>(
    client: &Client,
    re: &mut Handle,
    im: &mut Handle,
    len: usize,
    gate: &Gate,
    target_offset: usize,
) -> Result<(), CoreError> {
    let index = |target| offset(target, target_offset, len);
    if let Some((target, matrix)) = gate.single_qubit_matrix_f64() {
        return launch_single::<F>(client, re, im, len, index(target)?, matrix);
    }
    if let Some(([a, b], matrix)) = gate.two_qubit_matrix_f64() {
        return launch_two::<F>(client, re, im, len, [index(a)?, index(b)?], matrix);
    }
    match gate {
        Gate::UnitaryMatrix(unitary) => {
            return launch_unitary::<F>(client, re, im, len, unitary, target_offset)
        }
        Gate::GlobalPhase { phi } => {
            let (s, c) = phi.sin_cos();
            return launch_single::<F>(
                client,
                re,
                im,
                len,
                0,
                SingleQubitMatrixF64 {
                    re: [c, 0.0, 0.0, c],
                    im: [s, 0.0, 0.0, s],
                },
            );
        }
        Gate::Pauli { targets, paulis } => {
            for (&target, &axis) in targets.iter().zip(paulis) {
                let factor = match axis {
                    Pauli::X => Gate::X { target },
                    Pauli::Y => Gate::Y { target },
                    Pauli::Z => Gate::Z { target },
                };
                launch::<F>(client, re, im, len, &factor, target_offset)?;
            }
            return Ok(());
        }
        Gate::Measurement { .. } => {
            return Err(CoreError::UnsupportedCapability(
                "measurement requires run_shots",
            ))
        }
        _ => {}
    }
    let (count, dim, address) = grid(client, len)?;
    // SAFETY: Both planes store len scalars. The circuit validates arity and
    // distinctness; offset checks every translated target before dispatch.
    unsafe {
        let real = BufferArg::from_raw_parts(re.clone(), len);
        let imag = BufferArg::from_raw_parts(im.clone(), len);
        match gate {
            Gate::Cnot { control, target } => apply_cnot_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                real,
                imag,
                index(*control)? as u32,
                0,
                index(*target)? as u32,
                0,
                len,
            ),
            Gate::Cz { control, target } => apply_cz_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                real,
                imag,
                index(*control)? as u32,
                0,
                index(*target)? as u32,
                0,
                len,
            ),
            Gate::Swap { target1, target2 } => apply_swap_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                real,
                imag,
                index(*target1)? as u32,
                0,
                index(*target2)? as u32,
                0,
                len,
            ),
            Gate::Toffoli {
                control1,
                control2,
                target,
            } => apply_toffoli_kernel::launch_unchecked::<F>(
                client,
                count,
                dim,
                address,
                real,
                imag,
                index(*control1)? as u32,
                0,
                index(*control2)? as u32,
                0,
                index(*target)? as u32,
                0,
                len,
            ),
            Gate::MultiControlled {
                controls,
                target,
                matrix,
            } => {
                let mask = controls.iter().try_fold(0u64, |mask, &control| {
                    logical_qubit_mask(index(control)?).map(|bit| mask | bit)
                })?;
                let r = matrix.re.map(F::coefficient);
                let i = matrix.im.map(F::coefficient);
                apply_multi_controlled_kernel::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    address,
                    real,
                    imag,
                    mask as u32,
                    (mask >> 32) as u32,
                    index(*target)? as u32,
                    0,
                    len,
                    r[0],
                    i[0],
                    r[1],
                    i[1],
                    r[2],
                    i[2],
                    r[3],
                    i[3],
                )
            }
            Gate::PauliRotation {
                targets,
                paulis,
                angle,
            } => {
                let (mut flip, mut y, mut z) = (0u64, 0u64, 0u64);
                for (&target, &axis) in targets.iter().zip(paulis) {
                    let bit = logical_qubit_mask(index(target)?)?;
                    match axis {
                        Pauli::X => flip |= bit,
                        Pauli::Y => {
                            flip |= bit;
                            y |= bit;
                        }
                        Pauli::Z => z |= bit,
                    }
                }
                let (sine, cosine) = (angle * 0.5).sin_cos();
                apply_pauli_rotation_kernel::launch_unchecked::<F>(
                    client,
                    count,
                    dim,
                    address,
                    real,
                    imag,
                    len,
                    targets.len(),
                    flip as u32,
                    (flip >> 32) as u32,
                    y as u32,
                    (y >> 32) as u32,
                    z as u32,
                    (z >> 32) as u32,
                    y.count_ones() % 4,
                    F::coefficient(cosine),
                    F::coefficient(sine),
                )
            }
            _ => unreachable!("matrix and product gates were handled above"),
        }
    }
    Ok(())
}
