//! CPU statevector numerical kernels.
//!
//! This module owns precision-specific gate application and the execution of
//! operations already lowered by the common fusion planner.  The public
//! simulator facade and plan consumer do not classify gates or implement
//! numerical details here.

use crate::{
    circuit::Circuit,
    error::CoreError,
    gate::{Gate, SingleQubitMatrix, SingleQubitMatrixF64, TwoQubitMatrix, TwoQubitMatrixF64},
    statevector::{qubit_mask, state_len, try_reserve_vec, StateVector, StateVectorPartsMut},
};

use super::super::{fusion::LoweredOperation, Pauli};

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
    if let Some(operations) = lowered_operations {
        for operation in operations {
            match operation {
                LoweredOperation::DiagonalRun(run) => apply_diagonal_run_f32(re, im, run.gates()),
                LoweredOperation::SingleQubitMatrix(target_matrix) => {
                    apply_single_qubit_f32(re, im, target_matrix.target, target_matrix.matrix);
                }
                LoweredOperation::GenericBarrier(barrier) => {
                    apply_gate_f32(re, im, barrier.gate())?;
                }
                LoweredOperation::SingleQubitGate(_) => {
                    unreachable!("f32 CPU lowering uses composed single-qubit matrices")
                }
                LoweredOperation::FusedSingleQubitRun(_) => {
                    unreachable!("CPU lowering expands fused runs into single-qubit operations")
                }
            }
        }
        return Ok(());
    }
    for gate in circuit.gates() {
        apply_gate_f32(re, im, gate)?;
    }
    Ok(())
}

/// Apply one validated gate to an f32 statevector.
pub(crate) fn apply_gate_f32(re: &mut [f32], im: &mut [f32], gate: &Gate) -> Result<(), CoreError> {
    if let Some((target, matrix)) = gate.single_qubit_matrix() {
        apply_single_qubit_f32(re, im, target, matrix);
        return Ok(());
    }
    if let Some((targets, matrix)) = gate.two_qubit_matrix() {
        apply_two_qubit_matrix_f32(re, im, targets, matrix);
        return Ok(());
    }
    match gate {
        Gate::Cnot { control, target } => apply_cnot_f32(re, im, *control, *target),
        Gate::Cz { control, target } => apply_cz_f32(re, im, *control, *target),
        Gate::Swap { target1, target2 } => apply_swap_f32(re, im, *target1, *target2),
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => apply_toffoli_f32(re, im, *control1, *control2, *target),
        Gate::GlobalPhase { phi } => apply_global_phase_f32(re, im, *phi),
        Gate::Pauli { targets, paulis } => apply_pauli_f32(re, im, targets, paulis),
        Gate::PauliRotation {
            targets,
            paulis,
            angle,
        } => apply_pauli_rotation_f32(re, im, targets, paulis, *angle),
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => apply_multi_controlled_f32(re, im, controls, *target, *matrix),
        Gate::UnitaryMatrix(unitary) => return apply_unitary_f32(re, im, unitary),
        Gate::Measurement { .. } => {
            return Err(CoreError::UnsupportedCapability(
                "measurement requires run_shots",
            ))
        }
        Gate::X { .. }
        | Gate::Y { .. }
        | Gate::Z { .. }
        | Gate::H { .. }
        | Gate::S { .. }
        | Gate::Sdag { .. }
        | Gate::T { .. }
        | Gate::Tdag { .. }
        | Gate::Rx { .. }
        | Gate::Ry { .. }
        | Gate::Rz { .. }
        | Gate::SqrtX { .. }
        | Gate::SqrtXdag { .. }
        | Gate::SqrtY { .. }
        | Gate::SqrtYdag { .. }
        | Gate::U1 { .. }
        | Gate::U2 { .. }
        | Gate::U3 { .. } => unreachable!("all matrix gates are handled above"),
    }
    Ok(())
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
    if let Some(operations) = lowered_operations {
        for operation in operations {
            match operation {
                LoweredOperation::DiagonalRun(run) => apply_diagonal_run_f64(re, im, run.gates()),
                LoweredOperation::SingleQubitGate(gate) => apply_gate_f64(re, im, gate)?,
                LoweredOperation::GenericBarrier(barrier) => {
                    apply_gate_f64(re, im, barrier.gate())?;
                }
                LoweredOperation::SingleQubitMatrix(_)
                | LoweredOperation::FusedSingleQubitRun(_) => {
                    unreachable!("f64 CPU lowering retains source single-qubit gates")
                }
            }
        }
        return Ok(());
    }
    for gate in circuit.gates() {
        apply_gate_f64(re, im, gate)?;
    }
    Ok(())
}

/// Apply one validated gate to an f64 statevector.
pub(crate) fn apply_gate_f64(re: &mut [f64], im: &mut [f64], gate: &Gate) -> Result<(), CoreError> {
    if let Some((target, matrix)) = gate.single_qubit_matrix_f64() {
        apply_single_qubit_f64(re, im, target, matrix);
        return Ok(());
    }
    if let Some((targets, matrix)) = gate.two_qubit_matrix_f64() {
        apply_two_qubit_matrix_f64(re, im, targets, matrix);
        return Ok(());
    }
    match gate {
        Gate::Cnot { control, target } => apply_cnot_f64(re, im, *control, *target),
        Gate::Cz { control, target } => apply_cz_f64(re, im, *control, *target),
        Gate::Swap { target1, target2 } => apply_swap_f64(re, im, *target1, *target2),
        Gate::Toffoli {
            control1,
            control2,
            target,
        } => apply_toffoli_f64(re, im, *control1, *control2, *target),
        Gate::GlobalPhase { phi } => apply_global_phase_f64(re, im, *phi),
        Gate::Pauli { targets, paulis } => apply_pauli_f64(re, im, targets, paulis),
        Gate::PauliRotation {
            targets,
            paulis,
            angle,
        } => apply_pauli_rotation_f64(re, im, targets, paulis, *angle),
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => apply_multi_controlled_f64(re, im, controls, *target, *matrix),
        Gate::UnitaryMatrix(unitary) => return apply_unitary_f64(re, im, unitary),
        Gate::Measurement { .. } => {
            return Err(CoreError::UnsupportedCapability(
                "measurement requires run_shots",
            ))
        }
        Gate::X { .. }
        | Gate::Y { .. }
        | Gate::Z { .. }
        | Gate::H { .. }
        | Gate::S { .. }
        | Gate::Sdag { .. }
        | Gate::T { .. }
        | Gate::Tdag { .. }
        | Gate::Rx { .. }
        | Gate::Ry { .. }
        | Gate::Rz { .. }
        | Gate::SqrtX { .. }
        | Gate::SqrtXdag { .. }
        | Gate::SqrtY { .. }
        | Gate::SqrtYdag { .. }
        | Gate::U1 { .. }
        | Gate::U2 { .. }
        | Gate::U3 { .. } => unreachable!("all matrix gates are handled above"),
    };
    Ok(())
}

fn apply_diagonal_run_f32(re: &mut [f32], im: &mut [f32], gates: &[Gate]) {
    for index in 0..re.len() {
        let mut phase = (1.0f32, 0.0f32);
        for gate in gates {
            phase = complex_mul_f32(phase, diagonal_factor_f32(gate, index));
        }
        let old_re = re[index];
        let old_im = im[index];
        re[index] = phase.0 * old_re - phase.1 * old_im;
        im[index] = phase.0 * old_im + phase.1 * old_re;
    }
}

fn apply_diagonal_run_f64(re: &mut [f64], im: &mut [f64], gates: &[Gate]) {
    for index in 0..re.len() {
        let mut phase = (1.0f64, 0.0f64);
        for gate in gates {
            phase = complex_mul_f64(phase, diagonal_factor_f64(gate, index));
        }
        let old_re = re[index];
        let old_im = im[index];
        re[index] = phase.0 * old_re - phase.1 * old_im;
        im[index] = phase.0 * old_im + phase.1 * old_re;
    }
}

fn diagonal_factor_f32(gate: &Gate, index: usize) -> (f32, f32) {
    if let Some((target, matrix)) = gate.single_qubit_matrix() {
        let diagonal = if ((index >> target) & 1) == 0 { 0 } else { 3 };
        return (matrix.re[diagonal], matrix.im[diagonal]);
    }
    match gate {
        Gate::GlobalPhase { phi } => {
            let (im, re) = (*phi as f32).sin_cos();
            (re, im)
        }
        Gate::Cz { control, target } => {
            if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 1 {
                (-1.0, 0.0)
            } else {
                (1.0, 0.0)
            }
        }
        Gate::Pauli { targets, .. } => (z_parity_sign(index, targets) as f32, 0.0),
        Gate::PauliRotation { targets, angle, .. } => {
            let eigenvalue = z_parity_sign(index, targets) as f32;
            let (sine, cosine) = (*angle as f32 / 2.0).sin_cos();
            (cosine, -sine * eigenvalue)
        }
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => {
            if controls.iter().all(|control| ((index >> control) & 1) == 1) {
                let diagonal = if ((index >> target) & 1) == 0 { 0 } else { 3 };
                (matrix.re[diagonal] as f32, matrix.im[diagonal] as f32)
            } else {
                (1.0, 0.0)
            }
        }
        Gate::UnitaryMatrix(unitary) => diagonal_unitary_factor_f32(unitary, index),
        _ => unreachable!("planner only places eligible diagonal gates in a diagonal run"),
    }
}

fn diagonal_factor_f64(gate: &Gate, index: usize) -> (f64, f64) {
    if let Some((target, matrix)) = gate.single_qubit_matrix_f64() {
        let diagonal = if ((index >> target) & 1) == 0 { 0 } else { 3 };
        return (matrix.re[diagonal], matrix.im[diagonal]);
    }
    match gate {
        Gate::GlobalPhase { phi } => {
            let (im, re) = phi.sin_cos();
            (re, im)
        }
        Gate::Cz { control, target } => {
            if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 1 {
                (-1.0, 0.0)
            } else {
                (1.0, 0.0)
            }
        }
        Gate::Pauli { targets, .. } => (z_parity_sign(index, targets), 0.0),
        Gate::PauliRotation { targets, angle, .. } => {
            let eigenvalue = z_parity_sign(index, targets);
            let (sine, cosine) = (angle / 2.0).sin_cos();
            (cosine, -sine * eigenvalue)
        }
        Gate::MultiControlled {
            controls,
            target,
            matrix,
        } => {
            if controls.iter().all(|control| ((index >> control) & 1) == 1) {
                let diagonal = if ((index >> target) & 1) == 0 { 0 } else { 3 };
                (matrix.re[diagonal], matrix.im[diagonal])
            } else {
                (1.0, 0.0)
            }
        }
        Gate::UnitaryMatrix(unitary) => diagonal_unitary_factor_f64(unitary, index),
        _ => unreachable!("planner only places eligible diagonal gates in a diagonal run"),
    }
}

fn diagonal_unitary_local_index(unitary: &crate::gate::ValidatedUnitary, index: usize) -> usize {
    unitary
        .targets()
        .iter()
        .enumerate()
        .fold(0usize, |local, (bit, target)| {
            local | (((index >> target) & 1) << bit)
        })
}

fn diagonal_unitary_factor_f32(
    unitary: &crate::gate::ValidatedUnitary,
    index: usize,
) -> (f32, f32) {
    let local = diagonal_unitary_local_index(unitary, index);
    let dim = 1usize << unitary.targets().len();
    let diagonal = local * dim + local;
    match (unitary.f32_parts(), unitary.f64_parts()) {
        (Some((re, im)), _) => (re[diagonal], im[diagonal]),
        (_, Some((re, im))) => (re[diagonal] as f32, im[diagonal] as f32),
        (None, None) => unreachable!("validated unitary precision"),
    }
}

fn diagonal_unitary_factor_f64(
    unitary: &crate::gate::ValidatedUnitary,
    index: usize,
) -> (f64, f64) {
    let local = diagonal_unitary_local_index(unitary, index);
    let dim = 1usize << unitary.targets().len();
    let diagonal = local * dim + local;
    match (unitary.f64_parts(), unitary.f32_parts()) {
        (Some((re, im)), _) => (re[diagonal], im[diagonal]),
        (_, Some((re, im))) => (f64::from(re[diagonal]), f64::from(im[diagonal])),
        (None, None) => unreachable!("validated unitary precision"),
    }
}

fn complex_mul_f32(lhs: (f32, f32), rhs: (f32, f32)) -> (f32, f32) {
    (lhs.0 * rhs.0 - lhs.1 * rhs.1, lhs.0 * rhs.1 + lhs.1 * rhs.0)
}

fn complex_mul_f64(lhs: (f64, f64), rhs: (f64, f64)) -> (f64, f64) {
    (lhs.0 * rhs.0 - lhs.1 * rhs.1, lhs.0 * rhs.1 + lhs.1 * rhs.0)
}

fn validated_qubit_mask(qubit: usize) -> usize {
    match qubit_mask(qubit) {
        Ok(mask) => mask,
        Err(_) => unreachable!("circuit validation guarantees representable qubit masks"),
    }
}

fn apply_single_qubit_f32(
    re: &mut [f32],
    im: &mut [f32],
    target: usize,
    matrix: SingleQubitMatrix,
) {
    let stride = validated_qubit_mask(target);
    for base in (0..re.len()).step_by(stride << 1) {
        for offset in 0..stride {
            let i0 = base + offset;
            let i1 = i0 + stride;
            let a0_re = re[i0];
            let a0_im = im[i0];
            let a1_re = re[i1];
            let a1_im = im[i1];
            re[i0] = matrix.re[0] * a0_re - matrix.im[0] * a0_im + matrix.re[1] * a1_re
                - matrix.im[1] * a1_im;
            im[i0] = matrix.re[0] * a0_im
                + matrix.im[0] * a0_re
                + matrix.re[1] * a1_im
                + matrix.im[1] * a1_re;
            re[i1] = matrix.re[2] * a0_re - matrix.im[2] * a0_im + matrix.re[3] * a1_re
                - matrix.im[3] * a1_im;
            im[i1] = matrix.re[2] * a0_im
                + matrix.im[2] * a0_re
                + matrix.re[3] * a1_im
                + matrix.im[3] * a1_re;
        }
    }
}

fn apply_single_qubit_f64(
    re: &mut [f64],
    im: &mut [f64],
    target: usize,
    matrix: SingleQubitMatrixF64,
) {
    let stride = validated_qubit_mask(target);
    let re_len = re.len();
    for base in (0..re_len).step_by(stride << 1) {
        for offset in 0..stride {
            let i0 = base + offset;
            let i1 = i0 + stride;
            let a0_re = re[i0];
            let a0_im = im[i0];
            let a1_re = re[i1];
            let a1_im = im[i1];
            re[i0] = matrix.re[0] * a0_re - matrix.im[0] * a0_im + matrix.re[1] * a1_re
                - matrix.im[1] * a1_im;
            im[i0] = matrix.re[0] * a0_im
                + matrix.im[0] * a0_re
                + matrix.re[1] * a1_im
                + matrix.im[1] * a1_re;
            re[i1] = matrix.re[2] * a0_re - matrix.im[2] * a0_im + matrix.re[3] * a1_re
                - matrix.im[3] * a1_im;
            im[i1] = matrix.re[2] * a0_im
                + matrix.im[2] * a0_re
                + matrix.re[3] * a1_im
                + matrix.im[3] * a1_re;
        }
    }
}

fn apply_cnot_f32(re: &mut [f32], im: &mut [f32], control: usize, target: usize) {
    let target_mask = validated_qubit_mask(target);
    for index in 0..re.len() {
        if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 0 {
            let flipped = index | target_mask;
            re.swap(index, flipped);
            im.swap(index, flipped);
        }
    }
}

fn apply_cnot_f64(re: &mut [f64], im: &mut [f64], control: usize, target: usize) {
    let target_mask = validated_qubit_mask(target);
    let len = re.len();
    for index in 0..len {
        if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 0 {
            let flipped = index | target_mask;
            re.swap(index, flipped);
            im.swap(index, flipped);
        }
    }
}

fn apply_cz_f32(re: &mut [f32], im: &mut [f32], control: usize, target: usize) {
    for index in 0..re.len() {
        if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 1 {
            re[index] *= -1.0;
            im[index] *= -1.0;
        }
    }
}

fn apply_cz_f64(re: &mut [f64], im: &mut [f64], control: usize, target: usize) {
    let len = re.len();
    for index in 0..len {
        if ((index >> control) & 1) == 1 && ((index >> target) & 1) == 1 {
            re[index] *= -1.0;
            im[index] *= -1.0;
        }
    }
}

fn apply_swap_f32(re: &mut [f32], im: &mut [f32], target1: usize, target2: usize) {
    let swap_mask = validated_qubit_mask(target1) | validated_qubit_mask(target2);
    for index in 0..re.len() {
        let bit1 = (index >> target1) & 1;
        let bit2 = (index >> target2) & 1;
        if bit1 == 0 && bit2 == 1 {
            let swapped = index ^ swap_mask;
            re.swap(index, swapped);
            im.swap(index, swapped);
        }
    }
}

fn apply_swap_f64(re: &mut [f64], im: &mut [f64], target1: usize, target2: usize) {
    let swap_mask = validated_qubit_mask(target1) | validated_qubit_mask(target2);
    let len = re.len();
    for index in 0..len {
        let bit1 = (index >> target1) & 1;
        let bit2 = (index >> target2) & 1;
        if bit1 == 0 && bit2 == 1 {
            let swapped = index ^ swap_mask;
            re.swap(index, swapped);
            im.swap(index, swapped);
        }
    }
}

fn apply_toffoli_f32(
    re: &mut [f32],
    im: &mut [f32],
    control1: usize,
    control2: usize,
    target: usize,
) {
    let target_mask = validated_qubit_mask(target);
    for index in 0..re.len() {
        let controls_are_one = ((index >> control1) & 1) == 1 && ((index >> control2) & 1) == 1;
        if controls_are_one && ((index >> target) & 1) == 0 {
            let flipped = index | target_mask;
            re.swap(index, flipped);
            im.swap(index, flipped);
        }
    }
}

fn apply_toffoli_f64(
    re: &mut [f64],
    im: &mut [f64],
    control1: usize,
    control2: usize,
    target: usize,
) {
    let target_mask = validated_qubit_mask(target);
    let len = re.len();
    for index in 0..len {
        let controls_are_one = ((index >> control1) & 1) == 1 && ((index >> control2) & 1) == 1;
        if controls_are_one && ((index >> target) & 1) == 0 {
            let flipped = index | target_mask;
            re.swap(index, flipped);
            im.swap(index, flipped);
        }
    }
}

fn apply_two_qubit_matrix_f32(
    re: &mut [f32],
    im: &mut [f32],
    targets: [usize; 2],
    matrix: TwoQubitMatrix,
) {
    let masks = [
        validated_qubit_mask(targets[0]),
        validated_qubit_mask(targets[1]),
    ];
    let len = re.len();
    for base in 0..len {
        if (base & masks[0]) != 0 || (base & masks[1]) != 0 {
            continue;
        }
        let indices = [
            base,
            base | masks[0],
            base | masks[1],
            base | masks[0] | masks[1],
        ];
        let mut in_re = [0.0; 4];
        let mut in_im = [0.0; 4];
        for (slot, index) in indices.iter().enumerate() {
            in_re[slot] = re[*index];
            in_im[slot] = im[*index];
        }
        for (row, index) in indices.iter().enumerate() {
            let mut out_re = 0.0;
            let mut out_im = 0.0;
            for col in 0..4 {
                let matrix_index = row * 4 + col;
                out_re +=
                    matrix.re[matrix_index] * in_re[col] - matrix.im[matrix_index] * in_im[col];
                out_im +=
                    matrix.re[matrix_index] * in_im[col] + matrix.im[matrix_index] * in_re[col];
            }
            re[*index] = out_re;
            im[*index] = out_im;
        }
    }
}

fn apply_two_qubit_matrix_f64(
    re: &mut [f64],
    im: &mut [f64],
    targets: [usize; 2],
    matrix: TwoQubitMatrixF64,
) {
    let masks = [
        validated_qubit_mask(targets[0]),
        validated_qubit_mask(targets[1]),
    ];
    let len = re.len();
    for base in 0..len {
        if (base & masks[0]) != 0 || (base & masks[1]) != 0 {
            continue;
        }
        let indices = [
            base,
            base | masks[0],
            base | masks[1],
            base | masks[0] | masks[1],
        ];
        let mut in_re = [0.0; 4];
        let mut in_im = [0.0; 4];
        for (slot, index) in indices.iter().enumerate() {
            in_re[slot] = re[*index];
            in_im[slot] = im[*index];
        }
        for (row, index) in indices.iter().enumerate() {
            let mut out_re = 0.0;
            let mut out_im = 0.0;
            for col in 0..4 {
                let matrix_index = row * 4 + col;
                out_re +=
                    matrix.re[matrix_index] * in_re[col] - matrix.im[matrix_index] * in_im[col];
                out_im +=
                    matrix.re[matrix_index] * in_im[col] + matrix.im[matrix_index] * in_re[col];
            }
            re[*index] = out_re;
            im[*index] = out_im;
        }
    }
}

fn apply_global_phase_f32(re: &mut [f32], im: &mut [f32], phi: f64) {
    let (sine, cosine) = (phi as f32).sin_cos();
    for (real, imaginary) in re.iter_mut().zip(im.iter_mut()) {
        let old_real = *real;
        let old_imaginary = *imaginary;
        *real = cosine * old_real - sine * old_imaginary;
        *imaginary = cosine * old_imaginary + sine * old_real;
    }
}

fn apply_global_phase_f64(re: &mut [f64], im: &mut [f64], phi: f64) {
    let (sine, cosine) = phi.sin_cos();
    for (real, imaginary) in re.iter_mut().zip(im.iter_mut()) {
        let old_real = *real;
        let old_imaginary = *imaginary;
        *real = cosine * old_real - sine * old_imaginary;
        *imaginary = cosine * old_imaginary + sine * old_real;
    }
}

fn apply_pauli_f32(re: &mut [f32], im: &mut [f32], targets: &[usize], paulis: &[Pauli]) {
    for (&target, &pauli) in targets.iter().zip(paulis) {
        let matrix = match pauli {
            Pauli::X => SingleQubitMatrix {
                re: [0.0, 1.0, 1.0, 0.0],
                im: [0.0; 4],
            },
            Pauli::Y => SingleQubitMatrix {
                re: [0.0; 4],
                im: [0.0, -1.0, 1.0, 0.0],
            },
            Pauli::Z => SingleQubitMatrix {
                re: [1.0, 0.0, 0.0, -1.0],
                im: [0.0; 4],
            },
        };
        apply_single_qubit_f32(re, im, target, matrix);
    }
}

fn apply_pauli_f64(re: &mut [f64], im: &mut [f64], targets: &[usize], paulis: &[Pauli]) {
    for (&target, &pauli) in targets.iter().zip(paulis) {
        let matrix = match pauli {
            Pauli::X => SingleQubitMatrixF64 {
                re: [0.0, 1.0, 1.0, 0.0],
                im: [0.0; 4],
            },
            Pauli::Y => SingleQubitMatrixF64 {
                re: [0.0; 4],
                im: [0.0, -1.0, 1.0, 0.0],
            },
            Pauli::Z => SingleQubitMatrixF64 {
                re: [1.0, 0.0, 0.0, -1.0],
                im: [0.0; 4],
            },
        };
        apply_single_qubit_f64(re, im, target, matrix);
    }
}

fn pauli_phase_f32(source: usize, paulis: &[Pauli], targets: &[usize]) -> (f32, f32, usize) {
    let mut phase_re = 1.0;
    let mut phase_im = 0.0;
    let mut flip_mask = 0usize;
    for (&pauli, &target) in paulis.iter().zip(targets) {
        if matches!(pauli, Pauli::X | Pauli::Y) {
            flip_mask |= validated_qubit_mask(target);
        }
    }
    for (&pauli, &target) in paulis.iter().zip(targets) {
        let bit = (source >> target) & 1;
        match pauli {
            Pauli::X => {}
            Pauli::Y => {
                let factor_im = if bit == 0 { 1.0 } else { -1.0 };
                let next_re = -phase_im * factor_im;
                let next_im = phase_re * factor_im;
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
    (phase_re, phase_im, flip_mask)
}

fn pauli_flip_mask(paulis: &[Pauli], targets: &[usize]) -> usize {
    paulis
        .iter()
        .zip(targets)
        .filter(|(pauli, _)| matches!(pauli, Pauli::X | Pauli::Y))
        .fold(0usize, |mask, (_, &target)| {
            mask | validated_qubit_mask(target)
        })
}

fn pauli_phase_f64(source: usize, paulis: &[Pauli], targets: &[usize]) -> (f64, f64, usize) {
    let mut phase_re = 1.0;
    let mut phase_im = 0.0;
    let mut flip_mask = 0usize;
    for (&pauli, &target) in paulis.iter().zip(targets) {
        if matches!(pauli, Pauli::X | Pauli::Y) {
            flip_mask |= validated_qubit_mask(target);
        }
    }
    for (&pauli, &target) in paulis.iter().zip(targets) {
        let bit = (source >> target) & 1;
        match pauli {
            Pauli::X => {}
            Pauli::Y => {
                let factor_im = if bit == 0 { 1.0 } else { -1.0 };
                let next_re = -phase_im * factor_im;
                let next_im = phase_re * factor_im;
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
    (phase_re, phase_im, flip_mask)
}

fn apply_pauli_rotation_f32(
    re: &mut [f32],
    im: &mut [f32],
    targets: &[usize],
    paulis: &[Pauli],
    angle: f64,
) {
    let (sine, cosine) = (angle as f32 / 2.0).sin_cos();
    let flip_mask = pauli_flip_mask(paulis, targets);
    if flip_mask == 0 {
        for source in 0..re.len() {
            let (phase_re, phase_im, _) = pauli_phase_f32(source, paulis, targets);
            let old_re = re[source];
            let old_im = im[source];
            let transformed_re = phase_re * old_re - phase_im * old_im;
            let transformed_im = phase_re * old_im + phase_im * old_re;
            re[source] = cosine * old_re + sine * transformed_im;
            im[source] = cosine * old_im - sine * transformed_re;
        }
        return;
    }

    let lowest_flip = 1usize << flip_mask.trailing_zeros();
    for source in 0..re.len() {
        if source & lowest_flip != 0 {
            continue;
        }
        let target = source ^ flip_mask;
        let source_re = re[source];
        let source_im = im[source];
        let target_re = re[target];
        let target_im = im[target];
        let (phase_source_re, phase_source_im, _) = pauli_phase_f32(source, paulis, targets);
        let (phase_target_re, phase_target_im, _) = pauli_phase_f32(target, paulis, targets);
        let transformed_source_re = phase_target_re * target_re - phase_target_im * target_im;
        let transformed_source_im = phase_target_re * target_im + phase_target_im * target_re;
        let transformed_target_re = phase_source_re * source_re - phase_source_im * source_im;
        let transformed_target_im = phase_source_re * source_im + phase_source_im * source_re;
        re[source] = cosine * source_re + sine * transformed_source_im;
        im[source] = cosine * source_im - sine * transformed_source_re;
        re[target] = cosine * target_re + sine * transformed_target_im;
        im[target] = cosine * target_im - sine * transformed_target_re;
    }
}

fn apply_pauli_rotation_f64(
    re: &mut [f64],
    im: &mut [f64],
    targets: &[usize],
    paulis: &[Pauli],
    angle: f64,
) {
    let (sine, cosine) = (angle / 2.0).sin_cos();
    let flip_mask = pauli_flip_mask(paulis, targets);
    if flip_mask == 0 {
        for source in 0..re.len() {
            let (phase_re, phase_im, _) = pauli_phase_f64(source, paulis, targets);
            let old_re = re[source];
            let old_im = im[source];
            let transformed_re = phase_re * old_re - phase_im * old_im;
            let transformed_im = phase_re * old_im + phase_im * old_re;
            re[source] = cosine * old_re + sine * transformed_im;
            im[source] = cosine * old_im - sine * transformed_re;
        }
        return;
    }

    let lowest_flip = 1usize << flip_mask.trailing_zeros();
    for source in 0..re.len() {
        if source & lowest_flip != 0 {
            continue;
        }
        let target = source ^ flip_mask;
        let source_re = re[source];
        let source_im = im[source];
        let target_re = re[target];
        let target_im = im[target];
        let (phase_source_re, phase_source_im, _) = pauli_phase_f64(source, paulis, targets);
        let (phase_target_re, phase_target_im, _) = pauli_phase_f64(target, paulis, targets);
        let transformed_source_re = phase_target_re * target_re - phase_target_im * target_im;
        let transformed_source_im = phase_target_re * target_im + phase_target_im * target_re;
        let transformed_target_re = phase_source_re * source_re - phase_source_im * source_im;
        let transformed_target_im = phase_source_re * source_im + phase_source_im * source_re;
        re[source] = cosine * source_re + sine * transformed_source_im;
        im[source] = cosine * source_im - sine * transformed_source_re;
        re[target] = cosine * target_re + sine * transformed_target_im;
        im[target] = cosine * target_im - sine * transformed_target_re;
    }
}

fn apply_multi_controlled_f32(
    re: &mut [f32],
    im: &mut [f32],
    controls: &[usize],
    target: usize,
    matrix: SingleQubitMatrixF64,
) {
    let target_mask = validated_qubit_mask(target);
    for index in 0..re.len() {
        if ((index >> target) & 1) != 0
            || !controls.iter().all(|control| (index >> control) & 1 == 1)
        {
            continue;
        }
        let flipped = index | target_mask;
        let a0_re = re[index];
        let a0_im = im[index];
        let a1_re = re[flipped];
        let a1_im = im[flipped];
        let m = matrix;
        re[index] = m.re[0] as f32 * a0_re - m.im[0] as f32 * a0_im + m.re[1] as f32 * a1_re
            - m.im[1] as f32 * a1_im;
        im[index] = m.re[0] as f32 * a0_im
            + m.im[0] as f32 * a0_re
            + m.re[1] as f32 * a1_im
            + m.im[1] as f32 * a1_re;
        re[flipped] = m.re[2] as f32 * a0_re - m.im[2] as f32 * a0_im + m.re[3] as f32 * a1_re
            - m.im[3] as f32 * a1_im;
        im[flipped] = m.re[2] as f32 * a0_im
            + m.im[2] as f32 * a0_re
            + m.re[3] as f32 * a1_im
            + m.im[3] as f32 * a1_re;
    }
}

fn apply_multi_controlled_f64(
    re: &mut [f64],
    im: &mut [f64],
    controls: &[usize],
    target: usize,
    matrix: SingleQubitMatrixF64,
) {
    let target_mask = validated_qubit_mask(target);
    for index in 0..re.len() {
        if ((index >> target) & 1) != 0
            || !controls.iter().all(|control| (index >> control) & 1 == 1)
        {
            continue;
        }
        let flipped = index | target_mask;
        let a0_re = re[index];
        let a0_im = im[index];
        let a1_re = re[flipped];
        let a1_im = im[flipped];
        let m = matrix;
        re[index] = m.re[0] * a0_re - m.im[0] * a0_im + m.re[1] * a1_re - m.im[1] * a1_im;
        im[index] = m.re[0] * a0_im + m.im[0] * a0_re + m.re[1] * a1_im + m.im[1] * a1_re;
        re[flipped] = m.re[2] * a0_re - m.im[2] * a0_im + m.re[3] * a1_re - m.im[3] * a1_im;
        im[flipped] = m.re[2] * a0_im + m.im[2] * a0_re + m.re[3] * a1_im + m.im[3] * a1_re;
    }
}

fn apply_unitary_f32(
    re: &mut [f32],
    im: &mut [f32],
    unitary: &crate::gate::ValidatedUnitary,
) -> Result<(), CoreError> {
    let targets = unitary.targets();
    let dimension = state_len(targets.len())?;
    let mut input_re = try_reserve_vec::<f32>(dimension)?;
    let mut input_im = try_reserve_vec::<f32>(dimension)?;
    let matrix_f32 = unitary.f32_parts();
    let matrix_f64 = unitary.f64_parts();

    for base in 0..re.len() {
        if targets.iter().any(|&target| (base >> target) & 1 != 0) {
            continue;
        }
        input_re.clear();
        input_im.clear();
        for column in 0..dimension {
            let index = unitary_basis_index(base, column, targets);
            input_re.push(re[index]);
            input_im.push(im[index]);
        }
        for row in 0..dimension {
            let mut output_re = 0.0f32;
            let mut output_im = 0.0f32;
            for column in 0..dimension {
                let matrix_index = row * dimension + column;
                let (coefficient_re, coefficient_im) =
                    if let Some((matrix_re, matrix_im)) = matrix_f32 {
                        (matrix_re[matrix_index], matrix_im[matrix_index])
                    } else if let Some((matrix_re, matrix_im)) = matrix_f64 {
                        (
                            matrix_re[matrix_index] as f32,
                            matrix_im[matrix_index] as f32,
                        )
                    } else {
                        return Err(CoreError::BackendExecutionFailed(
                            "validated unitary has no matrix payload".to_owned(),
                        ));
                    };
                output_re += coefficient_re * input_re[column] - coefficient_im * input_im[column];
                output_im += coefficient_re * input_im[column] + coefficient_im * input_re[column];
            }
            let index = unitary_basis_index(base, row, targets);
            re[index] = output_re;
            im[index] = output_im;
        }
    }
    Ok(())
}

fn apply_unitary_f64(
    re: &mut [f64],
    im: &mut [f64],
    unitary: &crate::gate::ValidatedUnitary,
) -> Result<(), CoreError> {
    let targets = unitary.targets();
    let dimension = state_len(targets.len())?;
    let mut input_re = try_reserve_vec::<f64>(dimension)?;
    let mut input_im = try_reserve_vec::<f64>(dimension)?;
    let matrix_f32 = unitary.f32_parts();
    let matrix_f64 = unitary.f64_parts();

    for base in 0..re.len() {
        if targets.iter().any(|&target| (base >> target) & 1 != 0) {
            continue;
        }
        input_re.clear();
        input_im.clear();
        for column in 0..dimension {
            let index = unitary_basis_index(base, column, targets);
            input_re.push(re[index]);
            input_im.push(im[index]);
        }
        for row in 0..dimension {
            let mut output_re = 0.0f64;
            let mut output_im = 0.0f64;
            for column in 0..dimension {
                let matrix_index = row * dimension + column;
                let (coefficient_re, coefficient_im) =
                    if let Some((matrix_re, matrix_im)) = matrix_f64 {
                        (matrix_re[matrix_index], matrix_im[matrix_index])
                    } else if let Some((matrix_re, matrix_im)) = matrix_f32 {
                        (
                            f64::from(matrix_re[matrix_index]),
                            f64::from(matrix_im[matrix_index]),
                        )
                    } else {
                        return Err(CoreError::BackendExecutionFailed(
                            "validated unitary has no matrix payload".to_owned(),
                        ));
                    };
                output_re += coefficient_re * input_re[column] - coefficient_im * input_im[column];
                output_im += coefficient_re * input_im[column] + coefficient_im * input_re[column];
            }
            let index = unitary_basis_index(base, row, targets);
            re[index] = output_re;
            im[index] = output_im;
        }
    }
    Ok(())
}

fn unitary_basis_index(base: usize, local: usize, targets: &[usize]) -> usize {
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
