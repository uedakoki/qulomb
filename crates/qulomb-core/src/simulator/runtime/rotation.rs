//! Ordered Pauli rotation runs for fused `CubeCL` statevector execution.

use crate::{
    gate::{Gate, Pauli},
    kernels::rotation_run::apply_rotation_run_kernel,
    simulator::{fusion::LoweredOperation, runtime::gate_grid},
};
use cubecl::prelude::*;

const MAX_ROTATIONS: usize = 32;

#[derive(Clone, Copy)]
struct Rotation {
    flip: u32,
    phase: u32,
    odd_y: bool,
    angle: f64,
}

// SU(2) matrix [[r + iz, -y - ix], [y - ix, r - iz]].
#[derive(Clone, Copy)]
struct PairMatrix {
    r: f64,
    x: f64,
    y: f64,
    z: f64,
}

impl PairMatrix {
    fn compose(self, odd_y: bool, s: f64, c: f64) -> Self {
        let Self { r, x, y, z } = self;
        if odd_y {
            Self {
                r: c * r - s * y,
                x: c * x - s * z,
                y: c * y + s * r,
                z: c * z + s * x,
            }
        } else {
            Self {
                r: c * r - s * x,
                x: c * x + s * r,
                y: c * y + s * z,
                z: c * z - s * y,
            }
        }
    }

    fn coefficients(self) -> ([f32; 4], bool) {
        let Self { r, x, y, z } = self;
        let small = r > 0.5;
        // Recover r - 1 from the unit norm without subtracting nearly equal numbers.
        let d = if small {
            -(x * x + y * y + z * z) / (1.0 + r)
        } else {
            r
        };
        ([d as f32, x as f32, y as f32, z as f32], small)
    }
}

pub(in crate::simulator) struct RotationRun {
    flip: u32,
    reference: u32,
    basis: [u32; 3],
    matrices: [PairMatrix; 8],
    pub(in crate::simulator) count: usize,
}

fn rotation_term(operation: &LoweredOperation) -> Option<Rotation> {
    let LoweredOperation::GenericBarrier(barrier) = operation else {
        return None;
    };
    let Gate::PauliRotation {
        targets,
        paulis,
        angle,
    } = barrier.gate()
    else {
        return None;
    };
    let mut flip = 0u32;
    let mut phase = 0u32;
    for (&target, &pauli) in targets.iter().zip(paulis) {
        let bit = 1u32 << target;
        if pauli != Pauli::Z {
            flip |= bit;
        }
        if pauli != Pauli::X {
            phase |= bit;
        }
    }
    if flip == 0 {
        return None;
    }
    let y_count = (flip & phase).count_ones();
    let anchor = flip & flip.wrapping_neg();
    Some(Rotation {
        flip,
        phase: phase & !anchor,
        odd_y: y_count & 1 != 0,
        angle: if y_count & 2 != 0 { -*angle } else { *angle },
    })
}

pub(in crate::simulator) fn rotation_run(
    operations: &[LoweredOperation],
    len: usize,
) -> Option<RotationRun> {
    if len > u32::MAX as usize {
        return None;
    }
    let (first, rest) = operations.split_first()?;
    let first = rotation_term(first)?;
    let mut run = RotationRun {
        flip: first.flip,
        reference: first.phase,
        basis: [0; 3],
        matrices: [PairMatrix {
            r: 1.0,
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }; 8],
        count: 0,
    };
    let mut span = [0u32; 8];
    let mut size = 1usize;
    let terms = std::iter::once(first).chain(rest.iter().map_while(rotation_term));
    for term in terms.take(MAX_ROTATIONS) {
        if term.flip != run.flip {
            break;
        }
        // Each new independent relative sign doubles the number of pair matrices.
        let relative = term.phase ^ run.reference;
        let selector = if let Some(index) = span[..size].iter().position(|&mask| mask == relative) {
            index
        } else {
            if size == span.len() {
                break;
            }
            run.basis[size.trailing_zeros() as usize] = relative;
            for k in 0..size {
                span[size + k] = span[k] ^ relative;
                run.matrices[size + k] = run.matrices[k];
            }
            size *= 2;
            size / 2
        };
        let (s, c) = (term.angle * 0.5).sin_cos();
        for (slot, matrix) in run.matrices[..size].iter_mut().enumerate() {
            let negative = (slot & selector).count_ones() & 1 != 0;
            *matrix = matrix.compose(term.odd_y, if negative { -s } else { s }, c);
        }
        run.count += 1;
    }
    Some(run)
}

pub(in crate::simulator) fn launch_rotation_run(
    client: &Client,
    re_handle: &cubecl::server::Handle,
    im_handle: &cubecl::server::Handle,
    len: usize,
    run: &RotationRun,
) -> Result<(), String> {
    // Rotation runs are only formed for states whose length fits in u32.
    let address_type = AddressType::U32;
    let (cube_count, cube_dim, address_type) = gate_grid(client, len, address_type)?;
    let mut small = 0u32;
    let mut coefficients = [[0.0; 4]; 8];
    for (slot, matrix) in run.matrices.iter().enumerate() {
        let (row, update) = matrix.coefficients();
        coefficients[slot] = row;
        small |= u32::from(update) << slot;
    }
    let flip = run.flip;
    // SAFETY: The validated U32 state covers both planes and every XOR
    // partner. Only the member with the lowest flipped bit clear writes a pair.
    unsafe {
        apply_rotation_run_kernel::launch_unchecked(
            client,
            cube_count,
            cube_dim,
            address_type,
            BufferArg::from_raw_parts(re_handle.clone(), len),
            BufferArg::from_raw_parts(im_handle.clone(), len),
            len,
            flip,
            flip & flip.wrapping_neg(),
            run.reference,
            run.basis[0],
            run.basis[1],
            run.basis[2],
            small,
            coefficients[0][0],
            coefficients[0][1],
            coefficients[0][2],
            coefficients[0][3],
            coefficients[1][0],
            coefficients[1][1],
            coefficients[1][2],
            coefficients[1][3],
            coefficients[2][0],
            coefficients[2][1],
            coefficients[2][2],
            coefficients[2][3],
            coefficients[3][0],
            coefficients[3][1],
            coefficients[3][2],
            coefficients[3][3],
            coefficients[4][0],
            coefficients[4][1],
            coefficients[4][2],
            coefficients[4][3],
            coefficients[5][0],
            coefficients[5][1],
            coefficients[5][2],
            coefficients[5][3],
            coefficients[6][0],
            coefficients[6][1],
            coefficients[6][2],
            coefficients[6][3],
            coefficients[7][0],
            coefficients[7][1],
            coefficients[7][2],
            coefficients[7][3],
        );
    }
    Ok(())
}
