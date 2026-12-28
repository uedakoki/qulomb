// CubeCL generates public launch helpers for kernel items; those generated items cannot be
// documented at the source level. Keep the exception local to the kernel modules.
#![allow(missing_docs)]

use cubecl::prelude::*;

use crate::{error::CoreError, gate::Gate, statevector::logical_qubit_mask};

/// Encode the gate's two selectors, control mask and four diagonal coefficients.
pub(crate) fn encode_diagonal_gate<F: Float>(
    gate: &Gate,
    descriptors: &mut Vec<u32>,
    phase_re: &mut Vec<F>,
    phase_im: &mut Vec<F>,
) -> Result<(), CoreError> {
    let mask = |targets: &[usize]| {
        targets.iter().try_fold(0u64, |bits, &target| {
            logical_qubit_mask(target).map(|bit| bits | bit)
        })
    };
    let one = (1.0, 0.0);
    let (kind, selector0, selector1, condition, phases) = if let Some((target, matrix)) =
        gate.single_qubit_matrix_f64()
    {
        (
            0,
            logical_qubit_mask(target)?,
            0,
            0,
            [
                (matrix.re[0], matrix.im[0]),
                (matrix.re[3], matrix.im[3]),
                one,
                one,
            ],
        )
    } else if let Some((targets, matrix)) = gate.two_qubit_matrix_f64() {
        (
            0,
            logical_qubit_mask(targets[0])?,
            logical_qubit_mask(targets[1])?,
            0,
            [0, 5, 10, 15].map(|i| (matrix.re[i], matrix.im[i])),
        )
    } else {
        match gate {
            Gate::GlobalPhase { phi } => {
                let (im, re) = phi.sin_cos();
                (0, 0, 0, 0, [(re, im); 4])
            }
            Gate::Cz { control, target } => (
                0,
                logical_qubit_mask(*control)?,
                logical_qubit_mask(*target)?,
                0,
                [one, one, one, (-1.0, 0.0)],
            ),
            Gate::Pauli { targets, .. } => (1, mask(targets)?, 0, 0, [one, (-1.0, 0.0), one, one]),
            Gate::PauliRotation { targets, angle, .. } => {
                let (sine, cosine) = (angle * 0.5).sin_cos();
                (
                    1,
                    mask(targets)?,
                    0,
                    0,
                    [(cosine, -sine), (cosine, sine), one, one],
                )
            }
            Gate::MultiControlled {
                controls,
                target,
                matrix,
            } => (
                0,
                logical_qubit_mask(*target)?,
                0,
                mask(controls)?,
                [
                    (matrix.re[0], matrix.im[0]),
                    (matrix.re[3], matrix.im[3]),
                    one,
                    one,
                ],
            ),
            _ => {
                return Err(CoreError::BackendExecutionFailed(
                    "diagonal lowering received an ineligible gate".to_owned(),
                ))
            }
        }
    };
    descriptors.extend_from_slice(&[
        kind,
        selector0 as u32,
        (selector0 >> 32) as u32,
        selector1 as u32,
        (selector1 >> 32) as u32,
        condition as u32,
        (condition >> 32) as u32,
    ]);
    let convert =
        |value: f64| F::from(value).ok_or(CoreError::InvalidGateParameter("diagonal coefficient"));
    for (re, im) in phases {
        phase_re.push(convert(re)?);
        phase_im.push(convert(im)?);
    }
    Ok(())
}

#[cube]
fn masked_parity(index_low: u32, index_high: u32, mask_low: u32, mask_high: u32) -> usize {
    let mut bits = (index_low & mask_low) ^ (index_high & mask_high);
    bits = bits ^ (bits >> 16);
    bits = bits ^ (bits >> 8);
    bits = bits ^ (bits >> 4);
    bits = bits ^ (bits >> 2);
    bits = bits ^ (bits >> 1);
    (bits & 1) as usize
}

#[cube(launch_unchecked, address_type = "dynamic")]
/// Apply one contiguous diagonal run in place from compact phase descriptors.
pub fn apply_diagonal_run_kernel<F: Float>(
    re: &mut [F],
    im: &mut [F],
    descriptors: &[u32],
    phase_re: &[F],
    phase_im: &[F],
    len: usize,
    run_start: usize,
    run_gate_count: usize,
) {
    if ABSOLUTE_POS >= len {
        terminate!();
    }

    let index = ABSOLUTE_POS;
    let index_u64 = index as u64;
    let index_low = index_u64 as u32;
    let index_high = (index_u64 >> 32) as u32;
    let mut accumulated_re = F::new(1.0f32);
    let mut accumulated_im = F::new(0.0f32);
    let mut local_gate = 0usize;
    while local_gate < run_gate_count {
        let gate = run_start + local_gate;
        let descriptor = gate * 7;
        let kind = descriptors[descriptor];
        let selector0_low = descriptors[descriptor + 1];
        let selector0_high = descriptors[descriptor + 2];
        let selector1_low = descriptors[descriptor + 3];
        let selector1_high = descriptors[descriptor + 4];
        let condition_low = descriptors[descriptor + 5];
        let condition_high = descriptors[descriptor + 6];

        if (index_low & condition_low) == condition_low
            && (index_high & condition_high) == condition_high
        {
            let mut phase_index = 0usize;
            if kind == 1 {
                phase_index = masked_parity(index_low, index_high, selector0_low, selector0_high);
            } else {
                if (index_low & selector0_low) != 0 || (index_high & selector0_high) != 0 {
                    phase_index += 1;
                }
                if (index_low & selector1_low) != 0 || (index_high & selector1_high) != 0 {
                    phase_index += 2;
                }
            }
            let phase = gate * 4 + phase_index;
            let next_re = phase_re[phase];
            let next_im = phase_im[phase];
            let product_re = accumulated_re * next_re - accumulated_im * next_im;
            let product_im = accumulated_re * next_im + accumulated_im * next_re;
            accumulated_re = product_re;
            accumulated_im = product_im;
        }
        local_gate += 1;
    }

    let old_re = re[index];
    let old_im = im[index];
    re[index] = accumulated_re * old_re - accumulated_im * old_im;
    im[index] = accumulated_re * old_im + accumulated_im * old_re;
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::masked_parity;
    use cubecl::prelude::*;

    #[cube(launch_unchecked, address_type = "dynamic")]
    fn parity_probe(
        output: &mut [u32],
        index_low: u32,
        index_high: u32,
        mask_low: u32,
        mask_high: u32,
    ) {
        output[0] = masked_parity(index_low, index_high, mask_low, mask_high) as u32;
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal runtime"]
    fn masked_parity_across_word_boundary() {
        let client = cubecl::Device::Metal(Default::default()).client();
        let mask = (1u64 << 31) | (1u64 << 32);
        let indices = [0, 1 << 31, 1 << 32, mask];
        let actual = indices.map(|index| {
            let output = client.create_from_slice(u32::as_bytes(&[u32::MAX]));
            // SAFETY: A single work item writes only element zero of a one-word buffer.
            unsafe {
                parity_probe::launch_unchecked(
                    &client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(1),
                    AddressType::U32,
                    BufferArg::from_raw_parts(output.clone(), 1),
                    index as u32,
                    (index >> 32) as u32,
                    mask as u32,
                    (mask >> 32) as u32,
                );
            }
            u32::from_bytes(&client.read_one_unchecked(output))[0]
        });
        assert_eq!(actual, indices.map(|index| (index & mask).count_ones() % 2));
    }
}
