//! Independent scalar models for comparison with the shared kernels.
use crate::{
    gate::{Pauli, SingleQubitMatrixF64},
    statevector::qubit_mask,
};

fn validated_qubit_mask(qubit: usize) -> usize {
    match qubit_mask(qubit) {
        Ok(mask) => mask,
        Err(_) => unreachable!("circuit validation guarantees representable qubit masks"),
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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(9)]
fn swap_preserves_complex_amplitudes() {
    let [a, b, source]: [usize; 3] = kani::any();
    kani::assume(a < 3 && b < 3 && a != b && source < 8);

    // Reassemble the destination from the spectator bit and the two exchanged bits.
    let spectator = source & !(1 << a | 1 << b);
    let destination = spectator | (((source >> a) & 1) << b) | (((source >> b) & 1) << a);
    let [re32, im32]: [[f32; 8]; 2] = kani::any();
    let [re64, im64]: [[f64; 8]; 2] = kani::any();
    let (mut r32, mut i32) = (re32, im32);
    let (mut r64, mut i64) = (re64, im64);
    apply_swap_f32(&mut r32, &mut i32, a, b);
    apply_swap_f64(&mut r64, &mut i64, a, b);

    assert!(r32[destination].to_bits() == re32[source].to_bits());
    assert!(i32[destination].to_bits() == im32[source].to_bits());
    assert!(r64[destination].to_bits() == re64[source].to_bits());
    assert!(i64[destination].to_bits() == im64[source].to_bits());
    kani::cover!(a == 0 && b == 2 && source == 3 && destination == 6 && im32[3] == 1.0);
    kani::cover!(a == 2 && b == 0 && source == 6 && destination == 3 && im64[6] == -1.0);
}

#[cfg(kani)]
#[kani::proof]
fn finite_global_phase_has_finite_f32_coefficients() {
    use crate::gate::sin_cos_to_f32;
    let phi: f64 = kani::any();
    kani::assume(phi.is_finite());
    let (sine, cosine) = sin_cos_to_f32(phi);
    assert!(sine.abs() <= 1.0 && cosine.abs() <= 1.0);
    kani::cover!(phi == f64::MAX);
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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn pauli_xy_yy_phase_and_destination() {
    let source: usize = kani::any();
    let [x, y]: [usize; 2] = kani::any();
    let width = usize::BITS as usize;
    kani::assume(x < width && y < width && x != y);
    let yy: bool = kani::any();
    let y_first: bool = kani::any();
    let (paulis, targets) = if yy {
        ([Pauli::Y, Pauli::Y], [x, y])
    } else if y_first {
        ([Pauli::Y, Pauli::X], [y, x])
    } else {
        ([Pauli::X, Pauli::Y], [x, y])
    };

    let destination = source ^ (1usize << x) ^ (1usize << y);
    let bit_x = (source >> x) & 1;
    let bit_y = (source >> y) & 1;
    let (re32, im32, mask32) = pauli_phase_f32(source, &paulis, &targets);
    let (re64, im64, mask64) = pauli_phase_f64(source, &paulis, &targets);
    if yy {
        let sign = if bit_x == bit_y { -1 } else { 1 };
        assert!(re32 == sign as f32 && im32 == 0.0);
        assert!(re64 == sign as f64 && im64 == 0.0);
        kani::cover!(x == 0 && y == width - 1 && sign == -1);
        kani::cover!(x == width - 1 && y == 0 && sign == 1);
    } else {
        let sign = if bit_y == 0 { 1 } else { -1 };
        assert!(re32 == 0.0 && im32 == sign as f32);
        assert!(re64 == 0.0 && im64 == sign as f64);
        kani::cover!(y_first && y == width - 1 && x == 0 && sign == -1);
        kani::cover!(!y_first && x == width - 1 && y == 0 && sign == 1);
    }
    assert!(source ^ mask32 == destination && source ^ mask64 == destination);
    // Rotations use this separate mask rather than the ones returned above.
    assert!(source ^ pauli_flip_mask(&paulis, &targets) == destination);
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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(9)]
fn double_controlled_x_basis() {
    let [first, second, target]: [usize; 3] = kani::any();
    let source: usize = kani::any();
    kani::assume(first < 3 && second < 3 && target < 3 && source < 8);
    kani::assume(first != second && first != target && second != target);

    // In three qubits, setting the target leaves only the controls to check.
    let mask = 1usize << target;
    let destination = if source | mask == 0b111 {
        source ^ mask
    } else {
        source
    };
    let x = SingleQubitMatrixF64 {
        re: [0.0, 1.0, 1.0, 0.0],
        im: [0.0; 4],
    };
    let controls = [first, second];
    let (mut re32, mut im32) = ([0.0; 8], [0.0; 8]);
    let (mut re64, mut im64) = ([0.0; 8], [0.0; 8]);
    re32[source] = 1.0;
    re64[source] = 1.0;
    apply_multi_controlled_f32(&mut re32, &mut im32, &controls, target, x);
    apply_multi_controlled_f64(&mut re64, &mut im64, &controls, target, x);

    for i in 0..8 {
        let expected = if i == destination { 1.0 } else { 0.0 };
        assert!(re32[i] == expected as f32 && im32[i] == 0.0);
        assert!(re64[i] == expected && im64[i] == 0.0);
    }
    kani::cover!(source == 0);
    kani::cover!(source == 1 << first);
    kani::cover!(source == 1 << second);
    kani::cover!(source == 0b111 ^ mask);
    kani::cover!(source == 0b111);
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

#[cfg(kani)]
#[kani::proof]
#[kani::unwind(3)]
fn unitary_basis_index_preserves_target_order() {
    let [first, second]: [usize; 2] = kani::any();
    let width = usize::BITS as usize;
    kani::assume(first < width && second < width && first != second);
    let base: usize = kani::any();
    let local: usize = kani::any();
    let low = 1usize << first;
    let high = 1usize << second;
    kani::assume(base & (low | high) == 0 && local < 4);

    let expected = base + (local % 2) * low + (local / 2) * high;
    assert!(unitary_basis_index(base, local, &[first, second]) == expected);
    kani::cover!(first == width - 1 && second == 0 && local == 1 && base != 0);
}

#[test]
fn cpu_cube_matches_scalar_complex_permutations() -> Result<(), crate::error::CoreError> {
    use super::{apply_gate_f32, apply_gate_f64, complex_mul_f32, complex_mul_f64, z_parity_sign};
    use crate::gate::Gate;

    let r: [f64; 16] = std::array::from_fn(|i| z_parity_sign(i, &[0, 3]) * (i as f64 + 1.0) / 64.0);
    let i: [f64; 16] = std::array::from_fn(|i| ((3 * i) % 11) as f64 / 64.0);
    let (mut r32, mut i32) = (r.map(|x| x as f32), i.map(|x| x as f32));
    let (mut r64, mut i64) = (r, i);
    let (mut sr32, mut si32) = (r32, i32);
    let (mut sr64, mut si64) = (r64, i64);
    let swap = Gate::Swap {
        target1: 3,
        target2: 0,
    };
    apply_swap_f32(&mut sr32, &mut si32, 3, 0);
    apply_swap_f64(&mut sr64, &mut si64, 3, 0);
    apply_gate_f32(&mut r32, &mut i32, &swap)?;
    apply_gate_f64(&mut r64, &mut i64, &swap)?;
    assert_eq!((r32, i32), (sr32, si32));
    assert_eq!((r64, i64), (sr64, si64));

    let y = SingleQubitMatrixF64 {
        re: [0.0; 4],
        im: [0.0, -1.0, 1.0, 0.0],
    };
    let controlled = Gate::multi_controlled(vec![3, 1], 2, y)?;
    apply_multi_controlled_f32(&mut sr32, &mut si32, &[3, 1], 2, y);
    apply_multi_controlled_f64(&mut sr64, &mut si64, &[3, 1], 2, y);
    apply_gate_f32(&mut r32, &mut i32, &controlled)?;
    apply_gate_f64(&mut r64, &mut i64, &controlled)?;
    assert_eq!((r32, i32), (sr32, si32));
    assert_eq!((r64, i64), (sr64, si64));

    let axes = [Pauli::Y, Pauli::Z, Pauli::X];
    let targets = [3, 0, 2];
    let gate = Gate::pauli(targets.to_vec(), axes.to_vec())?;
    apply_gate_f32(&mut r32, &mut i32, &gate)?;
    apply_gate_f64(&mut r64, &mut i64, &gate)?;
    for source in 0..16 {
        let target = source ^ pauli_flip_mask(&axes, &targets);
        let (pr, pi, _) = pauli_phase_f32(source, &axes, &targets);
        assert_eq!(
            (r32[target], i32[target]),
            complex_mul_f32((pr, pi), (sr32[source], si32[source]))
        );
        let (pr, pi, _) = pauli_phase_f64(source, &axes, &targets);
        assert_eq!(
            (r64[target], i64[target]),
            complex_mul_f64((pr, pi), (sr64[source], si64[source]))
        );
    }

    let mut matrix = vec![0.0; 64];
    for column in 0..8 {
        matrix[((column + 1) % 8) * 8 + column] = 1.0;
    }
    let gate = Gate::unitary_matrix_f64(targets.to_vec(), vec![0.0; 64], matrix)?;
    let (before_re, before_im) = (r64, i64);
    apply_gate_f32(&mut r32, &mut i32, &gate)?;
    apply_gate_f64(&mut r64, &mut i64, &gate)?;
    for base in [0, 2] {
        for column in 0..8 {
            let input = unitary_basis_index(base, column, &targets);
            let output = unitary_basis_index(base, (column + 1) % 8, &targets);
            let expected = (-before_im[input], before_re[input]);
            assert_eq!((r64[output], i64[output]), expected);
            assert_eq!(
                (r32[output], i32[output]),
                (expected.0 as f32, expected.1 as f32)
            );
        }
    }
    Ok(())
}
