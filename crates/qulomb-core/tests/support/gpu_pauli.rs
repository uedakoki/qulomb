//! Common real-device checks for Pauli rotation runs and prepared reductions.

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::Pauli,
    simulator::{cpu, InitialState, PreparedState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

type Term = Vec<(Pauli, usize)>;
type Run = fn(&Circuit, RunOptions<'_>, bool, usize) -> Result<StateVector, CoreError>;
const ZERO: RunOptions<'static> = RunOptions {
    precision: Precision::F32,
    initial_state: InitialState::Zero,
};

pub(super) fn f32_parts(state: &StateVector) -> (&[f32], &[f32]) {
    match state.parts() {
        StateVectorParts::F32 { re, im } => (re, im),
        StateVectorParts::F64 { .. } => panic!("test requires f32 statevector"),
    }
}

pub(super) fn check_prepared_batches(
    prepare: fn(&Circuit, RunOptions<'_>, bool) -> Result<PreparedState, CoreError>,
    reference: impl Fn(&Circuit, &[Term]) -> Result<Vec<f64>, CoreError>,
    tolerance: f64,
) -> Result<(), CoreError> {
    use Pauli::{X, Y, Z};

    for (n, passes) in [
        (10, 0),
        (11, 2),
        (12, 3),
        (13, 3),
        (14, 3),
        (15, 4),
        (18, 5),
    ] {
        let high = n - 1;
        let mut builder = CircuitBuilder::new(n)?;
        let mut angle = 0.51;
        for target in 0..n {
            builder.u3(target, angle, -0.73, 0.21)?;
            angle += 0.037;
        }
        builder.cz(0, 3)?;
        builder.cz(1, high)?;
        let circuit = builder.build()?;
        let mut prepared = prepare(&circuit, ZERO, true)?;
        let mut terms = vec![
            vec![(X, 0), (X, 1), (X, high)],
            vec![(Z, high)],
            vec![(Y, 0), (X, 1), (X, high)],
            vec![(Y, 1)],
            vec![(Y, 0), (Y, 1), (X, high)],
            vec![(Y, 0), (Y, 1), (Y, high)],
            vec![(X, 0), (X, 1), (Y, high), (Z, 3)],
            vec![(X, 0), (X, 1), (X, high)],
            vec![(X, 0), (Y, 1), (X, high)],
        ];
        let mut expected = reference(&circuit, &terms)?;
        assert_eq!(expected.len(), terms.len());
        let identity = prepared.multi_term_z_expectations(&[vec![]])?;
        terms.insert(5, vec![]);
        expected.insert(5, identity.values[0]);

        let scalar = std::mem::size_of::<f32>();
        let mut cumulative_bytes = scalar;
        // Seven terms share one flip mask (4 + 2 + 1), two share zero, one stands alone.
        for (count, batches, width) in [(1, 1, 1), (3, 2, 2), (terms.len(), 5, 4)] {
            let result = prepared.general_pauli_expectations(&terms[..count])?;
            assert_eq!(result.values.len(), count);
            for (slot, (&actual, &want)) in result.values.iter().zip(&expected[..count]).enumerate()
            {
                assert!(
                    (actual - want).abs() <= tolerance,
                    "n={n}, count={count}, slot={slot}: {actual} != {want}"
                );
            }
            if count == terms.len() {
                let duplicate = terms
                    .iter()
                    .rposition(|term| term == &terms[0])
                    .unwrap_or(0);
                assert_ne!(duplicate, 0);
                assert_eq!(result.values[0], result.values[duplicate]);
            }
            let state_bytes = (1usize << n) * scalar;
            let (dispatches, scratch) = if n == 10 {
                (n * count, state_bytes)
            } else {
                (passes * batches, width * (state_bytes / 8))
            };
            assert_eq!(result.reduction_dispatch_count, dispatches);
            assert_eq!(result.temporary_buffer_bytes, scratch);
            assert_eq!(result.host_device_transfer_bytes, count * scalar);
            cumulative_bytes += count * scalar;
            let accounting = prepared.accounting()?;
            assert_eq!(accounting.estimated_readback_bytes, cumulative_bytes);
            assert_eq!(accounting.actual_readback_bytes, cumulative_bytes);
        }
    }
    Ok(())
}

pub(super) fn check_complex_rotations(run: Run) -> Result<(), CoreError> {
    use Pauli::{X, Y, Z};

    let mut builder = CircuitBuilder::new(5)?;
    builder.pauli_rotation(vec![4, 2, 1], vec![Y, X, X], 0.125)?;
    builder.pauli_rotation(vec![2, 0, 1, 4], vec![Y, Z, Y, Y], -0.125)?;
    builder.pauli_rotation(vec![1, 2, 4], vec![Y, X, X], -0.125)?;
    builder.pauli_rotation(vec![4, 2, 1], vec![X, X, X], 0.125)?;
    builder.pauli_rotation(vec![1, 2, 4, 3], vec![X, Y, Y, Z], -0.125)?;
    builder.pauli_rotation(vec![1, 2, 4], vec![Y, X, Y], 0.125)?;
    builder.pauli_rotation(vec![1, 2, 4], vec![Y, Y, X], -0.125)?;
    builder.pauli_rotation(vec![1, 2, 4, 0], vec![X, X, X, Z], -0.125)?;
    builder.pauli_rotation(vec![1, 2, 4, 0], vec![X, Y, Y, Z], 0.125)?;
    builder.pauli_rotation(vec![1, 2, 4, 3], vec![Y, X, Y, Z], -0.125)?;
    builder.pauli_rotation(vec![1, 2, 4, 3], vec![Y, Y, X, Z], 0.125)?;
    builder.pauli_rotation(vec![4, 2, 1], vec![X, X, X], 0.125)?;
    builder.pauli_rotation(vec![4, 2, 1], vec![X, X, X], 0.0625)?;
    builder.pauli_rotation(vec![4, 2], vec![X, X], 0.0625)?;
    builder.h(2)?;
    builder.pauli_rotation(vec![4, 2], vec![X, X], 0.0625)?;
    builder.pauli_rotation(vec![4, 2], vec![X, X], f64::MAX)?;
    builder.pauli_rotation(vec![4, 2], vec![X, X], f64::MAX)?;
    let circuit = builder.build()?;
    let re = [0.125f32; 32];
    let im: [f32; 32] = std::array::from_fn(|i| if i % 3 == 0 { -0.125 } else { 0.125 });
    let expected = cpu::run_unfused_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &re.map(f64::from),
                im: &im.map(f64::from),
            },
        },
    )?;
    let StateVectorParts::F64 {
        re: want_re,
        im: want_im,
    } = expected.parts()
    else {
        panic!("expected f64 reference");
    };
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector { re: &re, im: &im },
    };
    for (fused, dispatches) in [(true, 6), (false, circuit.gates().len())] {
        let state = run(&circuit, options, fused, dispatches)?;
        let (got_re, got_im) = f32_parts(&state);
        for i in 0..32 {
            assert!((f64::from(got_re[i]) - want_re[i]).abs() < 1e-6, "re[{i}]");
            assert!((f64::from(got_im[i]) - want_im[i]).abs() < 1e-6, "im[{i}]");
        }
    }
    Ok(())
}

pub(super) fn check_noncommuting_rotations(run: Run) -> Result<(), CoreError> {
    use std::f64::consts::{FRAC_PI_2, PI};
    use Pauli::{X, Y, Z};

    // The two sectors of qubit 1 see opposite X rotations and the same Y rotation.
    for reverse in [false, true] {
        let mut builder = CircuitBuilder::new(2)?;
        builder.h(1)?;
        if reverse {
            builder.pauli_rotation(vec![0], vec![Y], PI)?;
        }
        builder.pauli_rotation(vec![0, 1], vec![X, Z], FRAC_PI_2)?;
        if !reverse {
            builder.pauli_rotation(vec![0], vec![Y], PI)?;
        }
        let result = run(&builder.build()?, ZERO, true, 2)?;
        let (re, im) = f32_parts(&result);
        let sign = if reverse { -0.5 } else { 0.5 };
        for (i, (r, v)) in [(0.0, sign), (0.5, 0.0), (0.0, -sign), (0.5, 0.0)]
            .into_iter()
            .enumerate()
        {
            assert!((re[i] - r).abs() < 1e-6 && (im[i] - v).abs() < 1e-6);
        }
    }
    Ok(())
}

pub(super) fn check_small_rotations(run: Run) -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new(2)?;
    for _ in 0..2049 {
        builder.pauli_rotation(vec![1, 0], vec![Pauli::X, Pauli::Z], 0.0005)?;
    }
    let result = run(&builder.build()?, ZERO, true, 65)?;
    let (re, im) = f32_parts(&result);
    let (s, c) = (2049.0_f64 * 0.0005 / 2.0).sin_cos();
    assert!((f64::from(re[0]) - c).abs() < 2e-6);
    assert!((f64::from(im[2]) + s).abs() < 2e-6);
    Ok(())
}
