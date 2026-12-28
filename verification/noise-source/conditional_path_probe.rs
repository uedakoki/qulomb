// Appended as a private test module only to an archived CPU source tree.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::{
    circuit::CircuitBuilder,
    gate::Pauli,
    simulator::density::{
        self, DensityChannelApplication, DensityOutputRequest, DensityRequest, KrausOperator,
    },
    statevector::StateVectorParts,
};

const WIDTH: usize = 3;
const LEN: usize = 1 << WIDTH;
const F32_RE: [f32; LEN] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5];
const F32_IM: [f32; LEN] = [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0];
const RE: [f64; LEN] = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5];
const IM: [f64; LEN] = [0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0];

fn amplitudes(state: &StateVector) -> [(f64, f64); LEN] {
    match state.parts() {
        StateVectorParts::F32 { re, im } => std::array::from_fn(|i| (re[i].into(), im[i].into())),
        StateVectorParts::F64 { re, im } => std::array::from_fn(|i| (re[i], im[i])),
    }
}

fn close(got: f64, want: f64, tolerance: f64, label: &str) {
    assert!((got - want).abs() <= tolerance, "{label}: {got} not {want}");
}

fn mass(vector: &[(f64, f64); LEN]) -> f64 {
    vector.iter().map(|(re, im)| re * re + im * im).sum()
}

fn seed_for_midpoint(draw: f64) -> u64 {
    // Inverse of the documented odd LCG multiplier modulo 2^64. We choose
    // an interior grid point from the independent ideal interval, not a
    // successful sample found by searching the runtime's answers.
    let top = (draw * (1u64 << 53) as f64).floor() as u64;
    (top << 11)
        .wrapping_sub(1)
        .wrapping_mul(0xc097_ef87_329e_28a5)
}

fn interval_midpoint(weights: &[f64], i: usize) -> f64 {
    let left: f64 = weights[..i].iter().sum();
    left + weights[i] / 2.0
}

fn forced(
    incoming: &StateVector,
    scratch: &mut StateVector,
    channel: &KrausChannel,
    precision: Precision,
    weights: [f64; 3],
    i: usize,
    tolerance: f64,
) -> (StateVector, f64) {
    assert!(weights[i] > 0.0);
    let draw = interval_midpoint(&weights, i);
    let mut rng = seed_for_midpoint(draw);
    let mut state = incoming.clone();
    let mut actual_weights = [f64::NAN; 3];
    apply_channel(
        &mut state,
        scratch,
        &mut actual_weights,
        channel,
        precision,
        &mut rng,
    )
    .unwrap();
    for (actual, expected) in actual_weights.into_iter().zip(weights) {
        if expected == 0.0 {
            assert_eq!(
                actual, 0.0,
                "disabled or unreachable branch must have zero mass"
            );
        } else {
            close(
                actual,
                expected,
                tolerance,
                "actual conditional branch weight",
            );
        }
    }
    close(
        mass(&amplitudes(&state)),
        1.0,
        tolerance,
        "normalized branch norm",
    );
    let mut total = CompensatedSum::default();
    for weight in actual_weights {
        total.add(weight);
    }
    let actual_probability = actual_weights[i] / total.finish();
    (state, actual_probability)
}

fn leaf_reference(i: usize, j: usize) -> [(f64, f64); LEN] {
    // Ratios of unnormalized amplitudes derived by the two local damping
    // maps and the intervening CNOT. Common positive factors cancel.
    let mut vector = [(0.0, 0.0); LEN];
    match (i, j) {
        (0, 0) => {
            vector[0] = (4.0, 0.0);
            vector[2] = (0.0, 4.0);
            vector[4] = (0.0, 1.0);
            vector[6] = (1.0, 0.0);
        }
        (0, 2) => {
            vector[0] = (0.0, 1.0);
            vector[2] = (1.0, 0.0);
        }
        (2, 0) => {
            vector[1] = (0.0, 1.0);
            vector[3] = (1.0, 0.0);
        }
        _ => panic!("unreachable zero prefix"),
    }
    vector
}

#[test]
fn conditional_paths_replay_real_cpu_ops() {
    let op = |re: Vec<f64>| KrausOperator::new(re, vec![0.0; 4]).unwrap();
    let channel = KrausChannel::new(
        vec![2],
        vec![
            op(vec![1.0, 0.0, 0.0, 0.5]),
            op(vec![0.0; 4]),
            op(vec![0.0, 0.75_f64.sqrt(), 0.0, 0.0]),
        ],
    )
    .unwrap();
    let mut builder = CircuitBuilder::new(WIDTH).unwrap();
    builder.cnot(2, 0).unwrap();
    let circuit = builder.build().unwrap();
    let gate = &circuit.gates()[0];
    let steps = [
        StochasticApplication::new(0, &channel),
        StochasticApplication::new(1, &channel),
    ];
    let density_steps = [
        DensityChannelApplication::new(0, &channel),
        DensityChannelApplication::new(1, &channel),
    ];
    let pauli = [vec![(Pauli::Y, 2), (Pauli::Z, 1)]];
    for precision in [Precision::F32, Precision::F64] {
        let tolerance = if precision == Precision::F32 {
            2e-7
        } else {
            8e-16
        };
        let initial_state = match precision {
            Precision::F32 => InitialState::F32StateVector {
                re: &F32_RE,
                im: &F32_IM,
            },
            Precision::F64 => InitialState::F64StateVector { re: &RE, im: &IM },
        };
        let options = RunOptions {
            precision,
            initial_state,
        };
        assert_eq!(
            validate_request(
                &StochasticRequest {
                    circuit: &circuit,
                    options,
                    applications: &steps,
                    shots: 1,
                    seed: Some(0),
                },
                PlanBackendKind::CpuDirect
            )
            .unwrap(),
            LEN
        );
        let mut initial = StateVector::try_zero_with_validated_len(LEN, precision).unwrap();
        initialize_state(&mut initial, initial_state).unwrap();
        let mut scratch = initial.clone();
        let prior = [5.0 / 8.0, 0.0, 3.0 / 8.0];
        let later = [[17.0 / 20.0, 0.0, 3.0 / 20.0], [0.0; 3], [1.0, 0.0, 0.0]];
        let mut aggregate = [0.0; LEN];
        let mut phase = 0.0;
        let mut leaves = 0;
        let mut terminal_cells = 0;
        for i in 0..3 {
            if prior[i] == 0.0 {
                continue;
            } // actual zero mass asserted by each forced call
            let (mut prefix, p) = forced(
                &initial,
                &mut scratch,
                &channel,
                precision,
                prior,
                i,
                tolerance,
            );
            match prefix.parts_mut() {
                StateVectorPartsMut::F32 { re, im } => apply_gate_f32(re, im, gate).unwrap(),
                StateVectorPartsMut::F64 { re, im } => apply_gate_f64(re, im, gate).unwrap(),
            }
            for j in 0..3 {
                if later[i][j] == 0.0 {
                    continue;
                } // verify the native branch array at each prefix
                let (leaf, q) = forced(
                    &prefix,
                    &mut scratch,
                    &channel,
                    precision,
                    later[i],
                    j,
                    tolerance,
                );
                leaves += 1;
                let expected = leaf_reference(i, j);
                let ideal_mass = mass(&expected);
                let terminal = expected.map(|(re, im)| (re * re + im * im) / ideal_mass);
                let actual = amplitudes(&leaf);
                let diag = actual.map(|(a, b)| a * a + b * b);
                for k in 0..LEN {
                    let (a, b) = actual[k];
                    close(a, expected[k].0 / ideal_mass.sqrt(), tolerance, "leaf real");
                    close(
                        b,
                        expected[k].1 / ideal_mass.sqrt(),
                        tolerance,
                        "leaf imaginary",
                    );
                    close(diag[k], terminal[k], tolerance, "leaf terminal Born cell");
                    if terminal[k] > 0.0 {
                        terminal_cells += 1;
                        let mut rng = seed_for_midpoint(interval_midpoint(&terminal, k));
                        assert_eq!(terminal_outcome(&leaf, &mut rng).unwrap(), k as u64);
                    }
                    aggregate[k] += p * q * diag[k];
                    if k < 4 {
                        let (c, d) = actual[k + 4];
                        let sign = if k & 2 == 0 { 1.0 } else { -1.0 };
                        phase += p * q * 2.0 * sign * (a * d - b * c);
                    }
                }
                println!(
                    "receipt {precision:?} ({i},{j}): p={p} q={q} path={} actual Born={diag:?}, exact Born={terminal:?}",
                    p * q
                );
            }
        }
        assert_eq!((leaves, terminal_cells), (3, 8));
        let density = density::run_cpu(DensityRequest {
            circuit: &circuit,
            options,
            channel_applications: &density_steps,
            max_memory_bytes: None,
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&pauli),
        })
        .unwrap();
        let expected = [19, 12, 19, 12, 1, 0, 1, 0].map(|p| f64::from(p) / 64.0);
        let raw = density.diagonal_probabilities().unwrap();
        for i in 0..LEN {
            close(
                aggregate[i],
                expected[i],
                tolerance,
                "whole-path terminal mass",
            );
            close(
                raw[i],
                expected[i],
                tolerance,
                "native density terminal mass",
            );
        }
        close(phase, 0.25, tolerance, "whole-path Y2 Z1");
        close(
            density.pauli_expectations()[0],
            0.25,
            tolerance,
            "native density Y2 Z1",
        );
        close(density.trace(), 1.0, tolerance, "raw density trace");
    }
}
