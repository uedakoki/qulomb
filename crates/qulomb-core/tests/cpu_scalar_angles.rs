use qulomb_core::{
    circuit::CircuitBuilder,
    error::CoreError,
    gate::Gate,
    simulator::cpu::{run_unfused_with_options, run_with_options, InitialState, RunOptions},
    statevector::{Precision, StateVectorParts},
};

const ZERO: (f64, f64) = (0.0, 0.0);

fn pair(re: u64, im: u64) -> (f64, f64) {
    (f64::from_bits(re), f64::from_bits(im))
}

fn neg((r, i): (f64, f64)) -> (f64, f64) {
    (-r, -i)
}

// Expected values: MPFR 4.2.2, 2300-bit, exact binary64 arguments and exact
// phase sums. Check amplitudes, not just probabilities (which miss a phase).
fn check(gate: Gate, input_bit: usize, expected: [(f64, f64); 2]) -> Result<(), CoreError> {
    check_sequence(&[gate], input_bit, expected)
}

fn check_sequence(
    gates: &[Gate],
    input_bit: usize,
    expected: [(f64, f64); 2],
) -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new(3)?;
    for gate in gates {
        builder.push(gate.clone())?;
    }
    let circuit = builder.build()?;
    for (precision, abs_tol) in [(Precision::F32, 1e-5), (Precision::F64, 1e-12)] {
        for optimized in [false, true] {
            let options = RunOptions {
                precision,
                initial_state: InitialState::Basis(2 + 4 * input_bit),
            };
            let state = if optimized {
                run_with_options(&circuit, options)
            } else {
                run_unfused_with_options(&circuit, options)
            }?;
            for index in 0..8 {
                let actual = match state.parts() {
                    StateVectorParts::F32 { re, im } => {
                        (f64::from(re[index]), f64::from(im[index]))
                    }
                    StateVectorParts::F64 { re, im } => (re[index], im[index]),
                };
                let wanted = if index % 4 == 2 {
                    expected[index / 4]
                } else {
                    ZERO
                };
                assert!(
                    (actual.0 - wanted.0).abs() <= abs_tol && (actual.1 - wanted.1).abs() <= abs_tol,
                    "{gates:?} {precision:?} optimized={optimized} index={index}: got {actual:?}, expected {wanted:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn inverse_pairs_survive_diagonal_and_matrix_runs() -> Result<(), CoreError> {
    let angle = 1e40;
    // Each adjacent pair is identity in exact arithmetic. The diagonal and
    // non-diagonal runs must both preserve a basis state and its global phase.
    check_sequence(
        &[
            Gate::GlobalPhase { phi: angle },
            Gate::GlobalPhase { phi: -angle },
            Gate::Rx { target: 2, angle },
            Gate::Rx {
                target: 2,
                angle: -angle,
            },
            Gate::U1 {
                target: 2,
                lambda: angle,
            },
            Gate::U1 {
                target: 2,
                lambda: -angle,
            },
        ],
        1,
        [ZERO, (1.0, 0.0)],
    )
}

#[test]
fn large_global_phase_retains_the_original_angle() -> Result<(), CoreError> {
    check(
        Gate::GlobalPhase { phi: 1e40 },
        0,
        [pair(0xbfe8_67d0_a533_0fd0, 0x3fe4_b275_97db_33ce), ZERO],
    )
}

#[test]
fn large_rx_retains_the_half_angle() -> Result<(), CoreError> {
    let (c, s) = pair(0x3fd6_0be4_92f7_6103, 0x3fee_0a9c_299c_8018);
    check(
        Gate::Rx {
            target: 2,
            angle: 1e40,
        },
        0,
        [(c, 0.0), (0.0, -s)],
    )
}

#[test]
fn negative_large_ry_preserves_the_rotation_sign() -> Result<(), CoreError> {
    let (c, s) = pair(0x3fd6_0be4_92f7_6103, 0xbfee_0a9c_299c_8018);
    check(
        Gate::Ry {
            target: 2,
            angle: -1e40,
        },
        0,
        [(c, 0.0), (s, 0.0)],
    )
}

#[test]
fn large_rz_preserves_the_basis_dependent_phase() -> Result<(), CoreError> {
    let (c, s) = pair(0x3fd6_0be4_92f7_6103, 0x3fee_0a9c_299c_8018);
    let gate = Gate::Rz {
        target: 2,
        angle: 1e40,
    };
    check(gate.clone(), 0, [(c, -s), ZERO])?;
    check(gate, 1, [ZERO, (c, s)])
}

#[test]
fn large_representable_u1_is_not_rounded_before_trigonometry() -> Result<(), CoreError> {
    check(
        Gate::U1 {
            target: 2,
            lambda: 1e30,
        },
        1,
        [ZERO, pair(0xbfef_ffa4_b11f_1b45, 0x3f83_1c60_8f10_7767)],
    )
}

#[test]
fn u2_keeps_the_phase_when_finite_angles_have_an_overflowing_sum() -> Result<(), CoreError> {
    check(
        Gate::U2 {
            target: 2,
            phi: f64::MAX,
            lambda: f64::MAX,
        },
        1,
        [
            neg(pair(0xbfe6_a08c_2518_4476, 0x3f6c_be22_659e_9a04)),
            pair(0x3fe6_a055_6100_d352, 0xbf7c_be0b_352e_80d5),
        ],
    )
}

#[test]
fn u2_keeps_the_small_angle_when_the_sum_would_lose_it() -> Result<(), CoreError> {
    check(
        Gate::U2 {
            target: 2,
            phi: 2.0_f64.powi(100),
            lambda: 1.0,
        },
        1,
        [
            neg(pair(0x3fd8_7387_d143_d2fe, 0x3fe3_0a52_1332_7622)),
            pair(0x3fe6_9651_1fb8_6e45, 0xbfa5_950f_c375_d2da),
        ],
    )
}

#[test]
fn u3_keeps_the_phase_when_finite_angles_have_an_overflowing_sum() -> Result<(), CoreError> {
    check(
        Gate::U3 {
            target: 2,
            theta: -1.125,
            phi: f64::MAX,
            lambda: f64::MAX,
        },
        1,
        [
            neg(pair(0x3fe1_10c3_0003_e8b9, 0xbf65_ad88_8f8b_84a6)),
            pair(0x3feb_1178_e606_2c1a, 0xbf81_3147_9d0a_8b68),
        ],
    )
}

#[test]
fn interleaved_targets_keep_the_same_target_order_and_expected_amplitudes() -> Result<(), CoreError>
{
    use std::f64::consts::{FRAC_PI_2, PI};

    for width in [5, 6, 8] {
        let high = width - 2;
        let length = 1 << width;
        let mut builder = CircuitBuilder::new(width)?;
        for gate in [
            Gate::Ry {
                target: high,
                angle: FRAC_PI_2,
            },
            Gate::Rx {
                target: 0,
                angle: PI,
            },
            Gate::Rx {
                target: high,
                angle: PI,
            },
            Gate::Ry {
                target: 0,
                angle: FRAC_PI_2,
            },
        ] {
            builder.push(gate)?;
        }
        let circuit = builder.build()?;

        // high: -i(|0> + |1>)/sqrt(2), q0: i(|0> - |1>)/sqrt(2), with q2 kept set.
        // The product yields ±1/2 on each original amplitude, leaving the last
        // qubit and its relative phase intact. This distinguishes ordering and buffer swaps.
        let (mut input_re, mut input_im) = (vec![0.0f32; length], vec![0.0f32; length]);
        (input_re[4], input_im[4]) = (0.5, 0.5);
        let preserved = 1 << (width - 1);
        (input_re[4 | preserved], input_im[4 | preserved]) = (-0.5, 0.5);
        let promote = |v: &[f32]| v.iter().copied().map(f64::from).collect::<Vec<_>>();
        let (input_re64, input_im64) = (promote(&input_re), promote(&input_im));

        for (precision, tolerance, initial_state) in [
            (
                Precision::F32,
                1e-5,
                InitialState::F32StateVector {
                    re: &input_re,
                    im: &input_im,
                },
            ),
            (
                Precision::F64,
                1e-12,
                InitialState::F64StateVector {
                    re: &input_re64,
                    im: &input_im64,
                },
            ),
        ] {
            let options = RunOptions {
                precision,
                initial_state,
            };
            for state in [
                run_with_options(&circuit, options)?,
                run_unfused_with_options(&circuit, options)?,
            ] {
                for index in 0..length {
                    let expected = match index & !(1 << high) {
                        4 => (0.25, 0.25),
                        5 => (-0.25, -0.25),
                        i if i == (4 | preserved) => (-0.25, 0.25),
                        i if i == (5 | preserved) => (0.25, -0.25),
                        _ => ZERO,
                    };
                    let (re, im) = match state.parts() {
                        StateVectorParts::F32 { re, im } => {
                            (f64::from(re[index]), f64::from(im[index]))
                        }
                        StateVectorParts::F64 { re, im } => (re[index], im[index]),
                    };
                    assert!(
                        (re - expected.0).abs() <= tolerance && (im - expected.1).abs() <= tolerance,
                        "width={width} {precision:?} index={index}: got ({re}, {im}), expected {expected:?}"
                    );
                }
            }
        }
    }
    Ok(())
}
