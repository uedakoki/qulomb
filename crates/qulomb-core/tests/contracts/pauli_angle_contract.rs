use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::{Gate, Pauli},
    simulator::cpu::{self, InitialState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

const LOW: usize = 18;
const HIGH: usize = 27;
const LENGTH: usize = 32;

// The angle is an exact binary64 radian value. References are the rounded
// sine and cosine of its half, computed independently with MPFR 4.2.2 at
// 2300 bits, round-to-nearest throughout.
const COEFFICIENTS: [(u64, u64, u64); 5] = [
    (
        0x4629_3e59_39a0_8cea,
        0x3fef_ffe9_2c3f_a280,
        0x3f73_1c6e_3112_9223,
    ),
    (
        0x47f2_ced3_2a16_a1b1,
        0xbfd8_318c_e879_6115,
        0xbfed_a01e_3b87_75f8,
    ),
    (
        0x483d_6329_f1c3_5ca5,
        0x3fee_0a9c_299c_8018,
        0x3fd6_0be4_92f7_6103,
    ),
    (
        0x7fef_ffff_ffff_ffff,
        0x3fef_fff9_8bb3_443c,
        0x3f64_5300_b221_0ee6,
    ),
    (
        0xc83d_6329_f1c3_5ca5,
        0xbfee_0a9c_299c_8018,
        0x3fd6_0be4_92f7_6103,
    ),
];

fn cases(
    mut run: impl FnMut(&Circuit, RunOptions<'_>, bool) -> Result<StateVector, CoreError>,
    precisions: &[Precision],
) -> Result<(), CoreError> {
    let mut re = [0.0f32; LENGTH];
    let mut im = [0.0f32; LENGTH];
    re[LOW] = 0.5;
    im[LOW] = 0.5;
    re[HIGH] = -0.5;
    im[HIGH] = 0.5;
    let (re64, im64) = (re.map(f64::from), im.map(f64::from));

    for &(theta_bits, sine_bits, cosine_bits) in &COEFFICIENTS {
        let theta = f64::from_bits(theta_bits);
        let s = f64::from_bits(sine_bits);
        let c = f64::from_bits(cosine_bits);
        for diagonal in [false, true] {
            let mut builder = CircuitBuilder::new(5)?;
            if diagonal {
                builder.pauli_rotation(vec![3, 1], vec![Pauli::Z, Pauli::Z], theta)?;
                // A second diagonal gate distinguishes ownership of the whole run.
                builder.z(4)?;
            } else {
                builder.pauli_rotation(vec![3, 1, 0], vec![Pauli::Y, Pauli::Z, Pauli::X], theta)?;
                builder.z(4)?;
            }
            let circuit = builder.build()?;
            for &precision in precisions {
                let (tol, initial_state) = match precision {
                    Precision::F32 => (1e-5, InitialState::F32StateVector { re: &re, im: &im }),
                    Precision::F64 => (
                        1e-12,
                        InitialState::F64StateVector {
                            re: &re64,
                            im: &im64,
                        },
                    ),
                };
                for optimized in [true, false] {
                    let state = run(
                        &circuit,
                        RunOptions {
                            precision,
                            initial_state,
                        },
                        optimized,
                    )?;
                    for index in 0..LENGTH {
                        // Pauli eigenvalue at LOW/HIGH is -1/+1 for ZZ.
                        // For YZX, P|LOW> = -i|HIGH>, P|HIGH> = i|LOW>.
                        // The final Z(4) negates both affected amplitudes.
                        let want = match (diagonal, index) {
                            (true, LOW) => ((s - c) / 2.0, -(s + c) / 2.0),
                            (true, HIGH) => ((c - s) / 2.0, -(s + c) / 2.0),
                            (false, LOW) => ((s - c) / 2.0, -(s + c) / 2.0),
                            (false, HIGH) => ((s + c) / 2.0, (s - c) / 2.0),
                            _ => (0.0, 0.0),
                        };
                        let got = match state.parts() {
                            StateVectorParts::F32 { re, im } => {
                                (f64::from(re[index]), f64::from(im[index]))
                            }
                            StateVectorParts::F64 { re, im } => (re[index], im[index]),
                        };
                        assert!((got.0 - want.0).abs() <= tol && (got.1 - want.1).abs() <= tol,
                            "angle={theta_bits:x} diagonal={diagonal} optimized={optimized} {precision:?} index={index}: {got:?} != {want:?}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn cpu_pauli_rotation_preserves_half_angle_and_complex_pair_action() -> Result<(), CoreError> {
    cases(
        |circuit, options, optimized| {
            if optimized {
                cpu::run_with_options(circuit, options)
            } else {
                cpu::run_unfused_with_options(circuit, options)
            }
        },
        &[Precision::F32, Precision::F64],
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_pauli_rotation_and_global_phase_keep_binary64_arguments() -> Result<(), CoreError> {
    gpu_cases(qulomb_core::simulator::run_cuda_f32)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_pauli_rotation_and_global_phase_keep_binary64_arguments() -> Result<(), CoreError> {
    gpu_cases(|circuit, options, optimized| {
        if optimized {
            qulomb_core::simulator::metal::run_with_options(circuit, options)
        } else {
            qulomb_core::simulator::metal::run_unfused_with_options(circuit, options)
        }
    })
}

#[cfg(any(feature = "metal", feature = "cuda"))]
fn gpu_cases(
    mut run: impl FnMut(&Circuit, RunOptions<'_>, bool) -> Result<StateVector, CoreError>,
) -> Result<(), CoreError> {
    cases(&mut run, &[Precision::F32])?;
    let mut builder = CircuitBuilder::new(1)?;
    builder.global_phase(1e40)?;
    builder.z(0)?;
    let circuit = builder.build()?;
    // Full-angle MPFR reference, also used for the CPU GlobalPhase case.
    let want_re = f64::from_bits(0xbfe8_67d0_a533_0fd0);
    let want_im = f64::from_bits(0x3fe4_b275_97db_33ce);
    for optimized in [true, false] {
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        };
        let state = run(&circuit, options, optimized)?;
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("GPU result should be f32");
        };
        assert!((f64::from(re[0]) - want_re).abs() <= 1e-5);
        assert!((f64::from(im[0]) - want_im).abs() <= 1e-5);
        assert_eq!((re[1], im[1]), (0.0, 0.0));
    }
    Ok(())
}

#[test]
fn invalid_pauli_rotation_keeps_typed_admission_errors() -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new(5)?;
    for angle in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            builder.push(Gate::PauliRotation {
                targets: vec![5],
                paulis: vec![Pauli::X],
                angle
            }),
            Err(CoreError::QubitOutOfRange(5))
        ));
        assert!(matches!(
            builder.pauli_rotation(vec![0, 0], vec![Pauli::X, Pauli::Y], angle),
            Err(CoreError::InvalidInput("pauli targets must be unique"))
        ));
        assert!(matches!(
            builder.pauli_rotation(vec![0], vec![Pauli::Y], angle),
            Err(CoreError::InvalidGateParameter("pauli_rotation angle"))
        ));
    }
    assert!(builder.build()?.gates().is_empty());
    Ok(())
}
