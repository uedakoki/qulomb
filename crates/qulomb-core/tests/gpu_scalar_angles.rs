use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::Gate,
    parametric::ParametricCircuitBuilder,
    simulator::{cpu, InitialState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

type Amplitudes = [(u64, u64); 4];
type AngleCase = ([f64; 2], Amplitudes);

// Binary64 input angles and independent dense state-vector reference. The
// trigonometric factors were evaluated by MPFR 4.2.2 at 2300 bits, then the
// tensor action was composed using 80-digit decimal arithmetic.
const CASES: [([f64; 3], [AngleCase; 2]); 2] = [
    (
        [0.113, -0.914, -0.517],
        [
            (
                [0.299, -0.721],
                [
                    (0x3fdcf1a33096ac34, 0x3fc1d04386c0d84e),
                    (0x3fd524ea7e364394, 0xbfb1ad230f0d9385),
                    (0x3fd7e267dae3c1d3, 0xbf95c66e6c0a01a4),
                    (0xbfe2dc0789f0b28f, 0xbfdac832a91e4f30),
                ],
            ),
            (
                [-0.123, 0.613],
                [
                    (0x3fde30dabdf9d7af, 0x3fdb7b2a277230ee),
                    (0x3fdbf9d4f359ee3c, 0xbfd3068333fe118f),
                    (0x3fd41d4aa4d67295, 0xbfc1c56951f6b3ed),
                    (0xbfd79a47fd62ebd9, 0xbfcf3e95f2b6b3a9),
                ],
            ),
        ],
    ),
    (
        [f64::MAX, f64::MAX, -1.125],
        [
            (
                [1e40, 1e30],
                [
                    (0xbfaba6faf2c5e832, 0x3fe53d6601d7686b),
                    (0xbfc88f26071ec908, 0x3fc2b2335cc2fa4e),
                    (0x3fd2a6bb798581b5, 0xbfb1ec2a358bcf43),
                    (0x3fc31137d3601a8b, 0x3fe3e3f3cd9d8398),
                ],
            ),
            (
                [-1e40, f64::from_bits(0x4630_0000_0000_0000)],
                [
                    (0xbfc1a7219e47a2fa, 0xbfe538819d0bdc20),
                    (0x3fc7082b9be4fa1a, 0xbfb6db9f68617b2c),
                    (0x3fb14b238350e8bf, 0xbfc07be413a88001),
                    (0xbfb4dfa039086d93, 0x3fe602759dbe936f),
                ],
            ),
        ],
    ),
];

fn compare(
    mut run: impl FnMut(&Circuit, RunOptions<'_>, bool) -> Result<StateVector, CoreError>,
    precisions: &[Precision],
) -> Result<(), CoreError> {
    let re32 = [0.0f32, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, -0.5];
    let im32 = [0.0f32, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.5];
    let (re64, im64) = (re32.map(f64::from), im32.map(f64::from));
    for ([phi, lambda, theta], cases) in CASES {
        let u2 = Gate::U2 {
            target: 2,
            phi,
            lambda,
        };
        let u1 = Gate::U1 { target: 2, lambda };
        let cx = Gate::Cnot {
            control: 0,
            target: 2,
        };
        let u3 = Gate::U3 {
            target: 0,
            theta,
            phi,
            lambda,
        };
        let mut builder = ParametricCircuitBuilder::new(3, 0, 2)?;
        builder.push_rx(2, 0)?;
        builder.push_ry(0, 1)?;
        builder.push_concrete(u2.clone())?;
        builder.push_rz(0, 0)?;
        builder.push_concrete(u1.clone())?;
        builder.push_concrete(cx.clone())?;
        builder.push_concrete(u3.clone())?;
        builder.push_rx(0, 0)?;
        let reusable = builder.build();
        // Rebind A→B→A. RX/RY/RZ consume the native slots; the U gates
        // are always the original fixed concrete operations.
        for ([a, b], expected) in [cases[0], cases[1], cases[0]] {
            let bound = reusable.bind(&[a, b])?;
            let mut concrete = CircuitBuilder::new(3)?;
            concrete.rx(2, a)?;
            concrete.ry(0, b)?;
            concrete.push(u2.clone())?;
            concrete.rz(0, a)?;
            concrete.push(u1.clone())?;
            concrete.push(cx.clone())?;
            concrete.push(u3.clone())?;
            concrete.rx(0, a)?;
            let concrete = concrete.build()?;
            assert_eq!(bound.gates(), concrete.gates());
            assert!(matches!(
                reusable.bind(&[a]),
                Err(CoreError::InvalidInput(
                    "parametric vector length must equal parameter_count"
                ))
            ));
            assert!(matches!(
                reusable.bind(&[a, f64::NAN]),
                Err(CoreError::InvalidInput(
                    "parametric values must be finite real numbers"
                ))
            ));
            for &precision in precisions {
                let (initial_state, tolerance) = match precision {
                    Precision::F32 => (
                        InitialState::F32StateVector {
                            re: &re32,
                            im: &im32,
                        },
                        1e-5,
                    ),
                    Precision::F64 => (
                        InitialState::F64StateVector {
                            re: &re64,
                            im: &im64,
                        },
                        1e-12,
                    ),
                };
                let options = RunOptions {
                    initial_state,
                    precision,
                };
                for (circuit, optimized) in [(&bound, true), (&concrete, false)] {
                    let state = run(circuit, options, optimized)?;
                    for i in 0..8 {
                        let (r, j) = match state.parts() {
                            StateVectorParts::F32 { re, im } => {
                                (f64::from(re[i]), f64::from(im[i]))
                            }
                            StateVectorParts::F64 { re, im } => (re[i], im[i]),
                        };
                        let (er, ej) = if i & 2 == 0 {
                            (0, 0)
                        } else {
                            expected[(i >> 2) * 2 + (i & 1)]
                        };
                        assert!((r-f64::from_bits(er)).abs() <= tolerance && (j-f64::from_bits(ej)).abs() <= tolerance,
                                "precision={precision:?} optimized={optimized} angles={:?} index={i} amplitude=({r},{j})", [a,b,phi,lambda,theta]);
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn native_named_angles_follow_independent_amplitudes() -> Result<(), CoreError> {
    compare(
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

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires native Metal device"]
fn metal_named_angles_follow_independent_amplitudes() -> Result<(), CoreError> {
    use qulomb_core::simulator::metal;
    compare(
        |circuit, options, optimized| {
            if optimized {
                metal::run_with_options(circuit, options)
            } else {
                metal::run_unfused_with_options(circuit, options)
            }
        },
        &[Precision::F32],
    )
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
#[test]
#[ignore = "requires native CUDA device"]
fn cuda_named_angles_follow_independent_amplitudes() -> Result<(), CoreError> {
    compare(qulomb_core::simulator::run_cuda_f32, &[Precision::F32])
}
