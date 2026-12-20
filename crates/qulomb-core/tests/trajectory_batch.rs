use qulomb_core::{
    circuit::CircuitBuilder,
    error::CoreError,
    simulator::{
        density::{KrausChannel, KrausOperator},
        trajectory::{run_cpu, StochasticApplication, StochasticRequest, StochasticResult},
        InitialState, RunOptions,
    },
    statevector::Precision,
};

fn batch(
    run: fn(StochasticRequest<'_>) -> Result<StochasticResult, CoreError>,
    precision: Precision,
) -> Result<(), CoreError> {
    // Equal weights for S, -S, S†, -S†. The second channel cancels S.
    // H converts the surviving relative sign into bit zero.
    let mut operators = Vec::new();
    for phase in [0.5, -0.5] {
        for sign in [1.0, -1.0] {
            operators.push(KrausOperator::new(
                vec![sign * 0.5, 0., 0., 0.],
                vec![0., 0., 0., sign * phase],
            )?);
        }
    }
    let phases = KrausChannel::new(vec![0], operators)?;
    let undo = KrausChannel::new(
        vec![0],
        vec![KrausOperator::new(
            vec![1., 0., 0., 0.],
            vec![0., 0., 0., -1.],
        )?],
    )?;
    let flip = KrausChannel::new(
        vec![1],
        vec![KrausOperator::new(vec![0., 1., 1., 0.], vec![0.; 4])?],
    )?;
    let mut permutation = [0_f32; 64];
    for column in 0..8 {
        permutation[8 * (column ^ 4) + column] = 1.;
    }
    let input = [0.5, 0.5, 0., 0., 0., 0., 0., 0.];
    let real = input.map(f64::from);
    let imaginary = real.map(|x| -x);
    let imag32 = input.map(|x| -x);
    for vector in [false, true] {
        let mut builder = CircuitBuilder::new(3)?;
        let initial_state = if vector {
            match precision {
                Precision::F32 => InitialState::F32StateVector {
                    re: &input,
                    im: &imag32,
                },
                Precision::F64 => InitialState::F64StateVector {
                    re: &real,
                    im: &imaginary,
                },
            }
        } else {
            builder.h(0)?;
            InitialState::Zero
        };
        let at = usize::from(!vector);
        builder.h(0)?;
        match precision {
            Precision::F32 => builder.unitary_matrix(&[0, 1, 2], &permutation, &[0.; 64])?,
            Precision::F64 => {
                builder.unitary_matrix_f64(&[0, 1, 2], &permutation.map(f64::from), &[0.; 64])?
            }
        }
        let circuit = builder.build()?;
        let applications = [
            StochasticApplication::new(at, &phases),
            StochasticApplication::new(at, &undo),
            StochasticApplication::new(at + 2, &flip),
        ];
        let seed = 23;
        let mut word = u128::from(seed);
        let mut bins = [0_u64; 2];
        // Check every prefix so swapping successive outcomes cannot pass.
        for shots in 1..=9 {
            for draw in 0..4 {
                word = (word * 6_364_136_223_846_793_005 + 1) % (1_u128 << 64);
                if draw == 0 {
                    bins[(word >> 63) as usize] += 1;
                }
            }
            let expected = [(6, bins[0]), (7, bins[1])];
            let output = run(StochasticRequest {
                circuit: &circuit,
                options: RunOptions {
                    precision,
                    initial_state,
                },
                applications: &applications,
                shots,
                seed: Some(seed),
            })?;
            assert_eq!(
                output.counts(),
                expected
                    .iter()
                    .copied()
                    .filter(|r| r.1 > 0)
                    .collect::<Vec<_>>()
            );
        }
    }
    Ok(())
}

#[test]
fn cpu_batch() -> Result<(), CoreError> {
    batch(run_cpu, Precision::F32)?;
    batch(run_cpu, Precision::F64)
}

#[cfg(feature = "metal")]
#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_batch() -> Result<(), CoreError> {
    batch(
        qulomb_core::simulator::metal::run_trajectory,
        Precision::F32,
    )
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA runtime"]
fn cuda_batch() -> Result<(), CoreError> {
    batch(qulomb_core::simulator::trajectory::run_cuda, Precision::F32)
}
