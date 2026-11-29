#![allow(clippy::expect_used)]

use qulomb_core::{
    circuit::CircuitBuilder,
    error::CoreError,
    simulator::{
        density::{KrausChannel, KrausOperator},
        metal,
        trajectory::{run_cpu, StochasticApplication, StochasticRequest},
        InitialState, RunOptions,
    },
    statevector::Precision,
};

fn amplitude_damping(gamma: f64) -> KrausChannel {
    KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![1.0, 0.0, 0.0, (1.0 - gamma).sqrt()], vec![0.0; 4])
                .expect("K0 matrix"),
            KrausOperator::new(vec![0.0, gamma.sqrt(), 0.0, 0.0], vec![0.0; 4]).expect("K1 matrix"),
        ],
    )
    .expect("trace-preserving amplitude damping channel")
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_trajectory_applies_and_normalizes_the_selected_nonunitary_branch() {
    let circuit = CircuitBuilder::new(1)
        .expect("one-qubit circuit")
        .build()
        .expect("empty circuit");
    let channel = amplitude_damping(0.25);
    let applications = [StochasticApplication::new(0, &channel)];
    let seed = (0..128u64)
        .find(|seed| {
            run_cpu(StochasticRequest {
                circuit: &circuit,
                options: RunOptions {
                    precision: Precision::F32,
                    initial_state: InitialState::Basis(1),
                },
                applications: &applications,
                shots: 1,
                seed: Some(*seed),
            })
            .is_ok_and(|result| result.counts() == [(0, 1)])
        })
        .expect("find a deterministic seed selecting the damping branch");
    let cpu_result = run_cpu(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(1),
        },
        applications: &applications,
        shots: 1,
        seed: Some(seed),
    })
    .expect("CPU oracle");
    assert_eq!(cpu_result.counts(), &[(0, 1)]);

    let metal_result = metal::run_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(1),
        },
        applications: &applications,
        shots: 1,
        seed: Some(seed),
    })
    .expect("Metal trajectory");
    assert_eq!(metal_result.counts(), cpu_result.counts());
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_trajectory_preserves_boundary_order_target_order_and_shot_reset() {
    let mut builder = CircuitBuilder::new(2).expect("two-qubit circuit builder");
    builder.x(0).expect("append X gate");
    let circuit = builder.build().expect("circuit");
    let damping = KrausChannel::new(
        vec![1, 0],
        vec![
            KrausOperator::new(
                vec![
                    1.0, 0.0, 0.0, 0.0, // row 0
                    0.0, 0.0, 0.0, 0.0, // row 1
                    0.0, 0.0, 1.0, 0.0, // row 2
                    0.0, 0.0, 0.0, 0.0, // row 3
                ],
                vec![0.0; 16],
            )
            .expect("K0 matrix"),
            KrausOperator::new(
                vec![
                    0.0, 1.0, 0.0, 0.0, // row 0
                    0.0, 0.0, 0.0, 0.0, // row 1
                    0.0, 0.0, 0.0, 1.0, // row 2
                    0.0, 0.0, 0.0, 0.0, // row 3
                ],
                vec![0.0; 16],
            )
            .expect("K1 matrix"),
        ],
    )
    .expect("two-qubit channel with reversed target order");
    let bit_flip = KrausChannel::new(
        vec![1],
        vec![KrausOperator::new(vec![0.0, 1.0, 1.0, 0.0], vec![0.0; 4]).expect("X matrix")],
    )
    .expect("X channel");
    let applications = [
        StochasticApplication::new(1, &damping),
        StochasticApplication::new(1, &bit_flip),
    ];
    let cpu_result = run_cpu(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(2),
        },
        applications: &applications,
        shots: 3,
        seed: Some(23),
    })
    .expect("CPU ordering oracle");
    assert_eq!(cpu_result.counts(), &[(3, 3)]);

    let metal_result = metal::run_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(2),
        },
        applications: &applications,
        shots: 3,
        seed: Some(23),
    })
    .expect("Metal trajectory");
    assert_eq!(metal_result.counts(), cpu_result.counts());
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_trajectory_seeded_sampling_retains_small_probability_tail() {
    let qubits = 20;
    let len = 1usize << qubits;
    let tail_amplitude = (0.01_f64 / (len - 1) as f64).sqrt() as f32;
    let mut real = vec![tail_amplitude; len];
    real[0] = 0.99_f64.sqrt() as f32;
    let norm = real
        .iter()
        .map(|amplitude| f64::from(*amplitude) * f64::from(*amplitude))
        .sum::<f64>();
    let scale = (1.0 / norm.sqrt()) as f32;
    real.iter_mut().for_each(|amplitude| *amplitude *= scale);
    let imaginary = vec![0.0; len];
    let circuit = CircuitBuilder::new(qubits)
        .expect("20-qubit circuit")
        .build()
        .expect("empty circuit");
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &real,
            im: &imaginary,
        },
    };
    // This seed produces a first terminal threshold above 0.995.
    let seed = 171;

    let cpu_result = run_cpu(StochasticRequest {
        circuit: &circuit,
        options,
        applications: &[],
        shots: 1,
        seed: Some(seed),
    })
    .expect("CPU f64 sampling oracle");
    assert_ne!(cpu_result.counts()[0].0, 0);

    let metal_result = metal::run_trajectory(StochasticRequest {
        circuit: &circuit,
        options,
        applications: &[],
        shots: 1,
        seed: Some(seed),
    })
    .expect("Metal trajectory");
    assert_ne!(metal_result.counts()[0].0, 0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_trajectory_seeded_sampling_never_selects_zero_probability_state() {
    let circuit = CircuitBuilder::new(1)
        .expect("one-qubit circuit")
        .build()
        .expect("empty circuit");
    let result = metal::run_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        applications: &[],
        shots: 1,
        seed: Some(9_137_839_865_990_459_062),
    })
    .expect("Metal trajectory");

    assert_eq!(result.counts(), &[(0, 1)]);
}

#[test]
fn metal_trajectory_rejects_f64_without_device_access() {
    let circuit = CircuitBuilder::new(1)
        .expect("one-qubit circuit")
        .build()
        .expect("empty circuit");
    let result = metal::run_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        },
        applications: &[],
        shots: 1,
        seed: Some(1),
    });
    assert!(matches!(
        result,
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64"
        ))
    ));
}
