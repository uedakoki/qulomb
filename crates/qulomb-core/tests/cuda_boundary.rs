#![allow(clippy::expect_used)]

use std::{fs, path::Path};

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::{Gate, Pauli},
    simulator::{
        cpu, cuda_probabilities_f32, cuda_target_os_supported,
        density::{
            estimate_cuda_density_peak_bytes, run_cpu as run_cpu_density,
            run_cuda as run_cuda_density, DensityChannelApplication, DensityOutputRequest,
            DensityRequest, DensityResult, KrausChannel, KrausOperator,
        },
        prepare_cuda_f32, run_cuda, run_cuda_f32, run_cuda_shots,
        trajectory::{run_cuda as run_cuda_trajectory, StochasticApplication, StochasticRequest},
        InitialState, RunOptions,
    },
    statevector::{Precision, StateVector, StateVectorParts},
};

fn rust_sources(root: &Path, sources: &mut Vec<std::path::PathBuf>) {
    for entry in fs::read_dir(root).expect("source directory must be readable") {
        let path = entry.expect("source entry must be readable").path();
        if path.is_dir() {
            rust_sources(&path, sources);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            sources.push(path);
        }
    }
}

#[test]
fn cuda_target_support_matches_the_current_compile_target() {
    assert_eq!(cuda_target_os_supported(), cfg!(target_os = "linux"));
}

#[test]
fn concrete_cubecl_cuda_types_are_isolated_to_the_private_adapter() {
    let source_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let adapter = source_root.join("simulator/runtime/cuda.rs");
    let private_adapter = source_root.join("simulator/runtime/cuda");
    let mut sources = Vec::new();
    rust_sources(&source_root, &mut sources);

    for path in sources {
        let source = fs::read_to_string(&path).expect("Rust source must be UTF-8");
        if path != adapter && !path.starts_with(&private_adapter) {
            assert!(
                !source.contains("CudaRuntime") && !source.contains("CudaDevice"),
                "concrete CubeCL CUDA type leaked into {}",
                path.display()
            );
        }
    }
}

#[test]
fn cuda_f64_validates_input_without_probing_the_runtime() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Basis(2),
    };
    assert_eq!(
        run_cuda(&circuit, options, true),
        Err(CoreError::BasisIndexOutOfRange {
            index: 2,
            state_len: 2,
        })
    );
    assert!(matches!(
        run_cuda_f32(
            &circuit,
            RunOptions {
                initial_state: InitialState::Zero,
                ..options
            },
            true
        ),
        Err(CoreError::UnsupportedCapability(_))
    ));
}

#[test]
fn public_cuda_shots_return_empty_before_precision_validation_for_zero_shots() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");

    assert!(run_cuda_shots(&circuit, 0, Precision::F64, None)
        .expect("zero shots must return before backend validation")
        .is_empty());
}

#[test]
fn public_cuda_shots_return_zero_register_counts_without_measurement() {
    let mut builder = CircuitBuilder::new(1).expect("test circuit builder must be valid");
    builder.h(0).expect("H gate must be valid");
    let circuit = builder.build().expect("test circuit must be valid");

    assert_eq!(
        run_cuda_shots(&circuit, 3, Precision::F32, Some(1))
            .expect("unmeasured CUDA shots must not initialize a device"),
        vec![(Vec::new(), 3)]
    );
}

#[test]
fn public_cuda_trajectory_returns_empty_before_precision_validation_for_zero_shots() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");

    assert!(run_cuda_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(99),
        },
        applications: &[],
        shots: 0,
        seed: None,
    })
    .expect("zero shots must return before validation or CUDA initialization")
    .counts()
    .is_empty());
}

#[test]
fn public_cuda_trajectory_validates_f64_initial_state_before_runtime() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");
    let error = run_cuda_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(2),
        },
        applications: &[],
        shots: 1,
        seed: Some(3),
    })
    .expect_err("CUDA f64 must reject an invalid basis before device initialization");

    assert!(matches!(error, CoreError::BasisIndexOutOfRange { .. }));
}

#[test]
fn public_cuda_trajectory_rejects_invalid_channel_placement_before_runtime() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");
    let channel = amplitude_damping(0.3);
    let applications = [StochasticApplication::new(1, &channel)];
    let error = run_cuda_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        applications: &applications,
        shots: 1,
        seed: Some(4),
    })
    .expect_err("an out-of-range channel boundary must fail before CUDA initialization");

    assert_eq!(
        error,
        CoreError::InvalidInput("stochastic application boundary exceeds circuit gate count")
    );
}

#[test]
fn public_cuda_trajectory_rejects_mid_circuit_measurement_before_runtime() {
    let mut builder =
        CircuitBuilder::new_with_clbits(1, 1).expect("measurement circuit builder must be valid");
    builder
        .measure(vec![0], vec![0])
        .expect("measurement must be valid");
    let circuit = builder.build().expect("measurement circuit must be valid");
    let error = run_cuda_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        applications: &[],
        shots: 1,
        seed: Some(5),
    })
    .expect_err("mid-circuit measurement must fail before CUDA initialization");

    assert_eq!(
        error,
        CoreError::UnsupportedCapability(
            "stochastic trajectories do not support mid-circuit measurement"
        )
    );
}

#[test]
#[ignore = "requires CUDA ordinal 0; native CUDA stochastic trajectory execution"]
fn public_cuda_trajectory_applies_ordered_amplitude_damping_and_replays_seed() {
    let mut builder = CircuitBuilder::new(1).expect("test circuit builder must be valid");
    builder.x(0).expect("X gate must be valid");
    let circuit = builder.build().expect("test circuit must be valid");
    let channel = amplitude_damping(0.3);
    let applications = [StochasticApplication::new(1, &channel)];
    let initial_real = [0.2_f32.sqrt(), 0.0];
    let initial_imaginary = [0.0, 0.8_f32.sqrt()];
    let request = || StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &initial_real,
                im: &initial_imaginary,
            },
        },
        applications: &applications,
        shots: 512,
        seed: Some(0x519),
    };

    let first = run_cuda_trajectory(request()).expect("CUDA trajectory must execute");
    let replay = run_cuda_trajectory(request()).expect("same CUDA seed must replay");

    assert_eq!(first, replay);
    assert_eq!(
        first.counts().iter().map(|(_, count)| count).sum::<u64>(),
        512
    );
    let one_count = first
        .counts()
        .iter()
        .find(|(outcome, _)| *outcome == 1)
        .map_or(0, |(_, count)| *count);
    assert!(
        (40..=110).contains(&one_count),
        "amplitude damping outcome frequency is outside tolerance: {:?}",
        first.counts()
    );
}

#[test]
#[ignore = "requires CUDA ordinal 0; relative phase after stochastic Kraus selection"]
fn public_cuda_trajectory_preserves_branch_phase() -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new(2)?;
    builder.h(0)?;
    builder.h(1)?;
    builder.sdag(1)?;
    builder.h(1)?;

    // Diagonals (1, 0, i, 0) and (0, 1, 0, -i) in local order [0, 1].
    let mut operators = Vec::new();
    for (q0, phase) in [(0, 1.0), (1, -1.0)] {
        let mut re = vec![0.0; 16];
        let mut im = vec![0.0; 16];
        re[5 * q0] = 1.0;
        im[5 * (q0 + 2)] = phase;
        operators.push(KrausOperator::new(re, im)?);
    }
    let channel = KrausChannel::new(vec![0, 1], operators)?;
    let shots = 32;
    let result = run_cuda_trajectory(StochasticRequest {
        circuit: &builder.build()?,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        applications: &[StochasticApplication::new(2, &channel)],
        shots,
        seed: Some(7),
    })?;
    assert!(
        matches!(result.counts(), [(0, a), (3, b)] if *a > 0 && *b > 0 && a + b == shots),
        "expected keys 0 and 3, got {:?}",
        result.counts()
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA ordinal 0; repeated Kraus branch normalization"]
fn public_cuda_trajectory_normalizes_each_selected_branch() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("empty test circuit must be valid");
    let amplitude = std::f64::consts::FRAC_1_SQRT_2;
    let half_identity = KrausOperator::new(vec![amplitude, 0.0, 0.0, amplitude], vec![0.0; 4])
        .expect("scaled identity must be valid");
    let channel = KrausChannel::new(vec![0], vec![half_identity.clone(), half_identity])
        .expect("duplicate scaled identities form a trace-preserving channel");
    let applications = vec![StochasticApplication::new(0, &channel); 160];

    let result = run_cuda_trajectory(StochasticRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        applications: &applications,
        shots: 1,
        seed: Some(0x520),
    })
    .expect("repeated branch normalization must preserve the state norm");

    assert_eq!(result.counts(), &[(0, 1)]);
}

#[test]
#[ignore = "requires CUDA ordinal 0; native CUDA run_shots measurement execution"]
fn public_cuda_shots_execute_hadamard_measurement_and_replay_the_seed() {
    let mut builder =
        CircuitBuilder::new_with_clbits(1, 1).expect("test circuit builder must be valid");
    builder.h(0).expect("H gate must be valid");
    builder
        .measure(vec![0], vec![0])
        .expect("measurement must be valid");
    let circuit = builder.build().expect("test circuit must be valid");

    let first = run_cuda_shots(&circuit, 128, Precision::F32, Some(0x498))
        .expect("CUDA H and measurement execution must succeed");
    let replay = run_cuda_shots(&circuit, 128, Precision::F32, Some(0x498))
        .expect("CUDA H and measurement replay must succeed");

    assert_eq!(first, replay, "same CUDA seed must replay the shot counts");
    assert_eq!(first.iter().map(|(_, count)| count).sum::<usize>(), 128);
    for (register, _) in &first {
        assert_eq!(register.len(), 1);
        assert!(register[0] <= 1);
    }
    let zero_count = first
        .iter()
        .find(|(register, _)| register == &[0])
        .map_or(0, |(_, count)| *count);
    assert!(
        (32..=96).contains(&zero_count),
        "H measurement was not sampled: {first:?}"
    );
}

#[test]
#[ignore = "requires CUDA ordinal 0; partial collapse, post-gate, and repeated-write semantics"]
fn public_cuda_shots_preserve_partial_state_and_last_measurement_write() {
    let mut builder =
        CircuitBuilder::new_with_clbits(3, 5).expect("test circuit builder must be valid");
    builder.h(0).expect("H gate must be valid");
    builder.cnot(0, 1).expect("CNOT gate must be valid");
    builder.cnot(1, 2).expect("CNOT gate must be valid");
    builder
        .measure(vec![1, 0], vec![4, 0])
        .expect("sparse ordered measurement must be valid");
    builder.x(1).expect("post-measurement X gate must be valid");
    builder
        .measure(vec![1], vec![4])
        .expect("repeated classical write must be valid");
    builder
        .x(2)
        .expect("unmeasured subsystem X gate must be valid");
    builder
        .measure(vec![2], vec![2])
        .expect("final partial measurement must be valid");
    let circuit = builder.build().expect("test circuit must be valid");

    let counts = run_cuda_shots(&circuit, 128, Precision::F32, Some(0x498))
        .expect("CUDA partial measurement trajectory must succeed");
    assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 128);
    let mut keys: Vec<u64> = counts.iter().map(|(register, _)| register[0]).collect();
    keys.sort_unstable();
    assert_eq!(keys, [1, 20]);
    let twenties = counts
        .iter()
        .find(|(register, _)| register[0] == 20)
        .map_or(0, |(_, count)| *count);
    assert!(
        (32..=96).contains(&twenties),
        "unexpected trajectory counts: {counts:?}"
    );
}

#[test]
#[ignore = "requires CUDA ordinal 0; relative phase after partial measurement"]
fn public_cuda_shots_preserve_relative_phase() -> Result<(), CoreError> {
    // M-006: conjugate only the preparation, keeping the Y readout fixed.
    for (phase, expected) in [
        (Gate::S { target: 1 }, [0, 9]),
        (Gate::Sdag { target: 1 }, [1, 8]),
    ] {
        let mut builder = CircuitBuilder::new_with_clbits(2, 4)?;
        builder.h(0)?;
        builder.h(1)?;
        builder.cz(0, 1)?;
        builder.push(phase)?;
        builder.measure(vec![0], vec![3])?;
        builder.sdag(1)?;
        builder.h(1)?;
        builder.measure(vec![1], vec![0])?;

        let counts = run_cuda_shots(&builder.build()?, 32, Precision::F32, Some(7))?;
        assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 32);
        assert!(
            counts.len() == 2
                && expected.into_iter().all(|key| counts
                    .iter()
                    .any(|(bits, count)| bits == &[key] && *count > 0)),
            "expected {expected:?}, got {counts:?}"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA ordinal 0; relative phase after ordered two-target measurement"]
fn public_cuda_shots_preserve_target_order_on_collapse() -> Result<(), CoreError> {
    // M-007: amplitudes (-i, -1, 1, i) / 2 at basis indices 1, 3, 4, 6.
    let mut builder = CircuitBuilder::new_with_clbits(3, 3)?;
    builder.h(0)?;
    builder.h(1)?;
    builder.sdag(0)?;
    builder.s(1)?;
    builder.cz(0, 1)?;
    builder.x(2)?;
    builder.cnot(0, 2)?;
    builder.measure(vec![2, 0], vec![0, 1])?;
    builder.sdag(1)?;
    builder.h(1)?;
    builder.measure(vec![1], vec![2])?;

    let counts = run_cuda_shots(&builder.build()?, 32, Precision::F32, Some(7))?;
    assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 32);
    assert!(
        counts.len() == 2
            && [1, 6].into_iter().all(|key| counts
                .iter()
                .any(|(bits, count)| bits == &[key] && *count > 0)),
        "expected keys 1 and 6, got {counts:?}"
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA ordinal 0; ordered multi-target classical mapping"]
fn public_cuda_shots_pair_measurement_targets_with_classical_indices_in_order() {
    let mut builder =
        CircuitBuilder::new_with_clbits(2, 5).expect("test circuit builder must be valid");
    builder.x(0).expect("X gate must be valid");
    builder
        .measure(vec![1, 0], vec![4, 0])
        .expect("sparse ordered measurement must be valid");
    let circuit = builder.build().expect("test circuit must be valid");

    assert_eq!(
        run_cuda_shots(&circuit, 4, Precision::F32, Some(3))
            .expect("CUDA ordered measurement must succeed"),
        vec![(vec![1], 4)]
    );
}

#[path = "support/gpu_pauli.rs"]
mod gpu_pauli;

fn run_pauli(
    circuit: &Circuit,
    options: RunOptions<'_>,
    fused: bool,
    _dispatches: usize,
) -> Result<StateVector, CoreError> {
    run_cuda_f32(circuit, options, fused)
}

#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_prepared_pauli_batches_preserve_results_and_input_slots() -> Result<(), CoreError> {
    gpu_pauli::check_prepared_batches(
        prepare_cuda_f32,
        |circuit, terms| {
            cpu::general_pauli_expectations_with_options(
                circuit,
                terms,
                RunOptions {
                    precision: Precision::F64,
                    initial_state: InitialState::Zero,
                },
            )
        },
        1e-5,
    )
}

#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_pauli_rotation_runs_preserve_complex_phases_and_boundaries() -> Result<(), CoreError> {
    gpu_pauli::check_complex_rotations(run_pauli)
}

#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_pauli_rotation_runs_preserve_noncommuting_order_and_relative_signs() -> Result<(), CoreError>
{
    gpu_pauli::check_noncommuting_rotations(run_pauli)
}

#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_small_pauli_rotations_limit_drift_across_chunks() -> Result<(), CoreError> {
    gpu_pauli::check_small_rotations(run_pauli)
}

#[test]
#[ignore = "requires CUDA ordinal 0; shared Pauli dispatch and density cancellation"]
fn cuda_pauli_phases_survive_shared_execution_paths() -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new_with_clbits(3, 3)?;
    builder.x(0)?;
    builder.pauli_rotation(
        vec![2, 0],
        vec![Pauli::X, Pauli::Y],
        std::f64::consts::FRAC_PI_2,
    )?;
    // (|1> - |4>)/sqrt(2) becomes i(|1> + |4>)/sqrt(2).
    builder.pauli(vec![2, 0, 1], vec![Pauli::Y, Pauli::X, Pauli::Z])?;
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let terms = [vec![(Pauli::X, 2), (Pauli::X, 0)]];
    let density = |circuit| {
        run_cuda_density(DensityRequest {
            circuit,
            options,
            channel_applications: &[],
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
            max_memory_bytes: None,
        })
    };
    let before = builder.build()?;
    builder.global_phase(std::f64::consts::FRAC_PI_2)?;
    let circuit = builder.build()?;
    let rho = density(&circuit)?;
    assert_eq!(rho, density(&before)?);
    let diagonal = rho
        .diagonal_probabilities()
        .expect("requested probabilities");
    for (i, &probability) in diagonal.iter().enumerate() {
        let want = if i == 1 || i == 4 { 0.5 } else { 0.0 };
        assert!((probability - want).abs() < 1e-6);
    }
    assert!((rho.pauli_expectations()[0] - 1.0).abs() < 1e-6);
    for fused in [false, true] {
        let state = run_cuda_f32(&circuit, options, fused)?;
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("expected CUDA f32 state");
        };
        for i in 0..8 {
            let want = if i == 1 || i == 4 {
                -std::f32::consts::FRAC_1_SQRT_2
            } else {
                0.0
            };
            assert!((re[i] - want).abs() < 1e-6 && im[i].abs() < 1e-6);
        }
        let mut prepared = prepare_cuda_f32(&circuit, options, fused)?;
        let xx = prepared.general_pauli_expectations(&terms)?;
        assert!((xx.values[0] - 1.0).abs() < 1e-6);
    }
    // Interfere the two branches so the relative sign is observable as a bit.
    builder.cnot(2, 0)?;
    builder.h(2)?;
    let trajectory = run_cuda_trajectory(StochasticRequest {
        circuit: &builder.build()?,
        options,
        applications: &[],
        shots: 4,
        seed: Some(7),
    })?;
    assert_eq!(trajectory.counts(), &[(1, 4)]);
    builder.measure(vec![0, 1, 2], vec![0, 1, 2])?;
    assert_eq!(
        run_cuda_shots(&builder.build()?, 4, Precision::F32, Some(7))?,
        vec![(vec![1], 4)]
    );
    Ok(())
}

#[test]
#[ignore = "requires CUDA ordinal 0; real-device parity evidence"]
fn public_cuda_path_executes_four_qubit_unitary_against_cpu() {
    let dimension = 16;
    let amplitude = std::f32::consts::FRAC_1_SQRT_2;
    let mut real = vec![0.0; dimension * dimension];
    let mut imag = vec![0.0; dimension * dimension];
    for local in (0..dimension).step_by(2) {
        real[local * dimension + local] = amplitude;
        real[(local + 1) * dimension + local + 1] = amplitude;
        imag[local * dimension + local + 1] = amplitude;
        imag[(local + 1) * dimension + local] = amplitude;
    }
    let mut builder = CircuitBuilder::new(4).expect("test circuit builder must be valid");
    builder.h(1).expect("H must be valid");
    builder.cnot(1, 3).expect("CNOT must be valid");
    builder
        .unitary_matrix(&[3, 1, 0, 2], &real, &imag)
        .expect("4-qubit unitary must be valid");
    builder.x(2).expect("X must be valid");
    let circuit = builder.build().expect("test circuit must be valid");
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(9),
    };

    let expected = cpu::run_with_options(&circuit, options).expect("CPU reference must run");
    let actual = run_cuda_f32(&circuit, options, true).expect("CUDA runtime must run");
    let (expected_re, expected_im) = match expected.parts() {
        StateVectorParts::F32 { re, im } => (re, im),
        StateVectorParts::F64 { .. } => panic!("CPU reference must use f32"),
    };
    let (actual_re, actual_im) = match actual.parts() {
        StateVectorParts::F32 { re, im } => (re, im),
        StateVectorParts::F64 { .. } => panic!("CUDA result must use f32"),
    };
    assert_eq!(expected_re.len(), actual_re.len());
    for ((expected_re, expected_im), (actual_re, actual_im)) in expected_re
        .iter()
        .zip(expected_im)
        .zip(actual_re.iter().zip(actual_im))
    {
        assert!((expected_re - actual_re).abs() <= 1e-5);
        assert!((expected_im - actual_im).abs() <= 1e-5);
    }
}

#[test]
#[ignore = "requires CUDA ordinal 0; native readback evidence for complex unitary"]
fn cuda_near_unitary_raw_readback_reports_norm_failure() {
    let scale = 1.0 + 2_f32.powi(-17);
    let mut builder = CircuitBuilder::new(1).expect("a one-qubit circuit");
    let real = [0.0, 0.0, 0.0, 1.0];
    let imag = [scale, 0.0, 0.0, 0.0];
    builder
        .unitary_matrix(&[0], &real, &imag)
        .expect("payload passes Gram admission");
    let once = builder.build().expect("single gate circuit");
    builder
        .unitary_matrix(&[0], &real, &imag)
        .expect("same payload still passes Gram admission");
    let twice = builder.build().expect("two gate circuit");
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };

    for fusion in [true, false] {
        let state = run_cuda_f32(&once, options, fusion).expect("single gate readback");
        let StateVectorParts::F32 { re, im } = state.parts() else {
            panic!("CUDA must return f32 amplitudes");
        };
        assert_eq!(re, &[0.0, 0.0]);
        assert_eq!(im, &[scale, 0.0]);

        let error = run_cuda_f32(&twice, options, fusion).expect_err("two gates exceed norm bound");
        assert_eq!(
            error,
            CoreError::BackendExecutionFailed(
                concat!(
                    "cuda readback stage failed: ",
                    "invalid input: cuda readback statevector must have norm one",
                )
                .into()
            )
        );
    }
}

#[test]
#[ignore = "requires CUDA ordinal 0; CUDA-PROBABILITY-READBACK-001"]
fn cuda_probability_execution_reads_back_only_the_probability_vector() {
    let mut builder = CircuitBuilder::new(1).expect("test circuit builder must be valid");
    builder.h(0).expect("H gate must be valid");
    builder.s(0).expect("S gate must be valid");
    builder.h(0).expect("H gate must be valid");
    let circuit = builder.build().expect("test circuit builder must be valid");

    let cpu_state = cpu::run(&circuit).expect("CPU probability reference must succeed");
    let StateVectorParts::F32 { re, im } = cpu_state.parts() else {
        panic!("CPU reference must use f32 amplitudes");
    };
    let expected: Vec<f32> = re
        .iter()
        .zip(im)
        .map(|(real, imag)| real * real + imag * imag)
        .collect();

    let (actual, transfer_seconds, transfer_bytes) = cuda_probabilities_f32(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        true,
    )
    .expect("CUDA probability execution must succeed");

    assert_eq!(actual.len(), expected.len());
    assert_eq!(transfer_bytes, expected.len() * std::mem::size_of::<f32>());
    assert!(transfer_seconds >= 0.0);
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-5);
    }
}

#[test]
fn public_cuda_density_rejects_invalid_and_unsupported_requests_before_device_use() {
    let circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");

    let invalid_f64 = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(2),
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(0),
    };
    assert_eq!(
        run_cuda_density(invalid_f64),
        Err(CoreError::BasisIndexOutOfRange {
            index: 2,
            state_len: 2,
        })
    );

    let limited_f64 = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(0),
    };
    assert_eq!(
        run_cuda_density(limited_f64),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: 136,
            limit_bytes: 0,
        })
    );

    let mut measurement_builder = CircuitBuilder::new_with_clbits(1, 1)
        .expect("measurement test circuit builder must be valid");
    measurement_builder
        .measure(vec![0], vec![0])
        .expect("measurement must be valid");
    let measurement_circuit = measurement_builder
        .build()
        .expect("measurement circuit must be valid");
    assert_eq!(
        run_cuda_density(DensityRequest {
            circuit: &measurement_circuit,
            options: RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            channel_applications: &[],
            output: DensityOutputRequest::DiagonalProbabilities,
            max_memory_bytes: Some(0),
        }),
        Err(CoreError::UnsupportedCapability(
            "density execution does not support mid-circuit measurement"
        ))
    );

    let estimated = estimate_cuda_density_peak_bytes(&circuit, &[], false, 2, 0)
        .expect("small CUDA density estimate must fit host sizing");
    let over_budget = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(estimated - 1),
    };
    assert_eq!(
        run_cuda_density(over_budget),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: estimated,
            limit_bytes: estimated - 1,
        })
    );

    let wide_circuit = CircuitBuilder::new(usize::BITS as usize / 2)
        .expect("width must fit the statevector index contract")
        .build()
        .expect("empty wide circuit must be valid");
    assert_eq!(
        estimate_cuda_density_peak_bytes(&wide_circuit, &[], false, 0, 0),
        Err(CoreError::ResourceSizeOverflow {
            operation: "CUDA density matrix element count",
        })
    );
}

fn assert_density_results_close(actual: &DensityResult, expected: &DensityResult) {
    let close = |actual: f64, expected: f64| {
        assert!(
            (actual - expected).abs() <= 2.0e-4,
            "actual {actual} differs from expected {expected}"
        );
    };
    close(actual.trace(), expected.trace());
    assert_eq!(
        actual.diagonal_probabilities().map(<[f64]>::len),
        expected.diagonal_probabilities().map(<[f64]>::len)
    );
    if let (Some(actual), Some(expected)) = (
        actual.diagonal_probabilities(),
        expected.diagonal_probabilities(),
    ) {
        for (&actual, &expected) in actual.iter().zip(expected) {
            close(actual, expected);
        }
    }
    assert_eq!(
        actual.pauli_expectations().len(),
        expected.pauli_expectations().len()
    );
    for (&actual, &expected) in actual
        .pauli_expectations()
        .iter()
        .zip(expected.pauli_expectations())
    {
        close(actual, expected);
    }
}

fn amplitude_damping(gamma: f64) -> KrausChannel {
    let survival = (1.0 - gamma).sqrt();
    let decay = gamma.sqrt();
    KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![1.0, 0.0, 0.0, survival], vec![0.0; 4])
                .expect("no-jump operator must be valid"),
            KrausOperator::new(vec![0.0, decay, 0.0, 0.0], vec![0.0; 4])
                .expect("jump operator must be valid"),
        ],
    )
    .expect("amplitude damping channel must be valid")
}

fn bit_flip(probability: f64) -> KrausChannel {
    let identity = (1.0 - probability).sqrt();
    let flip = probability.sqrt();
    KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![identity, 0.0, 0.0, identity], vec![0.0; 4])
                .expect("no-flip operator must be valid"),
            KrausOperator::new(vec![0.0, flip, flip, 0.0], vec![0.0; 4])
                .expect("flip operator must be valid"),
        ],
    )
    .expect("bit-flip channel must be valid")
}

#[test]
#[ignore = "requires CUDA ordinal 0; native complex Kraus execution"]
fn cuda_kraus_transpose_changes_y_not_probabilities() {
    let mut builder = CircuitBuilder::new(1).expect("valid builder");
    builder.h(0).expect("valid H");
    let circuit = builder.build().expect("valid circuit");
    let k = KrausOperator::new(vec![0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0])
        .expect("valid complex operator");
    let channel = KrausChannel::new(vec![0], vec![k]).expect("valid unitary channel");
    let result = run_cuda_density(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[DensityChannelApplication::new(1, &channel)],
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&[vec![(Pauli::Y, 0)]]),
        max_memory_bytes: None,
    })
    .expect("CUDA density must run");
    let probabilities = result.diagonal_probabilities().expect("requested diagonal");
    assert!((result.trace() - 1.0).abs() <= 2.0e-6);
    assert!((probabilities[0] - 0.5).abs() <= 2.0e-6);
    assert!((probabilities[1] - 0.5).abs() <= 2.0e-6);
    let y = result.pauli_expectations()[0];
    assert!((y - 1.0).abs() <= 2.0e-6, "expected Y = +1, got {y}");
}

#[test]
#[ignore = "requires CUDA ordinal 0; native density initialization, gates, reductions, and Kraus execution"]
fn cuda_density_matches_cpu_for_no_noise_and_ordered_kraus_channels() {
    let mut builder = CircuitBuilder::new(2).expect("test circuit builder must be valid");
    builder.h(1).expect("H must be valid");
    builder.s(0).expect("S must be valid");
    builder.cnot(1, 0).expect("CNOT must be valid");
    builder.ry(0, 0.29).expect("RY must be valid");
    builder.rz(1, -0.41).expect("RZ must be valid");
    builder
        .unitary_matrix(
            &[1, 0],
            &[
                1.0_f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[
                0.0_f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .expect("complex two-qubit f32 unitary must be valid");
    let circuit = builder.build().expect("test circuit must be valid");
    let initial_real = [0.5_f32, 0.0, 0.5, 0.0];
    let initial_imag = [0.0_f32, 0.5, 0.0, 0.5];
    let terms = vec![
        vec![(Pauli::Y, 0)],
        vec![(Pauli::X, 1)],
        vec![(Pauli::Y, 0), (Pauli::Z, 1)],
        vec![],
    ];
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &initial_real,
            im: &initial_imag,
        },
    };
    let no_noise = || DensityRequest {
        circuit: &circuit,
        options,
        channel_applications: &[],
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
        max_memory_bytes: None,
    };
    let expected = run_cpu_density(no_noise()).expect("CPU no-noise reference must run");
    let actual = run_cuda_density(no_noise()).expect("CUDA no-noise density request must run");
    assert_density_results_close(&actual, &expected);

    let mut one_qubit_builder = CircuitBuilder::new(1).expect("test circuit builder must be valid");
    one_qubit_builder.x(0).expect("X must be valid");
    let one_qubit = one_qubit_builder
        .build()
        .expect("test circuit must be valid");
    let damping = amplitude_damping(0.25);
    let flip = bit_flip(0.4);
    let damping_then_flip = [
        DensityChannelApplication::new(1, &damping),
        DensityChannelApplication::new(1, &flip),
    ];
    let flip_then_damping = [
        DensityChannelApplication::new(1, &flip),
        DensityChannelApplication::new(1, &damping),
    ];
    let channel_terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
        vec![],
    ];
    let channel_options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(0),
    };
    for (applications, expected_probabilities, expected_z) in [
        (&damping_then_flip[..], [0.45, 0.55], -0.1),
        (&flip_then_damping[..], [0.55, 0.45], 0.1),
    ] {
        let request = || DensityRequest {
            circuit: &one_qubit,
            options: channel_options,
            channel_applications: applications,
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&channel_terms),
            max_memory_bytes: None,
        };
        let expected = run_cpu_density(request()).expect("CPU Kraus reference must run");
        let actual = run_cuda_density(request()).expect("CUDA Kraus request must run");
        assert_density_results_close(&actual, &expected);
        for (&actual, &expected) in actual
            .diagonal_probabilities()
            .expect("requested probabilities must be returned")
            .iter()
            .zip(expected_probabilities.iter())
        {
            assert!((actual - expected).abs() <= 2.0e-4);
        }
        assert!((actual.pauli_expectations()[2] - expected_z).abs() <= 2.0e-4);
    }

    let phase_channel = KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0])
                .expect("complex phase operator must be valid"),
        ],
    )
    .expect("phase channel must be trace preserving");
    let phase_applications = [DensityChannelApplication::new(0, &phase_channel)];
    let phase_circuit = CircuitBuilder::new(1)
        .expect("test circuit builder must be valid")
        .build()
        .expect("test circuit must be valid");
    let amplitude = std::f32::consts::FRAC_1_SQRT_2;
    let phase_initial_real = [amplitude, amplitude];
    let phase_initial_imag = [0.0_f32; 2];
    let phase_terms = vec![vec![(Pauli::X, 0)], vec![(Pauli::Y, 0)]];
    let phase_options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &phase_initial_real,
            im: &phase_initial_imag,
        },
    };
    let phase_request = || DensityRequest {
        circuit: &phase_circuit,
        options: phase_options,
        channel_applications: &phase_applications,
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&phase_terms),
        max_memory_bytes: None,
    };
    let phase_cpu = run_cpu_density(phase_request()).expect("CPU complex Kraus reference must run");
    let phase_cuda =
        run_cuda_density(phase_request()).expect("CUDA complex Kraus request must run");
    assert_density_results_close(&phase_cuda, &phase_cpu);
    assert!((phase_cuda.pauli_expectations()[0]).abs() <= 2.0e-4);
    assert!((phase_cuda.pauli_expectations()[1] - 1.0).abs() <= 2.0e-4);
}

#[path = "support/gpu_shots.rs"]
mod gpu_shots;

#[test]
#[ignore = "requires CUDA ordinal 0"]
fn cuda_partial_batch_preserves_rng_and_dense_output() -> Result<(), CoreError> {
    gpu_shots::check_partial_batch(run_cuda_shots)
}
