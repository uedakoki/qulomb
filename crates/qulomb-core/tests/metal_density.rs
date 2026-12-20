#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::{Pauli, SingleQubitMatrixF64},
    simulator::{
        density::{
            estimate_metal_density_peak_bytes, run_cpu, DensityChannelApplication,
            DensityOutputRequest, DensityRequest, DensityResult, KrausChannel, KrausOperator,
        },
        metal, InitialState, RunOptions,
    },
    statevector::Precision,
};

fn empty_circuit(n_qubits: usize) -> Circuit {
    CircuitBuilder::new(n_qubits).unwrap().build().unwrap()
}

fn single_qubit_x_unitary_circuit() -> Circuit {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder
        .unitary_matrix(&[0], &[0.0, 1.0, 1.0, 0.0], &[0.0; 4])
        .unwrap();
    builder.build().unwrap()
}

fn two_qubit_pauli_rotation_circuit(angle: f64) -> Circuit {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder
        .pauli_rotation(vec![0, 1], vec![Pauli::X, Pauli::Y], angle)
        .unwrap();
    builder.build().unwrap()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual} differs from expected {expected}"
    );
}

fn assert_results_close(actual: &DensityResult, expected: &DensityResult, tolerance: f64) {
    assert_close(actual.trace(), expected.trace(), tolerance);
    match (
        actual.diagonal_probabilities(),
        expected.diagonal_probabilities(),
    ) {
        (Some(actual), Some(expected)) => {
            assert_eq!(actual.len(), expected.len());
            for (&actual, &expected) in actual.iter().zip(expected) {
                assert_close(actual, expected, tolerance);
            }
        }
        (None, None) => {}
        _ => panic!("CPU and Metal probability outputs differ"),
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
        assert_close(actual, expected, tolerance);
    }
}

fn run_cpu_and_metal<'a>(
    circuit: &'a Circuit,
    options: RunOptions<'a>,
    channel_applications: &'a [DensityChannelApplication<'a>],
    output: DensityOutputRequest<'a>,
) -> (DensityResult, DensityResult) {
    let request = || DensityRequest {
        circuit,
        options,
        channel_applications,
        output,
        max_memory_bytes: None,
    };
    let cpu = run_cpu(request()).expect("CPU density reference should succeed");
    let metal = metal::run_density(request()).expect("Metal density execution should succeed");
    assert_results_close(&metal, &cpu, 5.0e-4);
    (cpu, metal)
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_zero_basis_and_pure_initial_diagonal_and_trace() {
    let circuit = empty_circuit(1);

    let (zero_cpu, zero_metal) = run_cpu_and_metal(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        &[],
        DensityOutputRequest::DiagonalProbabilities,
    );
    for result in [&zero_cpu, &zero_metal] {
        assert_eq!(result.diagonal_probabilities().unwrap(), &[1.0, 0.0]);
        assert_close(result.trace(), 1.0, 1.0e-5);
    }

    let (basis_cpu, basis_metal) = run_cpu_and_metal(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(1),
        },
        &[],
        DensityOutputRequest::DiagonalProbabilities,
    );
    for result in [&basis_cpu, &basis_metal] {
        assert_eq!(result.diagonal_probabilities().unwrap(), &[0.0, 1.0]);
        assert_close(result.trace(), 1.0, 1.0e-5);
    }

    let scale = std::f32::consts::FRAC_1_SQRT_2;
    let re = [scale, 0.0];
    let im = [0.0, scale];
    let (pure_cpu, pure_metal) = run_cpu_and_metal(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
        &[],
        DensityOutputRequest::DiagonalProbabilities,
    );
    for result in [&pure_cpu, &pure_metal] {
        for &probability in result.diagonal_probabilities().unwrap() {
            assert_close(probability, 0.5, 1.0e-5);
        }
        assert_close(result.trace(), 1.0, 1.0e-5);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_complex_initial_state_matches_analytic_y_and_multi_pauli_values() {
    let circuit = empty_circuit(2);
    // |+> on qubit 1 tensored with (|0> + i|1>)/sqrt(2) on qubit 0.
    let re = [0.5_f32, 0.0, 0.5, 0.0];
    let im = [0.0_f32, 0.5, 0.0, 0.5];
    let initial_re = re;
    let initial_im = im;
    let terms = vec![
        vec![(Pauli::Y, 0)],
        vec![(Pauli::X, 1)],
        vec![(Pauli::Y, 0), (Pauli::X, 1)],
        vec![],
        vec![(Pauli::Z, 0)],
    ];
    let (cpu, metal) = run_cpu_and_metal(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
        &[],
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
    );

    for result in [&cpu, &metal] {
        assert_eq!(result.diagonal_probabilities().unwrap(), &[0.25; 4]);
        assert_close(result.trace(), 1.0, 1.0e-5);
        for (&actual, &expected) in result
            .pauli_expectations()
            .iter()
            .zip([1.0, 1.0, 1.0, 1.0, 0.0].iter())
        {
            assert_close(actual, expected, 1.0e-5);
        }
    }
    assert_eq!(re, initial_re);
    assert_eq!(im, initial_im);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_complex_controlled_and_reversed_target_unitary_match_cpu() {
    let angle = 0.37_f32;
    let (sin, cos) = angle.sin_cos();
    let controlled = SingleQubitMatrixF64 {
        re: [
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
        ],
        im: [
            0.0,
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
            0.0,
        ],
    };
    let re = [0.5_f32, 0.0, -0.5, 0.0];
    let im = [0.0_f32, 0.5, 0.0, 0.5];
    let terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 1)],
        vec![(Pauli::Y, 0), (Pauli::X, 1)],
        vec![],
    ];
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.ry(1, 0.31).unwrap();
    builder.s(0).unwrap();
    builder.cnot(0, 1).unwrap();
    builder.multi_controlled(vec![1], 0, controlled).unwrap();

    // Local bit 0 is circuit qubit 1 and local bit 1 is circuit qubit 0.
    // This is a controlled-X in that reversed target order with complex phases.
    let unitary_re = [
        cos, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, cos, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    let unitary_im = [
        sin, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -sin, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    builder
        .unitary_matrix(&[1, 0], &unitary_re, &unitary_im)
        .unwrap();
    let circuit = builder.build().unwrap();

    let (cpu, metal) = run_cpu_and_metal(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
        &[],
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
    );

    for result in [&cpu, &metal] {
        assert_close(result.trace(), 1.0, 1.0e-5);
        assert_close(
            result.diagonal_probabilities().unwrap().iter().sum(),
            1.0,
            1.0e-5,
        );
        assert_close(*result.pauli_expectations().get(3).unwrap(), 1.0, 1.0e-5);
    }

    let mut controlled_builder = CircuitBuilder::new(2).unwrap();
    controlled_builder
        .multi_controlled(vec![1], 0, controlled)
        .unwrap();
    let controlled_circuit = controlled_builder.build().unwrap();
    let controlled_terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 1)],
        vec![],
    ];
    let (controlled_cpu, controlled_metal) = run_cpu_and_metal(
        &controlled_circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(2),
        },
        &[],
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(&controlled_terms),
    );
    for result in [&controlled_cpu, &controlled_metal] {
        for (&actual, &expected) in result
            .diagonal_probabilities()
            .unwrap()
            .iter()
            .zip([0.0, 0.0, 0.5, 0.5].iter())
        {
            assert_close(actual, expected, 1.0e-5);
        }
        for (&actual, &expected) in result
            .pauli_expectations()
            .iter()
            .zip([0.0, 1.0, -1.0, 1.0].iter())
        {
            assert_close(actual, expected, 1.0e-5);
        }
    }

    let mut reversed_target_builder = CircuitBuilder::new(2).unwrap();
    reversed_target_builder
        .unitary_matrix(&[1, 0], &unitary_re, &unitary_im)
        .unwrap();
    let reversed_target_circuit = reversed_target_builder.build().unwrap();
    let (reversed_cpu, reversed_metal) = run_cpu_and_metal(
        &reversed_target_circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(2),
        },
        &[],
        DensityOutputRequest::DiagonalProbabilities,
    );
    for result in [&reversed_cpu, &reversed_metal] {
        assert_eq!(
            result.diagonal_probabilities().unwrap(),
            &[0.0, 0.0, 0.0, 1.0]
        );
        assert_close(result.trace(), 1.0, 1.0e-5);
    }
}

fn metal_density_after_h(channel: &KrausChannel) -> DensityResult {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let terms = [Pauli::X, Pauli::Y, Pauli::Z].map(|p| vec![(p, 0)]);
    metal::run_density(DensityRequest {
        circuit: &builder.build().unwrap(),
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[DensityChannelApplication::new(1, channel)],
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
        max_memory_bytes: None,
    })
    .unwrap()
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_kraus_adjoint() {
    // Apply diag(1, (3+4i)/5) once after H. The trace detects a missing conjugate.
    let k = KrausOperator::new(vec![1.0, 0.0, 0.0, 0.6], vec![0.0, 0.0, 0.0, 0.8]).unwrap();
    let channel = KrausChannel::new(vec![0], vec![k]).unwrap();
    let result = metal_density_after_h(&channel);
    assert_close(result.trace(), 1.0, 1.0e-5);
    let diagonal = result.diagonal_probabilities().unwrap();
    assert_eq!(diagonal.len(), 2);
    for &p in diagonal {
        assert_close(p, 0.5, 1.0e-5);
    }
    assert_eq!(result.pauli_expectations().len(), 3);
    for (&value, expected) in result.pauli_expectations().iter().zip([0.6, 0.8, 0.0]) {
        assert_close(value, expected, 1.0e-5);
    }
}

fn amplitude_damping(gamma: f64) -> KrausChannel {
    let survival = (1.0 - gamma).sqrt();
    let decay = gamma.sqrt();
    KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![1.0, 0.0, 0.0, survival], vec![0.0; 4]).unwrap(),
            KrausOperator::new(vec![0.0, decay, 0.0, 0.0], vec![0.0; 4]).unwrap(),
        ],
    )
    .unwrap()
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_kraus_representation() {
    // Mix the two damping operators with [[3,4i],[4i,3]] / 5.
    let mixed = KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![0.6, 0.0, 0.0, 0.36], vec![0.0, 0.64, 0.0, 0.0]).unwrap(),
            KrausOperator::new(vec![0.0, 0.48, 0.0, 0.0], vec![0.8, 0.0, 0.0, 0.48]).unwrap(),
        ],
    )
    .unwrap();
    for channel in [amplitude_damping(0.64), mixed] {
        let result = metal_density_after_h(&channel);
        assert_close(result.trace(), 1.0, 1.0e-5);
        let diagonal = result.diagonal_probabilities().unwrap();
        assert_eq!(diagonal.len(), 2);
        assert_close(diagonal[0], 41.0 / 50.0, 1.0e-5);
        assert_close(diagonal[1], 9.0 / 50.0, 1.0e-5);
        let xyz = result.pauli_expectations();
        assert_eq!(xyz.len(), 3);
        assert_close(xyz[0], 3.0 / 5.0, 1.0e-5);
        assert_close(xyz[2], 16.0 / 25.0, 1.0e-5);
        assert_close(xyz[1], 0.0, 1.0e-5);
    }
}

fn bit_flip(probability: f64) -> KrausChannel {
    let identity = (1.0 - probability).sqrt();
    let flip = probability.sqrt();
    KrausChannel::new(
        vec![0],
        vec![
            KrausOperator::new(vec![identity, 0.0, 0.0, identity], vec![0.0; 4]).unwrap(),
            KrausOperator::new(vec![0.0, flip, flip, 0.0], vec![0.0; 4]).unwrap(),
        ],
    )
    .unwrap()
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_applies_ordered_two_operator_channels_with_analytic_results() {
    let circuit = empty_circuit(1);
    let damping = amplitude_damping(0.25);
    let flip = bit_flip(0.4);
    let damping_then_flip = [
        DensityChannelApplication::new(0, &damping),
        DensityChannelApplication::new(0, &flip),
    ];
    let flip_then_damping = [
        DensityChannelApplication::new(0, &flip),
        DensityChannelApplication::new(0, &damping),
    ];
    let terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
        vec![],
    ];
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(1),
    };

    let (cpu, metal) = run_cpu_and_metal(
        &circuit,
        options,
        &damping_then_flip,
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
    );
    for result in [&cpu, &metal] {
        assert_close(result.diagonal_probabilities().unwrap()[0], 0.45, 1.0e-5);
        assert_close(result.diagonal_probabilities().unwrap()[1], 0.55, 1.0e-5);
        assert_close(result.trace(), 1.0, 1.0e-5);
        for (&actual, &expected) in result
            .pauli_expectations()
            .iter()
            .zip([0.0, 0.0, -0.1, 1.0].iter())
        {
            assert_close(actual, expected, 1.0e-5);
        }
    }

    let (cpu, metal) = run_cpu_and_metal(
        &circuit,
        options,
        &flip_then_damping,
        DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
    );
    for result in [&cpu, &metal] {
        assert_close(result.diagonal_probabilities().unwrap()[0], 0.55, 1.0e-5);
        assert_close(result.diagonal_probabilities().unwrap()[1], 0.45, 1.0e-5);
        assert_close(result.trace(), 1.0, 1.0e-5);
        for (&actual, &expected) in result
            .pauli_expectations()
            .iter()
            .zip([0.0, 0.0, 0.1, 1.0].iter())
        {
            assert_close(actual, expected, 1.0e-5);
        }
    }
}

#[test]
fn metal_density_precedence_and_budget_errors_do_not_require_a_device() {
    let circuit = empty_circuit(1);
    let f64_request = DensityRequest {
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
        metal::run_density(f64_request),
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        )),
    );

    let estimate = estimate_metal_density_peak_bytes(&circuit, &[], false, 2, 0).unwrap();
    let budget_request = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(estimate - 1),
    };
    assert_eq!(
        metal::run_density(budget_request),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: estimate,
            limit_bytes: estimate - 1,
        }),
    );
}

#[test]
fn metal_density_two_qubit_output_budget_matches_live_peak() {
    let circuit = empty_circuit(2);
    let request = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(3),
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        // The 128-byte matrix (two f32 planes) and workspace coexist at 256 bytes.
        max_memory_bytes: Some(255),
    };

    assert_eq!(
        metal::run_density(request),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: 256,
            limit_bytes: 255,
        }),
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_two_qubit_output_succeeds_at_live_peak_budget() {
    let circuit = empty_circuit(2);
    let result = metal::run_density(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(3),
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(256),
    })
    .expect("the exact live-buffer budget should allow the Metal output");

    assert_eq!(
        result.diagonal_probabilities().unwrap(),
        &[0.0, 0.0, 0.0, 1.0]
    );
    assert_close(result.trace(), 1.0, 1.0e-5);
}

#[test]
fn metal_density_unitary_budget_includes_address_lanes() {
    let circuit = single_qubit_x_unitary_circuit();
    let request = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        // 64 state/workspace + 80 host/device upload + 8 address-lane bytes.
        max_memory_bytes: Some(151),
    };

    assert_eq!(
        metal::run_density(request),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: 152,
            limit_bytes: 151,
        }),
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_unitary_succeeds_at_address_lane_budget() {
    let circuit = single_qubit_x_unitary_circuit();
    let result = metal::run_density(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(152),
    })
    .expect("the address-lane-inclusive budget should allow the Metal unitary");

    assert_eq!(result.diagonal_probabilities().unwrap(), &[0.0, 1.0]);
    assert_close(result.trace(), 1.0, 1.0e-5);
}

#[test]
fn metal_density_pauli_rotation_budget_includes_target_lanes() {
    let circuit = two_qubit_pauli_rotation_circuit(0.3);
    let terms = [vec![(Pauli::Z, 0)]];
    let request = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::PauliExpectations(&terms),
        // 256 state/workspace + 16 address-lane + 8 host expectation bytes.
        max_memory_bytes: Some(279),
    };

    assert_eq!(
        metal::run_density(request),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: 280,
            limit_bytes: 279,
        }),
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_density_pauli_rotation_succeeds_at_target_lane_budget() {
    let angle = 0.3;
    let circuit = two_qubit_pauli_rotation_circuit(angle);
    let terms = [vec![(Pauli::Z, 0)]];
    let result = metal::run_density(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::PauliExpectations(&terms),
        max_memory_bytes: Some(280),
    })
    .expect("the target-lane-inclusive budget should allow the Metal rotation");

    assert_close(result.trace(), 1.0, 1.0e-5);
    assert_close(result.pauli_expectations()[0], angle.cos(), 1.0e-5);
}

#[test]
fn metal_density_rejects_non_trace_preserving_kraus_before_budget() {
    let circuit = empty_circuit(1);
    let invalid_channel = KrausChannel::new(
        vec![0],
        vec![KrausOperator::new(vec![1.0, 0.0, 0.0, 0.5], vec![0.0; 4]).unwrap()],
    )
    .unwrap();
    let applications = [DensityChannelApplication::new(0, &invalid_channel)];
    let request = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &applications,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(0),
    };

    assert_eq!(
        metal::run_density(request),
        Err(CoreError::InvalidInput(
            "Kraus operators must be trace-preserving at the requested precision",
        )),
    );
}

#[test]
fn metal_density_sizing_overflow_is_reported_without_allocating() {
    let circuit = empty_circuit(32);
    assert_eq!(
        estimate_metal_density_peak_bytes(&circuit, &[], false, 0, 0),
        Err(CoreError::ResourceSizeOverflow {
            operation: "Metal density matrix bytes",
        }),
    );
}
