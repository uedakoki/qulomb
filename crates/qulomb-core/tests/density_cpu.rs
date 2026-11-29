#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::Pauli,
    simulator::{
        density::{
            estimate_cpu_peak_bytes, run_cpu, validate_kraus_channel_values,
            DensityChannelApplication, DensityOutputRequest, DensityRequest, KrausChannel,
            KrausOperator,
        },
        InitialState, RunOptions,
    },
    statevector::Precision,
};

fn empty_circuit(n_qubits: usize) -> Circuit {
    CircuitBuilder::new(n_qubits).unwrap().build().unwrap()
}

fn amplitude_damping(gamma: f64, quantize_f32: bool) -> KrausChannel {
    let survival = (1.0 - gamma).sqrt();
    let decay = gamma.sqrt();
    let quantize = |value: f64| {
        if quantize_f32 {
            f64::from(value as f32)
        } else {
            value
        }
    };
    let no_jump =
        KrausOperator::new(vec![1.0, 0.0, 0.0, quantize(survival)], vec![0.0; 4]).unwrap();
    let jump = KrausOperator::new(vec![0.0, quantize(decay), 0.0, 0.0], vec![0.0; 4]).unwrap();
    KrausChannel::new(vec![0], vec![no_jump, jump]).unwrap()
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual} differs from expected {expected}"
    );
}

#[test]
fn cpu_f32_density_matches_amplitude_damping_reference() {
    let circuit = empty_circuit(1);
    let channel = amplitude_damping(0.5, false);
    let applications = [DensityChannelApplication::new(0, &channel)];
    let scale = std::f32::consts::FRAC_1_SQRT_2;
    let initial_re = [scale, scale];
    let initial_im = [0.0_f32; 2];
    let terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
        vec![],
    ];

    let result = run_cpu(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &initial_re,
                im: &initial_im,
            },
        },
        channel_applications: &applications,
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
        max_memory_bytes: None,
    })
    .unwrap();

    let probabilities = result.diagonal_probabilities().unwrap();
    assert_close(probabilities[0], 0.75, 2.0e-6);
    assert_close(probabilities[1], 0.25, 2.0e-6);
    assert_close(result.trace(), 1.0, 2.0e-6);
    assert_close(
        result.pauli_expectations()[0],
        std::f64::consts::FRAC_1_SQRT_2,
        2.0e-6,
    );
    assert_close(result.pauli_expectations()[1], 0.0, 2.0e-6);
    assert_close(result.pauli_expectations()[2], 0.5, 2.0e-6);
    assert_close(result.pauli_expectations()[3], 1.0, 2.0e-6);
    assert_eq!(initial_re, [scale, scale]);
    assert_eq!(initial_im, [0.0; 2]);
}

#[test]
fn cpu_f64_density_matches_amplitude_damping_reference() {
    let circuit = empty_circuit(1);
    let channel = amplitude_damping(0.5, false);
    let applications = [DensityChannelApplication::new(0, &channel)];
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    let initial_re = [scale, scale];
    let initial_im = [0.0_f64; 2];
    let terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
        vec![],
    ];

    let result = run_cpu(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &initial_re,
                im: &initial_im,
            },
        },
        channel_applications: &applications,
        output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
        max_memory_bytes: None,
    })
    .unwrap();

    let probabilities = result.diagonal_probabilities().unwrap();
    assert_close(probabilities[0], 0.75, 1.0e-12);
    assert_close(probabilities[1], 0.25, 1.0e-12);
    assert_close(result.trace(), 1.0, 1.0e-12);
    assert_close(
        result.pauli_expectations()[0],
        std::f64::consts::FRAC_1_SQRT_2,
        1.0e-12,
    );
    assert_close(result.pauli_expectations()[1], 0.0, 1.0e-12);
    assert_close(result.pauli_expectations()[2], 0.5, 1.0e-12);
    assert_close(result.pauli_expectations()[3], 1.0, 1.0e-12);
}

#[test]
fn density_channel_schedule_applies_at_the_requested_gate_boundary() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.x(0).unwrap();
    let circuit = builder.build().unwrap();
    let channel = amplitude_damping(0.25, false);
    let before_gate = [DensityChannelApplication::new(0, &channel)];
    let after_gate = [DensityChannelApplication::new(1, &channel)];
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };

    let before = run_cpu(DensityRequest {
        circuit: &circuit,
        options,
        channel_applications: &before_gate,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: None,
    })
    .unwrap();
    let after = run_cpu(DensityRequest {
        circuit: &circuit,
        options,
        channel_applications: &after_gate,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: None,
    })
    .unwrap();

    assert_eq!(before.diagonal_probabilities().unwrap(), &[0.0, 1.0]);
    assert_close(after.diagonal_probabilities().unwrap()[0], 0.25, 1.0e-12);
    assert_close(after.diagonal_probabilities().unwrap()[1], 0.75, 1.0e-12);
}

#[test]
fn density_hadamard_preserves_the_expected_coherence() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let terms = vec![
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
    ];
    for precision in [Precision::F32, Precision::F64] {
        let result = run_cpu(DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            channel_applications: &[],
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
            max_memory_bytes: None,
        })
        .unwrap();
        let tolerance = match precision {
            Precision::F32 => 2.0e-6,
            Precision::F64 => 1.0e-12,
        };
        assert_close(result.diagonal_probabilities().unwrap()[0], 0.5, tolerance);
        assert_close(result.diagonal_probabilities().unwrap()[1], 0.5, tolerance);
        assert_close(result.trace(), 1.0, tolerance);
        assert_close(result.pauli_expectations()[0], 1.0, tolerance);
        assert_close(result.pauli_expectations()[1], 0.0, tolerance);
        assert_close(result.pauli_expectations()[2], 0.0, tolerance);
    }
}

#[test]
fn borrowed_kraus_validator_reads_interleaved_values_and_rejects_bad_payloads() {
    let operators = [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, (1.0_f64 - 0.25).sqrt(), 0.0],
        [0.0, 0.0, 0.25_f64.sqrt(), 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    let targets = [0];
    assert!(validate_kraus_channel_values(
        1,
        &targets,
        2,
        2,
        Precision::F64,
        |operator, row, column| {
            let offset = (row * 2 + column) * 2;
            (operators[operator][offset], operators[operator][offset + 1])
        },
    )
    .is_ok());
    assert!(matches!(
        validate_kraus_channel_values(1, &targets, 2, 4, Precision::F64, |_, _, _| (0.0, 0.0)),
        Err(CoreError::InvalidInput(_))
    ));
    assert!(matches!(
        validate_kraus_channel_values(1, &targets, 1, 2, Precision::F32, |_, row, column| {
            if row == 0 && column == 0 {
                (f64::MAX, 0.0)
            } else {
                (0.0, 0.0)
            }
        }),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn metadata_peak_estimate_matches_native_budget_for_channels() {
    let circuit = empty_circuit(1);
    let estimate = estimate_cpu_peak_bytes(&circuit, Precision::F64, 1, 2, 0).unwrap();
    assert_eq!(estimate, 192);

    let channel = amplitude_damping(0.5, false);
    let applications = [DensityChannelApplication::new(0, &channel)];
    let request = |max_memory_bytes| DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        },
        channel_applications: &applications,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes,
    };
    assert_eq!(
        run_cpu(request(Some(estimate - 1))),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: estimate,
            limit_bytes: estimate - 1,
        })
    );
}

#[test]
fn density_channel_trace_preservation_uses_the_requested_precision() {
    let circuit = empty_circuit(1);
    let quantized_channel = amplitude_damping(0.37, true);
    let applications = [DensityChannelApplication::new(0, &quantized_channel)];
    let f32 = run_cpu(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &applications,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: None,
    });
    assert!(f32.is_ok());

    let f64 = run_cpu(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        },
        channel_applications: &applications,
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: None,
    });
    assert!(matches!(f64, Err(CoreError::InvalidInput(_))));
}

#[test]
fn density_budget_rejects_before_state_allocation_and_invalid_input_wins() {
    let circuit = empty_circuit(1);
    let request = |max_memory_bytes| DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes,
    };
    assert_eq!(
        run_cpu(request(Some(47))),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: 48,
            limit_bytes: 47,
        })
    );
    assert!(run_cpu(request(Some(48))).is_ok());

    let malformed_re = [1.0_f32];
    let malformed_im = [0.0_f32];
    let malformed = DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &malformed_re,
                im: &malformed_im,
            },
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: Some(0),
    };
    assert!(matches!(
        run_cpu(malformed),
        Err(CoreError::InvalidInput(_))
    ));
}

#[test]
fn density_sizing_reports_overflow_without_allocating() {
    let circuit = empty_circuit(32);
    let result = run_cpu(DensityRequest {
        circuit: &circuit,
        options: RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
        channel_applications: &[],
        output: DensityOutputRequest::DiagonalProbabilities,
        max_memory_bytes: None,
    });
    assert_eq!(
        result,
        Err(CoreError::ResourceSizeOverflow {
            operation: "density matrix element count",
        })
    );
}

#[test]
fn invalid_kraus_input_is_rejected_before_execution() {
    assert!(matches!(
        KrausOperator::new(vec![1.0, 0.0, 0.0], vec![0.0; 3]),
        Err(CoreError::InvalidInput(_))
    ));

    let non_trace_preserving = KrausChannel::new(
        vec![0],
        vec![KrausOperator::new(vec![1.0, 0.0, 0.0, 0.5], vec![0.0; 4]).unwrap()],
    )
    .unwrap();
    let circuit = empty_circuit(1);
    let applications = [DensityChannelApplication::new(0, &non_trace_preserving)];
    assert!(matches!(
        run_cpu(DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision: Precision::F64,
                initial_state: InitialState::Zero,
            },
            channel_applications: &applications,
            output: DensityOutputRequest::DiagonalProbabilities,
            max_memory_bytes: Some(0),
        }),
        Err(CoreError::InvalidInput(_))
    ));
}
