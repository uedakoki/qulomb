#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::Pauli,
    simulator::{
        cpu::run_with_options,
        density::{
            estimate_cpu_peak_bytes, run_cpu, validate_kraus_channel_values,
            DensityChannelApplication, DensityOutputRequest, DensityRequest, KrausChannel,
            KrausOperator,
        },
        trajectory::{run_cpu as run_trajectory, StochasticApplication, StochasticRequest},
        InitialState, RunOptions,
    },
    statevector::{Precision, StateVectorParts},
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
fn ordered_channels_preserve_phase_and_the_trajectory_distribution() {
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.x(2).unwrap();
    builder.h(1).unwrap();
    builder.s(1).unwrap();
    builder.cnot(1, 0).unwrap();
    let circuit = builder.build().unwrap();

    let half = std::f64::consts::FRAC_1_SQRT_2;
    let mut identity = vec![0.0; 16];
    let mut controlled = vec![0.0; 16];
    for column in 0..4 {
        identity[column * 4 + column] = half;
        let row = if column & 1 == 1 { column ^ 2 } else { column };
        controlled[row * 4 + column] = half;
    }
    let mix = KrausChannel::new(
        vec![2, 0],
        vec![
            KrausOperator::new(identity, vec![0.0; 16]).unwrap(),
            KrausOperator::new(controlled, vec![0.0; 16]).unwrap(),
        ],
    )
    .unwrap();
    let damping = amplitude_damping(0.5, false);
    let phase = KrausChannel::new(
        vec![1],
        vec![KrausOperator::new(vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]).unwrap()],
    )
    .unwrap();
    let applications = [
        DensityChannelApplication::new(3, &mix),
        DensityChannelApplication::new(3, &damping),
        DensityChannelApplication::new(4, &phase),
    ];

    let trajectory_applications = [
        StochasticApplication::new(3, &mix),
        StochasticApplication::new(3, &damping),
        StochasticApplication::new(4, &phase),
    ];

    // Toggle q0 with probability 1/2 and then leave it excited with
    // probability 1/4. CNOT entangles each branch with the complex q1
    // spectator; the final phase turns both pairs into relative-minus states.
    let expected = [0.0, 0.0, 0.0, 0.0, 0.375, 0.125, 0.125, 0.375];
    let terms = vec![
        vec![(Pauli::X, 0), (Pauli::X, 1)],
        vec![(Pauli::Z, 0), (Pauli::Z, 1)],
        vec![(Pauli::Z, 2)],
    ];
    for (precision, tol) in [(Precision::F32, 2e-6), (Precision::F64, 1e-12)] {
        let peak = estimate_cpu_peak_bytes(&circuit, precision, 2, 8, terms.len()).unwrap();
        let output = run_cpu(DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            channel_applications: &applications,
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
            max_memory_bytes: Some(peak),
        })
        .unwrap();
        assert_close(output.trace(), 1.0, tol);
        let probabilities = output.diagonal_probabilities().unwrap();
        assert_eq!(probabilities.len(), expected.len());
        for (&actual, expected) in probabilities.iter().zip(expected) {
            assert_close(actual, expected, tol);
        }
        let expectations = output.pauli_expectations();
        assert_eq!(expectations.len(), terms.len());
        for (&actual, expected) in expectations.iter().zip([-1.0, 0.5, -1.0]) {
            assert_close(actual, expected, tol);
        }

        let shots = 4096;
        let samples = run_trajectory(StochasticRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            applications: &trajectory_applications,
            shots,
            seed: Some(95),
        })
        .unwrap();
        assert_eq!(samples.counts().iter().map(|(_, n)| n).sum::<u64>(), shots);
        assert_eq!(
            samples
                .counts()
                .iter()
                .map(|(key, _)| *key)
                .collect::<Vec<_>>(),
            vec![4, 5, 6, 7]
        );
        for &(key, count) in samples.counts() {
            assert_close(count as f64 / shots as f64, expected[key as usize], 0.025);
        }
    }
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
fn kraus_transpose_changes_y_not_probabilities() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let k = KrausOperator::new(vec![0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0]).unwrap();
    let channel = KrausChannel::new(vec![0], vec![k]).unwrap();
    for (precision, tolerance) in [(Precision::F32, 2.0e-6), (Precision::F64, 1.0e-12)] {
        let result = run_cpu(DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Zero,
            },
            channel_applications: &[DensityChannelApplication::new(1, &channel)],
            output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&[vec![(Pauli::Y, 0)]]),
            max_memory_bytes: None,
        })
        .unwrap();
        let probabilities = result.diagonal_probabilities().unwrap();
        assert_close(result.trace(), 1.0, tolerance);
        assert_close(probabilities[0], 0.5, tolerance);
        assert_close(probabilities[1], 0.5, tolerance);
        assert_close(result.pauli_expectations()[0], 1.0, tolerance);
    }
}

#[test]
fn kraus_mixture_adds_opposite_phases() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let terms = [vec![(Pauli::X, 0)], vec![(Pauli::Y, 0)]];
    let plus = KrausOperator::new(vec![0.6, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.6]).unwrap();
    let minus = KrausOperator::new(vec![0.8, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, -0.8]).unwrap();
    for operators in [vec![plus.clone(), minus.clone()], vec![minus, plus]] {
        let channel = KrausChannel::new(vec![0], operators).unwrap();
        for (precision, tolerance) in [(Precision::F32, 2.0e-6), (Precision::F64, 1.0e-12)] {
            let result = run_cpu(DensityRequest {
                circuit: &circuit,
                options: RunOptions {
                    precision,
                    initial_state: InitialState::Zero,
                },
                channel_applications: &[DensityChannelApplication::new(1, &channel)],
                output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
                max_memory_bytes: None,
            })
            .unwrap();
            let probabilities = result.diagonal_probabilities().unwrap();
            assert_close(result.trace(), 1.0, tolerance);
            assert_close(probabilities[0], 0.5, tolerance);
            assert_close(probabilities[1], 0.5, tolerance);
            assert_close(result.pauli_expectations()[0], 0.0, tolerance);
            assert_close(result.pauli_expectations()[1], -7.0 / 25.0, tolerance);
        }
    }
}

fn phase_circuits() -> [Circuit; 3] {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.h(0).unwrap();
    let plus = builder.build().unwrap();
    builder.global_phase(std::f64::consts::FRAC_PI_2).unwrap();
    let mut relative = CircuitBuilder::new(1).unwrap();
    relative.h(0).unwrap();
    relative.s(0).unwrap();
    [plus, builder.build().unwrap(), relative.build().unwrap()]
}

#[test]
fn statevector_keeps_global_phase() {
    let [plus, global, relative] = phase_circuits();
    let a = std::f64::consts::FRAC_1_SQRT_2;
    for (circuit, expected) in [
        (plus, [(a, 0.0), (a, 0.0)]),
        (global, [(0.0, a), (0.0, a)]),
        (relative, [(a, 0.0), (0.0, a)]),
    ] {
        for (precision, tolerance) in [(Precision::F32, 2.0e-6), (Precision::F64, 1.0e-12)] {
            let options = RunOptions {
                precision,
                initial_state: InitialState::Zero,
            };
            let state = run_with_options(&circuit, options).unwrap();
            assert_eq!(state.precision(), precision);
            assert_eq!(state.len(), expected.len());
            for (i, (real, imag)) in expected.into_iter().enumerate() {
                let (r, j) = match state.parts() {
                    StateVectorParts::F32 { re, im } => (f64::from(re[i]), f64::from(im[i])),
                    StateVectorParts::F64 { re, im } => (re[i], im[i]),
                };
                assert_close(r, real, tolerance);
                assert_close(j, imag, tolerance);
            }
        }
    }
}

#[test]
fn density_cancels_global_phase_but_keeps_relative_phase() {
    let [plus, global, relative] = phase_circuits();
    let terms = [
        vec![(Pauli::X, 0)],
        vec![(Pauli::Y, 0)],
        vec![(Pauli::Z, 0)],
    ];
    for (circuit, x, y) in [(plus, 1.0, 0.0), (global, 1.0, 0.0), (relative, 0.0, 1.0)] {
        for (precision, tolerance) in [(Precision::F32, 2.0e-6), (Precision::F64, 1.0e-12)] {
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
            let probabilities = result.diagonal_probabilities().unwrap();
            assert_close(probabilities[0], 0.5, tolerance);
            assert_close(probabilities[1], 0.5, tolerance);
            assert_close(result.trace(), 1.0, tolerance);
            assert_close(result.pauli_expectations()[0], x, tolerance);
            assert_close(result.pauli_expectations()[1], y, tolerance);
            assert_close(result.pauli_expectations()[2], 0.0, tolerance);
        }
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
fn last_gram_entry_distinguishes_admission_from_raw_trace() {
    let circuit = empty_circuit(3);
    // Nonadjacent reverse targets [2, 0]; local |11> is reached by |101>.
    // Only the last Gram diagonal differs from identity, by about 1.91e-6.
    let gain = 1.0 + f64::from(f32::EPSILON) * 8.0;
    let mut matrix = vec![0.0; 16];
    for (index, value) in [1.0, 1.0, 1.0, gain].into_iter().enumerate() {
        matrix[index * 5] = value;
    }
    let channel = KrausChannel::new(
        vec![2, 0],
        vec![
            KrausOperator::new(matrix, vec![0.0; 16]).unwrap(),
            KrausOperator::new(vec![0.0; 16], vec![0.0; 16]).unwrap(),
        ],
    )
    .unwrap();
    let applications = [DensityChannelApplication::new(0, &channel)];
    let run = |precision| {
        run_cpu(DensityRequest {
            circuit: &circuit,
            options: RunOptions {
                precision,
                initial_state: InitialState::Basis(5),
            },
            channel_applications: &applications,
            output: DensityOutputRequest::DiagonalProbabilities,
            max_memory_bytes: None,
        })
    };
    let result = run(Precision::F32).unwrap();
    let raw = f64::from((gain as f32).powi(2));
    let mut expected = [0.0; 8];
    expected[5] = raw;
    assert_eq!(result.trace(), raw);
    assert_eq!(result.diagonal_probabilities().unwrap(), expected);
    assert_eq!(
        run(Precision::F64),
        Err(CoreError::InvalidInput(
            "Kraus operators must be trace-preserving at the requested precision"
        ))
    );
}

#[test]
fn wide_complex_unitary_preserves_target_order_at_the_live_peak() {
    // On targets [3, 0, 2], the leading block sends |0010> to (|0010> + i|1010>)/sqrt(2).
    let mut real = [0.0; 64];
    let mut imag = [0.0; 64];
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    real[0] = scale;
    real[9] = scale;
    imag[1] = scale;
    imag[8] = scale;
    for row in 2..8 {
        real[row * 9] = 1.0;
    }
    let mut builder = CircuitBuilder::new(4).unwrap();
    builder
        .unitary_matrix_f64(&[3, 0, 2], &real, &imag)
        .unwrap();
    let circuit = builder.build().unwrap();
    let channel = amplitude_damping(0.5, false);
    let applications = [DensityChannelApplication::new(1, &channel)];
    let terms = [vec![(Pauli::Y, 3)]];
    for (precision, bytes, tolerance) in [(Precision::F32, 4, 2e-6), (Precision::F64, 8, 1e-12)] {
        // State, spare channel destination and gate output. Gate coefficients
        // and target masks need more space than the separate Kraus upload.
        let peak = 3 * 16 * 16 * 2 * bytes + 3 * 64 * bytes + 4 * 3 * 4;
        assert_eq!(
            estimate_cpu_peak_bytes(&circuit, precision, 1, 16, 1).unwrap(),
            peak
        );
        let run = |limit| {
            run_cpu(DensityRequest {
                circuit: &circuit,
                options: RunOptions {
                    precision,
                    initial_state: InitialState::Basis(2),
                },
                channel_applications: &applications,
                output: DensityOutputRequest::ProbabilitiesAndPauliExpectations(&terms),
                max_memory_bytes: Some(limit),
            })
        };
        assert_eq!(
            run(peak - 1),
            Err(CoreError::ResourceLimitExceeded {
                requested_bytes: peak,
                limit_bytes: peak - 1
            })
        );
        let result = run(peak).unwrap();
        assert_close(result.trace(), 1.0, tolerance);
        assert_close(result.pauli_expectations()[0], 1.0, tolerance);
        let probabilities = result.diagonal_probabilities().unwrap();
        assert_close(probabilities[2], 0.5, tolerance);
        assert_close(probabilities[10], 0.5, tolerance);
    }
}

#[test]
fn metadata_peak_estimate_matches_native_budget_for_channels() {
    let circuit = empty_circuit(1);
    let estimate = estimate_cpu_peak_bytes(&circuit, Precision::F64, 1, 2, 0).unwrap();
    // Two complex 2x2 matrices, three scalar Kraus planes and one target.
    assert_eq!(estimate, 2 * 4 * 16 + 3 * 4 * 8 + 4);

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
    // Matrix, CubeCL row and host reduction row, then two f64 probabilities.
    let peak = 4 * 8 + 2 * 2 * 4 + 2 * 8;
    assert_eq!(
        run_cpu(request(Some(peak - 1))),
        Err(CoreError::ResourceLimitExceeded {
            requested_bytes: peak,
            limit_bytes: peak - 1,
        })
    );
    assert!(run_cpu(request(Some(peak))).is_ok());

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
