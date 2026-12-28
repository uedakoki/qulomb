#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::SingleQubitMatrixF64,
    simulator::cpu::{
        general_pauli_expectations_with_options, multi_term_z_expectations_with_options,
        prepare_state, run, run_shots, run_unfused_with_options, run_with_options,
        sample_compact_counts_with_metrics, sample_counts_with_metrics,
        single_term_z_expectation_with_options, InitialState, RunOptions,
    },
    simulator::{
        compact_counts::{decode_dense_sample_counts, encode_dense_sample_counts},
        Pauli,
    },
    statevector::{Precision, StateVector, StateVectorParts},
};

fn empty_circuit(n_qubits: usize) -> Circuit {
    CircuitBuilder::new(n_qubits).unwrap().build().unwrap()
}

fn f32_parts(state: &StateVector) -> (&[f32], &[f32]) {
    match state.parts() {
        StateVectorParts::F32 { re, im } => (re, im),
        StateVectorParts::F64 { .. } => panic!("test requires f32 statevector"),
    }
}

fn assert_expectations_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= tolerance);
    }
}

fn assert_cpu_prepared_metrics(
    result: &qulomb_core::simulator::PreparedReductionResult,
    dispatches: usize,
    temporary_bytes: usize,
) {
    assert_eq!(result.host_device_transfer_seconds, 0.0);
    assert_eq!(result.host_device_transfer_bytes, 0);
    assert_eq!(result.reduction_dispatch_count, dispatches);
    assert_eq!(result.temporary_buffer_bytes, temporary_bytes);
}

#[test]
fn prepared_cpu_state_reuses_one_handle_without_readback_and_closes_idempotently() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    builder.cnot(0, 1).unwrap();
    let circuit = builder.build().unwrap();
    let mut prepared = prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(1),
        },
        true,
    )
    .unwrap();

    let accounting = prepared.accounting().unwrap();
    assert_eq!(accounting.estimated_readback_bytes, 0);
    assert_eq!(accounting.actual_readback_bytes, 0);
    assert_eq!(accounting.host_device_transfer_seconds, 0.0);
    prepared.run_no_readback().unwrap();
    prepared.run_no_readback().unwrap();
    prepared.dispose().unwrap();
    prepared.dispose().unwrap();
    assert_eq!(
        prepared.run_no_readback(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    );
    assert_eq!(
        prepared.accounting(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    );
}

#[test]
fn prepared_cpu_f64_state_reuses_one_handle_without_readback() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.x(0).unwrap();
    let circuit = builder.build().unwrap();
    let prepared = prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(1),
        },
        true,
    )
    .unwrap();
    assert_eq!(prepared.accounting().unwrap().actual_readback_bytes, 0);
    prepared.run_no_readback().unwrap();
    prepared.run_no_readback().unwrap();
}

#[test]
fn concurrent_cpu_runs_preserve_gate_order_and_independent_prepared_states() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    for _ in 0..64 {
        builder.cnot(0, 1).unwrap();
        builder.cnot(1, 0).unwrap();
    }
    let circuit = builder.build().unwrap();
    let inputs = [(1, 2, [1.0, -1.0]), (2, 3, [-1.0, -1.0])];
    let start = std::sync::Barrier::new(inputs.len());
    for precision in [Precision::F32, Precision::F64] {
        std::thread::scope(|scope| {
            for (basis, output, expected_z) in inputs {
                let circuit = &circuit;
                let start = &start;
                scope.spawn(move || {
                    let options = RunOptions {
                        precision,
                        initial_state: InitialState::Basis(basis),
                    };
                    start.wait();
                    let state = run_with_options(circuit, options).unwrap();
                    let mut prepared = prepare_state(circuit, options, true).unwrap();
                    let z = prepared
                        .multi_term_z_expectations(&[vec![0], vec![1]])
                        .unwrap();

                    let mut expected = [0.0_f32; 4];
                    expected[output] = 1.0;
                    match precision {
                        Precision::F32 => assert_state_close(&state, &expected, &[0.0; 4]),
                        Precision::F64 => {
                            let (re, im) = f64_parts(&state);
                            assert_eq!(re, expected.map(f64::from));
                            assert_eq!(im, [0.0; 4]);
                        }
                    }
                    assert_eq!(z.values, expected_z);
                });
            }
        });
    }
}

#[test]
fn prepared_cpu_reductions_reuse_basis_state_and_preserve_order() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    builder.cnot(0, 1).unwrap();
    builder.ry(1, 0.37).unwrap();
    let circuit = builder.build().unwrap();
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(1),
    };
    let z_terms = vec![vec![1], vec![0, 1], vec![1]];
    let pauli_terms = vec![
        vec![(Pauli::X, 0), (Pauli::Y, 1)],
        vec![(Pauli::Z, 1)],
        vec![(Pauli::X, 0), (Pauli::Y, 1)],
    ];
    let single_oracle = single_term_z_expectation_with_options(&circuit, &[0], options).unwrap();
    let z_oracle = multi_term_z_expectations_with_options(&circuit, &z_terms, options).unwrap();
    let pauli_oracle =
        general_pauli_expectations_with_options(&circuit, &pauli_terms, options).unwrap();
    let mut prepared = prepare_state(&circuit, options, true).unwrap();

    let first = prepared.single_term_z_expectation(&[0]).unwrap();
    let second = prepared.single_term_z_expectation(&[0]).unwrap();
    assert_expectations_close(&first.values, &[single_oracle], 1e-6);
    assert_expectations_close(&second.values, &[single_oracle], 1e-6);
    assert_cpu_prepared_metrics(&first, 1, 20);
    assert_cpu_prepared_metrics(&second, 1, 20);

    let z = prepared.multi_term_z_expectations(&z_terms).unwrap();
    assert_expectations_close(&z.values, &z_oracle, 1e-6);
    assert_eq!(z.values[0], z.values[2]);
    assert_cpu_prepared_metrics(&z, 1, 20 * z_terms.len());

    let pauli = prepared.general_pauli_expectations(&pauli_terms).unwrap();
    assert_expectations_close(&pauli.values, &pauli_oracle, 1e-6);
    assert_eq!(pauli.values[0], pauli.values[2]);
    assert_cpu_prepared_metrics(&pauli, 1, 20 * pauli_terms.len());

    let accounting = prepared.accounting().unwrap();
    let payload_bytes = (2 + z_terms.len() + pauli_terms.len()) * std::mem::size_of::<f32>();
    assert_eq!(accounting.estimated_readback_bytes, payload_bytes);
    assert_eq!(accounting.actual_readback_bytes, payload_bytes);
    assert_eq!(accounting.host_device_transfer_seconds, 0.0);
}

#[test]
fn prepared_cpu_reductions_reuse_injected_f32_and_f64_states() {
    let circuit = empty_circuit(2);
    // (|01⟩ + i|10⟩)/√2 has opposite X₀Y₁ and Y₀X₁ expectations.
    let norm_f32 = 1.0_f32 / 2.0_f32.sqrt();
    let f32_re = [0.0, norm_f32, 0.0, 0.0];
    let f32_im = [0.0, 0.0, norm_f32, 0.0];
    let f32_options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &f32_re,
            im: &f32_im,
        },
    };
    let z_terms = vec![vec![0], vec![0, 1], vec![0]];
    let pauli_terms = vec![
        vec![(Pauli::X, 0), (Pauli::Y, 1)],
        vec![(Pauli::Y, 0), (Pauli::X, 1)],
        vec![(Pauli::Z, 0), (Pauli::Z, 1)],
        vec![(Pauli::X, 0), (Pauli::Y, 1)],
    ];
    let f32_z_oracle =
        multi_term_z_expectations_with_options(&circuit, &z_terms, f32_options).unwrap();
    let f32_pauli_oracle =
        general_pauli_expectations_with_options(&circuit, &pauli_terms, f32_options).unwrap();
    assert_expectations_close(&f32_pauli_oracle[..2], &[1.0, -1.0], 1e-6);
    let mut f32_prepared = prepare_state(&circuit, f32_options, true).unwrap();
    let f32_z = f32_prepared.multi_term_z_expectations(&z_terms).unwrap();
    let f32_pauli = f32_prepared
        .general_pauli_expectations(&pauli_terms)
        .unwrap();
    assert_expectations_close(&f32_z.values, &f32_z_oracle, 1e-6);
    assert_expectations_close(&f32_pauli.values, &f32_pauli_oracle, 1e-6);

    let norm_f64 = 1.0_f64 / 2.0_f64.sqrt();
    let f64_re = [0.0, norm_f64, 0.0, 0.0];
    let f64_im = [0.0, 0.0, norm_f64, 0.0];
    let f64_options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::F64StateVector {
            re: &f64_re,
            im: &f64_im,
        },
    };
    let f64_single_oracle =
        single_term_z_expectation_with_options(&circuit, &[0], f64_options).unwrap();
    let f64_z_oracle =
        multi_term_z_expectations_with_options(&circuit, &z_terms, f64_options).unwrap();
    let f64_pauli_oracle =
        general_pauli_expectations_with_options(&circuit, &pauli_terms, f64_options).unwrap();
    assert_expectations_close(&f64_pauli_oracle[..2], &[1.0, -1.0], 1e-12);
    let mut f64_prepared = prepare_state(&circuit, f64_options, true).unwrap();
    let f64_single = f64_prepared.single_term_z_expectation(&[0]).unwrap();
    let f64_z = f64_prepared.multi_term_z_expectations(&z_terms).unwrap();
    let f64_pauli = f64_prepared
        .general_pauli_expectations(&pauli_terms)
        .unwrap();
    assert_expectations_close(&f64_single.values, &[f64_single_oracle], 1e-12);
    assert_expectations_close(&f64_z.values, &f64_z_oracle, 1e-12);
    assert_expectations_close(&f64_pauli.values, &f64_pauli_oracle, 1e-12);
    assert_cpu_prepared_metrics(&f64_single, 1, 20);
    assert_cpu_prepared_metrics(&f64_z, 1, 20 * z_terms.len());
    assert_cpu_prepared_metrics(&f64_pauli, 1, 20 * pauli_terms.len());
}

#[test]
fn f32_pauli_z_rounding_bound() {
    let circuit = empty_circuit(1);
    let t = 2.0_f32.powi(-28);
    let unit = f64::from(t) * f64::from(t);
    for k in 0..=3 {
        for m in 4..=7 {
            let options = RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::F32StateVector {
                    re: &[1.0, m as f32 * t],
                    im: &[k as f32 * t, 0.0],
                },
            };
            let values =
                general_pauli_expectations_with_options(&circuit, &[vec![(Pauli::Z, 0)]], options)
                    .unwrap();
            // Compare deficits from 1; the exact expectation need not fit in f64.
            let error = f64::from(m * m - k * k) - (1.0 - values[0]) / unit;
            assert!(error.abs() <= 12.0, "k={k}, m={m}, error={error}");
            if (k, m) == (3, 6) {
                assert_eq!(error, 11.0);
            }
        }
    }
}

#[test]
fn f32_pauli_z_retains_small_term_after_cancellation() {
    let circuit = empty_circuit(2);
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let t = 2.0_f32.powi(-28);
    // The two s² terms cancel exactly; only ±t² remains.
    let unit = 2.0_f64.powi(-56);
    for (re, expected) in [([s, t, 0.0, s], -unit), ([t, s, s, 0.0], unit)] {
        let options = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &re,
                im: &[0.0; 4],
            },
        };
        let values =
            general_pauli_expectations_with_options(&circuit, &[vec![(Pauli::Z, 0)]], options)
                .unwrap();
        assert_eq!(values, [expected]);
    }
}

#[test]
fn prepared_cpu_marginal_probabilities_preserve_subset_order_and_reuse_state() {
    let circuit = empty_circuit(3);
    let re = [0.0_f64, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let im = [0.0_f64, 0.0, 0.0, 0.0, (0.75_f64).sqrt(), 0.0, 0.0, 0.0];
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::F64StateVector { re: &re, im: &im },
    };
    let mut prepared = prepare_state(&circuit, options, true).unwrap();

    let marginal = prepared.marginal_probabilities(&[2, 0]).unwrap();
    assert_expectations_close(&marginal.values, &[0.0, 0.75, 0.25, 0.0], 1e-12);
    assert_cpu_prepared_metrics(&marginal, 1, 8);

    let empty = prepared.marginal_probabilities(&[]).unwrap();
    assert_expectations_close(&empty.values, &[1.0], 1e-12);
    assert_cpu_prepared_metrics(&empty, 0, 0);

    let accounting = prepared.accounting().unwrap();
    assert_eq!(
        accounting.estimated_readback_bytes,
        5 * std::mem::size_of::<f64>()
    );
    assert_eq!(
        accounting.actual_readback_bytes,
        5 * std::mem::size_of::<f64>()
    );
}

#[test]
fn prepared_cpu_marginal_sums_shared_outcomes() {
    let circuit = empty_circuit(3);
    // Dropping q1 groups (0, 2) and (1, 3), each with two exact quarters.
    let re = [0.5_f32, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let im = [0.0_f32, 0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0];
    for options in [
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &re.map(f64::from),
                im: &im.map(f64::from),
            },
        },
    ] {
        let mut prepared = prepare_state(&circuit, options, true).unwrap();
        for (subset, expected) in [
            ([2, 0], [0.5, 0.0, 0.5, 0.0]),
            ([0, 2], [0.5, 0.5, 0.0, 0.0]),
        ] {
            let marginal = prepared.marginal_probabilities(&subset).unwrap();
            assert_eq!(
                marginal.values, expected,
                "{:?} {subset:?}",
                options.precision
            );
        }
    }
}

#[test]
fn prepared_cpu_marginal_probabilities_reject_invalid_subsets_atomically() {
    let circuit = empty_circuit(2);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let mut prepared = prepare_state(&circuit, options, true).unwrap();
    let before = prepared.accounting().unwrap();

    assert_eq!(
        prepared.marginal_probabilities(&[0, 0]),
        Err(CoreError::InvalidInput(
            "marginal probability subset requires unique qubits"
        ))
    );
    assert_eq!(
        prepared.marginal_probabilities(&[-1]),
        Err(CoreError::InvalidInput(
            "marginal probability subset qubit index must be non-negative"
        ))
    );
    assert_eq!(
        prepared.marginal_probabilities(&[2]),
        Err(CoreError::QubitOutOfRange(2))
    );
    let oversized_invalid_subset: Vec<isize> = (0..64).collect();
    assert_eq!(
        prepared.marginal_probabilities(&oversized_invalid_subset),
        Err(CoreError::QubitOutOfRange(2))
    );
    assert_eq!(prepared.accounting().unwrap(), before);
}

#[test]
fn prepared_cpu_reduction_failures_are_atomic_and_close_is_exact() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let oracle = single_term_z_expectation_with_options(&circuit, &[0], options).unwrap();
    let mut prepared = prepare_state(&circuit, options, true).unwrap();
    let before = prepared.accounting().unwrap();

    assert_eq!(
        prepared.single_term_z_expectation(&[2]),
        Err(CoreError::QubitOutOfRange(2))
    );
    assert_eq!(
        prepared.multi_term_z_expectations(&[]),
        Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term"
        ))
    );
    assert_eq!(
        prepared.general_pauli_expectations(&[vec![(Pauli::X, 0), (Pauli::Z, 0)]]),
        Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires unique qubits within each term"
        ))
    );
    assert_eq!(prepared.accounting().unwrap(), before);
    let after_failure = prepared.single_term_z_expectation(&[0]).unwrap();
    assert_expectations_close(&after_failure.values, &[oracle], 1e-6);

    prepared.dispose().unwrap();
    let closed = Err(CoreError::InvalidInput(
        "prepared state is already disposed",
    ));
    assert_eq!(prepared.single_term_z_expectation(&[0]), closed);
    assert_eq!(prepared.multi_term_z_expectations(&[vec![0]]), closed);
    assert_eq!(
        prepared.general_pauli_expectations(&[vec![(Pauli::Z, 0)]]),
        closed
    );
    assert_eq!(prepared.marginal_probabilities(&[0]), closed);
    assert!(matches!(
        prepared.run_no_readback(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    ));
    assert!(matches!(
        prepared.accounting(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    ));
}

#[test]
fn prepared_cpu_entrypoint_preserves_validation_precedence_and_overflow_checks() {
    let circuit = empty_circuit(1);
    assert!(matches!(
        prepare_state(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::F32StateVector {
                    re: &[1.0],
                    im: &[0.0],
                },
            },
            true,
        ),
        Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)"
        ))
    ));
    assert!(matches!(
        prepare_state(
            &circuit,
            RunOptions {
                precision: Precision::F64,
                initial_state: InitialState::F32StateVector {
                    re: &[1.0, 0.0],
                    im: &[0.0, 0.0],
                },
            },
            true,
        ),
        Err(CoreError::UnsupportedCapability(
            "initial_state dtype must match precision"
        ))
    ));
    let width = usize::BITS as usize - 1;
    let oversized = empty_circuit(width);
    assert!(matches!(
        prepare_state(
            &oversized,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
            true,
        ),
        Err(CoreError::ResourceSizeOverflow {
            operation: "state_len * scalar_bytes"
        })
    ));
}

fn f64_parts(state: &StateVector) -> (&[f64], &[f64]) {
    match state.parts() {
        StateVectorParts::F64 { re, im } => (re, im),
        StateVectorParts::F32 { .. } => panic!("test requires f64 statevector"),
    }
}

fn sparse_count(counts: &[(Vec<u64>, usize)], key: &[u64]) -> Option<usize> {
    counts
        .iter()
        .find_map(|(candidate, count)| (candidate == key).then_some(*count))
}

#[test]
fn reductions_match_analytic_oracle_for_cancellation_and_dynamic_range() {
    let n_qubits = 16;
    let len = 1usize << n_qubits;
    let tail_probability = 0.25 / (len - 2) as f64;
    let re64: Vec<f64> = (0..len)
        .map(|index| {
            let probability = match index {
                0 => 0.5,
                1 => 0.25,
                _ => tail_probability,
            };
            probability.sqrt()
        })
        .collect();
    let im64 = vec![0.0; len];
    let re32: Vec<f32> = re64.iter().map(|value| *value as f32).collect();
    let im32 = vec![0.0; len];
    let circuit = empty_circuit(n_qubits);
    let z_terms = vec![vec![0], vec![0, 1], vec![0]];
    let general_terms = vec![
        vec![(Pauli::Z, 0)],
        vec![(Pauli::Z, 0), (Pauli::Z, 1)],
        vec![(Pauli::Z, 0)],
    ];

    // The equal number of tail probabilities at even and odd indices cancel
    // exactly in the analytic oracle. The first two amplitudes retain a large
    // dynamic-range gap while the duplicate terms verify output order.
    let oracle = [0.25, 0.25, 0.25];
    for (precision, tolerance) in [(Precision::F32, 1e-5), (Precision::F64, 1e-12)] {
        let initial_state = match precision {
            Precision::F32 => InitialState::F32StateVector {
                re: &re32,
                im: &im32,
            },
            Precision::F64 => InitialState::F64StateVector {
                re: &re64,
                im: &im64,
            },
        };
        let options = RunOptions {
            precision,
            initial_state,
        };
        let z = multi_term_z_expectations_with_options(&circuit, &z_terms, options).unwrap();
        let general =
            general_pauli_expectations_with_options(&circuit, &general_terms, options).unwrap();

        for (actual, expected) in z.iter().zip(oracle) {
            assert!((actual - expected).abs() <= tolerance);
        }
        for (actual, expected) in general.iter().zip(oracle) {
            assert!((actual - expected).abs() <= tolerance);
        }
    }
}

#[test]
fn production_pauli_paths_retain_small_f64_mass_across_adversarial_ordering() {
    let angles: [f64; 21] = [
        0.062_245_86,
        2.701_418,
        0.787_936_87,
        2.029_226_3,
        1.521_640_9,
        2.447_142,
        2.727_396_5,
        2.785_154_8,
        1.633_818_4,
        2.981_063_6,
        2.820_507_5,
        2.110_408,
        2.363_185,
        0.593_274_6,
        2.690_197_7,
        3.088_485_2,
        2.819_259_2,
        0.404_311_03,
        1.228_467_3,
        2.862_695_5,
        0.328_124_46,
    ];
    let mut builder = CircuitBuilder::new(angles.len()).unwrap();
    for (qubit, angle) in angles.into_iter().enumerate() {
        builder.ry(qubit, angle).unwrap();
    }
    let circuit = builder.build().unwrap();
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };
    let target = angles.len() - 1;
    let oracle = angles[target].cos();

    let single = single_term_z_expectation_with_options(&circuit, &[target], options).unwrap();
    let multi =
        multi_term_z_expectations_with_options(&circuit, &[vec![target], vec![target]], options)
            .unwrap();
    let general = general_pauli_expectations_with_options(
        &circuit,
        &[vec![(Pauli::Z, target)], vec![(Pauli::Z, target)]],
        options,
    )
    .unwrap();

    assert!((single - oracle).abs() <= 1e-12);
    for actual in multi.into_iter().chain(general) {
        assert!((actual - oracle).abs() <= 1e-12);
    }
}

#[test]
fn f32_z_reduction_promotes_before_adversarial_accumulation() {
    let n_qubits = 19;
    let len = 1usize << n_qubits;
    let small_count = 200_000usize;
    let small_probability = 1e-10f32;
    let mut re = vec![0.0; len];
    let im = vec![0.0; len];
    re[0] = 0.5f32.sqrt();
    re[1..=small_count].fill(small_probability.sqrt());
    re[len - 1] = (0.5 - small_count as f32 * small_probability).sqrt();
    let circuit = empty_circuit(n_qubits);
    let expectation = single_term_z_expectation_with_options(
        &circuit,
        &[n_qubits - 1],
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
    )
    .unwrap();
    let oracle = 2.0 * f64::from(small_count as u32) * f64::from(small_probability);

    assert!((expectation - oracle).abs() <= 1e-5);
}

#[test]
fn multi_term_z_expectations_preserve_order_and_duplicate_terms() {
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.h(0).unwrap();
    builder.cnot(0, 1).unwrap();
    builder.x(2).unwrap();
    let circuit = builder.build().unwrap();
    let terms = vec![vec![0, 1], vec![0, 2], vec![2], vec![0, 1]];

    let expectations = multi_term_z_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(expectations.len(), terms.len());
    assert!((expectations[0] - 1.0).abs() <= 1e-5);
    assert!(expectations[1].abs() <= 1e-5);
    assert!((expectations[2] + 1.0).abs() <= 1e-5);
    assert!((expectations[3] - 1.0).abs() <= 1e-5);
}

#[test]
fn multi_term_z_expectations_support_cpu_f64_and_reject_invalid_shapes() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };

    let expectations =
        multi_term_z_expectations_with_options(&circuit, &[vec![0], vec![1]], options).unwrap();
    assert!(expectations[0].abs() <= 1e-12);
    assert!((expectations[1] - 1.0).abs() <= 1e-12);

    assert_eq!(
        multi_term_z_expectations_with_options(&circuit, &[], options),
        Err(CoreError::UnsupportedCapability(
            "multi_term_z_expectations requires at least one term"
        ))
    );
    assert!(multi_term_z_expectations_with_options(&circuit, &[vec![]], options).is_err());
    assert!(multi_term_z_expectations_with_options(&circuit, &[vec![0, 0]], options).is_err());
    assert_eq!(
        multi_term_z_expectations_with_options(&circuit, &[vec![2]], options),
        Err(CoreError::QubitOutOfRange(2))
    );
}

#[test]
fn general_pauli_expectations_support_mixed_terms_order_and_duplicates() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    builder.s(0).unwrap();
    builder.h(1).unwrap();
    let circuit = builder.build().unwrap();
    let terms = vec![
        vec![(Pauli::Y, 0)],
        vec![(Pauli::X, 1)],
        vec![(Pauli::Y, 0), (Pauli::X, 1)],
        vec![(Pauli::Z, 0)],
        vec![(Pauli::Y, 0)],
    ];

    let expectations = general_pauli_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(expectations.len(), terms.len());
    for (actual, expected) in expectations.iter().zip([1.0, 1.0, 1.0, 0.0, 1.0]) {
        assert!((actual - expected).abs() <= 1e-5);
    }
}

#[test]
fn general_pauli_expectations_cover_all_257_terms_in_both_precisions() {
    let circuit = empty_circuit(1);
    let terms: Vec<_> = [Pauli::X, Pauli::Y, Pauli::Z]
        .into_iter()
        .cycle()
        .take(257)
        .map(|pauli| vec![(pauli, 0)])
        .collect();
    let expected: Vec<_> = [4.0 / 9.0, -8.0 / 9.0, -1.0 / 9.0]
        .into_iter()
        .cycle()
        .take(terms.len())
        .collect();
    for (precision, tolerance) in [(Precision::F32, 1e-6), (Precision::F64, 1e-12)] {
        let initial_state = match precision {
            Precision::F32 => InitialState::F32StateVector {
                re: &[2.0 / 3.0, 1.0 / 3.0],
                im: &[0.0, -2.0 / 3.0],
            },
            Precision::F64 => InitialState::F64StateVector {
                re: &[2.0 / 3.0, 1.0 / 3.0],
                im: &[0.0, -2.0 / 3.0],
            },
        };
        let options = RunOptions {
            precision,
            initial_state,
        };
        let actual = general_pauli_expectations_with_options(&circuit, &terms, options).unwrap();
        assert_expectations_close(&actual, &expected, tolerance);
    }
}

#[test]
fn general_pauli_expectations_support_f64_and_reject_invalid_shapes() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    let circuit = builder.build().unwrap();
    let options = RunOptions {
        precision: Precision::F64,
        initial_state: InitialState::Zero,
    };

    let expectations = general_pauli_expectations_with_options(
        &circuit,
        &[vec![(Pauli::X, 0)], vec![(Pauli::Z, 1)]],
        options,
    )
    .unwrap();
    assert!((expectations[0] - 1.0).abs() <= 1e-12);
    assert!((expectations[1] - 1.0).abs() <= 1e-12);

    assert!(general_pauli_expectations_with_options(&circuit, &[], options).is_err());
    assert!(general_pauli_expectations_with_options(&circuit, &[vec![]], options).is_err());
    assert!(general_pauli_expectations_with_options(
        &circuit,
        &[vec![(Pauli::X, 0), (Pauli::Z, 0)]],
        options,
    )
    .is_err());
    assert_eq!(
        general_pauli_expectations_with_options(&circuit, &[vec![(Pauli::Y, 2)]], options),
        Err(CoreError::QubitOutOfRange(2))
    );
    assert_eq!(
        general_pauli_expectations_with_options(
            &circuit,
            &[vec![(Pauli::X, 0), (Pauli::Z, 0)]],
            RunOptions {
                precision: Precision::F64,
                initial_state: InitialState::Basis(4),
            },
        ),
        Err(CoreError::UnsupportedCapability(
            "general_pauli_expectations requires unique qubits within each term"
        ))
    );
}

#[test]
fn initial_state_shape_dtype_and_finiteness_use_stable_precedence() {
    let circuit = empty_circuit(1);

    let shape = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &[1.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        shape,
        Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)"
        ))
    );

    let dtype = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F32StateVector {
                re: &[1.0, 0.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        dtype,
        Err(CoreError::UnsupportedCapability(
            "initial_state dtype must match precision"
        ))
    );

    let non_finite = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &[f64::NAN, 0.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        non_finite,
        Err(CoreError::InvalidInput(
            "initial_state values must be finite"
        ))
    );
}

#[test]
fn reductions_validate_initial_state_before_output_resource_work() {
    let circuit = empty_circuit(1);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &[1.0],
            im: &[0.0],
        },
    };
    assert_eq!(
        multi_term_z_expectations_with_options(&circuit, &[vec![0]], options),
        Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)"
        ))
    );
    assert_eq!(
        general_pauli_expectations_with_options(&circuit, &[vec![(Pauli::Z, 0)]], options),
        Err(CoreError::InvalidInput(
            "initial_state shape must be (2**n,)"
        ))
    );
}

#[test]
fn f32_statevector_validation_uses_f64_accumulation() {
    let n_qubits = 19;
    let len = 1 << n_qubits;
    let mut re64 = Vec::with_capacity(len);
    let mut im64 = Vec::with_capacity(len);
    let mut seed = 0x1234_5678_u64;
    let mut norm = 0.0f64;

    for _ in 0..len {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let re = (((seed >> 32) as f64) / (u32::MAX as f64)) - 0.5;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let im = (((seed >> 32) as f64) / (u32::MAX as f64)) - 0.5;
        norm += re * re + im * im;
        re64.push(re);
        im64.push(im);
    }

    let scale = norm.sqrt();
    let re: Vec<f32> = re64
        .into_iter()
        .map(|value| (value / scale) as f32)
        .collect();
    let im: Vec<f32> = im64
        .into_iter()
        .map(|value| (value / scale) as f32)
        .collect();
    let circuit = empty_circuit(n_qubits);
    let result = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
    );

    assert!(result.is_ok());
}

#[test]
fn initial_state_norm_tolerance_tracks_precision() {
    let circuit = empty_circuit(1);
    let rejected = CoreError::InvalidInput("initial_state must be normalized");
    // [1, iδ] has squared norm 1 + δ².
    for (k32, k64, expected) in [(9, 20, None), (8, 19, Some(rejected))] {
        let single = RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &[1.0, 0.0],
                im: &[0.0, 2.0_f32.powi(-k32)],
            },
        };
        let double = RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &[1.0, 0.0],
                im: &[0.0, 2.0_f64.powi(-k64)],
            },
        };
        assert_eq!(
            run_with_options(&circuit, single).err(),
            expected,
            "f32 k={k32}"
        );
        assert_eq!(
            run_with_options(&circuit, double).err(),
            expected,
            "f64 k={k64}"
        );
    }
}

#[test]
fn f64_initial_state_norm_overflow_does_not_bypass_validation() {
    let circuit = empty_circuit(1);
    let overflowing_square = 2.0_f64.powi(512);
    let overflowing_sum = 1.5 * 2.0_f64.powi(511);
    let zero = [0.0; 2];
    let shape = "initial_state shape must be (2**n,)";
    let finite = "initial_state values must be finite";
    let norm = "initial_state must be normalized";
    for (re, im, expected) in [
        (&[overflowing_square, 0.0][..], &zero[..], norm),
        (&[overflowing_sum, 0.0], &[overflowing_sum, 0.0], norm),
        (&[overflowing_sum, overflowing_sum], &zero, norm),
        (&[overflowing_square, f64::NAN], &zero, finite),
        (&[overflowing_square, f64::NAN], &[0.0], shape),
    ] {
        for precision in [Precision::F32, Precision::F64] {
            let options = RunOptions {
                precision,
                initial_state: InitialState::F64StateVector { re, im },
            };
            assert_eq!(
                run_with_options(&circuit, options),
                Err(CoreError::InvalidInput(expected)),
                "{precision:?}: re={re:?}, im={im:?}",
            );
        }
    }
}

#[test]
fn invalid_statevector_initial_state_is_rejected() {
    let circuit = empty_circuit(1);
    let re = vec![1.0, 1.0];
    let im = vec![0.0, 0.0];
    let result = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
    );

    assert_eq!(
        result,
        Err(CoreError::InvalidInput("initial_state must be normalized"))
    );
}

#[test]
fn circuit_rejects_invalid_qubit_count() {
    assert!(matches!(
        CircuitBuilder::new(0),
        Err(CoreError::InvalidQubitCount)
    ));
}

#[test]
fn circuit_rejects_out_of_range_qubits() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    assert_eq!(builder.x(1), Err(CoreError::QubitOutOfRange(1)));
}

#[test]
fn circuit_rejects_invalid_cnot() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    assert_eq!(builder.cnot(0, 0), Err(CoreError::InvalidCnot));
}

#[test]
fn unfused_x_pairs_basis_indices() {
    for n in 1..=4 {
        let len = 1 << n;
        for q in 0..n {
            let mut builder = CircuitBuilder::new(n).unwrap();
            builder.x(q).unwrap();
            let circuit = builder.build().unwrap();

            for input in 0..len {
                // Use XOR to find the partner independently of the kernel's block traversal.
                let mut expected = vec![0.0_f32; len];
                expected[input ^ (1 << q)] = 1.0;
                let run_x = |precision| {
                    run_unfused_with_options(
                        &circuit,
                        RunOptions {
                            precision,
                            initial_state: InitialState::Basis(input),
                        },
                    )
                    .unwrap()
                };

                let single = run_x(Precision::F32);
                let double = run_x(Precision::F64);
                assert_eq!(
                    f32_parts(&single).0,
                    expected,
                    "f32 n={n} q={q} input={input}"
                );
                assert_eq!(f32_parts(&single).1, vec![0.0; len]);
                let expected: Vec<_> = expected.into_iter().map(f64::from).collect();
                assert_eq!(
                    f64_parts(&double).0,
                    expected,
                    "f64 n={n} q={q} input={input}"
                );
                assert_eq!(f64_parts(&double).1, vec![0.0; len]);
            }
        }
    }
}

#[test]
fn default_cpu_run_matches_unfused_for_single_qubit_gate_runs() {
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.h(0).unwrap();
    builder.rz(0, 0.37).unwrap();
    builder.x(2).unwrap();
    builder.ry(1, -0.41).unwrap();
    builder.cnot(0, 2).unwrap();
    builder.h(2).unwrap();
    builder.rz(2, 0.19).unwrap();
    let circuit = builder.build().unwrap();
    let fused = run(&circuit).unwrap();
    let unfused = run_unfused_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_state_close(&fused, f32_parts(&unfused).0, f32_parts(&unfused).1);
}

#[test]
fn default_cpu_run_keeps_unitary_matrix_and_multi_qubit_barriers_unfused_equivalent() {
    let one_qubit_re = vec![0.0, 1.0, 1.0, 0.0];
    let one_qubit_im = vec![0.0; 4];
    let two_qubit_re = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    let two_qubit_im = vec![0.0; 16];
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.h(0).unwrap();
    builder
        .unitary_matrix(&[1], &one_qubit_re, &one_qubit_im)
        .unwrap();
    builder
        .unitary_matrix(&[0, 1], &two_qubit_re, &two_qubit_im)
        .unwrap();
    builder.toffoli(0, 1, 2).unwrap();
    builder.rz(2, -0.23).unwrap();
    let circuit = builder.build().unwrap();
    let fused = run(&circuit).unwrap();
    let unfused = run_unfused_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_state_close(&fused, f32_parts(&unfused).0, f32_parts(&unfused).1);
}

#[test]
fn controlled_diagonal_preserves_relative_phase() {
    // A sign on the controlled block is not a global phase of |++>.
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector {
            re: &[0.5; 4],
            im: &[0.0; 4],
        },
    };
    for (sign, x_plus) in [(1.0, 0.85), (-1.0, 0.15)] {
        let phase = SingleQubitMatrixF64 {
            re: [0.6 * sign, 0.0, 0.0, 0.8 * sign],
            im: [0.8 * sign, 0.0, 0.0, -0.6 * sign],
        };
        let mut builder = CircuitBuilder::new(2).unwrap();
        builder.multi_controlled(vec![0], 1, phase).unwrap();
        let circuit = builder.build().unwrap();
        for state in [
            run_with_options(&circuit, options).unwrap(),
            run_unfused_with_options(&circuit, options).unwrap(),
        ] {
            let s = sign as f32;
            assert_state_close(
                &state,
                &[0.5, 0.3 * s, 0.5, 0.4 * s],
                &[0.0, 0.4 * s, 0.0, -0.3 * s],
            );
            // Project each q0 pair onto |+> without sampling.
            let (re, im) = f32_parts(&state);
            let p = |i: usize| ((re[i] + re[i + 1]).powi(2) + (im[i] + im[i + 1]).powi(2)) / 2.0;
            assert!((p(0) + p(2) - x_plus).abs() <= 1e-5);
        }
    }
}

#[test]
fn cpu_diagonal_runs_match_generic_execution_for_f32_f64_and_initial_state() {
    let controlled_phase = SingleQubitMatrixF64 {
        re: [1.0, 0.0, 0.0, 0.0],
        im: [0.0, 0.0, 0.0, 1.0],
    };
    let one_qubit_re = [1.0, 0.0, 0.0, 0.0];
    let one_qubit_im = [0.0, 0.0, 0.0, -1.0];
    let mut two_qubit_re = [0.0f64; 16];
    let mut two_qubit_im = [0.0f64; 16];
    for index in 0..4 {
        let angle = 0.17 * index as f64;
        let (sine, cosine) = angle.sin_cos();
        two_qubit_re[index * 4 + index] = cosine;
        two_qubit_im[index * 4 + index] = sine;
    }
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.h(0).unwrap();
    builder.h(1).unwrap();
    builder.z(2).unwrap();
    builder.sdag(0).unwrap();
    builder.s(2).unwrap();
    builder.t(1).unwrap();
    builder.tdag(0).unwrap();
    builder.rz(2, -0.31).unwrap();
    builder.u1(0, 0.29).unwrap();
    builder.global_phase(0.13).unwrap();
    builder.cz(2, 0).unwrap();
    builder.pauli(vec![2, 0], vec![Pauli::Z, Pauli::Z]).unwrap();
    builder
        .pauli_rotation(vec![1, 0], vec![Pauli::Z, Pauli::Z], 0.47)
        .unwrap();
    builder
        .multi_controlled(vec![2, 0], 1, controlled_phase)
        .unwrap();
    builder
        .unitary_matrix_f64(&[1], &one_qubit_re, &one_qubit_im)
        .unwrap();
    builder
        .unitary_matrix_f64(&[2, 0], &two_qubit_re, &two_qubit_im)
        .unwrap();
    builder.h(1).unwrap();
    builder.s(2).unwrap();
    let circuit = builder.build().unwrap();

    for precision in [Precision::F32, Precision::F64] {
        let options = RunOptions {
            precision,
            initial_state: InitialState::Basis(5),
        };
        let specialized = run_with_options(&circuit, options).unwrap();
        let generic = run_unfused_with_options(&circuit, options).unwrap();
        match precision {
            Precision::F32 => {
                let (actual_re, actual_im) = f32_parts(&specialized);
                let (expected_re, expected_im) = f32_parts(&generic);
                for (actual, expected) in actual_re
                    .iter()
                    .chain(actual_im)
                    .zip(expected_re.iter().chain(expected_im))
                {
                    assert!((actual - expected).abs() <= 1e-5);
                }
            }
            Precision::F64 => {
                let (actual_re, actual_im) = f64_parts(&specialized);
                let (expected_re, expected_im) = f64_parts(&generic);
                for (actual, expected) in actual_re
                    .iter()
                    .chain(actual_im)
                    .zip(expected_re.iter().chain(expected_im))
                {
                    assert!((actual - expected).abs() <= 1e-12);
                }
            }
        }
    }
}

#[test]
fn circuit_accepts_added_gate_builders() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.y(0).unwrap();
    builder.z(0).unwrap();
    builder.s(0).unwrap();
    builder.sdag(0).unwrap();
    builder.t(0).unwrap();
    builder.tdag(0).unwrap();
    builder.rx(0, 0.1).unwrap();
    builder.ry(0, 0.2).unwrap();
    builder.cz(0, 1).unwrap();
    builder.swap(0, 1).unwrap();
    let circuit = builder.build().unwrap();

    assert_eq!(circuit.gates().len(), 10);
}

#[test]
fn circuit_rejects_invalid_cz() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    assert_eq!(builder.cz(1, 1), Err(CoreError::InvalidCz));
}

#[test]
fn circuit_rejects_invalid_swap() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    assert_eq!(builder.swap(0, 0), Err(CoreError::InvalidSwap));
}

fn assert_state_close(state: &StateVector, expected_re: &[f32], expected_im: &[f32]) {
    assert_eq!(f32_parts(state).0.len(), expected_re.len());
    assert_eq!(f32_parts(state).1.len(), expected_im.len());
    for (actual, expected) in f32_parts(state).0.iter().zip(expected_re.iter()) {
        assert!((*actual - *expected).abs() <= 1e-5);
    }
    for (actual, expected) in f32_parts(state).1.iter().zip(expected_im.iter()) {
        assert!((*actual - *expected).abs() <= 1e-5);
    }
}

#[test]
fn y_on_zero_matches_standard_matrix() {
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.y(0).unwrap();
    let circuit = builder.build().unwrap();
    let state = run(&circuit).unwrap();
    assert_state_close(&state, &[0.0, 0.0], &[0.0, 1.0]);
}

#[test]
fn extension_gate_semantics_match_contract() {
    let mut phase_builder = CircuitBuilder::new(1).unwrap();
    phase_builder
        .global_phase(std::f64::consts::FRAC_PI_2)
        .unwrap();
    let phase = run(&phase_builder.build().unwrap()).unwrap();
    assert_state_close(&phase, &[0.0, 0.0], &[1.0, 0.0]);

    let mut pauli_builder = CircuitBuilder::new(2).unwrap();
    pauli_builder
        .pauli(vec![0, 1], vec![Pauli::X, Pauli::Y])
        .unwrap();
    let pauli = run(&pauli_builder.build().unwrap()).unwrap();
    assert_state_close(&pauli, &[0.0, 0.0, 0.0, 0.0], &[0.0, 0.0, 0.0, 1.0]);

    let mut rotation_builder = CircuitBuilder::new(1).unwrap();
    rotation_builder
        .pauli_rotation(vec![0], vec![Pauli::X], std::f64::consts::PI)
        .unwrap();
    let rotation = run(&rotation_builder.build().unwrap()).unwrap();
    assert_state_close(&rotation, &[0.0, 0.0], &[0.0, -1.0]);
}

#[test]
fn variable_multi_control_and_three_target_unitary_execute() {
    let matrix = SingleQubitMatrixF64 {
        re: [0.0, 1.0, 1.0, 0.0],
        im: [0.0; 4],
    };
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder.x(0).unwrap();
    builder.x(1).unwrap();
    builder.multi_controlled(vec![0, 1], 2, matrix).unwrap();
    let state = run(&builder.build().unwrap()).unwrap();
    assert_state_close(&state, &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], &[0.0; 8]);

    let mut identity = [0.0f32; 64];
    for index in 0..8 {
        identity[index * 8 + index] = 1.0;
    }
    let mut builder = CircuitBuilder::new(3).unwrap();
    builder
        .unitary_matrix(&[2, 0, 1], &identity, &[0.0; 64])
        .unwrap();
    let state = run(&builder.build().unwrap()).unwrap();
    assert_state_close(&state, &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[0.0; 8]);
}

#[test]
fn phase_gates_keep_standard_global_phase() {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let mut builder = CircuitBuilder::new(1).unwrap();
    builder.x(0).unwrap();
    builder.t(0).unwrap();
    builder.tdag(0).unwrap();
    builder.s(0).unwrap();
    let state = run(&builder.build().unwrap()).unwrap();
    assert_state_close(&state, &[0.0, 0.0], &[0.0, 1.0]);

    let mut t_builder = CircuitBuilder::new(1).unwrap();
    t_builder.x(0).unwrap();
    t_builder.t(0).unwrap();
    let t_state = run(&t_builder.build().unwrap()).unwrap();
    assert_state_close(&t_state, &[0.0, s], &[0.0, s]);
}

#[test]
fn rx_and_ry_follow_quri_rotation_convention() {
    let mut rx_builder = CircuitBuilder::new(1).unwrap();
    rx_builder.rx(0, std::f32::consts::PI).unwrap();
    let rx = run(&rx_builder.build().unwrap()).unwrap();
    let mut ry_builder = CircuitBuilder::new(1).unwrap();
    ry_builder.ry(0, std::f32::consts::PI).unwrap();
    let ry = run(&ry_builder.build().unwrap()).unwrap();

    assert_state_close(&rx, &[0.0, 0.0], &[0.0, -1.0]);
    assert_state_close(&ry, &[0.0, 1.0], &[0.0, 0.0]);
}

#[test]
fn cz_applies_phase_only_to_11() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    builder.h(1).unwrap();
    builder.cz(0, 1).unwrap();
    let state = run(&builder.build().unwrap()).unwrap();
    assert_state_close(&state, &[0.5, 0.5, 0.5, -0.5], &[0.0; 4]);
}

#[test]
fn v2_single_qubit_gates_match_quri_standard_matrices() {
    let mut sqrtx_builder = CircuitBuilder::new(1).unwrap();
    sqrtx_builder.sqrtx(0).unwrap();
    let sqrtx = run(&sqrtx_builder.build().unwrap()).unwrap();
    assert_state_close(&sqrtx, &[0.5, 0.5], &[0.5, -0.5]);

    let mut sqrty_builder = CircuitBuilder::new(1).unwrap();
    sqrty_builder.sqrty(0).unwrap();
    let sqrty = run(&sqrty_builder.build().unwrap()).unwrap();
    assert_state_close(&sqrty, &[0.5, 0.5], &[0.5, 0.5]);

    let mut u1_builder = CircuitBuilder::new(1).unwrap();
    u1_builder.x(0).unwrap();
    u1_builder.u1(0, 0.7).unwrap();
    let u1 = run(&u1_builder.build().unwrap()).unwrap();
    assert_state_close(&u1, &[0.0, 0.7f32.cos()], &[0.0, 0.7f32.sin()]);
}

#[test]
fn v2_gates_reject_invalid_payloads() {
    let mut builder = CircuitBuilder::new(3).unwrap();
    assert_eq!(builder.toffoli(0, 0, 2), Err(CoreError::InvalidToffoli));
    assert_eq!(
        builder.unitary_matrix(&[0, 1, 2], &[0.0; 64], &[0.0; 64]),
        Err(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix must be unitary within atol=1e-5 rtol=1e-5"
        ))
    );
    assert_eq!(
        builder.unitary_matrix(&[0, 0], &[0.0; 16], &[0.0; 16]),
        Err(CoreError::InvalidUnitaryMatrix(
            "unitary_matrix targets must differ"
        ))
    );
}

#[test]
fn cpu_run_shots_preserves_relative_phase() -> Result<(), CoreError> {
    let mut builder = CircuitBuilder::new_with_clbits(2, 4)?;
    builder.h(0)?;
    builder.h(1)?;
    builder.cz(0, 1)?;
    builder.s(1)?;
    builder.measure(vec![0], vec![3])?;
    // M-006: read q1 in the Y basis so its relative phase determines c0.
    builder.sdag(1)?;
    builder.h(1)?;
    builder.measure(vec![1], vec![0])?;
    let circuit = builder.build()?;

    for precision in [Precision::F32, Precision::F64] {
        let counts = run_shots(&circuit, 32, precision, Some(7))?;
        assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 32);
        assert!(
            counts.len() == 2
                && [0, 9]
                    .into_iter()
                    .all(|key| sparse_count(&counts, &[key]).is_some_and(|n| n > 0)),
            "{precision:?}: {counts:?}"
        );
    }
    Ok(())
}

#[test]
fn cpu_mid_circuit_measurement_collapses_and_counts() {
    let mut bell_builder = CircuitBuilder::new_with_clbits(2, 3).unwrap();
    bell_builder.h(0).unwrap();
    bell_builder.cnot(0, 1).unwrap();
    bell_builder.measure(vec![0, 1], vec![1, 2]).unwrap();
    let bell = bell_builder.build().unwrap();
    for precision in [Precision::F32, Precision::F64] {
        let counts = run_shots(&bell, 32, precision, Some(7)).unwrap();
        assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 32);
        assert!(counts
            .iter()
            .all(|(key, _)| key.as_slice() == [0] || key.as_slice() == [6]));
    }
    assert!(run_shots(&bell, 0, Precision::F32, Some(1))
        .unwrap()
        .is_empty());

    let mut repeated_builder = CircuitBuilder::new_with_clbits(1, 1).unwrap();
    repeated_builder.x(0).unwrap();
    repeated_builder.measure(vec![0], vec![0]).unwrap();
    repeated_builder.x(0).unwrap();
    repeated_builder.measure(vec![0], vec![0]).unwrap();
    let repeated_cbit = repeated_builder.build().unwrap();
    assert_eq!(
        sparse_count(
            &run_shots(&repeated_cbit, 8, Precision::F32, Some(1)).unwrap(),
            &[0],
        ),
        Some(8)
    );

    let mut measurement_free_builder = CircuitBuilder::new(1).unwrap();
    measurement_free_builder.x(0).unwrap();
    let measurement_free = measurement_free_builder.build().unwrap();
    assert_eq!(
        sparse_count(
            &run_shots(&measurement_free, 8, Precision::F64, Some(1)).unwrap(),
            &[],
        ),
        Some(8)
    );

    let mut arbitrary_width_builder = CircuitBuilder::new_with_clbits(1, 130).unwrap();
    arbitrary_width_builder.x(0).unwrap();
    arbitrary_width_builder.measure(vec![0], vec![129]).unwrap();
    let arbitrary_width = arbitrary_width_builder.build().unwrap();
    assert_eq!(
        sparse_count(
            &run_shots(&arbitrary_width, 8, Precision::F64, Some(1)).unwrap(),
            &[0, 0, 2],
        ),
        Some(8)
    );
}

#[test]
fn cpu_native_sample_counts_are_dense_reproducible_and_exact() {
    let mut bell_builder = CircuitBuilder::new(2).unwrap();
    bell_builder.h(0).unwrap();
    bell_builder.cnot(0, 1).unwrap();
    let bell = bell_builder.build().unwrap();
    let first = sample_counts_with_metrics(&bell, 256, 123).unwrap();
    let second = sample_counts_with_metrics(&bell, 256, 123).unwrap();

    assert_eq!(first.counts, second.counts);
    assert_eq!(first.counts.len(), 4);
    assert_eq!(
        first
            .counts
            .iter()
            .map(|count| u64::from(*count))
            .sum::<u64>(),
        256
    );
    assert_eq!(first.counts[1], 0);
    assert_eq!(first.counts[2], 0);
    assert_eq!(first.host_device_transfer_seconds, 0.0);
    assert_eq!(first.host_device_transfer_bytes, 0);
}

#[test]
fn cpu_native_compact_sample_counts_decode_to_the_dense_result() {
    let mut bell_builder = CircuitBuilder::new(2).unwrap();
    bell_builder.h(0).unwrap();
    bell_builder.cnot(0, 1).unwrap();
    let bell = bell_builder.build().unwrap();
    for (shots, expected_entries) in [(0, 0), (256, 2)] {
        let dense = sample_counts_with_metrics(&bell, shots, 123).unwrap();
        let compact = sample_compact_counts_with_metrics(&bell, shots, 123).unwrap();

        assert_eq!(compact.payload_entry_count, expected_entries);
        assert_eq!(
            compact.payload,
            encode_dense_sample_counts(2, Precision::F32, shots, &dense.counts).unwrap()
        );
        assert_eq!(
            decode_dense_sample_counts(&compact.payload, 2, Precision::F32, shots).unwrap(),
            dense.counts
        );
        assert_eq!(compact.host_device_transfer_seconds, 0.0);
        assert_eq!(compact.host_device_transfer_bytes, 0);
    }
}

#[test]
fn cpu_native_sample_counts_preserve_zero_shot_and_zero_probability_support() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.x(0).unwrap();
    let circuit = builder.build().unwrap();
    let zero = sample_counts_with_metrics(&circuit, 0, 123).unwrap();
    assert_eq!(zero.counts, vec![0, 0, 0, 0]);
    assert_eq!(zero.host_device_transfer_seconds, 0.0);
    assert_eq!(zero.host_device_transfer_bytes, 0);

    let one = sample_counts_with_metrics(&circuit, 128, 123).unwrap();
    assert_eq!(one.counts, vec![0, 128, 0, 0]);
}

#[test]
fn cpu_native_sample_counts_use_checked_dense_counts_sizing() {
    let n_qubits = usize::BITS as usize - 2;
    let circuit = empty_circuit(n_qubits);
    assert!(matches!(
        sample_counts_with_metrics(&circuit, 0, 123),
        Err(CoreError::ResourceSizeOverflow {
            operation: "allocation length * element size",
        })
    ));
}

#[test]
fn cpu_shots_reject_unrepresentable_classical_storage_before_execution() {
    let circuit = Circuit::new_with_clbits(1, usize::MAX).unwrap();
    for precision in [Precision::F32, Precision::F64] {
        assert!(run_shots(&circuit, 0, precision, Some(0))
            .unwrap()
            .is_empty());
        assert_eq!(
            run_shots(&circuit, 1, precision, Some(0)),
            Err(CoreError::ResourceSizeOverflow {
                operation: "classical register width",
            })
        );
    }
}
