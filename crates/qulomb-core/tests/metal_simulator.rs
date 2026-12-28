#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::{CoreError, UnsupportedCapabilityCode},
    gate::Gate,
    parametric::{ParametricCircuit, ParametricCircuitBuilder},
    simulator::{
        compact_counts::decode_dense_sample_counts,
        cpu,
        cpu::{InitialState, RunOptions},
        metal, Pauli,
    },
    statevector::{Precision, StateVector},
};

macro_rules! circuit {
    ($n_qubits:expr) => {{
        CircuitBuilder::new($n_qubits).unwrap().build().unwrap()
    }};
    ($n_qubits:expr, $( $method:ident ( $( $arg:expr ),* ) );+ $(;)?) => {{
        let mut builder = CircuitBuilder::new($n_qubits).unwrap();
        $(builder.$method($($arg),*).unwrap();)+
        builder.build().unwrap()
    }};
}

macro_rules! circuit_with_clbits {
    ($n_qubits:expr, $n_clbits:expr, $( $method:ident ( $( $arg:expr ),* ) );+ $(;)?) => {{
        let mut builder = CircuitBuilder::new_with_clbits($n_qubits, $n_clbits).unwrap();
        $(builder.$method($($arg),*).unwrap();)+
        builder.build().unwrap()
    }};
}

#[path = "support/gpu_pauli.rs"]
mod gpu_pauli;

use gpu_pauli::f32_parts;

fn run_pauli(
    circuit: &Circuit,
    options: RunOptions<'_>,
    fused: bool,
    dispatches: usize,
) -> Result<StateVector, CoreError> {
    let result = if fused {
        metal::run_with_options_and_metrics(circuit, options)?
    } else {
        metal::run_unfused_with_options_and_metrics(circuit, options)?
    };
    assert_eq!(result.kernel_dispatch_count, dispatches);
    Ok(result.state)
}

fn ghz_circuit(n_qubits: usize) -> Circuit {
    let mut builder = CircuitBuilder::new(n_qubits).unwrap();
    builder.h(0).unwrap();
    for target in 1..n_qubits {
        builder.cnot(0, target).unwrap();
    }
    builder.build().unwrap()
}

fn diagonal_inventory_circuit() -> Circuit {
    let controlled = qulomb_core::gate::SingleQubitMatrixF64 {
        re: [1.0, 0.0, 0.0, -1.0],
        im: [0.0; 4],
    };
    let one_re = [0.0, 0.0, 0.0, 0.0];
    let one_im = [1.0, 0.0, 0.0, -1.0];
    let mut two_re = [0.0f32; 16];
    let mut two_im = [0.0f32; 16];
    two_re[0] = 1.0;
    two_im[5] = 1.0;
    two_re[10] = -1.0;
    two_im[15] = -1.0;
    circuit!(
        3,
        z(0);
        s(1);
        sdag(2);
        t(0);
        tdag(1);
        rz(2, 0.37);
        u1(0, -0.23);
        global_phase(0.19);
        cz(2, 0);
        pauli(vec![0, 2], vec![Pauli::Z, Pauli::Z]);
        pauli_rotation(vec![2, 1], vec![Pauli::Z, Pauli::Z], 0.41);
        multi_controlled(vec![0, 1], 2, controlled);
        unitary_matrix(&[1], &one_re, &one_im);
        unitary_matrix(&[2, 0], &two_re, &two_im);
    )
}

#[test]
fn metal_shots_zero_and_measurement_free_fast_paths() {
    let circuit = circuit!(1);
    assert!(metal::run_shots(&circuit, 0, Precision::F32, Some(7))
        .unwrap()
        .is_empty());
    assert_eq!(
        metal::run_shots(&circuit, 3, Precision::F32, Some(7)).unwrap(),
        vec![(Vec::new(), 3)]
    );
}

#[test]
fn metal_shots_reject_f64_before_device_lookup() {
    let circuit = circuit_with_clbits!(1, 1, measure(vec![0], vec![0]));
    assert_eq!(
        metal::run_shots(&circuit, 1, Precision::F64, Some(7)),
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        )),
    );
}

fn parametric_rotation_plan() -> ParametricCircuit {
    let mut builder = ParametricCircuitBuilder::new(2, 0, 3).unwrap();
    builder.push_concrete(Gate::H { target: 0 }).unwrap();
    builder.push_rx(0, 0).unwrap();
    builder.push_ry(1, 1).unwrap();
    builder
        .push_pauli_rotation(vec![0, 1], vec![Pauli::Z, Pauli::X], 0)
        .unwrap();
    builder.push_rz(0, 2).unwrap();
    builder.build()
}

#[test]
fn parametric_metal_f64_is_rejected_before_device_lookup() {
    let circuit = parametric_rotation_plan()
        .bind(&[0.37, -0.22, 0.91])
        .unwrap();
    assert_eq!(
        metal::run_with_options(
            &circuit,
            RunOptions {
                precision: Precision::F64,
                initial_state: InitialState::Zero,
            },
        ),
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        )),
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn parametric_metal_f32_matches_cpu_after_concrete_lowering() {
    let plan = parametric_rotation_plan();
    for values in [[0.37, -0.22, 0.91], [-0.51, 0.28, -0.13]] {
        let concrete = plan.bind(&values).unwrap();
        let expected = cpu::run_with_options(
            &concrete,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
        )
        .unwrap();
        let actual = match metal::run_with_options(
            &concrete,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
        ) {
            Ok(state) => state,
            Err(CoreError::DeviceUnavailable(_)) => return,
            Err(error) => panic!("unexpected Metal execution error: {error:?}"),
        };
        for (actual, expected) in f32_parts(&actual)
            .0
            .iter()
            .chain(f32_parts(&actual).1)
            .zip(f32_parts(&expected).0.iter().chain(f32_parts(&expected).1))
        {
            assert!((actual - expected).abs() <= 1e-5);
        }
    }
}

#[test]
fn metal_prepared_state_reuses_without_readback_and_closes_idempotently() {
    let circuit = circuit!(1, h(0));
    let mut prepared = match metal::prepare_state(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(0),
        },
        true,
    ) {
        Ok(prepared) => prepared,
        Err(CoreError::DeviceUnavailable(_)) => return,
        Err(error) => panic!("unexpected Metal prepare error: {error:?}"),
    };
    let accounting = prepared.accounting().unwrap();
    assert_eq!(accounting.estimated_readback_bytes, 0);
    assert_eq!(accounting.actual_readback_bytes, 0);
    prepared.run_no_readback().unwrap();
    prepared.run_no_readback().unwrap();
    prepared.dispose().unwrap();
    prepared.dispose().unwrap();
    assert_eq!(
        prepared.single_term_z_expectation(&[0]),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    );
    assert_eq!(
        prepared.marginal_probabilities(&[0]),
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
    assert_eq!(
        prepared.run_no_readback(),
        Err(CoreError::InvalidInput(
            "prepared state is already disposed"
        ))
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_prepared_reductions_reuse_one_state_with_small_payload_metrics() {
    let circuit = circuit!(3);
    let norm = 1.0_f32 / 2.0_f32.sqrt();
    let re = [norm, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let im = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, norm];
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector { re: &re, im: &im },
    };
    let z_terms = vec![vec![2], vec![0, 1, 2], vec![2]];
    let pauli_terms = vec![
        vec![(Pauli::X, 0), (Pauli::Y, 1), (Pauli::Z, 2)],
        vec![(Pauli::Z, 0), (Pauli::Z, 1)],
        vec![(Pauli::X, 0), (Pauli::Y, 1), (Pauli::Z, 2)],
    ];
    let single_oracle =
        cpu::single_term_z_expectation_with_options(&circuit, &[0], options).unwrap();
    let z_oracle =
        cpu::multi_term_z_expectations_with_options(&circuit, &z_terms, options).unwrap();
    let pauli_oracle =
        cpu::general_pauli_expectations_with_options(&circuit, &pauli_terms, options).unwrap();
    let mut prepared = metal::prepare_state(&circuit, options, true).unwrap();

    let single = prepared.single_term_z_expectation(&[0]).unwrap();
    let z = prepared.multi_term_z_expectations(&z_terms).unwrap();
    let pauli = prepared.general_pauli_expectations(&pauli_terms).unwrap();

    assert_eq!(single.values.len(), 1);
    assert!((single.values[0] - single_oracle).abs() <= 1e-5);
    assert_eq!(z.values.len(), z_oracle.len());
    assert_eq!(pauli.values.len(), pauli_oracle.len());
    for (actual, expected) in z.values.iter().zip(z_oracle) {
        assert!((actual - expected).abs() <= 1e-5);
    }
    for (actual, expected) in pauli.values.iter().zip(pauli_oracle) {
        assert!((actual - expected).abs() <= 1e-5);
    }
    assert_eq!(z.values[0], z.values[2]);
    assert_eq!(pauli.values[0], pauli.values[2]);

    let scalar_bytes = std::mem::size_of::<f32>();
    let state_len = 1usize << circuit.n_qubits();
    for (result, term_count) in [
        (&single, 1usize),
        (&z, z_terms.len()),
        (&pauli, pauli_terms.len()),
    ] {
        assert_eq!(result.host_device_transfer_bytes, term_count * scalar_bytes);
        assert!(result.host_device_transfer_seconds >= 0.0);
        assert_eq!(
            result.reduction_dispatch_count,
            term_count * circuit.n_qubits()
        );
        assert_eq!(result.temporary_buffer_bytes, state_len * scalar_bytes);
    }

    let accounting = prepared.accounting().unwrap();
    let payload_bytes = (1 + z_terms.len() + pauli_terms.len()) * scalar_bytes;
    assert_eq!(accounting.estimated_readback_bytes, payload_bytes);
    assert_eq!(accounting.actual_readback_bytes, payload_bytes);
    assert_eq!(
        accounting.host_device_transfer_seconds,
        single.host_device_transfer_seconds
            + z.host_device_transfer_seconds
            + pauli.host_device_transfer_seconds
    );
    assert!(payload_bytes < state_len * 2 * scalar_bytes);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_prepared_pauli_batches_preserve_pairwise_results_and_input_slots() -> Result<(), CoreError>
{
    gpu_pauli::check_prepared_batches(
        metal::prepare_state,
        |circuit, terms| {
            Ok(metal::general_pauli_expectations_with_metrics(circuit, terms)?.expectations)
        },
        0.0,
    )
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_prepared_marginal_probabilities_preserve_subset_order_and_readback_size() {
    let circuit = circuit!(2, x(0); h(1));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let mut prepared = metal::prepare_state(&circuit, options, true).unwrap();

    let marginal = prepared.marginal_probabilities(&[1, 0]).unwrap();
    assert_eq!(marginal.values.len(), 4);
    assert_eq!(marginal.values[0], 0.0);
    assert_eq!(marginal.values[1], 0.0);
    assert!((marginal.values[2] - 0.5).abs() <= 1e-5);
    assert!((marginal.values[3] - 0.5).abs() <= 1e-5);
    assert_eq!(
        marginal.host_device_transfer_bytes,
        4 * std::mem::size_of::<f32>()
    );
    assert_eq!(marginal.reduction_dispatch_count, 1);
    assert!(marginal.temporary_buffer_bytes >= std::mem::size_of::<u32>());

    let empty = prepared.marginal_probabilities(&[]).unwrap();
    assert_eq!(empty.values, vec![1.0]);
    assert_eq!(empty.host_device_transfer_bytes, std::mem::size_of::<f32>());

    let accounting = prepared.accounting().unwrap();
    assert_eq!(
        accounting.estimated_readback_bytes,
        5 * std::mem::size_of::<f32>()
    );
    assert_eq!(
        accounting.actual_readback_bytes,
        5 * std::mem::size_of::<f32>()
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_prepared_marginal_probabilities_validate_before_dispatch() {
    let circuit = circuit!(2);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Zero,
    };
    let mut prepared = metal::prepare_state(&circuit, options, true).unwrap();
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
    assert_eq!(prepared.accounting().unwrap(), before);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_shots_measurement_collapse_and_following_gate_stay_on_device() {
    let circuit = circuit_with_clbits!(
        1,
        2,
        h(0);
        measure(vec![0], vec![0]);
        x(0);
        measure(vec![0], vec![1]);
    );
    let counts = metal::run_shots(&circuit, 128, Precision::F32, Some(0x1234_5678)).unwrap();
    assert_eq!(counts.iter().map(|(_, count)| *count).sum::<usize>(), 128);
    assert!(counts
        .iter()
        .all(|(key, _)| *key == vec![1] || *key == vec![2]));
    let repeated = metal::run_shots(&circuit, 128, Precision::F32, Some(0x1234_5678)).unwrap();
    assert_eq!(counts, repeated);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_shots_overwrite_cbits_in_order_across_words() {
    // M-002: clear c65, preserve c64 and set c0.
    let circuit = circuit_with_clbits!(
        3, 66,
        x(0);
        x(1);
        measure(vec![0, 1], vec![65, 64]);
        measure(vec![2, 0], vec![65, 0]);
    );
    assert_eq!(
        metal::run_shots(&circuit, 8, Precision::F32, Some(7)).unwrap(),
        vec![(vec![1, 1], 8)]
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_run_shots_preserves_relative_phase() {
    // M-006: conjugate only the preparation, keeping the Y readout fixed.
    for (phase, expected) in [
        (Gate::S { target: 1 }, [0, 9]),
        (Gate::Sdag { target: 1 }, [1, 8]),
    ] {
        let circuit = circuit_with_clbits!(
            2, 4,
            h(0);
            h(1);
            cz(0, 1);
            push(phase);
            measure(vec![0], vec![3]);
            sdag(1);
            h(1);
            measure(vec![1], vec![0]);
        );
        let counts = metal::run_shots(&circuit, 32, Precision::F32, Some(7)).unwrap();
        assert_eq!(counts.iter().map(|(_, count)| count).sum::<usize>(), 32);
        assert!(
            counts.len() == 2
                && expected.into_iter().all(|key| counts
                    .iter()
                    .any(|(bits, count)| bits == &[key] && *count > 0)),
            "expected {expected:?}, got {counts:?}"
        );
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_shots_unitary_swap_preserves_nonzero_padded_rows_for_following_gates() {
    let x_re = [0.0, 1.0, 1.0, 0.0];
    let x_im = [0.0; 4];
    let circuit = circuit_with_clbits!(
        1,
        1,
        unitary_matrix(&[0], &x_re, &x_im);
        x(0);
        measure(vec![0], vec![0]);
    );

    assert_eq!(
        metal::run_shots(&circuit, 3, Precision::F32, Some(11)).unwrap(),
        vec![(vec![0], 3)]
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_shots_supplied_seed_top_bits_change_the_device_stream() {
    let mut builder = CircuitBuilder::new_with_clbits(8, 8).unwrap();
    for qubit in 0..8 {
        builder.h(qubit).unwrap();
    }
    builder.measure((0..8).collect(), (0..8).collect()).unwrap();
    let circuit = builder.build().unwrap();

    let low = metal::run_shots(&circuit, 512, Precision::F32, Some(0x0123_4567_89ab_cdef)).unwrap();
    let high =
        metal::run_shots(&circuit, 512, Precision::F32, Some(0x8123_4567_89ab_cdef)).unwrap();
    assert_ne!(low, high);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_global_phase_pauli_and_multi_controlled() {
    let matrix = qulomb_core::gate::SingleQubitMatrixF64 {
        re: [0.0, 1.0, 1.0, 0.0],
        im: [0.0; 4],
    };
    let circuit = circuit!(
        3,
        h(0);
        global_phase(0.37);
        pauli(vec![0, 2], vec![Pauli::Y, Pauli::Z]);
        multi_controlled(vec![0, 1], 2, matrix);
    );
    assert_matches_cpu(&circuit);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_mixed_pauli_rotation() {
    let circuit = circuit!(
        3,
        h(0);
        pauli_rotation(vec![2, 0, 1], vec![Pauli::X, Pauli::Y, Pauli::Z], 0.713);
    );
    assert_matches_cpu(&circuit);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_pauli_rotation_runs_preserve_complex_phases_and_boundaries() -> Result<(), CoreError> {
    gpu_pauli::check_complex_rotations(run_pauli)
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_pauli_rotation_runs_preserve_noncommuting_order_and_relative_signs(
) -> Result<(), CoreError> {
    gpu_pauli::check_noncommuting_rotations(run_pauli)
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_small_pauli_rotations_limit_drift_across_chunks() -> Result<(), CoreError> {
    gpu_pauli::check_small_rotations(run_pauli)
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_noncanonical_three_target_unitary_f32_and_f64() {
    let mut re = vec![0.0f32; 64];
    let im = vec![0.0f32; 64];
    for index in 0..8 {
        re[index * 8 + index] = 1.0;
    }
    re[0] = 0.0;
    re[5] = 1.0;
    re[5 * 8 + 5] = 0.0;
    re[5 * 8] = 1.0;
    let targets = vec![2, 0, 1];
    let circuit = circuit!(3, unitary_matrix(&targets, &re, &im));
    assert_matches_cpu(&circuit);
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(0),
    };
    let mapped = metal::run_with_options(&circuit, options).unwrap();
    let (mapped_re, mapped_im) = f32_parts(&mapped);
    assert!((mapped_re[6] - 1.0).abs() <= 1e-5);
    assert!(mapped_im[6].abs() <= 1e-5);
    let re64: Vec<f64> = re.iter().copied().map(f64::from).collect();
    let im64 = vec![0.0f64; 64];
    let circuit_f64 = circuit!(3, unitary_matrix_f64(&targets, &re64, &im64));
    assert_matches_cpu(&circuit_f64);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_multi_controlled_active_all_controls_one_changes_target() {
    let matrix = qulomb_core::gate::SingleQubitMatrixF64 {
        re: [0.0, 1.0, 1.0, 0.0],
        im: [0.0; 4],
    };
    let circuit = circuit!(3, multi_controlled(vec![0, 1], 2, matrix));
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::Basis(3),
    };
    let cpu = cpu::run_with_options(&circuit, options).unwrap();
    let metal = metal::run_with_options(&circuit, options).unwrap();
    assert_matches_cpu_with_options(&circuit, options);
    let (cpu_re, cpu_im) = f32_parts(&cpu);
    let (metal_re, metal_im) = f32_parts(&metal);
    assert!(cpu_re[7].abs() > 0.9 && cpu_im[7].abs() < 1e-5);
    assert!((metal_re[7] - cpu_re[7]).abs() <= 1e-5);
    assert!((metal_im[7] - cpu_im[7]).abs() <= 1e-5);
}

fn assert_matches_cpu(circuit: &Circuit) {
    let cpu = cpu::run(circuit).unwrap();
    let metal = metal::run(circuit).unwrap();
    assert_eq!(f32_parts(&cpu).0.len(), f32_parts(&metal).0.len());
    assert_eq!(f32_parts(&cpu).1.len(), f32_parts(&metal).1.len());
    for ((cpu_re, cpu_im), (metal_re, metal_im)) in f32_parts(&cpu)
        .0
        .iter()
        .zip(f32_parts(&cpu).1)
        .zip(f32_parts(&metal).0.iter().zip(f32_parts(&metal).1))
    {
        assert!((cpu_re - metal_re).abs() <= 1e-5);
        assert!((cpu_im - metal_im).abs() <= 1e-5);
    }
}

fn assert_matches_cpu_with_options(circuit: &Circuit, options: RunOptions<'_>) {
    let cpu = cpu::run_with_options(circuit, options).unwrap();
    let metal = metal::run_with_options(circuit, options).unwrap();
    assert_eq!(f32_parts(&cpu).0.len(), f32_parts(&metal).0.len());
    assert_eq!(f32_parts(&cpu).1.len(), f32_parts(&metal).1.len());
    for ((cpu_re, cpu_im), (metal_re, metal_im)) in f32_parts(&cpu)
        .0
        .iter()
        .zip(f32_parts(&cpu).1)
        .zip(f32_parts(&metal).0.iter().zip(f32_parts(&metal).1))
    {
        assert!((cpu_re - metal_re).abs() <= 1e-5);
        assert!((cpu_im - metal_im).abs() <= 1e-5);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_diagonal_inventory_is_one_dispatch_with_initial_state_and_no_readback() {
    let circuit = diagonal_inventory_circuit();
    let norm = 1.0f32 / (8.0f32).sqrt();
    let re = [norm; 8];
    let im = [0.0f32; 8];
    let options = RunOptions {
        precision: Precision::F32,
        initial_state: InitialState::F32StateVector { re: &re, im: &im },
    };
    assert_matches_cpu_with_options(&circuit, options);
    let result = metal::run_with_options_and_metrics(&circuit, options).unwrap();
    assert_eq!(result.kernel_dispatch_count, 1);
    metal::run_no_readback_with_options(&circuit, options, true).unwrap();
}

#[test]
fn metal_rejects_invalid_basis_initial_state() {
    let circuit = circuit!(2);
    let result = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Basis(4),
        },
    );

    assert_eq!(
        result,
        Err(CoreError::BasisIndexOutOfRange {
            index: 4,
            state_len: 4,
        })
    );

    // An invalid payload wins over an otherwise unsupported precision.
    let unsupported_precision = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Basis(4),
        },
    );
    assert_eq!(
        unsupported_precision,
        Err(CoreError::BasisIndexOutOfRange {
            index: 4,
            state_len: 4,
        })
    );
}

#[test]
fn metal_initial_state_validation_uses_cpu_error_taxonomy_and_precedence() {
    let circuit = circuit!(1);

    let shape = metal::run_with_options(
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
            "initial_state shape must be (2**n,)",
        ))
    );

    // Payload validation precedes dtype/precision capability checks.
    let malformed_f32_with_f64_precision = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F32StateVector {
                re: &[f32::NAN, 0.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        malformed_f32_with_f64_precision,
        Err(CoreError::InvalidInput(
            "initial_state values must be finite",
        ))
    );

    let non_finite = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &[f32::NAN, 0.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        non_finite,
        Err(CoreError::InvalidInput(
            "initial_state values must be finite",
        ))
    );

    let non_normalized = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &[1.0, 1.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        non_normalized,
        Err(CoreError::InvalidInput("initial_state must be normalized"))
    );

    let dtype_mismatch = metal::run_with_options(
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
        dtype_mismatch,
        Err(CoreError::UnsupportedCapability(
            "initial_state dtype must match precision",
        ))
    );

    let unsupported_f64 = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::F64StateVector {
                re: &[1.0, 0.0],
                im: &[0.0, 0.0],
            },
        },
    );
    assert_eq!(
        unsupported_f64,
        Err(CoreError::UnsupportedCapability(
            "unsupported precision for device: metal does not support f64",
        ))
    );

    let invalid_f64 = metal::run_with_options(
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
        invalid_f64,
        Err(CoreError::InvalidInput(
            "initial_state values must be finite",
        ))
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_f32_statevector_initial_state() {
    let circuit = circuit!(1, h(0));
    let re = [0.0, 1.0];
    let im = [0.0, 0.0];

    assert_matches_cpu_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector { re: &re, im: &im },
        },
    );
}

#[test]
fn metal_rejects_f64_statevector_initial_state() {
    let circuit = circuit!(1);
    let re = [1.0, 0.0];
    let im = [0.0, 0.0];
    let result = metal::run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F64StateVector { re: &re, im: &im },
        },
    );

    assert_eq!(
        result,
        Err(CoreError::UnsupportedCapability(
            "initial_state dtype must match precision",
        ))
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_extended_single_qubit_sequence() {
    let circuit = circuit!(
        1,
        h(0);
        y(0);
        z(0);
        s(0);
        sdag(0);
        t(0);
        tdag(0);
        rx(0, 0.31);
        ry(0, -0.27);
        rz(0, 0.19);
    );
    assert_matches_cpu(&circuit);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_cz_and_swap() {
    let circuit = circuit!(2, h(0); h(1); cz(0, 1); swap(0, 1));
    assert_matches_cpu(&circuit);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_probability_readback_matches_cpu_probabilities() {
    let circuit = circuit!(2, h(0); cnot(0, 1); rz(1, 0.37));
    let cpu = qulomb_core::simulator::cpu::run(&circuit).unwrap();
    let metal = metal::probabilities_with_metrics(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(f32_parts(&cpu).0.len(), metal.probabilities.len());
    for ((re, im), probability) in f32_parts(&cpu)
        .0
        .iter()
        .zip(f32_parts(&cpu).1)
        .zip(metal.probabilities)
    {
        assert!((re * re + im * im - probability).abs() <= 1e-5);
    }
    assert!(metal.host_device_transfer_seconds >= 0.0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_probability_readback_applies_nonzero_initial_state() {
    let circuit = circuit!(1, x(0));
    let initial_re = [0.0, 1.0];
    let initial_im = [0.0, 0.0];
    let metal = metal::probabilities_with_metrics(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::F32StateVector {
                re: &initial_re,
                im: &initial_im,
            },
        },
    )
    .unwrap();

    assert_eq!(metal.probabilities, [1.0, 0.0]);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_match_cpu_probability_reference_matrix() {
    // Frozen outputs of tests.support.sampling.sample_distribution_tolerance
    // for categories = 1 << n_qubits; the Python helper is the sole authority.
    for (n_qubits, shots, tolerance) in [
        (3_usize, 128_usize, 0.20227031998873976_f64),
        (3, 4096, 0.03461975141719771),
        (8, 128, 0.23442202015545277),
        (8, 4096, 0.04030342272083757),
    ] {
        let circuit = ghz_circuit(n_qubits);
        let cpu = cpu::run(&circuit).unwrap();
        let (cpu_re, cpu_im) = f32_parts(&cpu);
        let first = match metal::sample_counts_with_metrics(&circuit, shots, 0x00c0_ffee) {
            Ok(result) => result,
            Err(CoreError::DeviceUnavailable(message)) => {
                eprintln!("native-unavailable: Metal sampler matrix skipped: {message}");
                return;
            }
            Err(error) => panic!("unexpected Metal sampler matrix error: {error:?}"),
        };
        let repeated = metal::sample_counts_with_metrics(&circuit, shots, 0x00c0_ffee).unwrap();

        assert_eq!(first.counts, repeated.counts);
        assert_eq!(first.counts.len(), 1 << n_qubits);
        let total: u64 = first.counts.iter().map(|count| u64::from(*count)).sum();
        assert_eq!(total, shots as u64);

        let ghz_high_state = (1 << n_qubits) - 1;
        for (state, count) in first.counts.iter().enumerate() {
            if state != 0 && state != ghz_high_state {
                assert_eq!(
                    *count, 0,
                    "native sampler emitted unsupported state {state}"
                );
            }
            let expected_probability = f64::from(cpu_re[state]) * f64::from(cpu_re[state])
                + f64::from(cpu_im[state]) * f64::from(cpu_im[state]);
            let observed_probability = f64::from(*count) / shots as f64;
            assert!(
                (observed_probability - expected_probability).abs() <= tolerance,
                "state {state}: observed {observed_probability}, expected {expected_probability}, tolerance {tolerance}"
            );
        }
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_never_selects_zero_probability_fallback() {
    let circuit = circuit!(2, h(0));

    let result = metal::sample_counts_with_metrics(&circuit, 1, 0xd5f9_efc4).unwrap();

    assert_eq!(result.counts.iter().sum::<u32>(), 1);
    assert_eq!(result.counts[2], 0);
    assert_eq!(result.counts[3], 0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_skips_zero_probability_basis_at_zero_threshold() {
    let circuit = circuit!(1, x(0));

    let result = metal::sample_counts_with_metrics(&circuit, 1, 0).unwrap();

    assert_eq!(result.counts, vec![0, 1]);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_reaches_low_probability_support() {
    // sin(0.0002 / 2)^2 is positive but below 2^-24, while the preceding
    // cos term rounds to 1.0 in the sampler's f32 state vector. The
    // exponential race must still retain the positive support point.
    let circuit = circuit!(1, ry(0, 0.0002));

    // This seed gives basis 1 the smallest *non-zero* endpoint code.  The
    // regression must not depend on the zero endpoint that used to arise from
    // pair-hash cancellation.
    let result = metal::sample_counts_with_metrics(&circuit, 1, 0x760b_9653).unwrap();

    assert_eq!(result.counts, vec![0, 1]);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_does_not_force_tiny_zero_seed_outcome() {
    // RY followed by X gives probabilities approximately [1e-8, 1-1e-8].
    // With seed=shot=0, the old XOR pair hash made basis 0's endpoint exactly
    // zero, so the tiny-probability basis won deterministically.  Multiple
    // shots make sure this is not just a single-shot boundary assertion.
    let circuit = circuit!(1, ry(0, 0.0002); x(0));

    let result = metal::sample_counts_with_metrics(&circuit, 2, 0).unwrap();

    assert_eq!(result.counts.iter().sum::<u32>(), 2);
    assert_eq!(result.counts, vec![0, 2]);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_exponential_race_preserves_distribution() {
    let circuit = circuit!(1, h(0));

    let result = metal::sample_counts_with_metrics(&circuit, 100_000, 0x91e1_0da5).unwrap();

    assert_eq!(result.counts.iter().sum::<u32>(), 100_000);
    assert!(
        (48_500..=51_500).contains(&result.counts[0]),
        "balanced-state count outside deterministic 4.7-sigma bound: {:?}",
        result.counts
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_sample_counts_do_not_reject_statevectors_over_retired_state_size_cap() {
    let circuit = circuit!(25);

    match metal::sample_counts_with_metrics(&circuit, 1, 123) {
        Ok(result) => {
            assert_eq!(result.counts.len(), 1 << 25);
            assert_eq!(
                result
                    .counts
                    .iter()
                    .map(|count| u64::from(*count))
                    .sum::<u64>(),
                1
            );
        }
        Err(CoreError::UnsupportedCapabilityWithCode {
            code: UnsupportedCapabilityCode::NativeSamplerCountsQubitLimit,
            ..
        }) => panic!("retired native-counts qubit gate was selected"),
        Err(
            CoreError::DeviceUnavailable(_)
            | CoreError::ResourceLimitExceeded { .. }
            | CoreError::ResourceAllocationFailed { .. }
            | CoreError::BackendExecutionFailed(_),
        ) => {}
        Err(error) => panic!("unexpected native-counts admission error: {error:?}"),
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn metal_native_sample_counts_rejects_unhashable_basis_index_before_device_work() {
    let circuit = circuit!(33);

    assert_eq!(
        metal::sample_counts_with_metrics(&circuit, 1, 123).unwrap_err(),
        CoreError::UnsupportedCapability(
            "metal native sampler counts require basis indices <= u32::MAX"
        )
    );
}

#[test]
fn metal_native_sample_counts_zero_shots_returns_dense_zero_counts() {
    let circuit = circuit!(2);

    let result = metal::sample_counts_with_metrics(&circuit, 0, 123).unwrap();

    assert_eq!(result.counts, vec![0, 0, 0, 0]);
    assert_eq!(result.host_device_transfer_seconds, 0.0);
    assert_eq!(result.host_device_transfer_bytes, 0);
}

#[test]
fn metal_native_compact_sample_counts_zero_shots_avoid_device_execution() {
    let circuit = circuit!(2);

    let result = metal::sample_compact_counts_with_metrics(&circuit, 0, 123).unwrap();

    assert_eq!(
        decode_dense_sample_counts(&result.payload, 2, Precision::F32, 0).unwrap(),
        vec![0, 0, 0, 0]
    );
    assert_eq!(result.host_device_transfer_seconds, 0.0);
    assert_eq!(result.host_device_transfer_bytes, 0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_compact_sample_counts_decode_to_dense_counts() {
    let circuit = circuit!(2, h(0); cnot(0, 1));
    let dense = metal::sample_counts_with_metrics(&circuit, 256, 123).unwrap();
    let compact = metal::sample_compact_counts_with_metrics(&circuit, 256, 123).unwrap();

    assert_eq!(
        decode_dense_sample_counts(&compact.payload, 2, Precision::F32, 256).unwrap(),
        dense.counts
    );
}

#[test]
fn metal_native_ideal_counts_rejects_shots_that_exceed_f32_integer_precision() {
    let circuit = circuit!(1);

    let result = metal::ideal_counts_with_metrics(&circuit, (1 << 24) + 1);

    assert_eq!(
        result.unwrap_err().to_string(),
        "unsupported capability: native ideal counts require shots <= 16777216"
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_native_ideal_counts_match_known_f32_distributions_and_are_reproducible() {
    let cases = vec![
        (circuit!(1, h(0)), vec![0.5_f64, 0.5]),
        (circuit!(2, x(0)), vec![0.0_f64, 1.0, 0.0, 0.0]),
        (circuit!(2, h(0); cnot(0, 1)), vec![0.5_f64, 0.0, 0.0, 0.5]),
    ];
    let shots = 4096_usize;

    for (circuit, expected_probabilities) in cases {
        let first = metal::ideal_counts_with_metrics(&circuit, shots).unwrap();
        let repeated = metal::ideal_counts_with_metrics(&circuit, shots).unwrap();

        assert_eq!(first.weighted_counts, repeated.weighted_counts);
        assert_eq!(first.weighted_counts.len(), expected_probabilities.len());

        let total: f64 = first
            .weighted_counts
            .iter()
            .map(|count| f64::from(*count))
            .sum();
        assert!(
            (total - shots as f64).abs() <= 1e-2,
            "ideal weighted-count total {total} differs from shots {shots}"
        );

        for (state, (actual, expected_probability)) in first
            .weighted_counts
            .iter()
            .zip(expected_probabilities)
            .enumerate()
        {
            let expected = expected_probability * shots as f64;
            if expected_probability == 0.0 {
                assert_eq!(*actual, 0.0, "zero-probability state {state} was emitted");
            } else {
                assert!(
                    (f64::from(*actual) - expected).abs() <= 1e-2,
                    "state {state}: ideal count {}, expected {expected}",
                    actual
                );
            }
        }
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_single_term_z_expectation_matches_cpu_without_probability_readback() {
    let circuits = [
        circuit!(3, h(0); cnot(0, 1); x(2)),
        circuit!(5, h(0); cnot(0, 1); x(4)),
    ];

    for circuit in circuits {
        let cpu = cpu::single_term_z_expectation(&circuit, &[0, 1]).unwrap();
        let metal = metal::single_term_z_expectation_with_metrics(&circuit, &[0, 1]).unwrap();

        assert!((cpu - metal.expectation).abs() <= 1e-5);
        assert_eq!(metal.host_device_transfer_bytes, std::mem::size_of::<f32>());
        assert!(metal.host_device_transfer_seconds >= 0.0);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_canonical_pairwise_reduction_is_repeatable_and_within_oracle_tolerance() {
    let angles = [
        2.576_189_3f32,
        1.147_277_8,
        2.186_327_5,
        2.664_761,
        1.999_605_2,
        1.717_024_2,
        2.367_432_8,
        2.227_595_8,
        1.470_193,
        1.790_275_2,
        2.318_82,
        0.243_234_32,
        2.016_503,
        2.287_613_6,
        1.262_226_9,
        1.591_834_9,
    ];
    let mut builder = CircuitBuilder::new(angles.len()).unwrap();
    for (qubit, angle) in angles.into_iter().enumerate() {
        builder.ry(qubit, angle).unwrap();
    }
    let circuit = builder.build().unwrap();
    let terms = vec![vec![0], vec![0, 1], vec![0]];
    let oracle = [
        f64::from(angles[0]).cos(),
        f64::from(angles[0]).cos() * f64::from(angles[1]).cos(),
        f64::from(angles[0]).cos(),
    ];
    let cpu = cpu::multi_term_z_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();
    let first = metal::multi_term_z_expectations_with_metrics(&circuit, &terms).unwrap();
    let second = metal::multi_term_z_expectations_with_metrics(&circuit, &terms).unwrap();

    assert_eq!(first.expectations, second.expectations);
    assert_eq!(first.reduction_dispatch_count, terms.len() * angles.len());
    assert_eq!(
        second.reduction_dispatch_count,
        first.reduction_dispatch_count
    );
    for ((metal, cpu), expected) in first.expectations.iter().zip(cpu).zip(oracle) {
        assert!((metal - expected).abs() <= 1e-5);
        assert!((metal - cpu).abs() <= 1e-5);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_single_term_z_expectation_uses_little_endian_parity() {
    let circuit = circuit!(2, x(0));

    assert!((metal::single_term_z_expectation(&circuit, &[0]).unwrap() + 1.0).abs() <= 1e-5);
    assert!((metal::single_term_z_expectation(&circuit, &[1]).unwrap() - 1.0).abs() <= 1e-5);
    assert!((metal::single_term_z_expectation(&circuit, &[0, 1]).unwrap() + 1.0).abs() <= 1e-5);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_multi_term_z_expectations_match_cpu_with_small_vector_readback() {
    let circuit = circuit!(3, h(0); cnot(0, 1); x(2));
    let terms = vec![vec![0, 1], vec![0, 2], vec![2], vec![0, 1]];
    let cpu = cpu::multi_term_z_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();
    let metal = metal::multi_term_z_expectations_with_metrics(&circuit, &terms).unwrap();

    assert_eq!(cpu.len(), metal.expectations.len());
    for (cpu, metal) in cpu.iter().zip(&metal.expectations) {
        assert!((cpu - metal).abs() <= 1e-5);
    }
    assert_eq!(
        metal.host_device_transfer_bytes,
        terms.len() * std::mem::size_of::<f32>()
    );
    assert!(metal.host_device_transfer_seconds >= 0.0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_general_pauli_expectations_match_cpu_with_small_vector_readback() {
    let circuit = circuit!(3, h(0); s(0); rx(1, 0.37); cnot(0, 2); ry(2, -0.41));
    let terms = vec![
        vec![(Pauli::X, 0), (Pauli::Y, 1), (Pauli::Z, 2)],
        vec![(Pauli::Y, 0), (Pauli::Y, 2)],
        vec![(Pauli::Z, 1), (Pauli::X, 2)],
        vec![(Pauli::Y, 0), (Pauli::Y, 2)],
    ];
    let cpu = cpu::general_pauli_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();
    let metal = metal::general_pauli_expectations_with_metrics(&circuit, &terms).unwrap();

    assert_eq!(cpu.len(), metal.expectations.len());
    for (cpu, metal) in cpu.iter().zip(&metal.expectations) {
        assert!((cpu - metal).abs() <= 1e-5);
    }
    assert_eq!(
        metal.host_device_transfer_bytes,
        terms.len() * std::mem::size_of::<f32>()
    );
    assert!(metal.host_device_transfer_seconds >= 0.0);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_single_term_reduction_strategies_match_and_report_comparison_metrics() {
    let circuit = circuit!(9, h(0); cnot(0, 1); x(8));
    let cpu = cpu::single_term_z_expectation(&circuit, &[0, 1, 8]).unwrap();

    let pairwise = metal::single_term_z_expectation_with_strategy_and_metrics(
        &circuit,
        &[0, 1, 8],
        metal::MetalReductionStrategy::Pairwise,
    )
    .unwrap();
    let block = metal::single_term_z_expectation_with_strategy_and_metrics(
        &circuit,
        &[0, 1, 8],
        metal::MetalReductionStrategy::Block,
    )
    .unwrap();
    let fused = metal::single_term_z_expectation_with_strategy_and_metrics(
        &circuit,
        &[0, 1, 8],
        metal::MetalReductionStrategy::FusedBlock,
    )
    .unwrap();

    for result in [&pairwise, &block, &fused] {
        assert!((cpu - result.expectation).abs() <= 1e-5);
        assert_eq!(
            result.host_device_transfer_bytes,
            std::mem::size_of::<f32>()
        );
        assert!(result.reduction_dispatch_count > 0);
        assert!(result.temporary_buffer_bytes > 0);
    }
    assert!(block.reduction_dispatch_count < pairwise.reduction_dispatch_count);
    assert!(fused.reduction_dispatch_count < pairwise.reduction_dispatch_count);
    assert!(fused.temporary_buffer_bytes < block.temporary_buffer_bytes);
    assert_eq!(pairwise.reduction_dispatch_count, 9);
    assert_eq!(block.reduction_dispatch_count, 2);
    assert_eq!(fused.reduction_dispatch_count, 2);
    assert_eq!(
        pairwise.temporary_buffer_bytes,
        512 * std::mem::size_of::<f32>()
    );
    assert_eq!(
        block.temporary_buffer_bytes,
        514 * std::mem::size_of::<f32>()
    );
    assert_eq!(fused.temporary_buffer_bytes, 3 * std::mem::size_of::<f32>());
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_block_reduction_zero_pads_incomplete_first_block() {
    let circuit = circuit!(7, h(0); cnot(0, 1); x(6));
    let cpu = cpu::single_term_z_expectation(&circuit, &[0, 1, 6]).unwrap();

    for strategy in [
        metal::MetalReductionStrategy::Block,
        metal::MetalReductionStrategy::FusedBlock,
    ] {
        let metal = metal::single_term_z_expectation_with_strategy_and_metrics(
            &circuit,
            &[0, 1, 6],
            strategy,
        )
        .unwrap();
        assert!((cpu - metal.expectation).abs() <= 1e-5);
        assert_eq!(metal.reduction_dispatch_count, 1);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_multi_term_reduction_strategies_match_and_keep_small_vector_readback() {
    let circuit = circuit!(9, h(0); cnot(0, 1); x(8));
    let terms = vec![vec![0, 1], vec![0, 8], vec![8], vec![0, 1, 8]];
    let cpu = cpu::multi_term_z_expectations_with_options(
        &circuit,
        &terms,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    for strategy in [
        metal::MetalReductionStrategy::Pairwise,
        metal::MetalReductionStrategy::Block,
        metal::MetalReductionStrategy::FusedBlock,
    ] {
        let metal =
            metal::multi_term_z_expectations_with_strategy_and_metrics(&circuit, &terms, strategy)
                .unwrap();
        assert_eq!(cpu.len(), metal.expectations.len());
        for (cpu, metal) in cpu.iter().zip(&metal.expectations) {
            assert!((cpu - metal).abs() <= 1e-5);
        }
        assert_eq!(
            metal.host_device_transfer_bytes,
            terms.len() * std::mem::size_of::<f32>()
        );
        assert!(metal.reduction_dispatch_count >= terms.len());
        assert!(metal.temporary_buffer_bytes > 0);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_matches_cpu_for_v2_gate_sequence() {
    let circuit = circuit!(
        3,
        sqrtx(0);
        sqrty(1);
        u1(0, 0.7);
        u2(1, 0.2, 0.3);
        u3(2, 0.4, 0.5, 0.6);
        toffoli(0, 1, 2);
        unitary_matrix(
            &[1, 0],
            &[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
            &[0.0; 16]
        );
    );

    assert_matches_cpu(&circuit);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_fused_unfused_and_cpu_reference_match_for_gate_fusion_cases() {
    let x_re = [0.0, 1.0, 1.0, 0.0];
    let x_im = [0.0; 4];
    let two_qubit_re = [
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    ];
    let two_qubit_im = [0.0; 16];
    let circuits = [
        circuit!(3, h(0); rz(0, 0.37); x(2); ry(1, -0.41)),
        circuit!(
            3,
            h(0);
            unitary_matrix(&[1], &x_re, &x_im);
            unitary_matrix(&[0, 1], &two_qubit_re, &two_qubit_im);
            toffoli(0, 1, 2);
            rz(2, -0.23);
        ),
    ];

    for circuit in circuits {
        let cpu = cpu::run(&circuit).unwrap();
        let metal_fused = metal::run(&circuit).unwrap();
        let metal_unfused = metal::run_unfused_with_options(
            &circuit,
            RunOptions {
                precision: Precision::F32,
                initial_state: InitialState::Zero,
            },
        )
        .unwrap();
        for (((cpu_re, cpu_im), (fused_re, fused_im)), (unfused_re, unfused_im)) in f32_parts(&cpu)
            .0
            .iter()
            .zip(f32_parts(&cpu).1)
            .zip(
                f32_parts(&metal_fused)
                    .0
                    .iter()
                    .zip(f32_parts(&metal_fused).1),
            )
            .zip(
                f32_parts(&metal_unfused)
                    .0
                    .iter()
                    .zip(f32_parts(&metal_unfused).1),
            )
        {
            assert!((cpu_re - fused_re).abs() <= 1e-5);
            assert!((cpu_im - fused_im).abs() <= 1e-5);
            assert!((cpu_re - unfused_re).abs() <= 1e-5);
            assert!((cpu_im - unfused_im).abs() <= 1e-5);
        }
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_mixed_target_gate_fusion_reports_backend_dispatch_count() {
    let circuit = circuit!(3, h(0); ry(2, 0.37); x(1));

    let fused = metal::run_with_metrics(&circuit).unwrap();
    let unfused = metal::run_unfused_with_options_and_metrics(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(fused.kernel_dispatch_count, 1);
    assert_eq!(unfused.kernel_dispatch_count, 3);
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_diagonal_mixed_boundaries_and_contiguous_cz_run_match_cpu() {
    let coexistence = circuit!(1, z(0); h(0); s(0));
    assert_matches_cpu(&coexistence);
    assert_eq!(
        metal::run_with_metrics(&coexistence)
            .unwrap()
            .kernel_dispatch_count,
        3
    );

    let contiguous = circuit!(2, h(0); h(1); z(0); cz(0, 1); s(1));
    assert_matches_cpu(&contiguous);
    assert_eq!(
        metal::run_with_metrics(&contiguous)
            .unwrap()
            .kernel_dispatch_count,
        2
    );
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_twelve_target_gate_fusion_uses_three_cost_bounded_dispatches() {
    let mut builder = CircuitBuilder::new(12).unwrap();
    for target in 0..12 {
        builder.ry(target, 0.17 + target as f32 * 0.03).unwrap();
    }
    let circuit = builder.build().unwrap();

    let cpu = cpu::run(&circuit).unwrap();
    let fused = metal::run_with_metrics(&circuit).unwrap();
    let unfused = metal::run_unfused_with_options_and_metrics(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(fused.kernel_dispatch_count, 3);
    assert_eq!(unfused.kernel_dispatch_count, 12);
    for (((cpu_re, cpu_im), (fused_re, fused_im)), (unfused_re, unfused_im)) in f32_parts(&cpu)
        .0
        .iter()
        .zip(f32_parts(&cpu).1)
        .zip(
            f32_parts(&fused.state)
                .0
                .iter()
                .zip(f32_parts(&fused.state).1),
        )
        .zip(
            f32_parts(&unfused.state)
                .0
                .iter()
                .zip(f32_parts(&unfused.state).1),
        )
    {
        assert!((cpu_re - fused_re).abs() <= 1e-5);
        assert!((cpu_im - fused_im).abs() <= 1e-5);
        assert!((cpu_re - unfused_re).abs() <= 1e-5);
        assert!((cpu_im - unfused_im).abs() <= 1e-5);
    }
}

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_thirteen_target_gate_fusion_uses_four_cost_bounded_dispatches() {
    let mut builder = CircuitBuilder::new(13).unwrap();
    for target in 0..13 {
        builder.ry(target, 0.17 + target as f32 * 0.03).unwrap();
    }
    let circuit = builder.build().unwrap();

    let cpu = cpu::run(&circuit).unwrap();
    let fused = metal::run_with_metrics(&circuit).unwrap();
    let unfused = metal::run_unfused_with_options_and_metrics(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();

    assert_eq!(fused.kernel_dispatch_count, 4);
    assert_eq!(unfused.kernel_dispatch_count, 13);
    for (((cpu_re, cpu_im), (fused_re, fused_im)), (unfused_re, unfused_im)) in f32_parts(&cpu)
        .0
        .iter()
        .zip(f32_parts(&cpu).1)
        .zip(
            f32_parts(&fused.state)
                .0
                .iter()
                .zip(f32_parts(&fused.state).1),
        )
        .zip(
            f32_parts(&unfused.state)
                .0
                .iter()
                .zip(f32_parts(&unfused.state).1),
        )
    {
        assert!((cpu_re - fused_re).abs() <= 1e-5);
        assert!((cpu_im - fused_im).abs() <= 1e-5);
        assert!((cpu_re - unfused_re).abs() <= 1e-5);
        assert!((cpu_im - unfused_im).abs() <= 1e-5);
    }
}

#[path = "support/gpu_shots.rs"]
mod gpu_shots;

#[test]
#[ignore = "requires Apple Silicon Metal runtime"]
fn metal_partial_batch_preserves_rng_and_dense_output() -> Result<(), qulomb_core::error::CoreError>
{
    gpu_shots::check_partial_batch(metal::run_shots)
}
