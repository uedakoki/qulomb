#![allow(clippy::expect_used, clippy::unwrap_used)]

use qulomb_core::{
    circuit::{Circuit, CircuitBuilder},
    error::CoreError,
    gate::{Gate, Pauli},
    parametric::{ParametricCircuit, ParametricCircuitBuilder},
    simulator::{cpu, InitialState, RunOptions},
    statevector::{Precision, StateVector, StateVectorParts},
};

fn plan_with_all_supported_families() -> ParametricCircuit {
    let mut builder = ParametricCircuitBuilder::new(2, 0, 3).unwrap();
    builder.push_concrete(Gate::H { target: 0 }).unwrap();
    builder.push_rx(0, 0).unwrap();
    builder.push_ry(1, 1).unwrap();
    // Slot zero is deliberately reused: this is one distinct parameter
    // consumed by two operations, not two parameters with equal values.
    builder
        .push_pauli_rotation(vec![0, 1], vec![Pauli::Z, Pauli::X], 0)
        .unwrap();
    builder.push_rz(0, 2).unwrap();
    builder.build()
}

fn concrete_oracle(values: &[f64]) -> Circuit {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.h(0).unwrap();
    builder.rx(0, values[0]).unwrap();
    builder.ry(1, values[1]).unwrap();
    builder
        .pauli_rotation(vec![0, 1], vec![Pauli::Z, Pauli::X], values[0])
        .unwrap();
    builder.rz(0, values[2]).unwrap();
    builder.build().unwrap()
}

fn empty_circuit(n_qubits: usize) -> Circuit {
    CircuitBuilder::new(n_qubits).unwrap().build().unwrap()
}

fn h_circuit(n_qubits: usize, target: usize) -> Circuit {
    let mut builder = CircuitBuilder::new(n_qubits).unwrap();
    builder.h(target).unwrap();
    builder.build().unwrap()
}

fn assert_state_close(actual: &StateVector, expected: &StateVector, tolerance: f64) {
    match (actual.parts(), expected.parts()) {
        (
            StateVectorParts::F32 {
                re: actual_re,
                im: actual_im,
            },
            StateVectorParts::F32 {
                re: expected_re,
                im: expected_im,
            },
        ) => {
            for (actual, expected) in actual_re
                .iter()
                .chain(actual_im)
                .zip(expected_re.iter().chain(expected_im))
            {
                assert!((f64::from(*actual) - f64::from(*expected)).abs() <= tolerance);
            }
        }
        (
            StateVectorParts::F64 {
                re: actual_re,
                im: actual_im,
            },
            StateVectorParts::F64 {
                re: expected_re,
                im: expected_im,
            },
        ) => {
            for (actual, expected) in actual_re
                .iter()
                .chain(actual_im)
                .zip(expected_re.iter().chain(expected_im))
            {
                assert!((actual - expected).abs() <= tolerance);
            }
        }
        _ => panic!("statevector precision mismatch"),
    }
}

fn run_cpu(circuit: &Circuit, precision: Precision) -> StateVector {
    cpu::run_with_options(
        circuit,
        RunOptions {
            precision,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap()
}

#[test]
fn shared_slots_preserve_signed_zero_after_rebinding() {
    let mut builder = ParametricCircuitBuilder::new(3, 0, 2).unwrap();
    builder.push_rx(0, 0).unwrap();
    builder.push_ry(1, 1).unwrap();
    builder.push_rz(2, 0).unwrap();
    let plan = builder.build();
    let first = plan.bind(&[0.0, -0.0]).unwrap();
    let second = plan.bind(&[-0.0, 0.0]).unwrap();
    for (circuit, a, b) in [(first, 0.0_f64, -0.0_f64), (second, -0.0, 0.0)] {
        let [Gate::Rx {
            target: 0,
            angle: x,
        }, Gate::Ry {
            target: 1,
            angle: y,
        }, Gate::Rz {
            target: 2,
            angle: z,
        }] = circuit.gates()
        else {
            panic!("unexpected bound gate sequence");
        };
        assert_eq!(x.to_bits(), a.to_bits());
        assert_eq!(y.to_bits(), b.to_bits());
        assert_eq!(z.to_bits(), a.to_bits());
    }
}

#[test]
fn reusable_plan_matches_concrete_cpu_execution_and_keeps_vectors_isolated() {
    let plan = plan_with_all_supported_families();
    let first_values = [0.19, -0.38, 0.71];
    let second_values = [-0.51, 0.27, -0.13];

    assert_eq!(plan.parameter_count(), 3);
    assert_eq!(
        plan.gates()
            .iter()
            .filter_map(|gate| match gate {
                qulomb_core::parametric::ParametricGate::Rx { slot, .. }
                | qulomb_core::parametric::ParametricGate::Ry { slot, .. }
                | qulomb_core::parametric::ParametricGate::Rz { slot, .. }
                | qulomb_core::parametric::ParametricGate::PauliRotation { slot, .. } => {
                    Some(*slot)
                }
                qulomb_core::parametric::ParametricGate::Concrete(_) => None,
            })
            .collect::<Vec<_>>(),
        vec![0, 1, 0, 2]
    );
    assert_eq!(
        plan.bind(&first_values).unwrap(),
        concrete_oracle(&first_values)
    );
    assert_eq!(
        plan.bind(&second_values).unwrap(),
        concrete_oracle(&second_values)
    );

    for (precision, tolerance) in [(Precision::F32, 1e-5), (Precision::F64, 1e-12)] {
        let first = run_cpu(&plan.bind(&first_values).unwrap(), precision);
        let second = run_cpu(&plan.bind(&second_values).unwrap(), precision);
        let first_again = run_cpu(&plan.bind(&first_values).unwrap(), precision);

        assert_state_close(
            &first,
            &run_cpu(&concrete_oracle(&first_values), precision),
            tolerance,
        );
        assert_state_close(
            &second,
            &run_cpu(&concrete_oracle(&second_values), precision),
            tolerance,
        );
        // Every bind/run starts from a fresh concrete circuit and zero state;
        // evaluation of the second vector cannot affect a later first run.
        assert_state_close(&first_again, &first, tolerance);
    }
}

#[test]
fn vector_validation_happens_before_lowering_and_zero_empty_is_valid() {
    let plan = plan_with_all_supported_families();
    assert_eq!(
        plan.bind(&[]),
        Err(CoreError::InvalidInput(
            "parametric vector length must equal parameter_count"
        ))
    );
    assert_eq!(
        plan.bind(&[0.1, 0.2, 0.3, 0.4]),
        Err(CoreError::InvalidInput(
            "parametric vector length must equal parameter_count"
        ))
    );
    assert_eq!(
        plan.bind(&[0.1, f64::NAN, 0.3]),
        Err(CoreError::InvalidInput(
            "parametric values must be finite real numbers"
        ))
    );
    assert_eq!(
        plan.bind(&[0.1, f64::INFINITY, 0.3]),
        Err(CoreError::InvalidInput(
            "parametric values must be finite real numbers"
        ))
    );
    assert_eq!(
        plan.bind(&[0.1, f64::NEG_INFINITY, 0.3]),
        Err(CoreError::InvalidInput(
            "parametric values must be finite real numbers"
        ))
    );

    let mut builder = ParametricCircuitBuilder::new(1, 0, 0).unwrap();
    builder.push_concrete(Gate::H { target: 0 }).unwrap();
    let zero_parameter_plan = builder.build();
    let concrete = zero_parameter_plan.bind(&[]).unwrap();
    assert_eq!(concrete, h_circuit(1, 0));
    assert_state_close(
        &run_cpu(&concrete, Precision::F32),
        &run_cpu(&h_circuit(1, 0), Precision::F32),
        1e-5,
    );

    let empty_plan = ParametricCircuitBuilder::new(1, 0, 0).unwrap().build();
    let empty = empty_plan.bind(&[]).unwrap();
    assert_eq!(empty, empty_circuit(1));
    assert_state_close(
        &run_cpu(&empty, Precision::F64),
        &run_cpu(&empty_circuit(1), Precision::F64),
        1e-12,
    );
}
