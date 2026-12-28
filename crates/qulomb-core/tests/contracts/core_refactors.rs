#![allow(clippy::unwrap_used)]

use qulomb_core::{
    circuit::CircuitBuilder,
    error::CoreError,
    gate::Gate,
    simulator::cpu::{run_with_options, InitialState, RunOptions},
    statevector::{
        join_logical_index, logical_qubit_mask, logical_state_len, qubit_mask, split_logical_index,
        state_len, Precision, StateVectorParts, StateVectorPartsMut,
    },
};

#[test]
fn statevector_parts_expose_named_precision_tagged_fields_for_read_and_write() {
    let circuit = CircuitBuilder::new(1).unwrap().build().unwrap();
    let mut f32_state = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F32,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();
    match f32_state.parts_mut() {
        StateVectorPartsMut::F32 { re, im } => {
            re[1] = 0.25;
            im[1] = -0.5;
        }
        StateVectorPartsMut::F64 { .. } => panic!("expected f32 tagged storage"),
    }
    match f32_state.parts() {
        StateVectorParts::F32 { re, im } => {
            assert_eq!(re[1], 0.25);
            assert_eq!(im[1], -0.5);
        }
        StateVectorParts::F64 { .. } => panic!("expected f32 tagged storage"),
    }

    let mut f64_state = run_with_options(
        &circuit,
        RunOptions {
            precision: Precision::F64,
            initial_state: InitialState::Zero,
        },
    )
    .unwrap();
    match f64_state.parts_mut() {
        StateVectorPartsMut::F64 { re, im } => {
            re[1] = 0.125;
            im[1] = -0.25;
        }
        StateVectorPartsMut::F32 { .. } => panic!("expected f64 tagged storage"),
    }
    match f64_state.parts() {
        StateVectorParts::F64 { re, im } => {
            assert_eq!(re[1], 0.125);
            assert_eq!(im[1], -0.25);
        }
        StateVectorParts::F32 { .. } => panic!("expected f64 tagged storage"),
    }
}

#[test]
fn checked_state_helpers_reject_unrepresentable_shifts() {
    let bit_width = usize::BITS as usize;

    assert_eq!(
        state_len(bit_width),
        Err(CoreError::QubitCountTooLarge(bit_width))
    );
    assert_eq!(
        qubit_mask(bit_width),
        Err(CoreError::QubitIndexTooLarge(bit_width))
    );
    assert_eq!(
        CircuitBuilder::new(bit_width).map(|builder| builder.build().unwrap()),
        Err(CoreError::QubitCountTooLarge(bit_width))
    );
}

#[test]
fn mutable_builder_builds_without_changing_immutable_api() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.push(Gate::H { target: 0 }).unwrap();
    builder
        .push(Gate::Cnot {
            control: 0,
            target: 1,
        })
        .unwrap();

    let built = builder.build().unwrap();
    let mut immutable_builder = CircuitBuilder::new(2).unwrap();
    immutable_builder.h(0).unwrap();
    immutable_builder.cnot(0, 1).unwrap();
    let immutable = immutable_builder.build().unwrap();
    assert_eq!(built, immutable);
}

#[test]
fn mutable_builder_and_immutable_api_share_validation() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    assert_eq!(
        builder.push(Gate::Cnot {
            control: 0,
            target: 0,
        }),
        Err(CoreError::InvalidCnot)
    );
    assert!(builder.build().unwrap().gates().is_empty());

    assert_eq!(
        {
            let mut builder = CircuitBuilder::new(2).unwrap();
            builder.cnot(0, 0)
        },
        Err(CoreError::InvalidCnot)
    );
}

#[test]
fn gate_matrix_semantics_match_across_precisions() {
    let gates = [
        Gate::H { target: 0 },
        Gate::Rx {
            target: 0,
            angle: 0.37,
        },
        Gate::U3 {
            target: 0,
            theta: 0.2,
            phi: -0.4,
            lambda: 0.6,
        },
    ];

    for gate in gates {
        let (_, f32_matrix) = gate.single_qubit_matrix().unwrap();
        let (_, f64_matrix) = gate.single_qubit_matrix_f64().unwrap();
        for index in 0..4 {
            assert!((f64::from(f32_matrix.re[index]) - f64_matrix.re[index]).abs() <= 1e-6);
            assert!((f64::from(f32_matrix.im[index]) - f64_matrix.im[index]).abs() <= 1e-6);
        }
    }
}

#[test]
fn metal_logical_index_lane_boundaries_round_trip_without_truncation() {
    for value in [
        (1u64 << 31) - 1,
        1u64 << 31,
        (1u64 << 32) - 1,
        1u64 << 32,
        (1u64 << 63) - 1,
    ] {
        let lanes = split_logical_index(value);
        assert_eq!(join_logical_index(lanes.low, lanes.high), value);
    }
    assert_eq!(logical_qubit_mask(31).unwrap(), 1u64 << 31);
    assert_eq!(logical_qubit_mask(32).unwrap(), 1u64 << 32);
    assert_eq!(logical_qubit_mask(63).unwrap(), 1u64 << 63);
    assert_eq!(logical_state_len(31).unwrap(), 1u64 << 31);
    assert_eq!(logical_state_len(32).unwrap(), 1u64 << 32);
    assert_eq!(logical_state_len(63).unwrap(), 1u64 << 63);
}
