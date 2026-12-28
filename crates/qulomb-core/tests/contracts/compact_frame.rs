#![allow(clippy::unwrap_used, clippy::expect_used)]

use qulomb_core::{
    circuit::CircuitBuilder,
    compact_counts::{
        CompactNativeCount, CompactNativeCounts, CompactNativeCountsError as FrameError,
        NativeCountsPrecision,
    },
    error::{CoreError, CoreErrorCode},
    simulator::{
        compact_counts::decode_dense_sample_counts,
        cpu::{sample_compact_counts_with_options_and_metrics, InitialState, RunOptions},
    },
    statevector::Precision,
};

const VECTORS: &str = include_str!("../fixtures/compact_native_counts_v1.txt");

fn vectors() -> impl Iterator<Item = (&'static str, Vec<u8>)> {
    VECTORS.lines().map(|line| {
        let (name, hex) = line.split_once(' ').unwrap();
        let payload = (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect();
        (name, payload)
    })
}

#[test]
fn compact_frame_matches_external_v1_grammar_and_diagnostic_rows() {
    for (name, payload) in vectors() {
        let decoded = CompactNativeCounts::decode(&payload);
        let error = match name {
            "empty" | "cpu32" | "cpu64" | "index64" | "count64" | "both64" => {
                assert_eq!(decoded.unwrap().encode().unwrap(), payload, "{name}");
                continue;
            }
            "duplicate" | "descending" => FrameError::NonCanonicalOrder,
            "zero" => FrameError::ZeroCount,
            "range" => FrameError::StateIndexOutOfRange {
                state_index: 4,
                n_qubits: 2,
            },
            "count_overflow" => FrameError::CountTotalOverflow,
            "index_overwide" => FrameError::NonCanonicalWidth { field: "index" },
            "count_overwide" => FrameError::NonCanonicalWidth { field: "count" },
            "shot_total" => FrameError::ShotTotalMismatch {
                expected: 8,
                actual: 7,
            },
            "wrong_precision" => FrameError::InvalidPrecision(0),
            "checksum" => FrameError::ChecksumMismatch,
            "truncated" => FrameError::Truncated {
                minimum: 44,
                actual: 43,
            },
            "trailing" => FrameError::TrailingBytes {
                expected: 44,
                actual: 45,
            },
            "short_before_magic" => FrameError::Truncated {
                minimum: 36,
                actual: 35,
            },
            "reserved_before_cap" => FrameError::NonzeroReservedBytes,
            "cap_before_body_length" => FrameError::EntryCountLimit {
                entry_count: (1 << 24) + 1,
                maximum: 1 << 24,
            },
            "crc_before_qubit_width" => FrameError::ChecksumMismatch,
            "qubit_width_after_crc" => FrameError::InvalidQubitWidth(0),
            _ => panic!("unexpected fixture name: {name}"),
        };
        assert_eq!(decoded, Err(error.clone()), "{name}");
        let bridge_error = decode_dense_sample_counts(&payload, 2, Precision::F32, 7).unwrap_err();
        assert_eq!(
            bridge_error,
            CoreError::CompactNativeCounts(error),
            "{name}"
        );
        assert_eq!(bridge_error.code(), CoreErrorCode::BackendExecutionFailed);
    }
}

#[test]
fn cpu_compact_frame_records_actual_precision_before_dense_reconstruction() {
    let mut builder = CircuitBuilder::new(2).unwrap();
    builder.x(1).unwrap();
    let circuit = builder.build().unwrap();
    for (precision, name, metadata, other) in [
        (
            Precision::F32,
            "cpu32",
            NativeCountsPrecision::F32,
            Precision::F64,
        ),
        (
            Precision::F64,
            "cpu64",
            NativeCountsPrecision::F64,
            Precision::F32,
        ),
    ] {
        // X1 applied to basis |01⟩ leaves all seven outcomes at index 3.
        let result = sample_compact_counts_with_options_and_metrics(
            &circuit,
            7,
            11,
            RunOptions {
                precision,
                initial_state: InitialState::Basis(1),
            },
        )
        .unwrap();
        let original = vectors()
            .find_map(|(key, value)| (key == name).then_some(value))
            .unwrap();
        assert_eq!(result.payload, original, "{name}");
        let decoded = CompactNativeCounts::decode(&original).unwrap();
        assert_eq!(decoded.metadata.precision, metadata);
        assert_eq!(
            decoded.entries,
            [CompactNativeCount {
                state_index: 3,
                count: 7
            }]
        );
        let dense = decode_dense_sample_counts(&original, 2, precision, 7).unwrap();
        assert_eq!(dense, [0, 0, 0, 7]);
        assert!(matches!(
            decode_dense_sample_counts(&original, 2, other, 7),
            Err(CoreError::BackendExecutionFailed(_))
        ));
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn valid_wire_count_can_exceed_the_legacy_bridge_width() {
    let (_, wire) = vectors().find(|(name, _)| *name == "count64").unwrap();
    let decoded = CompactNativeCounts::decode(&wire).unwrap();
    let shots = (1usize << 32) + 1;
    assert_eq!(decoded.metadata.shots, shots as u64);
    assert_eq!(decoded.entries[0].count, 1 << 32);
    assert_eq!(
        decode_dense_sample_counts(&wire, 2, Precision::F64, shots),
        Err(CoreError::BackendExecutionFailed(
            "compact native counts value cannot be represented by the legacy dense bridge"
                .to_owned()
        ))
    );
}
