import numpy as np
import pytest

from tests.support.qulomb_reference import Circuit, Gate, MatrixPayload, Simulator


def test_reference_mid_circuit_measurement_oracle() -> None:
    circuit = Circuit(1, n_clbits=1).x(0).measure(0, 0)
    assert Simulator(precision="f64").run_shots(circuit, 8, seed=3) == {1: 8}


@pytest.mark.parametrize("n_clbits", [True, 1.5, -1])
def test_reference_rejects_invalid_classical_width(n_clbits: object) -> None:
    with pytest.raises(ValueError, match="n_clbits"):
        Circuit(1, n_clbits=n_clbits)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("targets", "cbits"),
    [
        ([], []),
        ([0], [0, 1]),
        ([0, 0], [0, 1]),
        ([0, 1], [0, 0]),
        ([0.5], [0]),
        ([True], [0]),
        ([2], [0]),
        ([0], [0.5]),
        ([0], [True]),
        ([0], [2]),
    ],
)
def test_reference_rejects_invalid_measurement_payloads(
    targets: object,
    cbits: object,
) -> None:
    with pytest.raises(ValueError):
        Circuit(2, n_clbits=2).measure(targets, cbits)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("shots", "seed"),
    [
        (True, None),
        (1.5, None),
        (-1, None),
        (1, True),
        (1, 1.5),
        (1, -1),
        (1, 1 << 64),
    ],
)
def test_reference_run_shots_rejects_invalid_counts_and_seed(
    shots: object,
    seed: object,
) -> None:
    with pytest.raises(ValueError):
        Simulator().run_shots(  # type: ignore[arg-type]
            Circuit(1),
            shots,
            seed=seed,
        )


def test_circuit_methods_return_new_instances() -> None:
    base = Circuit(2)
    updated = base.h(0).cnot(0, 1)

    assert base.gates == ()
    assert len(updated.gates) == 2


def test_cnot_rejects_same_control_and_target() -> None:
    try:
        Circuit(2).cnot(0, 0)
    except ValueError as exc:
        assert "control and target must differ" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_direct_construction_normalizes_gates_to_immutable_tuple() -> None:
    source_gates = [Gate("x", 0)]

    circuit = Circuit(1, source_gates)
    source_gates.append(Gate("h", 0))

    assert circuit.gates == (Gate("x", 0),)
    assert isinstance(circuit.gates, tuple)


def test_direct_construction_rejects_malformed_cnot() -> None:
    with pytest.raises(ValueError, match="control and target must differ"):
        Circuit(2, (Gate("cnot", 1, control=1),))


def test_direct_construction_rejects_malformed_rz() -> None:
    with pytest.raises(ValueError, match="rz gates require an angle"):
        Circuit(1, (Gate("rz", 0),))


def test_direct_construction_normalizes_unitary_matrix_payload_with_source_precision() -> None:
    matrix = (
        (np.cos(0.37), -1j * np.sin(0.37)),
        (-1j * np.sin(0.37), np.cos(0.37)),
    )

    direct = Circuit(1, (Gate("unitary_matrix", 0, targets=(0,), matrix=matrix),))
    builder = Circuit(1).unitary_matrix((0,), matrix)

    assert direct.gates == builder.gates
    assert isinstance(direct.gates[0].matrix, MatrixPayload)
    assert direct.gates[0].matrix.precision == "f64"


def test_public_matrix_payload_rejects_invalid_precision() -> None:
    with pytest.raises(ValueError, match="unsupported matrix precision: invalid"):
        MatrixPayload("invalid", ((1, 0), (0, 1)))  # type: ignore[arg-type]


def test_public_f32_matrix_payload_is_canonicalized_before_f64_execution() -> None:
    phase = complex(np.exp(0.37j))
    payload = MatrixPayload("f32", ((1, 0), (0, phase)))
    circuit = Circuit(1, (Gate("unitary_matrix", 0, targets=(0,), matrix=payload),))

    stored = circuit.gates[0].matrix
    assert isinstance(stored, MatrixPayload)
    assert stored.values[1][1] == complex(np.complex64(phase))

    state = Simulator(precision="f64").run(
        circuit, initial_state=np.array([0, 1], dtype=np.complex128)
    )
    assert state[1] == complex(np.complex64(phase))


def test_direct_construction_rejects_non_gate_entries() -> None:
    with pytest.raises(ValueError, match="gates must be Gate instances"):
        Circuit(1, ("not a gate",))


def test_direct_construction_rejects_mutable_duck_typed_gates() -> None:
    class MutableDuckGate:
        kind = "x"
        target = 0
        control = None
        angle = None

    with pytest.raises(ValueError, match="gates must be Gate instances"):
        Circuit(1, (MutableDuckGate(),))


@pytest.mark.parametrize("angle", ["bad", True])
def test_rz_rejects_invalid_angle_payloads(angle: object) -> None:
    with pytest.raises(ValueError, match="rz angle must be a real number"):
        Circuit(1).rz(0, angle)


@pytest.mark.parametrize(
    "angle",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_reference_rejects_non_finite_rotation_angles(
    angle: float,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        Circuit(1).rz(0, angle)


@pytest.mark.parametrize(
    "parameter",
    [float("nan"), float("inf")],
)
def test_reference_rejects_non_finite_u_parameters(
    parameter: float,
) -> None:
    with pytest.raises(ValueError, match="finite"):
        Circuit(1).u2(0, parameter, 0.0)


@pytest.mark.parametrize("n_qubits", [0, -1, 1.5, True])
def test_circuit_rejects_non_positive_or_non_integral_qubit_counts(
    n_qubits: int | float | bool,
) -> None:
    with pytest.raises(ValueError):
        Circuit(n_qubits)


def test_circuit_rejects_width_that_cannot_form_a_portable_state_length() -> None:
    pointer_bits = np.dtype(np.uintp).itemsize * 8

    with pytest.raises(ValueError, match=f"smaller than {pointer_bits}"):
        Circuit(pointer_bits)


def test_reference_reports_huge_non_portable_qubit_index_without_decimal_overflow() -> None:
    huge_index = 1 << 20_000

    with pytest.raises(ValueError, match="out of range") as excinfo:
        Circuit(1).x(huge_index)
    assert "bit length" in str(excinfo.value)


@pytest.mark.parametrize("target", [0.5, True])
def test_circuit_rejects_non_integral_targets(target: object) -> None:
    with pytest.raises(ValueError, match="qubit index must be an integer"):
        Circuit(2).x(target)


def test_reference_normalizes_numpy_integer_widths_and_indices() -> None:
    circuit = Circuit(np.int64(2)).cnot(np.uint32(0), np.int64(1))

    assert type(circuit.n_qubits) is int
    assert type(circuit.gates[0].control) is int
    assert type(circuit.gates[0].target) is int


def test_x_and_rz_payloads_are_preserved() -> None:
    circuit = Circuit(1).x(0).rz(0, 0.25)

    assert circuit.gates == (Gate("x", 0), Gate("rz", 0, angle=0.25))


def test_x_uses_little_endian_basis_order() -> None:
    state = Simulator().run(Circuit(2).x(0))

    np.testing.assert_allclose(state, np.array([0, 1, 0, 0], dtype=np.complex64))


def test_reference_precision_defaults_to_f32_and_accepts_f64() -> None:
    f32_state = Simulator().run(Circuit(1).h(0))
    f64_state = Simulator(precision="f64").run(Circuit(1).h(0))

    assert f32_state.dtype == np.complex64
    assert f64_state.dtype == np.complex128
    np.testing.assert_allclose(
        f64_state,
        np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


def test_reference_rejects_unsupported_precision() -> None:
    with pytest.raises(ValueError, match="unsupported precision: bogus"):
        Simulator(precision="bogus")


def test_reference_accepts_little_endian_basis_initial_state() -> None:
    state = Simulator().run(Circuit(2).x(0), initial_state=2)

    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex64))


def test_reference_accepts_numpy_integer_basis_initial_state() -> None:
    state = Simulator().run(Circuit(2), initial_state=np.int64(3))

    np.testing.assert_array_equal(state, np.array([0, 0, 0, 1], dtype=np.complex64))


@pytest.mark.parametrize("initial_state", [-1, 4, True, "01"])
def test_reference_rejects_invalid_basis_initial_state(initial_state: object) -> None:
    with pytest.raises(ValueError):
        Simulator().run(Circuit(2), initial_state=initial_state)


def test_reference_accepts_precision_matched_statevector_and_copies_input() -> None:
    initial = np.array([0, 1], dtype=np.complex64)
    state = Simulator().run(Circuit(1).h(0), initial_state=initial)
    initial[:] = 0

    np.testing.assert_allclose(
        state,
        np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex64),
        atol=1e-5,
        rtol=1e-5,
    )


def test_reference_accepts_f64_statevector_initial_state() -> None:
    state = Simulator(precision="f64").run(
        Circuit(1).h(0),
        initial_state=np.array([0, 1], dtype=np.complex128),
    )

    assert state.dtype == np.complex128
    np.testing.assert_allclose(
        state,
        np.array([1 / np.sqrt(2), -1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("initial_state", "message"),
    [
        (np.array([[1, 0]], dtype=np.complex64), "initial_state shape must be"),
        (np.array([1, 0, 0, 0], dtype=np.complex64), "initial_state shape must be"),
        (np.array([1, 0], dtype=np.complex128), "initial_state dtype must match precision"),
        (np.array([np.nan, 0], dtype=np.complex64), "initial_state values must be finite"),
        (np.array([1, 1], dtype=np.complex64), "initial_state must be normalized"),
    ],
)
def test_reference_rejects_invalid_statevector_initial_state(
    initial_state: np.ndarray,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        Simulator().run(Circuit(1), initial_state=initial_state)


def test_h_on_zero_matches_expected_amplitudes() -> None:
    state = Simulator().run(Circuit(1).h(0))
    expected = np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex64)

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_rz_on_zero_matches_expected_phase() -> None:
    state = Simulator().run(Circuit(1).rz(0, np.pi / 2))
    expected = np.array(
        [1 / np.sqrt(2) - 1j / np.sqrt(2), 0],
        dtype=np.complex64,
    )

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_cnot_flips_target_when_control_is_one() -> None:
    state = Simulator().run(Circuit(2).x(0).cnot(0, 1))

    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex64))


def test_bell_state() -> None:
    state = Simulator().run(Circuit(2).h(0).cnot(0, 1))
    expected = np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)], dtype=np.complex64)

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_ghz_state() -> None:
    state = Simulator().run(Circuit(3).h(0).cnot(0, 1).cnot(1, 2))
    expected = np.array(
        [1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2)],
        dtype=np.complex64,
    )

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_probabilities_and_norm() -> None:
    sim = Simulator()
    state = sim.run(Circuit(1).h(0))

    np.testing.assert_allclose(
        sim.probabilities(state),
        np.array([0.5, 0.5], dtype=np.float32),
        atol=1e-5,
    )
    assert abs(sim.norm(state) - 1.0) <= 1e-5


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ([1.0, 0.0], "state must be a NumPy array"),
        (np.array([[1.0, 0.0]], dtype=np.complex64), "one-dimensional"),
        (np.array([1.0, 0.0], dtype=np.float32), "complex64 or complex128"),
        (np.array([np.inf, 0.0], dtype=np.complex64), "state values must be finite"),
    ],
)
def test_reference_probability_helpers_reject_invalid_numeric_state(
    state: object,
    message: str,
) -> None:
    simulator = Simulator()

    with pytest.raises(ValueError, match=message):
        simulator.probabilities(state)
    with pytest.raises(ValueError, match=message):
        simulator.norm(state)


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (lambda c: c.y(0), np.array([0, 1j], dtype=np.complex64)),
        (lambda c: c.z(0).x(0), np.array([0, 1], dtype=np.complex64)),
        (lambda c: c.x(0).z(0), np.array([0, -1], dtype=np.complex64)),
        (lambda c: c.x(0).s(0), np.array([0, 1j], dtype=np.complex64)),
        (lambda c: c.x(0).sdag(0), np.array([0, -1j], dtype=np.complex64)),
        (
            lambda c: c.x(0).t(0),
            np.array([0, (1 + 1j) / np.sqrt(2)], dtype=np.complex64),
        ),
        (
            lambda c: c.x(0).tdag(0),
            np.array([0, (1 - 1j) / np.sqrt(2)], dtype=np.complex64),
        ),
        (
            lambda c: c.rx(0, np.pi),
            np.array([0, -1j], dtype=np.complex64),
        ),
        (
            lambda c: c.ry(0, np.pi),
            np.array([0, 1], dtype=np.complex64),
        ),
    ],
)
def test_added_single_qubit_gates_match_standard_matrices(builder, expected) -> None:
    state = Simulator().run(builder(Circuit(1)))

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_cz_applies_phase_only_to_11() -> None:
    state = Simulator().run(Circuit(2).h(0).h(1).cz(0, 1))
    expected = np.array([0.5, 0.5, 0.5, -0.5], dtype=np.complex64)

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_swap_exchanges_little_endian_basis_bits() -> None:
    state = Simulator().run(Circuit(2).x(0).swap(0, 1))

    np.testing.assert_allclose(state, np.array([0, 0, 1, 0], dtype=np.complex64))


def test_added_inverse_gates_cancel() -> None:
    state = Simulator().run(Circuit(1).h(0).s(0).sdag(0).t(0).tdag(0).h(0))

    np.testing.assert_allclose(state, np.array([1, 0], dtype=np.complex64), atol=1e-5)


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (lambda: Circuit(2).cz(0, 0), "control and target must differ"),
        (lambda: Circuit(2).swap(1, 1), "swap targets must differ"),
        (lambda: Circuit(1).rx(0, True), "rx angle must be a real number"),
        (lambda: Circuit(1).ry(0, "bad"), "ry angle must be a real number"),
    ],
)
def test_added_reference_gates_reject_invalid_payloads(builder, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        builder()


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (
            lambda c: c.sqrtx(0),
            np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=np.complex64),
        ),
        (
            lambda c: c.sqrty(0),
            np.array([0.5 + 0.5j, 0.5 + 0.5j], dtype=np.complex64),
        ),
        (
            lambda c: c.x(0).u1(0, 0.7),
            np.array([0.0, np.exp(0.7j)], dtype=np.complex64),
        ),
        (
            lambda c: c.x(0).u2(0, 0.2, 0.3),
            np.array(
                [-np.exp(0.3j) / np.sqrt(2), np.exp(0.5j) / np.sqrt(2)],
                dtype=np.complex64,
            ),
        ),
        (
            lambda c: c.x(0).u3(0, 0.4, 0.5, 0.6),
            np.array(
                [
                    -np.exp(0.6j) * np.sin(0.2),
                    np.exp(1.1j) * np.cos(0.2),
                ],
                dtype=np.complex64,
            ),
        ),
    ],
)
def test_v2_single_qubit_gates_match_quri_standard_matrices(builder, expected) -> None:
    state = Simulator().run(builder(Circuit(1)))

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_toffoli_flips_target_only_when_both_controls_are_one() -> None:
    state = Simulator().run(Circuit(3).x(0).x(1).toffoli(0, 1, 2))

    np.testing.assert_allclose(
        state,
        np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.complex64),
    )


def test_toffoli_control_order_is_execution_symmetric() -> None:
    ordered = Simulator().run(Circuit(3).x(0).x(1).toffoli(0, 1, 2))
    reversed_controls = Simulator().run(Circuit(3).x(0).x(1).toffoli(1, 0, 2))

    np.testing.assert_allclose(reversed_controls, ordered, atol=1e-5, rtol=1e-5)


def test_unitary_matrix_preserves_target_order_for_local_basis() -> None:
    matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=np.complex64,
    )

    state = Simulator().run(Circuit(2).x(0).unitary_matrix((1, 0), matrix))

    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex64))


def test_unitary_matrix_f64_values_are_validated_without_f32_narrowing() -> None:
    matrix = np.array([[1.0e100, 0.0], [0.0, 1.0]], dtype=np.complex128)

    with pytest.raises(ValueError, match="unitary"):
        Circuit(1).unitary_matrix((0,), matrix)
    with pytest.raises(ValueError, match="unitary"):
        Circuit(1, (Gate("unitary_matrix", 0, targets=(0,), matrix=matrix),))


def test_unitary_matrix_precision_tags_are_retained_and_lowered_explicitly() -> None:
    angle = np.pi / 7
    matrix64 = np.array([[1, 0], [0, np.cos(angle) + 1j * np.sin(angle)]], dtype=np.complex128)
    matrix32 = np.eye(2, dtype=np.complex64)
    circuit64 = Circuit(1).x(0).unitary_matrix((0,), matrix64)
    circuit32 = Circuit(1).unitary_matrix((0,), matrix32)

    payload64 = circuit64.gates[-1].matrix
    payload32 = circuit32.gates[-1].matrix
    assert isinstance(payload64, MatrixPayload)
    assert isinstance(payload32, MatrixPayload)
    assert payload64.precision == "f64"
    assert payload32.precision == "f32"
    assert payload64.values[1][1] == complex(matrix64[1, 1])

    f64_state = Simulator(precision="f64").run(circuit64)
    f32_state = Simulator(precision="f32").run(circuit64)
    assert f64_state.dtype == np.complex128
    assert f32_state.dtype == np.complex64
    np.testing.assert_allclose(f64_state[1], matrix64[1, 1], atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(f32_state[1], matrix64[1, 1], atol=1e-5, rtol=1e-5)
    assert circuit64.gates[-1].matrix.precision == "f64"


@pytest.mark.parametrize(
    ("matrix", "precision"),
    [
        (np.eye(2, dtype=np.float16), "f64"),
        (np.eye(2, dtype=np.int16), "f64"),
        (np.eye(2, dtype=np.bool_), "f64"),
        (np.array([[1, 0], [0, 1]], dtype=object), "f64"),
        (((1, 0), (0, 1)), "f64"),
    ],
    ids=["float16", "integer", "bool", "object", "sequence"],
)
def test_unitary_matrix_dtype_promotion_is_explicit(matrix: object, precision: str) -> None:
    payload = Circuit(1).unitary_matrix((0,), matrix).gates[-1].matrix

    assert isinstance(payload, MatrixPayload)
    assert payload.precision == precision
    assert payload.dtype == np.dtype(np.complex128)


@pytest.mark.parametrize(
    "dtype",
    [
        *(
            [np.dtype(np.longdouble)]
            if np.dtype(np.longdouble).itemsize > np.dtype(np.float64).itemsize
            else []
        ),
        *(
            [np.dtype(np.clongdouble)]
            if np.dtype(np.clongdouble).itemsize > np.dtype(np.complex128).itemsize
            else []
        ),
    ],
    ids=lambda dtype: dtype.name,
)
def test_unitary_matrix_rejects_dtype_wider_than_f64(dtype: np.dtype) -> None:
    with pytest.raises(ValueError, match="dtype must not exceed float64 precision"):
        Circuit(1).unitary_matrix((0,), np.eye(2, dtype=dtype))


def test_unitary_matrix_normalizes_hostile_object_conversion_errors() -> None:
    class HostileValue:
        def __complex__(self) -> complex:
            raise RuntimeError("must not escape")

    matrix = np.array([[HostileValue(), 0], [0, 1]], dtype=object)
    with pytest.raises(ValueError, match="values must be complex-compatible"):
        Circuit(1).unitary_matrix((0,), matrix)


@pytest.mark.parametrize("direct_payload", [False, True], ids=["matrix", "payload"])
def test_reference_unitary_matrix_does_not_reclassify_memory_error(
    direct_payload: bool,
) -> None:
    class ExhaustedArray:
        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            del dtype, copy
            raise MemoryError("resource exhausted")

    with pytest.raises(MemoryError, match="resource exhausted"):
        if direct_payload:
            MatrixPayload("f64", ExhaustedArray())  # type: ignore[arg-type]
        else:
            Circuit(1).unitary_matrix((0,), ExhaustedArray())


def test_f64_two_qubit_unitary_preserves_target_order_and_execution_precision() -> None:
    matrix = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]],
        dtype=np.complex128,
    )
    circuit = Circuit(2).x(0).unitary_matrix((1, 0), matrix)

    payload = circuit.gates[-1].matrix
    assert isinstance(payload, MatrixPayload)
    assert payload.precision == "f64"
    state = Simulator(precision="f64").run(circuit)
    assert state.dtype == np.complex128
    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex128))


def test_reference_accepts_arbitrary_arity_unitary_and_preserves_target_order() -> None:
    matrix = np.roll(np.eye(8, dtype=np.complex64), 1, axis=1)
    circuit = Circuit(3).unitary_matrix((2, 0, 1), matrix)

    state = Simulator().run(circuit)

    np.testing.assert_allclose(state, np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.complex64))


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (lambda: Circuit(3).toffoli(0, 0, 2), "toffoli qubits must be distinct"),
        (
            lambda: Circuit(2).unitary_matrix((0, 0), np.eye(4, dtype=np.complex64)),
            "unitary_matrix targets must differ",
        ),
        (
            lambda: Circuit(1).unitary_matrix((0,), np.eye(4, dtype=np.complex64)),
            "unitary_matrix shape must be",
        ),
        (
            lambda: Circuit(1).unitary_matrix((0,), np.array([[1, 0], [0, np.nan]])),
            "unitary_matrix values must be finite",
        ),
        (
            lambda: Circuit(1).unitary_matrix((0,), np.array([[1, 1], [0, 1]])),
            "unitary_matrix must be unitary",
        ),
    ],
)
def test_v2_reference_gates_reject_invalid_payloads(builder, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        builder()
