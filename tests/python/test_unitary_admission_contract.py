"""Independent public witnesses for user-supplied complex matrix admission."""

import os
from fractions import Fraction

import numpy as np
import pytest
from qulomb import (
    CircuitBuilder,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)

_CUDA = pytest.mark.skipif(
    os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") != "1",
    reason="requires the actual CUDA host-evidence gate",
)
_ROUTES = pytest.mark.parametrize(
    ("device", "precision"),
    [
        pytest.param("cpu", "f32", id="cpu-f32"),
        pytest.param("cpu", "f64", id="cpu-f64"),
        pytest.param("metal", "f32", id="metal-f32", marks=pytest.mark.requires_metal),
        pytest.param("cuda", "f32", id="cuda-f32", marks=_CUDA),
    ],
)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_bad_imaginary_gram_is_rejected_without_appending(dtype: np.dtype) -> None:
    builder = CircuitBuilder(1).x(0)
    # Both columns have norm 1 and their inner product has real part zero.
    # The imaginary part is i, so checking only the diagonal or real part fails.
    matrix = np.array([[1, 1j], [0, 0]], dtype=dtype)
    with pytest.raises(InvalidCircuitError, match="must be unitary") as raised:
        builder.unitary_matrix([0], matrix)
    assert raised.value.error_code == "invalid_input"
    result = Simulator(device="cpu").run(builder.build()).to_numpy()
    np.testing.assert_array_equal(result, np.array([0, 1], dtype=np.complex64))


@_ROUTES
def test_owned_complex_unitary_preserves_local_order_and_phase(device: str, precision: str) -> None:
    dtype = np.complex64 if precision == "f32" else np.complex128
    left = np.array([1, -1j, -1, 1j], dtype=dtype)
    right = np.array([1, 1j, -1, -1j], dtype=dtype)
    hadamard = (
        np.array(
            [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]],
            dtype=dtype,
        )
        / 2
    )
    matrix = left[:, None] * hadamard * right[None, :]
    targets = [2, 0]
    builder = CircuitBuilder(3).x(1).x(2).unitary_matrix(targets, matrix)
    matrix[:] = 0
    targets.reverse()
    circuit = builder.build()

    # Basis input 6, local column 1, spectator q1=1. Read the second
    # column by hand: bit order (q2,q0) maps these rows to (2,6,3,7).
    expected = np.zeros(8, dtype=dtype)
    expected[[2, 6, 3, 7]] = [0.5j, -0.5, -0.5j, 0.5]
    simulator = Simulator(device=device, precision=precision)
    for run in (simulator.run, simulator._run_unfused):
        observed = run(circuit).to_numpy()
        assert observed.dtype == expected.dtype
        np.testing.assert_array_equal(observed, expected)


@_ROUTES
def test_near_unitary_admission_does_not_promise_normalized_raw_state(
    device: str, precision: str
) -> None:
    dtype = np.complex64 if precision == "f32" else np.complex128
    # Its Gram diagonal defect 2^-16 + 2^-34 passes both payload validators.
    scale = 1 + 2.0**-17
    payload = np.diag(np.array([1j * scale, 1], dtype=dtype))
    builder = CircuitBuilder(1).unitary_matrix([0], payload)
    one = builder.build()
    twice = builder.unitary_matrix([0], payload).build()
    simulator = Simulator(device=device, precision=precision)

    for run in (simulator.run, simulator._run_unfused):
        np.testing.assert_array_equal(run(one).to_numpy(), np.array([1j * scale, 0], dtype=dtype))
        if device == "cuda":
            # The native Rust fixture checks the precise readback reason.
            # Both Python layers intentionally sanitize backend diagnostics.
            expected = ("backend_execution_failed", "runtime", "backend execution failed")
            with pytest.raises(ExecutionError) as raised:
                run(twice)
            error = raised.value
            assert (error.error_code, error.category, error.message) == expected
            cause = error.__cause__
            assert type(cause) is RuntimeError
            assert str(cause) == error.message
            metadata = vars(cause)
            assert (metadata["error_code"], metadata["category"], metadata["message"]) == expected
        else:
            np.testing.assert_array_equal(
                run(twice).to_numpy(), np.array([-(scale**2), 0], dtype=dtype)
            )


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("payload_dtype", [np.complex64, np.complex128])
def test_cpu_dense_matrix_roundoff_covers_all_columns_and_spectators(
    precision: str, payload_dtype: np.dtype
) -> None:
    dtype = np.complex64 if precision == "f32" else np.complex128
    # Multiplying Fourier-4 rows by unit phasors preserves unitarity. Unlike a
    # one-hot state, this case exercises every real/imaginary dot contribution.
    matrix = np.array(
        [
            [phase * (1j ** (row * col)) / 2 for col in range(4)]
            for row, phase in enumerate([0.6 + 0.8j, 0.8 - 0.6j, -1j, -1])
        ],
        dtype=payload_dtype,
    )
    saved = matrix.astype(dtype)
    source = (
        np.array([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j, -1 + 1j, 1 + 1j, 1 - 1j, 1 + 1j], dtype=dtype)
        / 4
    )
    pairs = ((0, 4, 1, 5), (2, 6, 3, 7))  # q2 first, then q0, q1 spectator.
    expected = np.empty(8, dtype=np.complex128)
    for indices in pairs:
        for row, dest in enumerate(indices):
            real = imag = Fraction(0)
            for col, src in enumerate(indices):
                cr, ci = (
                    Fraction(float(part)) for part in (saved[row, col].real, saved[row, col].imag)
                )
                ar, ai = (Fraction(float(part)) for part in (source[src].real, source[src].imag))
                real += cr * ar - ci * ai
                imag += cr * ai + ci * ar
            expected[dest] = complex(float(real), float(imag))
    # K ≤ 1 verifies the finite headroom using a binade cutoff B = 16.
    budget = 16 * 2.0 ** (4 - (24 if precision == "f32" else 53))
    circuit = CircuitBuilder(3).unitary_matrix([2, 0], matrix).build()
    failing = CircuitBuilder(3, n_clbits=1).measure(1, 0).unitary_matrix([2, 0], matrix).build()
    simulator = Simulator(device="cpu", precision=precision)
    original = source.copy()
    for run in (simulator.run, simulator._run_unfused):
        with pytest.raises(
            UnsupportedCapabilityError, match="measurement requires run_shots"
        ) as first:
            run(failing, source)
        assert first.value.error_code == "unsupported_capability"
        np.testing.assert_array_equal(source, original)
        result = run(circuit, source).to_numpy()
        assert result.dtype == dtype
        np.testing.assert_array_equal(source, original)
        np.testing.assert_allclose(result.real, expected.real, atol=budget, rtol=0)
        np.testing.assert_allclose(result.imag, expected.imag, atol=budget, rtol=0)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("metal", marks=pytest.mark.requires_metal),
        pytest.param("cuda", marks=_CUDA),
    ],
)
def test_f32_unitary_execution_accepts_original_storage_precision(device: str) -> None:
    from qulomb_quri import convert_circuit
    from quri_parts.circuit import QuantumCircuit

    rotation = np.array([[3, -4], [4, 3]], dtype=np.float64) / 5
    matrix = np.array([1, 1j, -1, -1j])[:, None] * np.kron(rotation, rotation)
    initial = np.array([1, 0, -1, 0, 1j, 0, 1, 0], dtype=np.complex64) / 2
    # Local bits are (q2, q0), spectator q1. These exact numerators come from
    # applying diag(1,i,-1,-i)(R⊗R) to each spectator vector, not a backend oracle.
    want = np.array([9 - 12j, -12 + 16j, -21, 28, -9 + 12j, 12 - 16j, -3j, 4j]) / 50
    targets = [2, 0]
    quri = QuantumCircuit(3)
    quri.add_UnitaryMatrix_gate(targets, matrix)
    simulator = Simulator(device=device, precision="f32")
    direct = CircuitBuilder(3).unitary_matrix(targets, matrix).build()
    converted = convert_circuit(quri)
    for circuit in (
        CircuitBuilder(3).unitary_matrix(targets, matrix.astype(np.complex64)).build(),
        direct,
        converted,
    ):
        before = initial.copy()
        for run in (simulator.run, simulator._run_unfused):
            actual = run(circuit, initial_state=initial).to_numpy()
            assert actual.dtype == np.complex64
            np.testing.assert_array_equal(initial, before)
            np.testing.assert_allclose(actual, want, atol=2.0**-20, rtol=0)

    if device == "cuda":
        probabilities, _ = simulator._probabilities(converted, initial)
        np.testing.assert_allclose(probabilities, np.abs(want) ** 2, atol=2.0**-20, rtol=0)
        with simulator._prepare_state(converted, initial) as prepared:
            prepared._run_no_readback()
            assert prepared._accounting()["actual_readback_bytes"] == 0

    # Reuse the direct and tuple-backed circuits at the original precision.
    for wide in (direct, converted):
        result = Simulator(device="cpu", precision="f64").run(wide, initial.astype(np.complex128))
        np.testing.assert_allclose(result.to_numpy(), want, atol=2.0**-50, rtol=0)


@pytest.mark.requires_metal
def test_metal_generic_unitary_mixes_all_three_ordered_targets() -> None:
    # Phased Walsh rows as in dense_fixture, with q2, q0, q1 in local bit order.
    phase = (1, 1j, -1, -1j)
    matrix = np.array(
        [
            [
                (-1) ** (row & col).bit_count()
                * phase[(row + 2 * (row // 4)) % 4]
                * phase[(2 * col + col // 2) % 4]
                for col in range(8)
            ]
            for row in range(8)
        ],
        dtype=np.complex128,
    ) / np.sqrt(8)
    initial = np.array([1, 0, 1j, 0, 0, -1, 0, -1j], dtype=np.complex64) / 2
    # Exact Walsh sums in global basis order; the row phases distinguish
    # exchanging q2 and q1, not just the number of targets.
    expected = np.array([1, 1j, -1j, 1, 1, -1j, -1j, -1]) / (2 * np.sqrt(2))
    circuit = CircuitBuilder(3).unitary_matrix([2, 0, 1], matrix).build()
    matrix[:] = 0
    simulator = Simulator(device="metal", precision="f32")
    for run in (simulator.run, simulator._run_unfused):
        actual = run(circuit, initial).to_numpy()
        assert actual.dtype == np.complex64
        np.testing.assert_allclose(actual, expected, atol=2.0**-20, rtol=0)
