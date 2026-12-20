"""Native terminal frame results at the established QURI sampler boundary."""

import numpy as np
import pytest
from qulomb import CircuitBuilder, ExecutionError, Simulator
from qulomb_quri import _sampling_backend, create_vector_sampler
from quri_parts.circuit import QuantumCircuit


@pytest.mark.parametrize("device", ["cpu", pytest.param("metal", marks=pytest.mark.requires_metal)])
def test_terminal_compact_frame_reaches_sparse_public_counts(device, monkeypatch):
    def forbid_fallback(*args, **kwargs):
        raise AssertionError("valid compact sampling must not use the probability path")

    monkeypatch.setattr(_sampling_backend, "probability_vector", forbid_fallback)
    circuit = QuantumCircuit(4)
    circuit.add_X_gate(0)
    circuit.add_CNOT_gate(0, 3)
    # These two gates put all probability at |1001⟩, independently of the RNG.
    counts = create_vector_sampler(device=device, seed=11)(circuit, shots=7)
    assert list(counts.items()) == [(9, 7)]
    assert type(next(iter(counts))) is int and type(counts[9]) is int


@pytest.mark.parametrize(("precision", "dtype"), [("f32", np.complex64), ("f64", np.complex128)])
def test_private_cpu_compact_frame_checks_the_requested_precision(precision, dtype):
    circuit = CircuitBuilder(2).x(1).build()
    initial = np.array([0, 1, 0, 0], dtype=dtype)
    counts, _, _ = Simulator(device="cpu", precision=precision)._sample_compact_counts(
        circuit, 7, 11, initial
    )
    np.testing.assert_array_equal(counts, np.array([0, 0, 0, 7], dtype=np.uint32))
    assert counts.dtype == np.dtype(np.uint32)


def test_terminal_compact_codec_error_is_sanitized_and_not_retried(monkeypatch):
    simulator = Simulator(device="cpu")

    class InvalidNativeFrame:
        def sample_compact_counts(self, *_args):
            raise error

    error = RuntimeError("compact native counts checksum mismatch")
    error.error_code = "backend_execution_failed"  # type: ignore[attr-defined]
    simulator._native = InvalidNativeFrame()
    monkeypatch.setattr(_sampling_backend, "Simulator", lambda **kwargs: simulator)

    def forbid_fallback(*args, **kwargs):
        raise AssertionError("invalid compact sampling must not use the probability path")

    monkeypatch.setattr(_sampling_backend, "probability_vector", forbid_fallback)
    with pytest.raises(ExecutionError, match=r"^backend execution failed$") as result:
        create_vector_sampler(device="cpu", seed=11)(QuantumCircuit(1), shots=1)
    assert (result.value.error_code, result.value.category) == (
        "backend_execution_failed",
        "runtime",
    )
    assert result.value.__cause__ is error
