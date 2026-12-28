"""Check the real compact decoder/NumPy/PyO3/QURI path in a disposable wheel."""

# Test assertions are the oracle. Refuse optimized execution.
# ruff: noqa: S101
import sys
from pathlib import Path

import numpy as np
import qulomb
import qulomb._native as native
import qulomb_quri
from qulomb import CircuitBuilder, ExecutionError, Simulator
from qulomb_quri import create_vector_sampler, create_vector_state_sampler
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.state import QuantumStateVector


def _main() -> None:
    if not __debug__:
        raise SystemExit("run the ABI probe with assertions enabled")
    site = Path(sys.argv[1]).resolve()
    for module in (qulomb, native, qulomb_quri):
        assert Path(module.__file__).resolve().is_relative_to(site), module.__file__
    assert not native.metal_feature_enabled() and not native.cuda_feature_enabled()

    # Input |00> would yield exactly {0: shots} on the real fallback producer,
    # never this independent two-row frame. No mocked Python error or array.
    circuit = QuantumCircuit(2)
    state = QuantumStateVector(2, vector=np.array([1, 0, 0, 0], dtype=np.complex64))
    dense, seconds, readback = Simulator(device="cpu")._sample_compact_counts(
        CircuitBuilder(2).build(), 7, 11
    )
    assert isinstance(dense, np.ndarray)
    assert dense.dtype == np.dtype(np.uint32) and dense.shape == (4,)
    np.testing.assert_array_equal(dense, [0, 2, 0, 5])
    assert (seconds, readback) == (0.0, 52)  # Identifies the isolated producer.
    print("real PyO3 dense shape, u32 dtype, zero fill and private tuple PASS")

    metadata = ("backend_execution_failed", "runtime", "backend execution failed")
    for name, sampler, subject in (
        ("circuit", create_vector_sampler(device="cpu", seed=11), circuit),
        ("state", create_vector_state_sampler(device="cpu", seed=11), state),
    ):
        result = sampler(subject, 7)
        assert list(result.items()) == [(1, 2), (3, 5)]
        assert all(type(k) is int and type(v) is int for k, v in result.items())
        assert sum(result.values()) == 7
        for shots, fault in ((8, "checksum"), (9, "request-metadata")):
            try:
                sampler(subject, shots)
            except ExecutionError as err:
                assert type(err) is ExecutionError
                assert (err.error_code, err.category, err.message) == metadata
                assert str(err) == metadata[2]
                cause = err.__cause__
                assert type(cause) is RuntimeError
                assert (cause.error_code, cause.category, cause.message) == metadata
                assert str(cause) == metadata[2]
                assert not hasattr(cause, "capability_code")
                assert not hasattr(cause, "requested_bytes")
            else:
                raise AssertionError(f"{name}: {fault} returned a result or fell back")
        assert sampler(subject, 0) == {}
        print(f"{name}: exact integer mapping, real checksum/metadata errors and zero PASS")


if __name__ == "__main__":
    _main()
