"""Finite public CPU checks for the source-linked trajectory request law."""

from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
from qulomb import InvalidCircuitError, _native
from qulomb import simulator as facade
from qulomb_quri import create_stochastic_vector_sampler, create_stochastic_vector_state_sampler
from qulomb_quri.errors import UnsupportedStateError
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, KrausNoise, NoiseModel
from quri_parts.core.state import QuantumStateVector

SEED = 23


def _require(condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(detail)


def _check(precision: str) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_Identity_gate(0)
    flip = BitFlipNoise(1.0, qubit_indices=[0], target_gates=["Identity"])
    # Independent reset K0=|0><0|, K1=|0><1|. X;reset sends |0> to |0>;
    # reset;X sends it to |1>. Reversing registrations is not a mutant build.
    reset_ops = [[[1, 0], [0, 0]], [[0, 1], [0, 0]]]
    reset = KrausNoise(reset_ops, qubit_indices=[0], target_gates=["Identity"])
    ordered = NoiseModel([flip, reset])
    reversed_order = NoiseModel([reset, flip])
    for model, key in ((ordered, 0), (reversed_order, 1)):
        make = create_stochastic_vector_sampler(model, device="cpu", precision=precision, seed=SEED)
        _require(make(circuit, 2) == {key: 2}, "ordered X/reset registration")

    native_simulator = facade.NativeSimulator
    rows: list[tuple[int, int]] = []

    class RecordForward:
        def __init__(self, device: str, selected_precision: str) -> None:
            _require((device, selected_precision) == ("cpu", precision), "selected CPU precision")
            self.actual = native_simulator(device, selected_precision)

        def run_trajectory(
            self,
            native_circuit: _native.NativeCircuit,
            shots: int,
            word: int,
            initial_state_kind: str,
            basis_index: int,
            state32: np.ndarray | None,
            state64: np.ndarray | None,
            applications: list[tuple[int, list[int], np.ndarray]],
        ) -> list[tuple[int, int]]:
            _require(type(word) is int, "exact Python seed type")
            _require(
                tuple((boundary, tuple(targets)) for boundary, targets, _ in applications)
                == ((0, (0,)), (0, (0,))),
                "same-boundary same-target placement",
            )
            np.testing.assert_array_equal(applications[0][2], [[[0, 0], [0, 0]], [[0, 1], [1, 0]]])
            np.testing.assert_array_equal(applications[1][2], reset_ops)
            rows.append((shots, word))
            return self.actual.run_trajectory(
                native_circuit,
                shots,
                word,
                initial_state_kind,
                basis_index,
                state32,
                state64,
                applications,
            )

    source = QuantumStateVector(1, vector=[1, 0], circuit=circuit)
    input_snapshot = source.vector.copy()
    invalid = QuantumStateVector(1, vector=[0, 0], circuit=circuit)
    with patch.object(facade, "NativeSimulator", RecordForward):
        sample = create_stochastic_vector_state_sampler(
            ordered, device="cpu", precision=precision, seed=SEED
        )
        _require(sample(source, 2) == {0: 2}, "first success")
        _require(sample(object(), 0) == {}, "zero-shot early return")
        try:
            sample(object(), 1)
        except UnsupportedStateError:
            pass
        else:
            raise AssertionError("unsupported state did not stop before the draw")
        _require(len(rows) == 1, "no pre-launch dispatch")
        try:
            sample(invalid, 1)
        except InvalidCircuitError as error:
            _require(
                (error.error_code, error.category) == ("invalid_input", "invalid"),
                "same native error metadata",
            )
            _require("initial_state must be normalized" in str(error), "first native failure")
        else:
            raise AssertionError("zero-norm state did not fail at the real native boundary")
        _require(len(rows) == 2, "native dispatch for invalid norm")
        _require(sample(source, 3) == {0: 3}, "success after native failure")

    # Compare only the exact NumPy word stream in this pinned installation;
    # this is not an independent implementation of NumPy or a frequency test.
    reference = np.random.default_rng(SEED).bit_generator
    expected = [int(reference.random_raw()) for _ in range(3)]
    _require(all(word > 2**32 - 1 for word in expected), "not a u32-only fixture")
    _require(rows == list(zip([2, 1, 3], expected, strict=True)), "exact next full-width word")
    np.testing.assert_array_equal(source.vector, input_snapshot)
    print(f"{precision} X/reset keys 0/1; native raw {rows}; pre/post-draw errors and reuse PASS")


if __name__ == "__main__":
    for distribution, locked in (
        ("numpy", "2.5.5"),
        ("quri-parts-core", "0.30.0"),
        ("quri-parts-circuit", "0.30.0"),
        ("quri-parts-rust", "0.30.0"),
    ):
        _require(version(distribution) == locked, f"expected locked {distribution} {locked}")
    binary = Path(_native.__file__)
    print(f"loaded native {binary} sha256={sha256(binary.read_bytes()).hexdigest()}")
    for selected in ("f32", "f64"):
        _check(selected)
