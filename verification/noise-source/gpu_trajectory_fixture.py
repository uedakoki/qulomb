"""Finite trajectory witness for an explicitly selected native backend."""

import sys
from collections import Counter
from unittest.mock import Mock, patch

import numpy as np
from qulomb import Circuit, CircuitBuilder, ExecutionError, Simulator
from qulomb_quri import create_stochastic_vector_sampler, create_stochastic_vector_state_sampler
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import AmplitudeDampingNoise, KrausNoise, NoiseModel
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

LCG_MULTIPLIER = 6_364_136_223_846_793_005


def _seed_for_quarter(quarter: int) -> int:
    # The first draw is exactly 0, 1/4, 1/2 or 3/4. The oracle uses
    # the half-open CDF contract and exact representable weights, not GPU output.
    modulus = 2**64
    return ((quarter * 2**62 - 1) * pow(LCG_MULTIPLIER, -1, modulus)) % modulus


def check_public_batch(device: str, precision: str) -> None:
    """Exercise the retained outer generator through both public factories."""
    phases = [[[sign * 0.5, 0], [0, sign * phase]] for phase in (0.5, -0.5) for sign in (1, -1)]
    # H after ±I/±Z turns the sign into a key. Reversing the two channels gives only zero.
    h = 2**-0.5
    # Supply ordered replies at the resolver boundary. Placement belongs to QURI.
    channels = (((0,), KrausNoise(phases)), ((0,), KrausNoise([[[h, h], [h, -h]]])))
    model = Mock(spec=NoiseModel)
    model.noises_for_circuit.return_value.noises_for_depth.return_value = ()
    model.noises_for_circuit.return_value.noises_for_gate.return_value = ()
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_Identity_gate(0)
    tail = QuantumCircuit(1)
    tail.add_Z_gate(0)
    tail.add_Identity_gate(0)
    vector = QuantumStateVector(1, vector=[0.5 - 0.5j, -0.5 + 0.5j], circuit=tail)
    snapshot = vector.vector.copy()
    original = Simulator._run_trajectory
    seen: list[int] = []
    failure = ExecutionError("injected after native trajectory")

    def observe(
        simulator: Simulator,
        native: Circuit,
        shots: int,
        seed: int,
        initial: object,
        applications: tuple[tuple[int, tuple[int, ...], np.ndarray], ...],
    ) -> list[tuple[int, int]]:
        seen.append(seed)
        rows = original(simulator, native, shots, seed, initial, applications)
        if len(seen) == 2:
            raise failure
        return rows

    for factory, source in (
        (create_stochastic_vector_sampler, circuit),
        (create_stochastic_vector_state_sampler, GeneralCircuitQuantumState(1, circuit=circuit)),
        (create_stochastic_vector_state_sampler, vector),
    ):
        for seed in (23, None):
            model.noises_for_gate.side_effect = [(), channels] * 3
            # These are inputs to Qulomb, independent of any NumPy bit generator.
            words = (0x8000000000000017, 0xFFFFFFFFFFFFFFFF, 0x123456789ABCDEF0)
            with patch("qulomb_quri.sampler.np") as numpy:
                make = numpy.random.default_rng
                raw = make.return_value.bit_generator.random_raw
                raw.side_effect = words
                if seed is None:
                    sample = factory(model, device=device, precision=precision)
                else:
                    sample = factory(model, device=device, precision=precision, seed=seed)
                make.assert_called_once_with(seed)
            seen.clear()
            with patch.object(Simulator, "_run_trajectory", observe):
                for call, expected_seed in enumerate(words):
                    if sample(source, 0) != {} or raw.call_count != call:
                        raise AssertionError("zero shots")
                    word = expected_seed
                    expected = Counter()
                    for _ in range(9):
                        # Both Kraus choices, including the certain one, precede the terminal.
                        for draw in range(3):
                            word = (word * LCG_MULTIPLIER + 1) % 2**64
                            if draw == 0:
                                expected[word >> 63] += 1
                    try:
                        result = sample(source, 9)
                    except ExecutionError as error:
                        if call != 1 or error is not failure:
                            raise
                    else:
                        if call == 1 or result != dict(expected):
                            raise AssertionError((call, result, expected))
                    if raw.call_count != call + 1 or seen != list(words[: call + 1]):
                        raise AssertionError((seen, expected_seed))
        np.testing.assert_array_equal(vector.vector, snapshot)
    print(device, precision, "circuit/CQS/QSV ordered phases and next seed PASS")


def main(device: str) -> None:
    """Check dyadic branch boundaries, ordered targets, phase, and QURI routing."""
    if device not in {"cpu", "metal", "cuda"}:
        raise ValueError(f"explicit native device required: {device}")
    check_public_batch(device, "f32")
    if device == "cpu":
        check_public_batch(device, "f64")
    simulator = Simulator(device=device, precision="f32")
    operators = np.zeros((4, 4, 4), dtype=np.complex128)
    for op in range(4):
        for col in range(4):
            operators[op, col ^ op, col] = 0.5
    basis_zero = np.array([1, 0, 0, 0], dtype=np.complex64)
    # For I/2, X_local0/2, X_local1/2 and X_both/2, each norm² is 1/4.
    # With reversed targets, local bit0 belongs to physical bit1.
    for targets, expected in (((1, 0), (0, 2, 1, 3)), ((0, 1), (0, 1, 2, 3))):
        for op, key in enumerate(expected):
            result = simulator._run_trajectory(
                CircuitBuilder(2).build(),
                1,
                _seed_for_quarter(op),
                basis_zero,
                ((0, targets, operators),),
            )
            if result != [(key, 1)]:
                raise AssertionError((targets, op, result))
            print(device, "exact branch", targets, op, "=>", result)

    # S acts on equal superposition. After S†H the positive phase gives 0;
    # its conjugate gives 1. This actually observes the imaginary sign.
    superposition = np.array([0.5 + 0.5j, 0.5 + 0.5j], dtype=np.complex64)
    for sign, key in ((1, 0), (-1, 1)):
        phase = np.array([[[1, 0], [0, sign * 1j]]], dtype=np.complex128)
        counts = simulator._run_trajectory(
            CircuitBuilder(1).sdag(0).h(0).build(), 8, 91, superposition, ((0, (0,), phase),)
        )
        if counts != [(key, 8)]:
            raise AssertionError((sign, counts))
        print(device, "coherent phase", sign, "=>", counts)

    quri = QuantumCircuit(1)
    quri.add_X_gate(0)
    model = NoiseModel([AmplitudeDampingNoise(1.0, 0.0, qubit_indices=(0,), target_gates=("X",))])
    sampler = create_stochastic_vector_sampler(model, device=device, precision="f32", seed=91)
    result = sampler(quri, 8)
    if result != {0: 8}:
        raise AssertionError(result)
    print(device, "public QURI full relaxation =>", result)


if __name__ == "__main__":
    main(sys.argv[1])
