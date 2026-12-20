import json
import os
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.convert as convert_module
import qulomb_quri.sampler as sampler_module
from qulomb import (
    Circuit,
    DeviceUnavailableError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb.circuit import CircuitBuilder
from qulomb_quri import (
    CircuitConversionError,
    SamplerInputError,
    ShotResult,
    create_shot_runner,
    create_vector_sampler,
)
from quri_parts.circuit import QuantumCircuit

_MEASUREMENT_FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "mid_circuit_measurement_cases.json").read_text()
)


def _build_fixture_circuit(case: dict[str, object]) -> QuantumCircuit:
    circuit = QuantumCircuit(
        cast(int, case["n_qubits"]),
        cast(int, case["n_clbits"]),
    )
    for operation in cast(list[dict[str, object]], case["operations"]):
        if "measure" in operation:
            measurement = cast(dict[str, list[int]], operation["measure"])
            circuit.measure(measurement["targets"], measurement["cbits"])
        elif operation["gate"] == "x":
            circuit.add_X_gate(cast(int, operation["target"]))
        elif operation["gate"] == "h":
            circuit.add_H_gate(cast(int, operation["target"]))
        elif operation["gate"] == "cnot":
            circuit.add_CNOT_gate(
                cast(int, operation["control"]),
                cast(int, operation["target"]),
            )
        else:
            raise AssertionError(f"unknown fixture operation: {operation}")
    return circuit


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_shot_runner_returns_classical_counts_for_measurement(precision: str) -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.add_X_gate(0)
    circuit.measure(0, 0)

    result = create_shot_runner(device="cpu", precision=precision)(circuit, 8, seed=123)

    assert isinstance(result, ShotResult)
    assert result.classical_counts == {1: 8}

    # Both calls must create a fresh |0>; starting at |1> would flip the only key.
    native = CircuitBuilder(1, 1).x(0).measure([0], [0]).build()
    assert Simulator(device="cpu", precision=precision).run_shots(native, 8, seed=123) == {1: 8}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_seeded_measurement_trace_preserves_cursor_and_last_public_key(precision: str) -> None:
    quri = QuantumCircuit(2, 130)
    quri.add_H_gate(0)
    quri.measure(0, 65)
    quri.measure(0, 0)  # Certain after collapse; still consumes one draw.
    quri.add_X_gate(0)
    quri.measure(0, 0)  # Certain opposite bit overwrites the prior write.
    quri.add_H_gate(1)
    quri.measure(1, 129)
    native = CircuitBuilder(2, 130)
    native.h(0).measure([0], [65]).measure([0], [0]).x(0).measure([0], [0]).h(1).measure([1], [129])
    shot_runner = create_shot_runner(device="cpu", precision=precision)
    simulator = Simulator(device="cpu", precision=precision)
    snapshot = native.build()

    # Independent integer oracle for documented CPU LCG and exact half-mass
    # crossings. Only draws 1 and 4 can affect this shot's final key.
    for seed, shots in ((0, 1), (0, 6), (1 << 63, 1), (1 << 63, 6)):
        expected: dict[int, int] = {}
        state = seed
        for _ in range(shots):
            draws = []
            for _ in range(4):
                state = (state * 6364136223846793005 + 1) % (1 << 64)
                draws.append(state >> 63)
            first, last = draws[0], draws[3]
            key = (last << 129) | (first << 65) | (1 - first)
            expected[key] = expected.get(key, 0) + 1
        for _ in range(2):
            assert shot_runner(quri, shots, seed=seed).classical_counts == expected
            assert simulator.run_shots(snapshot, shots, seed=seed) == expected


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_shots_bind_ordered_cnot_swap_to_joint_key(precision: str) -> None:
    runner = create_shot_runner(device="cpu", precision=precision)
    simulator = Simulator(device="cpu", precision=precision)
    for reversed_block in (False, True):
        circuit = QuantumCircuit(2, 130)
        circuit.add_H_gate(0)
        circuit.measure(0, 65)
        native = CircuitBuilder(2, 130).h(0).measure([0], [65])
        if reversed_block:
            circuit.add_SWAP_gate(0, 1)
            circuit.add_CNOT_gate(0, 1)
            native.swap(0, 1).cnot(0, 1)
        else:
            circuit.add_CNOT_gate(0, 1)
            circuit.add_SWAP_gate(0, 1)
            native.cnot(0, 1).swap(0, 1)
        circuit.measure(0, 129)
        native.measure([0], [129])

        # From branch |a,0>, CNOT then SWAP leaves q0=a; the reverse
        # order leaves q0=0. The intervening gates never read classical c65.
        expected = {0, (1 << 65) | (0 if reversed_block else 1 << 129)}
        for rows in (
            runner(circuit, 16, seed=7).classical_counts,
            simulator.run_shots(native.build(), 16, seed=7),
        ):
            assert set(rows) == expected
            assert all(count > 0 for count in rows.values())
            assert sum(rows.values()) == 16


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_shots_compose_collapse_interference_and_sparse_publication(precision: str) -> None:
    # After observing q0=b, q1 is (|0> + (-1)^b i|1>)/sqrt(2).
    # S† then H reads out b from that phase, which Z probabilities alone cannot.
    quri = QuantumCircuit(3, 133)
    quri.add_H_gate(0)
    quri.add_H_gate(1)
    quri.add_S_gate(1)
    quri.add_CZ_gate(0, 1)
    quri.measure(0, 65)
    quri.add_Sdag_gate(1)
    quri.add_H_gate(1)
    quri.measure(1, 129)
    quri.measure(1, 0)
    quri.add_X_gate(0)
    quri.measure(0, 0)
    quri.add_H_gate(2)
    quri.measure(2, 132)
    native = (
        CircuitBuilder(3, 133)
        .h(0)
        .h(1)
        .s(1)
        .cz(0, 1)
        .measure([0], [65])
        .sdag(1)
        .h(1)
        .measure([1], [129])
        .measure([1], [0])
        .x(0)
        .measure([0], [0])
        .h(2)
        .measure([2], [132])
        .build()
    )

    seed, shots = 1 << 63, 16
    cursor = seed
    expected: dict[int, int] = {}
    for _ in range(shots):
        bits = []
        for _ in range(5):
            cursor = (cursor * 6364136223846793005 + 1) % (1 << 64)
            bits.append(cursor >> 63)
        first, last = bits[0], bits[4]
        key = (last << 132) | (first << 129) | (first << 65) | (1 - first)
        expected[key] = expected.get(key, 0) + 1
    assert len(expected) == 4
    assert (
        Simulator(device="cpu", precision=precision).run_shots(native, shots, seed=seed) == expected
    )
    assert (
        create_shot_runner(device="cpu", precision=precision)(
            quri, shots, seed=seed
        ).classical_counts
        == expected
    )


def test_cpu_shot_size_overflow_keeps_invalid_input_category() -> None:
    # One operation and one shot; checked state sizing rejects before vector allocation.
    circuit = CircuitBuilder(63, 1).measure([0], [0]).build()
    sim = Simulator(device="cpu", precision="f32")

    with pytest.raises(InvalidCircuitError) as raised:
        sim.run_shots(circuit, 1, seed=0)

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"
    cause = raised.value.__cause__
    assert isinstance(cause, ValueError)
    assert getattr(cause, "error_code", None) == "invalid_input"


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_two_measurements_use_the_conditional_seed_fibre(precision: str) -> None:
    # The first outcome 0 has positive mass below one CPU tick (2^-53),
    # so only tick 0 selects it. H then gives equal weights on either branch.
    snapshot = (
        CircuitBuilder(1, 2).x(0).ry(0, 2.0**-26).measure([0], [0]).h(0).measure([0], [1]).build()
    )
    sim = Simulator(device="cpu", precision=precision)
    modulus = 1 << 64
    multiplier = 6364136223846793005
    inverse = pow(multiplier, -1, modulus)

    # First tick 0 leaves all eleven hidden bits. The two adjacent tick-1
    # endpoints and the last tick also check which first branch is selected.
    for state in (*range(2048), 2048, 4095, modulus - 1):
        seed = (inverse * (state - 1)) % modulus
        next_state = (multiplier * state + 1) % modulus
        key = int(state >= 2048) | ((next_state >> 63) << 1)
        assert sim.run_shots(snapshot, 1, seed=seed) == {key: 1}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_single_qubit_hadamard_shots_reuse_the_full_seed(precision: str) -> None:
    # Sixty-five measurements, not sixty-five qubits. Every H on the
    # collapsed basis state has equal weights; bit 63 of the new LCG
    # state selects the branch, including the strict half-open endpoint.
    rounds = 65
    circuit = QuantumCircuit(1, rounds)
    for bit in range(rounds):
        circuit.add_H_gate(0)
        circuit.measure(0, bit)
    runner = create_shot_runner(device="cpu", precision=precision)
    modulus = 1 << 64
    multiplier = 6364136223846793005
    inverse = pow(multiplier, -1, modulus)
    for first in ((1 << 63) - 1, 1 << 63):
        seed = cursor = ((first - 1) * inverse) % modulus
        expected: dict[int, int] = {}
        for _ in range(3):
            key = 0
            for bit in range(rounds):
                cursor = (cursor * multiplier + 1) % modulus
                key |= (cursor >> 63) << bit
            expected[key] = expected.get(key, 0) + 1
        assert any(key >= 1 << 64 for key in expected)
        assert runner(circuit, 3, seed=seed).classical_counts == expected


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_unequal_bins_use_the_stored_threshold(precision: str) -> None:
    native = (
        CircuitBuilder(4, 66).h(0).h(1).h(2).toffoli(0, 1, 3).measure(3, 65).measure(3, 0).build()
    )
    quri = QuantumCircuit(4, 66)
    for q in range(3):
        quri.add_H_gate(q)
    quri.add_TOFFOLI_gate(0, 1, 3)
    quri.measure(3, 65)
    quri.measure(3, 0)
    sim = Simulator(device="cpu", precision=precision)
    runner = create_shot_runner(device="cpu", precision=precision)

    # H on three axes produces eight equal represented amplitudes. CCX
    # partitions them 6:2, including the spectator. Probability sums are f64.
    cast_amp = np.float32 if precision == "f32" else float
    h = cast_amp(float.fromhex("0x1.6a09e667f3bcdp-1"))
    amplitude = float(cast_amp(cast_amp(h * h) * h))
    mass = amplitude * amplitude
    first = 0.0
    for _ in range(6):
        first += mass
    # For these two moderate stored bins, the compensated result is the
    # nearest binary64 value of their exact sum (not the ideal mass 1).
    total = Fraction(float(Fraction(first) + 2 * Fraction(mass)))
    inverse = pow(6364136223846793005, -1, 1 << 64)
    ideal_cut = 3 << 51
    for tick in (ideal_cut - 2, ideal_cut - 1, ideal_cut):
        threshold = float(Fraction(tick, 1 << 53) * total)
        branch = int(threshold >= first)
        if tick == ideal_cut - 1:
            assert branch == int(precision == "f64")
        seed = (((tick << 11) - 1) * inverse) % (1 << 64)
        expected = {(branch << 65) | branch: 1}
        assert sim.run_shots(native, 1, seed=seed) == expected
        assert runner(quri, 1, seed=seed).classical_counts == expected


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_nonuniform_multitarget_reorders_after_collapse(precision: str) -> None:
    native = (
        CircuitBuilder(4, 130)
        .h(0)
        .h(1)
        .h(2)
        .toffoli(0, 1, 3)
        .measure([3, 1], [0, 65])
        .measure([1, 3], [0, 129])
        .build()
    )
    quri = QuantumCircuit(4, 130)
    for q in range(3):
        quri.add_H_gate(q)
    quri.add_TOFFOLI_gate(0, 1, 3)
    quri.measure([3, 1], [0, 65])
    quri.measure([1, 3], [0, 129])

    # q3=q0&q1. In first descriptor order [3,1] the eight equal
    # Born weights give multiplicities [4,0,2,2]; seed ticks are deliberately
    # far from the cuts, so stored-value rounding cannot decide this fixture.
    # After collapse a second draw is consumed, but the qubit values stay.
    # The second descriptor's first position overwrites bit 0 with q1.
    expected: dict[int, int] = {}
    shots, seed = 24, 123
    cursor = seed
    for _ in range(shots):
        cursor = (cursor * 6364136223846793005 + 1) % (1 << 64)
        tick = cursor >> 11
        assert min(abs(tick - (1 << 52)), abs(tick - (3 << 51))) > 1 << 40
        q1, q3 = int(tick >= 1 << 52), int(tick >= 3 << 51)
        cursor = (cursor * 6364136223846793005 + 1) % (1 << 64)
        key = (q3 << 129) | (q1 << 65) | q1
        expected[key] = expected.get(key, 0) + 1
    assert len(expected) == 3
    sim = Simulator(device="cpu", precision=precision)
    runner = create_shot_runner(device="cpu", precision=precision)
    assert sim.run_shots(native, shots, seed=seed) == expected
    assert runner(quri, shots, seed=seed).classical_counts == expected


def test_shot_runner_without_measurement_returns_zero_classical_register() -> None:
    circuit = QuantumCircuit(1)

    result = create_shot_runner(device="cpu")(circuit, 5)

    assert result.classical_counts == {0: 5}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_shot_runner_zero_shots_returns_empty_counts(device: str) -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    result = create_shot_runner(device=device, precision="invalid")(circuit, 0)

    assert result.classical_counts == {}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shots", [True, 1.5, -1, sys.maxsize + 1])
def test_shot_runner_rejects_invalid_shots_before_conversion(device: str, shots: object) -> None:
    with pytest.raises(SamplerInputError) as raised:
        create_shot_runner(device=device)(object(), shots)

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("seed", [True, 1.5, -1, 1 << 64])
def test_shot_runner_rejects_invalid_seed_before_conversion(device: str, seed: object) -> None:
    with pytest.raises(SamplerInputError) as raised:
        create_shot_runner(device=device)(object(), 1, seed=seed)  # type: ignore[arg-type]

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


@pytest.mark.parametrize(
    ("device", "precision"),
    [("metal", "f64"), ("cuda", "f64"), ("bogus", "f32"), ("cpu", "invalid")],
)
def test_shot_runner_rejects_unsupported_selection_without_fallback(
    device: str, precision: str
) -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    with pytest.raises(UnsupportedCapabilityError) as raised:
        create_shot_runner(device=device, precision=precision)(circuit, 1, seed=0)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_cuda_shot_runner_uses_native_run_shots_without_sampling_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.add_X_gate(0)
    circuit.measure(0, 0)
    native_circuit = CircuitBuilder(1).build()
    captured: list[tuple[str, str, object, int, int | None]] = []
    converted: list[object] = []

    def convert_shot_circuit(circuit: object) -> Circuit:
        converted.append(circuit)
        return native_circuit

    class NativeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            captured.append((device, precision, None, 0, None))

        def run_shots(
            self,
            circuit: object,
            shots: int,
            *,
            seed: int | None,
        ) -> dict[int, int]:
            captured[-1] = (captured[-1][0], captured[-1][1], circuit, shots, seed)
            return {1: shots}

    monkeypatch.setattr(sampler_module, "Simulator", NativeSimulator)
    monkeypatch.setattr(sampler_module, "_convert_shot_circuit", convert_shot_circuit)
    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda *args, **kwargs: pytest.fail("CUDA shots must not read back probabilities"),
    )
    monkeypatch.setattr(
        sampler_module,
        "convert_circuit",
        lambda *args, **kwargs: pytest.fail("CUDA shots must use private Measurement conversion"),
    )

    result = create_shot_runner(device="cuda", precision="f32")(circuit, 8, seed=123)

    assert isinstance(result, ShotResult)
    assert result.classical_counts == {1: 8}
    assert converted == [circuit]
    assert captured[0][:2] == ("cuda", "f32")
    assert captured[0][2] is native_circuit
    assert captured[0][3:] == (8, 123)


@pytest.mark.parametrize(
    ("error", "error_stage"),
    [
        (UnsupportedDeviceError("CUDA feature is disabled"), "init"),
        (DeviceUnavailableError("CUDA runtime is unavailable"), "run"),
    ],
)
def test_cuda_shot_runner_propagates_native_errors_without_fallback(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    error_stage: str,
) -> None:
    class FailingSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert device == "cuda"
            assert precision == "f32"
            if error_stage == "init":
                raise error

        def run_shots(
            self,
            circuit: object,
            shots: int,
            *,
            seed: int | None,
        ) -> dict[int, int]:
            del circuit, shots, seed
            raise error

    monkeypatch.setattr(sampler_module, "Simulator", FailingSimulator)
    monkeypatch.setattr(
        sampling_backend_module,
        "probability_vector",
        lambda *args, **kwargs: pytest.fail("CUDA shots must not read back probabilities"),
    )

    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(type(error)) as raised:
        create_shot_runner(device="cuda", precision="f32")(circuit, 1, seed=0)

    assert raised.value is error


def _require_cuda_shots() -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail("CUDA host evidence requires the CUDA-enabled native extension")
        pytest.skip("requires the CUDA-enabled native extension")


def test_cuda_shot_runner_matches_cpu_mid_circuit_distribution() -> None:
    _require_cuda_shots()
    circuit = QuantumCircuit(2, 3)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_X_gate(1)
    circuit.measure([1, 0], [2, 0])
    shots = 20_000
    cpu_counts = create_shot_runner(device="cpu")(circuit, shots, seed=7).classical_counts
    cuda_runner = create_shot_runner(device="cuda", precision="f32")
    cuda_counts = cuda_runner(circuit, shots, seed=7).classical_counts
    cuda_replay_counts = cuda_runner(circuit, shots, seed=7).classical_counts

    assert sum(cuda_counts.values()) == shots
    assert set(cuda_counts) == {1, 4}
    assert set(cpu_counts) == {1, 4}
    assert cuda_counts.keys() == cpu_counts.keys()
    assert cuda_replay_counts == cuda_counts
    for key in (1, 4):
        assert cuda_counts.get(key, 0) / shots == pytest.approx(
            cpu_counts.get(key, 0) / shots,
            abs=0.04,
        )


def test_shot_runner_accepts_uint64_seed() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.add_X_gate(0)
    circuit.measure(0, 0)

    result = create_shot_runner(device="cpu")(circuit, 4, seed=(1 << 64) - 1)

    assert result.classical_counts == {1: 4}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_shot_runner_matches_mid_circuit_measurement_fixture(precision: str) -> None:
    runner = create_shot_runner(device="cpu", precision=precision)
    for case in cast(list[dict[str, object]], _MEASUREMENT_FIXTURE["cases"]):
        invariants = cast(dict[str, object], case["invariants"])
        shots = 10_000 if "probabilities" in invariants else 32
        counts = runner(_build_fixture_circuit(case), shots, seed=7).classical_counts

        assert sum(counts.values()) == shots
        if "exact_key" in invariants:
            assert counts == {cast(int, invariants["exact_key"]): shots}
        if "exact_set_bits" in invariants:
            expected_key = sum(1 << bit for bit in cast(list[int], invariants["exact_set_bits"]))
            assert counts == {expected_key: shots}
        if "allowed_keys" in invariants:
            assert set(counts) <= set(cast(list[int], invariants["allowed_keys"]))
        if "probabilities" in invariants:
            tolerance = cast(float, invariants["absolute_tolerance"])
            for key, expected in cast(dict[str, float], invariants["probabilities"]).items():
                assert counts.get(int(key), 0) / shots == pytest.approx(expected, abs=tolerance)


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
def test_measurement_bit_layout(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_shots()
    circuit = QuantumCircuit(4, 5)
    circuit.add_X_gate(0)
    circuit.add_X_gate(1)
    sampler = create_vector_sampler(device=device, precision=precision, seed=7)
    assert sampler(circuit, 8) == {0b0011: 8}

    # M-001: the packed outcome is 0b10; only cbit 3 receives a one.
    circuit.measure([2, 0], [4, 3])
    runner = create_shot_runner(device=device, precision=precision)
    assert runner(circuit, 8, seed=7).classical_counts == {0b01000: 8}


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
def test_mid_circuit_phase_and_wide_classical_counts(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_shots()

    circuit = QuantumCircuit(4, 131)
    circuit.add_X_gate(3)
    for cbit in (0, 64, 66):
        circuit.measure(3, cbit)

    # M-007: the two branches leave q1 with relative phase +i and -i.
    circuit.add_H_gate(0)
    circuit.add_H_gate(1)
    circuit.add_Sdag_gate(0)
    circuit.add_S_gate(1)
    circuit.add_CZ_gate(0, 1)
    circuit.add_X_gate(2)
    circuit.add_CNOT_gate(0, 2)
    circuit.measure([2, 0], [66, 65])
    circuit.measure([2, 0], [129, 130])
    circuit.add_Sdag_gate(1)
    circuit.add_H_gate(1)
    circuit.measure(1, 67)
    circuit.add_X_gate(0)
    circuit.measure(0, 65)

    runner = create_shot_runner(device=device, precision=precision)
    counts = runner(circuit, 32, seed=7).classical_counts

    # Repeat retains (q2,q0) in the third limb. The spectator's interference
    # reveals the retained phase, then X0 and remeasurement overwrite c65.
    # The second branch must also clear the preset c66; both retain c0/c64.
    assert set(counts) == {(1 << 129) | (7 << 64) | 1, (1 << 130) | (9 << 64) | 1}
    assert all(type(key) is int for key in counts)
    assert all(type(count) is int and count > 0 for count in counts.values())
    assert sum(counts.values()) == 32
    assert runner(circuit, 32, seed=7).classical_counts == counts


def _dense_mid_shot_readout_matrix() -> np.ndarray:
    # Given q0=b, q1 is in the Y eigenstate (-1)^b and q3 is |+>.
    # A single dense gate at target order (3, 1) applies H S† to q1
    # and X H to q3. The low local target belongs on the right of kron.
    from_y_basis = np.array([[1, -1j], [1, 1j]], dtype=np.complex64)
    plus_to_one = np.array([[1, -1], [1, 1]], dtype=np.complex64)
    return np.kron(from_y_basis, plus_to_one) / 2


def _dense_mid_shot_circuit() -> QuantumCircuit:
    circuit = QuantumCircuit(4, 130)
    circuit.add_H_gate(0)
    circuit.add_H_gate(1)
    circuit.add_S_gate(1)
    circuit.add_CZ_gate(0, 1)
    circuit.add_H_gate(3)
    circuit.measure(0, 65)
    circuit.add_UnitaryMatrix_gate((3, 1), _dense_mid_shot_readout_matrix())
    circuit.measure([1, 3], [0, 129])
    return circuit


def _assert_dense_mid_shot_counts(counts: dict[int, int]) -> None:
    bit129 = 1 << 129
    assert set(counts) == {bit129, bit129 | (1 << 65) | 1}
    assert all(count > 0 for count in counts.values())
    assert sum(counts.values()) == 24


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
def test_dense_unitary_observes_its_own_mid_shot_complex_row(device: str, precision: str) -> None:
    if device == "cuda":
        _require_cuda_shots()

    circuit = _dense_mid_shot_circuit()
    runner = create_shot_runner(device=device, precision=precision)
    counts = runner(circuit, 24, seed=7).classical_counts
    _assert_dense_mid_shot_counts(counts)
    assert runner(circuit, 24, seed=7).classical_counts == counts


def test_cuda_f32_dense_gate_like_observes_its_own_mid_shot_complex_row() -> None:
    _require_cuda_shots()
    circuit = _dense_mid_shot_circuit()
    gates = list(circuit.gates)
    (unitary,) = [i for i, gate in enumerate(gates) if gate.name == "UnitaryMatrix"]
    # Exercise the borrowed complex64 planes with the same source shots.
    original = gates[unitary]
    gates[unitary] = SimpleNamespace(
        name=original.name,
        target_indices=original.target_indices,
        control_indices=original.control_indices,
        params=original.params,
        unitary_matrix=_dense_mid_shot_readout_matrix(),
    )
    source = SimpleNamespace(
        qubit_count=circuit.qubit_count, cbit_count=circuit.cbit_count, gates=gates
    )
    runner = create_shot_runner(device="cuda", precision="f32")
    counts = runner(source, 24, seed=7).classical_counts
    _assert_dense_mid_shot_counts(counts)
    assert runner(source, 24, seed=7).classical_counts == counts


def test_shot_runner_pairs_measurement_indices_in_source_order() -> None:
    circuit = QuantumCircuit(2, 3)
    circuit.add_X_gate(0)
    circuit.measure([1, 0], [0, 2])

    result = create_shot_runner(device="cpu")(circuit, 8, seed=123)

    assert result.classical_counts == {4: 8}


def test_shot_runner_collapses_before_post_measurement_gates() -> None:
    circuit = QuantumCircuit(1, 2)
    circuit.add_H_gate(0)
    circuit.measure(0, 0)
    circuit.add_X_gate(0)
    circuit.measure(0, 1)

    counts = create_shot_runner(device="cpu")(circuit, 2_000, seed=123).classical_counts

    assert set(counts) <= {1, 2}
    assert sum(counts.values()) == 2_000
    assert counts[1] > 0
    assert counts[2] > 0


def test_shot_runner_reuses_one_shot_measurement_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class OneShotMeasurement:
        name = "Measurement"

        def __init__(self) -> None:
            self.target_reads = 0
            self.cbit_reads = 0

        @property
        def target_indices(self) -> tuple[int, ...]:
            self.target_reads += 1
            if self.target_reads > 1:
                raise AssertionError("target payload was read more than once")
            return (0,)

        @property
        def classical_indices(self) -> tuple[int, ...]:
            self.cbit_reads += 1
            if self.cbit_reads > 1:
                raise AssertionError("classical payload was read more than once")
            return (1,)

    gate = OneShotMeasurement()
    x_gate = SimpleNamespace(name="X", target_indices=(0,), control_indices=(), params=())
    circuit = SimpleNamespace(qubit_count=1, cbit_count=2, gates=(x_gate, gate))
    captured: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    original_measure = CircuitBuilder.measure

    def spy_measure(
        builder: CircuitBuilder,
        targets: int | Sequence[int],
        cbits: int | Sequence[int],
    ) -> CircuitBuilder:
        captured.append((cast(tuple[int, ...], targets), cast(tuple[int, ...], cbits)))
        return original_measure(builder, targets, cbits)

    monkeypatch.setattr(convert_module.CircuitBuilder, "measure", spy_measure)

    result = create_shot_runner(device="cpu")(circuit, 8, seed=123)

    assert captured == [((0,), (1,))]
    assert gate.target_reads == 1
    assert gate.cbit_reads == 1
    assert result.classical_counts == {2: 8}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("targets", "cbits"),
    [
        ([], []),
        ([0], [0, 1]),
        ([0, 0], [0, 1]),
        ([0, 1], [0, 0]),
        ([-1], [0]),
        ([2], [0]),
        ([0], [2]),
    ],
)
def test_shot_runner_rejects_invalid_measurement_before_native_builder(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    targets: list[int],
    cbits: list[int],
) -> None:
    gate = SimpleNamespace(
        name="Measurement",
        target_indices=targets,
        classical_indices=cbits,
    )
    circuit = SimpleNamespace(qubit_count=2, cbit_count=2, gates=(gate,))

    def fail_builder(*args: object, **kwargs: object) -> object:
        del args, kwargs
        raise AssertionError("invalid Measurement payload reached native builder")

    monkeypatch.setattr(convert_module, "CircuitBuilder", fail_builder)

    with pytest.raises(CircuitConversionError):
        create_shot_runner(device=device)(circuit, 1)


@pytest.mark.requires_metal
def test_shot_runner_uses_native_metal_measurement_route() -> None:
    case = next(
        case
        for case in cast(list[dict[str, object]], _MEASUREMENT_FIXTURE["cases"])
        if case["name"] == "deterministic_x"
    )

    result = create_shot_runner(device="metal")(_build_fixture_circuit(case), 8, seed=123)

    assert result.classical_counts == {1: 8}
