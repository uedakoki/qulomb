import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
import qulomb_quri._sampling_backend as sampling_backend_module
import qulomb_quri.convert as convert_module
import qulomb_quri.sampler as sampler_module
from qulomb import (
    Circuit,
    DeviceUnavailableError,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb.circuit import CircuitBuilder
from qulomb_quri import (
    CircuitConversionError,
    SamplerInputError,
    ShotResult,
    create_shot_runner,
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


def test_cuda_shot_runner_matches_cpu_mid_circuit_distribution() -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
            pytest.fail("CUDA host evidence requires the CUDA-enabled native extension")
        pytest.skip("requires the CUDA-enabled native extension")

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
