from __future__ import annotations

import numpy as np
import pytest
import qulomb_quri as quri
import qulomb_quri._sampling_backend as sampling_backend_module
from qulomb import (
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    Simulator,
    UnsupportedDeviceError,
)
from qulomb._native import cuda_feature_enabled
from qulomb_quri import (
    SamplerInputError,
    UnsupportedGateError,
    create_concurrent_vector_sampler,
    create_concurrent_vector_state_sampler,
    create_vector_ideal_sampler,
    create_vector_ideal_state_sampler,
    create_vector_sampler,
    create_vector_state_sampler,
)
from quri_parts.circuit import LinearMappedParametricQuantumCircuit, QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, NoiseModel
from quri_parts.core.estimator.sampling import (
    create_general_sampling_estimator,
    create_sampling_estimator,
)
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.sampling import (
    GeneralSampler,
    create_concurrent_parametric_sampler_from_concurrent_sampler,
    create_concurrent_parametric_state_sampler_from_concurrent_state_sampler,
    create_parametric_sampler_from_sampler,
    create_parametric_state_sampler_from_state_sampler,
)
from quri_parts.core.sampling.shots_allocator import create_equipartition_shots_allocator
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)

from examples.quri_sampler_helpers import main


def _require_cuda_runtime() -> None:
    if not cuda_feature_enabled():
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_standard_sampler_helpers_compose_on_cpu(precision: str) -> None:
    main(device="cpu", precision=precision)


@pytest.mark.requires_metal
def test_standard_sampler_helpers_compose_on_metal_f32() -> None:
    main(device="metal", precision="f32")


def test_standard_sampler_helpers_compose_on_cuda_f32() -> None:
    _require_cuda_runtime()
    main(device="cuda", precision="f32")


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
)
@pytest.mark.parametrize("ideal", [False, True], ids=["standard", "ideal"])
def test_terminal_state_sampler_phase(
    device: str, precision: str, ideal: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda":
        _require_cuda_runtime()

    # Observe actual executions, including any extra call due to fallback.
    routes = []

    def observe(method):
        def traced(sim, *args, **kwargs):
            assert (sim._device, sim._precision) == (device, precision)
            routes.append(method.__name__)
            return method(sim, *args, **kwargs)

        return traced

    for method in (
        Simulator._sample_compact_counts,
        Simulator._ideal_counts,
        Simulator._probabilities,
    ):
        monkeypatch.setattr(Simulator, method.__name__, observe(method))

    # Terminal measurement gives P(1)=9/25 and P(7)=16/25.
    circuit = QuantumCircuit(3)
    circuit.add_Sdag_gate(2)
    circuit.add_H_gate(2)
    circuit.add_CNOT_gate(2, 0)
    vector = np.array([0, 3, 4, 0, 0, 3j, -4j, 0]) / np.sqrt(50)
    state = QuantumStateVector(3, vector=vector, circuit=circuit)
    other = QuantumStateVector(3, vector=np.array([0, 0, 0, 1, 0, 0, 0, 0], dtype=np.complex128))
    shots = 1024

    def sequence():
        if ideal:
            sample = create_vector_ideal_state_sampler(device=device, precision=precision)
            route = "_ideal_counts" if device == "metal" else "_probabilities"
        else:
            sample = create_vector_state_sampler(device=device, precision=precision, seed=71)
            native = device in {"cpu", "metal"} and precision == "f32"
            route = "_sample_compact_counts" if native else "_probabilities"

        results = []
        for current in (state, other, state):
            original = current.vector.copy()
            gates = tuple(current.circuit.gates)
            counts = sample(current, shots)
            assert routes == [route]
            routes.clear()
            np.testing.assert_array_equal(current.vector, original)
            assert tuple(current.circuit.gates) == gates
            expected = (
                {1: shots * 9 / 25, 7: shots * 16 / 25} if current is state else {3: float(shots)}
            )
            if ideal:
                tol = 1e-5 if precision == "f32" else 1e-12
                assert all(type(w) is float and w > 0 for w in counts.values())
                assert sum(counts.values()) == pytest.approx(shots, rel=tol)
                # GPU f32 can leave O(eps²) mass at the two destructive cancellations.
                cutoff = shots * np.finfo(np.float32).eps ** 2
                weights = {k: w for k, w in counts.items() if w > cutoff}
                assert set(weights) == set(expected)
                residual = {2, 4} if device != "cpu" and current is state else set()
                assert counts.keys() - weights.keys() <= residual
                assert weights == pytest.approx(expected, rel=tol)
            else:
                assert set(counts) == set(expected)
                assert all(type(n) is int and n > 0 for n in counts.values())
                assert sum(counts.values()) == shots
            results.append(counts)
        return results

    assert sequence() == sequence()


def _draw(seed: int, shot: int, basis: int) -> int:
    """Domain-separated integer hash; equal H masses need no log for the reference."""
    mask = 2**32 - 1
    x = seed
    for v in (0x9E3779B9, shot ^ 0x243F6A88, basis ^ 0x85EBCA6B):
        x ^= v
        x = ((x ^ (x >> 16)) * 0x7FEB352D) & mask
        x = ((x ^ (x >> 15)) * 0x846CA68B) & mask
        x ^= x >> 16
    return x or 1


def _reference(shots: int, seed: int) -> dict[int, int]:
    # -log(1-u)/p is strictly increasing in u for the same p. These inputs
    # separate all pairs by > 2^-12 in u. No general libm error claim.
    delta = [_draw(seed, i, 0) - _draw(seed, i, 1) for i in range(shots)]
    assert min(map(abs, delta)) > 2**20
    first = sum(d < 0 for d in delta)
    return {0: first, 1: shots - first}


@pytest.mark.requires_metal
def test_metal_terminal_clock_order(monkeypatch: pytest.MonkeyPatch) -> None:
    native = CircuitBuilder(1).h(0).build()
    sim = Simulator(device="metal", precision="f32")
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    sample = create_vector_sampler(device="metal", seed=71)
    ideal = create_vector_ideal_sampler(device="metal")
    rng = np.random.default_rng(71)
    calls = []

    def trace(method):
        def observed(instance, *args, **kwargs):
            assert (instance._device, instance._precision) == ("metal", "f32")
            calls.append((method.__name__, *args[1:]))
            return method(instance, *args, **kwargs)

        return observed

    for name in ("_sample_counts", "_sample_compact_counts", "_ideal_counts", "_probabilities"):
        monkeypatch.setattr(Simulator, name, trace(getattr(Simulator, name)))

    for shots in (31, 257):
        dense, _, dense_bytes = sim._sample_counts(native, shots, 71)
        compact, _, compact_bytes = sim._sample_compact_counts(native, shots, 71)
        assert dense_bytes == 8 and compact_bytes == 32
        np.testing.assert_array_equal(dense, list(_reference(shots, 71).values()))
        np.testing.assert_array_equal(compact, dense)
        assert calls == [("_sample_counts", shots, 71), ("_sample_compact_counts", shots, 71)]
        calls.clear()
        assert sample(circuit, 0) == ideal(circuit, 0) == {}
        assert not calls
        seed = int(rng.integers(0, np.iinfo(np.uint32).max, dtype=np.uint32))
        counts, weights = sample(circuit, shots), ideal(circuit, shots)
        assert calls == [("_sample_compact_counts", shots, seed), ("_ideal_counts", shots)]
        calls.clear()
        assert list(counts.items()) == list(_reference(shots, seed).items())
        assert all(type(n) is int for n in counts.values())
        assert list(weights) == [0, 1] and all(type(w) is float for w in weights.values())
        # Account for rounding the H coefficient to f32, squaring and scaling by shots.
        np.testing.assert_allclose(list(weights.values()), [shots / 2] * 2, rtol=1e-5, atol=0)


def test_state_sampler_composes_with_quri_parametric_and_general_helpers() -> None:
    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    vector = np.array([1.0, 0.0], dtype=np.complex128)
    state = ParametricQuantumStateVector(1, parametric_circuit, vector=vector)
    original_vector = state.vector.copy()
    state_sampler = create_vector_state_sampler(device="cpu", seed=9, precision="f64")
    parametric_state_sampler = create_parametric_state_sampler_from_state_sampler(state_sampler)

    helper_counts = parametric_state_sampler(state, 256, [np.pi])
    bound_state = state.bind_parameters([np.pi])
    explicit_counts = create_vector_state_sampler(device="cpu", seed=9, precision="f64")(
        bound_state, 256
    )
    assert helper_counts == explicit_counts == {1: 256}
    np.testing.assert_array_equal(state.vector, original_vector)

    general_sampler = GeneralSampler(
        create_vector_sampler(device="cpu", seed=11),
        state_sampler,
    )
    x_circuit = QuantumCircuit(1)
    x_circuit.add_X_gate(0)
    vector_state = QuantumStateVector(1, vector=np.array([0.0, 1.0], dtype=np.complex128))

    assert general_sampler(x_circuit, 16) == {1: 16}
    assert general_sampler(vector_state, 16) == {1: 16}


def test_cuda_state_sampler_composes_with_quri_parametric_and_general_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulator_calls: list[tuple[str, str, np.ndarray | None]] = []

    class CudaProbabilitySimulator:
        def __init__(self, *, device: str, precision: object) -> None:
            assert (device, precision) == ("cuda", "f32")

        def _probabilities(
            self,
            circuit: object,
            initial_state: np.ndarray | None = None,
        ) -> tuple[np.ndarray, float]:
            del circuit
            simulator_calls.append(("cuda", "f32", initial_state))
            return np.array([0.0, 1.0], dtype=np.float32), 0.0

    monkeypatch.setattr(sampling_backend_module, "Simulator", CudaProbabilitySimulator)
    parametric_circuit = LinearMappedParametricQuantumCircuit(1)
    theta = parametric_circuit.add_parameter("theta")
    parametric_circuit.add_ParametricRY_gate(0, theta)
    state = ParametricQuantumStateVector(
        1, parametric_circuit, vector=np.array([1.0, 0.0], dtype=np.complex128)
    )
    state_sampler = create_vector_state_sampler(device="cuda", seed=9)
    parametric_state_sampler = create_parametric_state_sampler_from_state_sampler(state_sampler)

    helper_counts = parametric_state_sampler(state, 32, [np.pi])
    explicit_counts = create_vector_state_sampler(device="cuda", seed=9)(
        state.bind_parameters([np.pi]), 32
    )
    assert helper_counts == explicit_counts == {1: 32}

    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1, vector=np.array([1.0, 0.0], dtype=np.complex128), circuit=circuit
    )
    general_sampler = GeneralSampler(
        create_vector_sampler(device="cuda", seed=11),
        create_vector_state_sampler(device="cuda", seed=11),
    )
    assert general_sampler(vector_state, 16) == {1: 16}
    assert all(device == "cuda" and precision == "f32" for device, precision, _ in simulator_calls)
    assert simulator_calls[0][2] is not None
    assert simulator_calls[0][2].dtype == np.complex64


def test_parametric_sampler_propagates_cuda_unavailability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = DeviceUnavailableError(
        "CUDA device is unavailable", error_code="device_unavailable", category="device"
    )

    class UnavailableSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")
            raise error

    monkeypatch.setattr(sampling_backend_module, "Simulator", UnavailableSimulator)
    circuit = LinearMappedParametricQuantumCircuit(1)
    theta = circuit.add_parameter("theta")
    circuit.add_ParametricRY_gate(0, theta)
    parametric_sampler = create_parametric_sampler_from_sampler(
        create_vector_sampler(device="cuda", seed=1, precision="f32")
    )

    with pytest.raises(DeviceUnavailableError) as raised:
        parametric_sampler(circuit, 8, [0.2])

    assert raised.value is error


@pytest.mark.parametrize("state_factory", [False, True], ids=["circuit", "state"])
def test_concurrent_parametric_binding_is_complete_before_direct_sampler(
    state_factory: bool,
) -> None:
    helper, direct_factory = (
        (
            create_concurrent_parametric_state_sampler_from_concurrent_state_sampler,
            create_concurrent_vector_state_sampler,
        )
        if state_factory
        else (
            create_concurrent_parametric_sampler_from_concurrent_sampler,
            create_concurrent_vector_sampler,
        )
    )
    events = []
    bound = [object(), object()]
    sentinel = ValueError("later binding")
    source_error = RuntimeError("later input")
    direct = direct_factory(device="cpu", seed=1)

    class Bind:
        def bind_parameters(self, params: list[int]) -> object:
            events.append(("bind", params[0]))
            if params[0] == 2:
                raise sentinel
            return bound[params[0]]

    def rows(first: int, later: str):
        events.append("first pull")
        yield first, [0]
        events.append("second pull")
        if later == "iteration":
            raise source_error
        if later == "unpack":
            yield object()
        else:
            yield 1, [2 if later == "binding" else 1]
        events.append("exhaustion")

    def inspect_batch(batch):
        events.append("direct")
        assert isinstance(batch, list)
        if not batch:
            return []
        assert len(batch) == 2
        for idx, (item, count) in enumerate(batch):
            assert item is bound[idx]
            assert count == [0, 1][idx]
        return [{}, {1: 1}]

    assert helper(inspect_batch)(Bind(), rows(0, "bound")) == [{}, {1: 1}]
    assert events == ["first pull", ("bind", 0), "second pull", ("bind", 1), "exhaustion", "direct"]
    events.clear()
    assert helper(inspect_batch)(Bind(), []) == []
    assert events == ["direct"]

    def actual_batch(batch):
        events.append("direct")
        return direct(batch)

    for later, error in (("binding", sentinel), ("iteration", source_error), ("unpack", TypeError)):
        events.clear()
        with pytest.raises(type(error) if isinstance(error, Exception) else error) as caught:
            helper(actual_batch)(Bind(), rows(-1, later))
        if isinstance(error, Exception):
            assert caught.value is error
        expected = ["first pull", ("bind", 0), "second pull"]
        assert events == expected + ([("bind", 2)] if later == "binding" else [])

    events.clear()
    with pytest.raises(SamplerInputError):
        helper(actual_batch)(Bind(), rows(-1, "bound"))
    assert events == ["first pull", ("bind", 0), "second pull", ("bind", 1), "exhaustion", "direct"]


def test_concurrent_parametric_sampler_propagates_unsupported_gate() -> None:
    unsupported_gate = type("UnsupportedGate", (), {"name": "UnknownGate"})()
    unsupported_circuit = type(
        "UnsupportedCircuit", (), {"qubit_count": 1, "gates": (unsupported_gate,)}
    )()
    parametric_circuit = type(
        "ParametricCircuit",
        (),
        {"bind_parameters": lambda self, parameters: unsupported_circuit},
    )()
    concurrent_sampler = create_concurrent_vector_sampler(device="cuda", seed=1)
    parametric_sampler = create_concurrent_parametric_sampler_from_concurrent_sampler(
        concurrent_sampler
    )

    with pytest.raises(UnsupportedGateError, match="UnknownGate"):
        list(parametric_sampler(parametric_circuit, [(8, [0.2])]))


def test_concurrent_sampling_estimator_propagates_cuda_execution_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = ExecutionError(
        "CUDA execution failed", error_code="backend_execution_failed", category="runtime"
    )

    def fail_probability_vector(*args: object, **kwargs: object) -> object:
        assert args[0] == "cuda"
        assert kwargs["precision"] == "f32"
        raise error

    monkeypatch.setattr(sampling_backend_module, "probability_vector", fail_probability_vector)
    sampler = create_concurrent_vector_sampler(device="cuda", seed=1, precision="f32")
    estimator = create_general_sampling_estimator(
        8,
        sampler,
        bitwise_commuting_pauli_measurement,
        create_equipartition_shots_allocator(),
    )
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    with pytest.raises(ExecutionError) as raised:
        list(estimator.concurrent_estimator([pauli_label("Z0")], [state]))

    assert raised.value is error


@pytest.mark.parametrize("shots_per_group", [1, 32])
def test_sampling_estimate_uses_joint_complex_scores_and_actual_counts(
    shots_per_group: int,
) -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    state = GeneralCircuitQuantumState(2, circuit)
    z0, z1, x0 = map(pauli_label, ("Z0", "Z1", "X0"))
    identity = 3 - 2j
    operator = Operator({PAULI_IDENTITY: identity, z0: 1, z1: 1 + 1j, x0: 2j})
    base = create_concurrent_vector_sampler(device="cpu", seed=51, precision="f32")
    observed = []

    def sample(requests):
        counts = base(requests)
        observed.extend(counts)
        return counts

    def measure(op):
        # Preserve the real group/circuit/decoder objects; choose Z before X so
        # the independent score oracle never has to infer the order from counts.
        groups = {group.pauli_set: group for group in bitwise_commuting_pauli_measurement(op)}
        return [groups[frozenset(terms)] for terms in ((z0, z1), (x0,))]

    estimator = create_sampling_estimator(
        2 * shots_per_group, sample, measure, create_equipartition_shots_allocator()
    )
    result = estimator(operator, state)
    assert len(observed) == 2
    z_counts, x_counts = observed
    assert set(z_counts) <= {0, 3}
    if shots_per_group > 1:
        assert set(z_counts) == {0, 3}
    z_scores = [
        complex(1 - 2 * (key & 1), 0) + (1 + 1j) * (1 - 2 * ((key >> 1) & 1))
        for key, count in z_counts.items()
        for _ in range(count)
    ]
    x_scores = [2j * (1 - 2 * (key & 1)) for key, count in x_counts.items() for _ in range(count)]
    assert len(z_scores) == len(x_scores) == shots_per_group
    means = [sum(scores) / len(scores) for scores in (z_scores, x_scores)]
    expected_error = (
        sum(
            sum(abs(z - mean) ** 2 for z in scores) / len(scores) ** 2
            for scores, mean in zip((z_scores, x_scores), means, strict=True)
        )
        ** 0.5
    )
    assert result.value == pytest.approx(identity + sum(means), abs=1e-12)
    assert result.error == pytest.approx(expected_error, abs=1e-12)

    observed.clear()
    constant = estimator(Operator({PAULI_IDENTITY: identity}), state)
    assert (constant.value, constant.error, observed) == (identity, 0, [])


@pytest.mark.parametrize(
    ("factory", "circuit_factory", "state_factory", "noisy", "ideal"),
    [
        (
            quri.create_general_vector_sampler,
            create_vector_sampler,
            create_vector_state_sampler,
            False,
            False,
        ),
        (
            quri.create_general_vector_ideal_sampler,
            create_vector_ideal_sampler,
            create_vector_ideal_state_sampler,
            False,
            True,
        ),
        (
            quri.create_general_density_matrix_sampler,
            quri.create_density_matrix_sampler,
            quri.create_density_matrix_state_sampler,
            True,
            False,
        ),
        (
            quri.create_general_density_matrix_ideal_sampler,
            quri.create_density_matrix_ideal_sampler,
            quri.create_density_matrix_ideal_state_sampler,
            True,
            True,
        ),
        (
            quri.create_general_stochastic_vector_sampler,
            quri.create_stochastic_vector_sampler,
            quri.create_stochastic_vector_state_sampler,
            True,
            False,
        ),
    ],
)
def test_general_sampler_matches_quri_composition(
    factory, circuit_factory, state_factory, noisy: bool, ideal: bool
) -> None:
    options = {"device": "cpu", "precision": "f64"}
    if noisy:
        options["noise_model"] = NoiseModel([BitFlipNoise(1.0)])
    if not ideal:
        options["seed"] = 91
    sampler = factory(**options)
    manual = GeneralSampler(circuit_factory(**options), state_factory(**options))

    flip = QuantumCircuit(1)
    flip.add_X_gate(0)
    parametric = LinearMappedParametricQuantumCircuit(1)
    theta = parametric.add_parameter("theta")
    parametric.add_ParametricRY_gate(0, theta)
    state = ParametricQuantumStateVector(1, parametric, vector=np.array([1.0, 0.0]))
    for request in ((flip, 7), (GeneralCircuitQuantumState(1, flip), 7)):
        counts = sampler(*request)
        assert counts == manual(*request) == {0 if noisy else 1: 7}
        assert type(next(iter(counts.values()))) is (float if ideal else int)

    for request in ((parametric, 31, [np.pi / 2]), (state, 31, [np.pi / 2])):
        counts = sampler(*request)
        assert counts == manual(*request)
        assert sum(counts.values()) == pytest.approx(31)
        if ideal:
            assert counts == pytest.approx({0: 15.5, 1: 15.5})


@pytest.mark.parametrize(
    "factory",
    [quri.create_general_density_matrix_sampler, quri.create_general_density_matrix_ideal_sampler],
)
def test_general_density_sampler_preserves_memory_limit(factory) -> None:
    sampler = factory(NoiseModel(), device="cpu", max_memory_bytes=1)
    circuit = QuantumCircuit(1)
    for request in (circuit, GeneralCircuitQuantumState(1, circuit)):
        with pytest.raises(ExecutionError) as exc:
            sampler(request, 1)
        assert exc.value.error_code == "resource_limit_exceeded"
        assert exc.value.limit_bytes == 1
