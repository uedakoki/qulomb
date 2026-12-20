"""Public QURI density budgets and internal CPU bridge diagnostics."""

import sys

import numpy as np
import pytest
import qulomb_quri._density_noise as noise_module
import qulomb_quri.density as density_module
import qulomb_quri.sampler as sampler_module
from qulomb import (
    CircuitBuilder,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)
from qulomb_quri import (
    create_density_matrix_estimator,
    create_density_matrix_ideal_sampler,
    create_density_matrix_ideal_state_sampler,
    create_density_matrix_sampler,
    create_density_matrix_state_sampler,
    create_stochastic_vector_sampler,
    create_stochastic_vector_state_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise, GateIntervalNoise, KrausNoise, NoiseModel
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import QuantumStateVector


@pytest.mark.parametrize(("precision", "complex_bytes"), [("f32", 8), ("f64", 16)])
@pytest.mark.parametrize("with_state", [False, True], ids=["zero", "basis-2"])
def test_cpu_density_budget_rejects_then_retries_at_exact_total(
    monkeypatch: pytest.MonkeyPatch, precision: str, complex_bytes: int, with_state: bool
) -> None:
    circuit = QuantumCircuit(2)
    noise = NoiseModel()
    vector = np.array([0, 0, 1, 0], dtype=np.complex128)
    state = QuantumStateVector(2, vector=vector, circuit=circuit) if with_state else None
    source = state.vector if state is not None else None
    writeable = source.flags.writeable if source is not None else None

    # Matrix storage + four f64 probabilities, plus the bridge's
    # split-complex copy and (only in f32) the QURI adapter's cast.
    required = 16 * complex_bytes + 4 * 8
    if with_state:
        required += 4 * complex_bytes
        if precision == "f32":
            required += 4 * complex_bytes

    materializations = 0
    original = density_module._materialize_initial_state

    def record_materialization(*args):
        nonlocal materializations
        materializations += 1
        return original(*args)

    monkeypatch.setattr(density_module, "_materialize_initial_state", record_materialization)

    def execute(limit: int):
        if state is None:
            sample_circuit = create_density_matrix_ideal_sampler(
                noise, device="cpu", precision=precision, max_memory_bytes=limit
            )
            return sample_circuit(circuit, shots=1)
        sample_state = create_density_matrix_ideal_state_sampler(
            noise, device="cpu", precision=precision, max_memory_bytes=limit
        )
        return sample_state(state, shots=1)

    with pytest.raises(ExecutionError) as rejected:
        execute(required - 1)
    assert rejected.value.error_code == "resource_limit_exceeded"
    assert rejected.value.category == "resource"
    assert rejected.value.requested_bytes == required
    assert rejected.value.limit_bytes == required - 1
    assert materializations == 0
    if source is not None:
        np.testing.assert_array_equal(source, [0, 0, 1, 0])
        assert source.flags.writeable == writeable

    assert execute(required) == {2 if with_state else 0: 1.0}
    assert materializations == 1
    if source is not None:
        np.testing.assert_array_equal(state.vector, [0, 0, 1, 0])
        np.testing.assert_array_equal(source, [0, 0, 1, 0])
        assert source.flags.writeable == writeable
        assert state.vector.flags.writeable == writeable


@pytest.mark.parametrize(
    "execute",
    [Simulator._preflight_density_matrix, Simulator._run_density_matrix],
    ids=["preflight", "run"],
)
def test_internal_cpu_density_input_then_capability_precede_budget(execute) -> None:
    circuit = CircuitBuilder(2, 1).measure(0, 0).x(1).build()
    initial_state = np.zeros(4, dtype=np.complex128)

    with pytest.raises(InvalidCircuitError) as invalid:
        execute(
            circuit, device="cpu", precision="f64", initial_state=initial_state, max_memory_bytes=1
        )
    assert invalid.value.error_code == "invalid_input"
    assert invalid.value.category == "invalid"

    initial_state[2] = 1
    with pytest.raises(UnsupportedCapabilityError) as unsupported:
        execute(
            circuit, device="cpu", precision="f64", initial_state=initial_state, max_memory_bytes=1
        )
    assert unsupported.value.error_code == "unsupported_capability"
    assert unsupported.value.category == "unsupported"


@pytest.mark.parametrize(("precision", "item_bytes"), [("f32", 8), ("f64", 16)])
def test_noisy_density_public_factories_share_exact_budget_handoff(
    monkeypatch: pytest.MonkeyPatch, precision: str, item_bytes: int
) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    circuit.add_X_gate(0)
    state = QuantumStateVector(1, vector=[0.5 + 0.5j, 0.5 - 0.5j], circuit=circuit)
    noise = NoiseModel([GateIntervalNoise([BitFlipNoise(0.25)], 1)])
    # Same registration, but the installed resolver returns two simultaneous
    # Python owners. Adapter matrices: 2 owners x 2 Kraus x 4 complex128.
    # Bridge matrices: 2 applications x 2 Kraus x 4 complex128.
    # Native: 4 density + 2 gate-vector + 4 destination + 4 local items.
    native = (4 + 2 + 4 + 4) * item_bytes
    kraus = 2 * 2 * 4 * 16
    state_copies = 2 * item_bytes + (2 * 8 if precision == "f32" else 0)
    phases = []
    real_materialize = density_module._materialize_noise_plan
    real_draw = density_module._sampling_backend.host_sample_counts

    def materialize(plan):
        phases.append("materialize")
        assert [(boundary, targets) for boundary, targets, _ in plan.scheduled] == [
            (1, (0,)),
            (2, (0,)),
        ]
        assert plan.scheduled[0][2] is not plan.scheduled[1][2]
        assert plan.adapter_owned_bytes == kraus
        return real_materialize(plan)

    def draw(*args):
        phases.append("draw")
        return real_draw(*args)

    real_run = Simulator._run_density_matrix

    def run(*args, **kwargs):
        phases.append("run")
        assert kwargs["device"] == "cpu" and kwargs["precision"] == precision
        return real_run(*args, **kwargs)

    monkeypatch.setattr(density_module, "_materialize_noise_plan", materialize)
    monkeypatch.setattr(density_module._sampling_backend, "host_sample_counts", draw)
    monkeypatch.setattr(Simulator, "_run_density_matrix", staticmethod(run))
    operator = Operator({PAULI_IDENTITY: 1, pauli_label("Y0"): 2 + 3j})
    rows = (
        (create_density_matrix_sampler, circuit, "standard"),
        (create_density_matrix_ideal_sampler, circuit, "ideal"),
        (create_density_matrix_state_sampler, state, "standard"),
        (create_density_matrix_ideal_state_sampler, state, "ideal"),
        (create_density_matrix_estimator, state, "estimate"),
    )
    for factory, source, mode in rows:
        required = native + 2 * kraus + (state_copies if source is state else 0)
        argument = (operator, state) if mode == "estimate" else (source, 4)
        extra = {"seed": 5} if mode == "standard" else {}

        def invoke(limit, factory=factory, extra=extra, argument=argument):
            return factory(
                noise, device="cpu", precision=precision, max_memory_bytes=limit, **extra
            )(*argument)

        phases.clear()
        with pytest.raises(ExecutionError) as caught:
            invoke(required - 1)
        error = caught.value
        assert (error.error_code, error.category) == ("resource_limit_exceeded", "resource")
        assert (error.requested_bytes, error.limit_bytes) == (required, required - 1)
        assert phases == []  # No materialization, native execution, host draw or partial output.

        result = invoke(required)
        assert phases == ["materialize", "run", *(["draw"] if mode == "standard" else [])]
        if mode == "estimate":
            # Y starts at -1, two X signs cancel, and the two channels attenuate by 1/2 each.
            assert result.value == pytest.approx(0.5 - 0.75j)
            assert result.error == 0.0
        elif mode == "ideal":
            expected = {0: 2.0, 1: 2.0} if source is state else {0: 2.5, 1: 1.5}
            assert result == pytest.approx(expected)
            if source is circuit and sys.maxsize > 2**32:
                # Large caller limit, not a large request: the same 1q plan.
                phases.clear()
                assert invoke(2**32) == pytest.approx(expected)
                assert phases == ["materialize", "run"]
        else:
            assert set(result) <= {0, 1} and sum(result.values()) == 4
            assert all(type(count) is int for count in result.values())
    np.testing.assert_array_equal(state.vector, [0.5 + 0.5j, 0.5 - 0.5j])
    assert not state.vector.flags.writeable


def test_density_explicit_kraus_payload_counts_each_matrix_before_execution() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    # A list-backed payload with two distinct Kraus operators, sqrt(3) I/2 and X/2.
    k = np.sqrt(3.0) / 2.0
    channel = KrausNoise([[[k, 0], [0, k]], [[0, 0.5], [0.5, 0]]], target_gates=["X"])
    noise = NoiseModel([channel])
    # f32 native peak: 14 x 8 B. Both adapter and bridge need 2 x 4 x 16 B.
    required = 14 * 8 + 2 * 2 * 4 * 16
    reject = create_density_matrix_ideal_sampler(noise, device="cpu", max_memory_bytes=required - 1)
    with pytest.raises(ExecutionError) as caught:
        reject(circuit, 4)
    error = caught.value
    assert (error.error_code, error.category) == ("resource_limit_exceeded", "resource")
    assert (error.requested_bytes, error.limit_bytes) == (required, required - 1)
    admit = create_density_matrix_ideal_sampler(noise, device="cpu", max_memory_bytes=required)
    assert admit(circuit, 4) == pytest.approx({0: 1.0, 1: 3.0})


def test_density_one_resolver_owner_is_materialized_once_but_used_twice(monkeypatch) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    circuit.add_X_gate(0)
    channel = BitFlipNoise(0.25)
    monkeypatch.setattr(
        noise_module,
        "_scheduled_noise",
        lambda *_args, **_kwargs: [(1, (0,), channel), (2, (0,), channel)],
    )
    # This isolates the supported alias case after the resolver, not a claim
    # that QURI preserves the user's registration object's identity.
    adapter = 2 * 4 * 16
    bridge = 2 * adapter
    required = 14 * 8 + adapter + bridge
    for limit in (required - 1, required):
        run = create_density_matrix_ideal_sampler(
            NoiseModel(), device="cpu", max_memory_bytes=limit
        )
        if limit == required:
            assert run(circuit, 4) == pytest.approx({0: 2.5, 1: 1.5})
        else:
            with pytest.raises(ExecutionError) as caught:
                run(circuit, 4)
            assert (caught.value.requested_bytes, caught.value.limit_bytes) == (required, limit)
            assert caught.value.error_code == "resource_limit_exceeded"


@pytest.mark.parametrize("state_sampler", [False, True])
def test_trajectory_common_admission_refuses_before_rng_and_native_run(
    monkeypatch: pytest.MonkeyPatch, state_sampler: bool
) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    source = QuantumStateVector(1, vector=[1, 0], circuit=circuit) if state_sampler else circuit
    factory = (
        create_stochastic_vector_state_sampler
        if state_sampler
        else create_stochastic_vector_sampler
    )
    # Stable tiny invalid channel; it is not the separate upstream interval panic.
    bad = NoiseModel([KrausNoise([np.eye(2).tolist(), np.eye(2).tolist()])])
    rng = np.random.default_rng(23)
    before = rng.bit_generator.state
    monkeypatch.setattr(sampler_module.np.random, "default_rng", lambda _seed: rng)

    def forbid_backend(*args, **kwargs):
        raise AssertionError("common input refusal must not construct a backend")

    monkeypatch.setattr(sampler_module, "Simulator", forbid_backend)
    run = factory(bad, device="cpu", precision="f64", seed=23)
    assert run(source, 0) == {}
    with pytest.raises(InvalidCircuitError) as caught:
        run(source, 4)
    assert (caught.value.error_code, caught.value.category) == ("invalid_input", "invalid")
    assert rng.bit_generator.state == before
