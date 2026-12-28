"""Prepared result payload, private charge, and physical transfer are separate."""

import gc

import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import CircuitBuilder, ExecutionError, InvalidCircuitError, Simulator
from qulomb._prepared_state import _PreparedState
from qulomb_quri import BackendContractError, create_vector_estimator
from qulomb_quri.estimator import estimate_with_internal_acceleration
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState


@pytest.mark.parametrize(("precision", "scalar_bytes"), [("f32", 4), ("f64", 8)])
def test_prepared_cpu_resource_and_readback_units(precision, scalar_bytes, monkeypatch):
    def forbid_full_readback(*args, **kwargs):
        raise AssertionError("native estimator must not materialize a host statevector")

    monkeypatch.setattr(Simulator, "run", forbid_full_readback)
    monkeypatch.setattr(Simulator, "_probabilities", forbid_full_readback)

    # A 2q empty circuit has no gate snapshot storage. CPU retains one real
    # and one imaginary array, each of four scalars, and needs no readback.
    with Simulator(device="cpu", precision=precision)._prepare_state(
        CircuitBuilder(2).build()
    ) as prepared:
        initial = prepared._accounting()
        assert initial["required_bytes"] == 4 * scalar_bytes
        assert initial["persistent_bytes"] == 8 * scalar_bytes
        # The plan still holds its host allocation descriptors while executing;
        # their native representation is not a portable byte constant.
        assert initial["estimated_peak_bytes"] == 8 * scalar_bytes + initial["temporary_bytes"]
        assert initial["estimated_readback_bytes"] == initial["actual_readback_bytes"] == 0
        assert initial["host_device_transfer_seconds"] == 0.0
        prepared._run_no_readback()
        assert prepared._accounting() == initial

    gates = QuantumCircuit(2)
    gates.add_X_gate(0)
    state = GeneralCircuitQuantumState(2, gates)
    z0, z1, x0 = (pauli_label(term) for term in ("Z0", "Z1", "X0"))
    # For |01>: Z0 = -1, Z1 = +1, <X0> = 0, and <I> = 1.
    cases = (
        (z0, -1, 1, "multi_term_z_only_native_reduction", "scalar"),
        (
            Operator({z0: 2, z1: 3j}),
            -2 + 3j,
            2,
            "multi_term_z_only_native_reduction",
            "small_vector",
        ),
        (
            Operator({x0: 2, PAULI_IDENTITY: 3j}),
            3j,
            2,
            "general_pauli_native_reduction",
            "small_vector",
        ),
    )
    with create_vector_estimator(device="cpu", precision=precision) as estimator:
        total_terms = 0
        for op, expected, count, capability, boundary in cases:
            estimate = estimator(op, state)
            total_terms += count
            assert estimate.value == expected and estimate.error == 0
            assert not hasattr(estimate, "metrics")
            prepared = estimator._cached_prepared
            cumulative = prepared._accounting()
            assert cumulative["actual_readback_bytes"] == scalar_bytes * total_terms
            assert cumulative["estimated_readback_bytes"] == scalar_bytes * total_terms
            assert cumulative["host_device_transfer_seconds"] == 0.0
            with pytest.raises(InvalidCircuitError) as error:
                prepared._multi_term_z_expectations(((2,),))
            assert (error.value.error_code, error.value.category) == ("invalid_input", "invalid")
            assert prepared._accounting() == cumulative

            strict = estimate_with_internal_acceleration(
                op, state, device="cpu", capability=capability, precision=precision
            )
            assert strict.value == expected and strict.error == 0
            assert strict.metrics["readback_boundary"] == boundary
            assert strict.metrics["materialization_boundary"] == boundary
            assert strict.metrics["estimated_readback_bytes"] == count * scalar_bytes
            assert strict.metrics["actual_readback_bytes"] == count * scalar_bytes
            assert strict.metrics["host_device_transfer_seconds"] == 0.0

        result = prepared._single_term_z_expectation((0,))
        value, seconds, transferred, dispatches, temporary = result
        assert (value, seconds, transferred) == (-1, 0.0, 0)
        # A single launch consumes one five-word Pauli descriptor.
        assert (dispatches, temporary) == (1, 5 * 4)


def test_estimator_does_not_close_borrowed_handle_or_replace_primary_error(monkeypatch):
    close = _PreparedState.close
    prepare = Simulator._prepare_state
    owned_handles = []
    closed_handles = []
    failing_handles = []
    unrelated_id = None
    unrelated_closed = []

    def track_prepare(simulator, *args, **kwargs):
        prepared = prepare(simulator, *args, **kwargs)
        owned_handles.append(prepared)
        return prepared

    def evaluate(estimator, operator, state):
        # Register the handles of this call before a reduction can close them.
        with monkeypatch.context() as patch:
            patch.setattr(Simulator, "_prepare_state", track_prepare)
            return estimator(operator, state)

    def track_close(prepared):
        if any(prepared is handle for handle in owned_handles):
            closed_handles.append(prepared)
        close(prepared)
        if id(prepared) == unrelated_id:
            unrelated_closed.append(unrelated_id)
        if any(prepared is handle for handle in failing_handles):
            raise RuntimeError("injected error after native close")

    monkeypatch.setattr(_PreparedState, "close", track_close)

    circuit = QuantumCircuit(1)
    state = GeneralCircuitQuantumState(1, circuit)
    equal_state = GeneralCircuitQuantumState(1, circuit)
    assert equal_state is not state

    estimator = create_vector_estimator(device="cpu")
    z0, x0 = (pauli_label(term) for term in ("Z0", "X0"))
    assert evaluate(estimator, z0, state).value == 1
    first = estimator._cached_prepared
    # The scalar, Z batch and general-Pauli paths must all borrow the same live
    # owner. |0⟩ has Z = 1, I = 1, and X = 0, independently of the code.
    assert evaluate(estimator, Operator({z0: 2, PAULI_IDENTITY: 3j}), state).value == 2 + 3j
    assert evaluate(estimator, x0, state).value == 0
    assert estimator._cached_prepared is first and closed_handles == []
    assert first._accounting()["actual_readback_bytes"] == 16

    # Collection may close an unrelated native handle while the spy is active.
    unrelated = prepare(Simulator(device="cpu"), CircuitBuilder(1).build())
    unrelated_id = id(unrelated)
    cycle = [unrelated]
    cycle.append(cycle)
    del unrelated, cycle
    gc.collect()
    assert unrelated_closed == [unrelated_id] and closed_handles == []

    assert evaluate(estimator, z0, equal_state).value == 1
    new = estimator._cached_prepared
    assert new is not first
    assert closed_handles == [first]
    with pytest.raises(InvalidCircuitError, match="disposed"):
        first._accounting()

    assert evaluate(estimator, Operator(), equal_state).value == 0
    assert estimator._cached_prepared is None and closed_handles == [first, new]

    with estimator:
        assert evaluate(estimator, z0, state).value == 1
        failed = estimator._cached_prepared
        prior = failed._accounting()
        failing_handles.append(failed)
        primary = RuntimeError("injected reduction failure")
        cause = ValueError("original cause")

        def fail_reduction(prepared, terms):
            assert prepared is failed
            assert prepared._accounting() == prior
            raise primary from cause

        monkeypatch.setattr(_PreparedState, "_general_pauli_expectations", fail_reduction)
        with pytest.raises(RuntimeError) as error:
            evaluate(estimator, x0, state)
        assert error.value is primary and error.value.__cause__ is cause
        assert estimator._cached_prepared is None
        with pytest.raises(InvalidCircuitError, match="disposed"):
            failed._run_no_readback()
    assert closed_handles == [first, new, failed]

    body_error = ValueError("injected context body failure")
    another = create_vector_estimator(device="cpu")
    with pytest.raises(ValueError) as error, another:
        assert evaluate(another, z0, state).value == 1
        last = another._cached_prepared
        failing_handles.append(last)
        raise body_error
    assert error.value is body_error
    another.close()
    assert closed_handles == [first, new, failed, last]


@pytest.mark.parametrize(
    ("device", "label", "error_code", "requested", "limit"),
    [
        ("metal", "Z0", "resource_limit_exceeded", 64, 63),
        ("cuda", "Y0", "resource_allocation_failed", 8, None),
    ],
)
def test_prepared_resource_failure_keeps_native_metadata_at_public_estimate(
    monkeypatch, device, label, error_code, requested, limit
):
    # Inject the failure below the real _PreparedState translator, after
    # operator validation. Neither allocation nor a device is being tested.
    class ResourceFailure(RuntimeError):
        pass

    failure = ResourceFailure("untrusted driver allocation detail")
    failure.error_code = error_code
    failure.requested_bytes = requested
    if limit is not None:
        failure.limit_bytes = limit
    calls = []

    class Native:
        def multi_term_z_expectations(self, terms):
            assert (device, terms) == ("metal", [[], [0]])
            calls.append("z")
            raise failure

        def general_pauli_expectations(self, terms):
            assert (device, terms) == ("cuda", [[], [("Y", 0)]])
            calls.append("pauli")
            raise failure

        def close(self):
            calls.append("closed")

    class SelectedSimulator:
        def __init__(self, *, device: str, precision: str):
            assert (device, precision) == (expected_device, "f32")

        def _prepare_state(self, circuit):
            assert circuit.n_qubits == 2
            return _PreparedState(
                Native(), metal_n_qubits=2 if expected_device == "metal" else None
            )

    expected_device = device
    monkeypatch.setattr(estimator_module, "Simulator", SelectedSimulator)
    state = GeneralCircuitQuantumState(2, QuantumCircuit(2))
    operator = Operator({PAULI_IDENTITY: 2 + 3j, pauli_label(label): -1 + 2j})
    with pytest.raises(ExecutionError) as raised:
        create_vector_estimator(device=device)(operator, state)

    error = raised.value
    assert (error.error_code, error.category) == (error_code, "resource")
    assert (error.requested_bytes, error.limit_bytes) == (requested, limit)
    assert error.__cause__ is failure
    assert "untrusted driver allocation detail" not in str(error)
    assert calls == ["z" if device == "metal" else "pauli", "closed"]


@pytest.mark.parametrize("operation", ["close", "normal_exit", "replacement", "zero"])
def test_release_error_detaches_only_the_selected_owner(monkeypatch, operation):
    # Inject below the real Python translator after CPU disposal. No CPU
    # barrier failure or hardware behavior is inferred from this fixture.
    class SyncFailure(RuntimeError):
        error_code = "backend_execution_failed"

    failure = SyncFailure("private detail")
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    other = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    z = pauli_label("Z0")
    owner = create_vector_estimator(device="cpu")
    peer = create_vector_estimator(device="cpu")
    assert owner(z, state).value == peer(z, other).value == 1
    first = owner._cached_prepared
    unrelated = peer._cached_prepared
    native = first._native
    calls = []

    class FailingClose:
        def close(self):
            calls.append((owner._closed, owner._cached_state, owner._cached_prepared))
            native.close()
            raise failure

    first._native = FailingClose()
    prepare = Simulator._prepare_state

    def tracked_prepare(simulator, *args, **kwargs):
        calls.append("prepare")
        return prepare(simulator, *args, **kwargs)

    execution = estimator_module._execution
    evaluate = execution._estimate_native_z_only_terms
    scalar = _PreparedState._single_term_z_expectation

    def tracked_evaluate(**kwargs):
        calls.append(("evaluate", kwargs["prepared_state"]))
        return evaluate(**kwargs)

    def tracked_scalar(prepared, qubits):
        calls.append(("scalar", prepared))
        return scalar(prepared, qubits)

    monkeypatch.setattr(Simulator, "_prepare_state", tracked_prepare)
    monkeypatch.setattr(execution, "_estimate_native_z_only_terms", tracked_evaluate)
    monkeypatch.setattr(_PreparedState, "_single_term_z_expectation", tracked_scalar)
    with pytest.raises(ExecutionError) as caught:
        if operation == "close":
            owner.close()
        elif operation == "normal_exit":
            with owner:
                pass
        elif operation == "replacement":
            owner(z, other)
        else:
            owner(Operator(), state)
    first._native = native
    assert type(caught.value) is ExecutionError
    assert caught.value.__cause__ is failure
    assert (caught.value.error_code, caught.value.category, str(caught.value)) == (
        "backend_execution_failed",
        "runtime",
        "backend execution failed",
    )
    closed = operation in ("close", "normal_exit")
    assert calls == [(closed, None, None)]
    assert owner._cached_state is owner._cached_prepared is None
    if closed:
        owner.close()
        for use in (owner.__enter__, lambda: owner(None, None)):
            with pytest.raises(BackendContractError) as refused:
                use()
            assert (refused.value.error_code, refused.value.category) == (
                "invalid_input",
                "invalid",
            )
        assert calls == [(True, None, None)]
    else:
        assert owner(z, state).value == 1
        fresh = owner._cached_prepared
        assert owner._cached_state is state and fresh is not first
        assert calls == [(False, None, None), "prepare", ("evaluate", fresh), ("scalar", fresh)]
        owner.close()
    assert peer(z, other).value == 1 and peer._cached_prepared is unrelated
    peer.close()
