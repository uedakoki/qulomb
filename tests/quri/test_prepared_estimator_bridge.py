import gc
from dataclasses import dataclass

import numpy as np
import pytest
import qulomb_quri.estimator as estimator_module
import qulomb_quri.state as state_module
from qulomb import InvalidCircuitError, StateVector, UnsupportedCapabilityError
from qulomb._prepared_state import _PreparedState
from qulomb_quri import BackendContractError, OperatorConversionError, create_vector_estimator
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector


def test_quri_native_estimator_uses_one_private_prepared_state(monkeypatch) -> None:
    calls = {"prepare": 0, "reduce": 0, "close": 0}

    @dataclass
    class Prepared:
        def _general_pauli_expectations(self, terms):
            calls["reduce"] += 1
            if calls["reduce"] == 1:
                assert terms == ((("Z", 0),), (("X", 0),))
                return (0.25, -0.5), 0.0, 8, 2, 16
            assert terms == ((("X", 0),),)
            return (-0.5,), 0.0, 4, 1, 8

        def close(self):
            calls["close"] += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cpu", "f32")

        def _prepare_state(self, circuit):
            del circuit
            calls["prepare"] += 1
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    circuit = QuantumCircuit(1)
    state = GeneralCircuitQuantumState(1, circuit)
    operator = Operator()
    operator.add_term(pauli_label("Z0"), 2.0)
    operator.add_term(pauli_label("X0"), 3.0)

    estimator = estimator_module.create_vector_estimator(device="cpu")
    estimate = estimator(operator, state)
    second_operator = Operator()
    second_operator.add_term(pauli_label("X0"), 1.0)
    second_estimate = estimator(second_operator, state)

    assert estimate.value == -1.0 + 0.0j
    assert second_estimate.value == -0.5 + 0.0j
    del estimator
    gc.collect()
    assert calls == {"prepare": 1, "reduce": 2, "close": 1}


def test_quri_qsv_estimator_owns_initial_copy_and_caches_by_state_identity(monkeypatch) -> None:
    calls = {"prepare": [], "close": 0}
    converted_circuits = []

    @dataclass
    class Prepared:
        def _single_term_z_expectation(self, z_qubits):
            assert z_qubits == (0,)
            return 1.0, 0.0, 4, 1, 0

        def close(self):
            calls["close"] += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cpu", "f64")

        def _prepare_state(self, circuit, initial_state=None):
            del circuit
            assert initial_state is not None
            calls["prepare"].append(initial_state)
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    convert = estimator_module.convert_circuit

    def record_conversion(circuit):
        converted_circuits.append(circuit)
        return convert(circuit)

    monkeypatch.setattr(estimator_module, "convert_circuit", record_conversion)
    monkeypatch.setattr(state_module, "convert_circuit", record_conversion)
    circuit = QuantumCircuit(1)
    first = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128), circuit=circuit)
    replacement = QuantumStateVector(
        1,
        vector=np.array([0, 1], dtype=np.complex128),
        circuit=circuit,
    )
    estimator = estimator_module._VectorEstimator(device="cpu", precision="f64")

    estimator(pauli_label("Z0"), first)
    estimator(pauli_label("Z0"), first)
    estimator(pauli_label("Z0"), replacement)
    estimator.close()

    assert len(calls["prepare"]) == 2
    assert calls["prepare"][0] is not first.vector
    assert calls["prepare"][1] is not replacement.vector
    assert calls["prepare"][0].dtype == np.complex128
    assert calls["prepare"][1].dtype == np.complex128
    np.testing.assert_array_equal(calls["prepare"][0], np.array([1, 0], dtype=np.complex128))
    np.testing.assert_array_equal(calls["prepare"][1], np.array([0, 1], dtype=np.complex128))
    assert converted_circuits == [circuit, circuit]
    assert calls["close"] == 2


def test_cuda_qsv_estimator_copies_reuses_and_releases_by_state_identity(monkeypatch) -> None:
    events = []
    converted_circuits = []

    @dataclass
    class Prepared:
        initial_state: np.ndarray

        def _single_term_z_expectation(self, z_qubits):
            assert z_qubits == (0,)
            events.append(("reduce", self.initial_state.copy()))
            value = abs(self.initial_state[0]) ** 2 - abs(self.initial_state[1]) ** 2
            return value, 0.0, 4, 1, 0

        def close(self):
            events.append(("close", None))

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cuda", "f32")
            events.append(("construct", (device, precision)))

        def _prepare_state(self, circuit, initial_state=None):
            assert initial_state is not None
            events.append(("prepare", circuit, initial_state))
            return Prepared(initial_state.copy())

        def run(self, circuit, initial_state=None):
            del circuit, initial_state
            raise AssertionError("CUDA estimator must not materialize a host statevector")

        def _probabilities(self, circuit):
            del circuit
            raise AssertionError("CUDA estimator must not read back a probability vector")

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError("CUDA estimator must not materialize a host statevector")
        ),
    )
    convert = estimator_module.convert_circuit

    def record_conversion(circuit):
        converted_circuits.append(circuit)
        converted = convert(circuit)
        events.append(("convert", converted))
        return converted

    monkeypatch.setattr(estimator_module, "convert_circuit", record_conversion)
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    first_vector = np.array([0.8, 0.6], dtype=np.complex128)
    second_vector = np.array([0.6, 0.8], dtype=np.complex128)
    first = QuantumStateVector(1, vector=first_vector.copy(), circuit=circuit)
    second = QuantumStateVector(1, vector=second_vector.copy(), circuit=circuit)
    estimator = estimator_module.create_vector_estimator(device="cuda", precision="f32")

    with estimator:
        assert estimator(pauli_label("Z0"), first).value == pytest.approx(0.28)
        assert estimator(pauli_label("Z0"), first).value == pytest.approx(0.28)
        assert estimator(pauli_label("Z0"), second).value == pytest.approx(-0.28)
    estimator.close()
    estimator.close()

    prepare_events = [event for event in events if event[0] == "prepare"]
    assert len(prepare_events) == 2
    assert prepare_events[0][1] is next(event[1] for event in events if event[0] == "convert")
    assert prepare_events[1][1] is next(
        event[1]
        for event in events
        if event[0] == "convert" and event[1] is not prepare_events[0][1]
    )
    assert all(
        event[2] is not first.vector and event[2] is not second.vector for event in prepare_events
    )
    assert all(event[2].dtype == np.complex64 for event in prepare_events)
    np.testing.assert_array_equal(prepare_events[0][2], first_vector.astype(np.complex64))
    np.testing.assert_array_equal(prepare_events[1][2], second_vector.astype(np.complex64))
    assert converted_circuits == [circuit, circuit]
    assert len(circuit.gates) == 1
    close_index = next(index for index, event in enumerate(events) if event[0] == "close")
    second_prepare_index = next(
        index for index, event in enumerate(events) if event is prepare_events[1]
    )
    assert close_index < second_prepare_index
    assert events[-1][0] == "close"
    np.testing.assert_array_equal(first.vector, first_vector)
    np.testing.assert_array_equal(second.vector, second_vector)


@pytest.mark.parametrize(
    ("device", "precision"),
    [("metal", "f64"), ("cuda", "f64"), ("not-a-device", "f32")],
)
def test_quri_qsv_estimator_rejects_unsupported_backend_before_owned_copy(
    monkeypatch,
    device,
    precision,
) -> None:
    state = QuantumStateVector(1, vector=np.array([1, 0], dtype=np.complex128))
    array = state_module.np.array
    copy_calls = 0

    def record_copy(*args, **kwargs):
        nonlocal copy_calls
        copy_calls += 1
        return array(*args, **kwargs)

    monkeypatch.setattr(state_module.np, "array", record_copy)

    with pytest.raises(UnsupportedCapabilityError) as raised:
        estimator_module.create_vector_estimator(device=device, precision=precision)(
            pauli_label("Z0"), state
        )

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"
    assert copy_calls == 0


def test_quri_all_z_estimator_uses_prepared_scalar_and_batch_reductions(monkeypatch) -> None:
    calls = {"prepare": 0, "single": 0, "multi": 0, "general": 0, "close": 0}

    @dataclass
    class Prepared:
        def _single_term_z_expectation(self, z_qubits):
            calls["single"] += 1
            assert z_qubits == (0,)
            return 0.25, 0.0, 4, 1, 8

        def _multi_term_z_expectations(self, z_qubit_terms):
            calls["multi"] += 1
            assert z_qubit_terms == ((0,), (), (1,))
            return (0.5, 1.0, -0.75), 0.0, 12, 1, 16

        def _general_pauli_expectations(self, terms):
            calls["general"] += 1
            raise AssertionError(f"all-Z estimator used general reduction: {terms!r}")

        def close(self):
            calls["close"] += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cpu", "f32")

        def _prepare_state(self, circuit):
            del circuit
            calls["prepare"] += 1
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(2, QuantumCircuit(2))
    estimator = estimator_module.create_vector_estimator(device="cpu")

    single = estimator(pauli_label("Z0"), state)
    operator = Operator()
    operator.add_term(pauli_label("Z0"), 1.0)
    operator.add_term(PAULI_IDENTITY, 0.25)
    operator.add_term(pauli_label("Z1"), -2.0)
    multi = estimator(operator, state)

    assert single.value == 0.25 + 0.0j
    assert multi.value == 2.25 + 0.0j
    assert calls == {"prepare": 1, "single": 1, "multi": 1, "general": 0, "close": 0}

    del estimator
    gc.collect()
    assert calls["close"] == 1


def test_quri_estimator_owner_close_is_idempotent_and_rejects_later_calls(monkeypatch) -> None:
    close_calls = 0

    class Prepared:
        def _single_term_z_expectation(self, z_qubits):
            assert z_qubits == (0,)
            return 1.0, 0.0, 4, 1, 0

        def close(self):
            nonlocal close_calls
            close_calls += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cpu", "f32")

        def _prepare_state(self, circuit):
            del circuit
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    estimator = estimator_module._VectorEstimator(device="cpu")
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    assert estimator(pauli_label("Z0"), state).value == 1.0 + 0.0j
    estimator.close()
    estimator.close()

    assert close_calls == 1
    with pytest.raises(BackendContractError, match="closed") as raised:
        estimator(pauli_label("Z0"), state)
    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"


def test_quri_estimator_context_manager_closes_retained_state(monkeypatch) -> None:
    close_calls = 0

    class Prepared:
        def _single_term_z_expectation(self, z_qubits):
            del z_qubits
            return 1.0, 0.0, 4, 1, 0

        def close(self):
            nonlocal close_calls
            close_calls += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            del device, precision

        def _prepare_state(self, circuit):
            del circuit
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    owner = estimator_module._VectorEstimator(device="cpu")

    with owner as estimator:
        estimator(pauli_label("Z0"), GeneralCircuitQuantumState(1, QuantumCircuit(1)))

    assert close_calls == 1


def test_quri_estimator_cleanup_does_not_mask_reduction_failure(monkeypatch) -> None:
    close_calls = 0

    class Prepared:
        def _general_pauli_expectations(self, terms):
            del terms
            raise LookupError("primary reduction failure")

        def close(self):
            nonlocal close_calls
            close_calls += 1
            raise RuntimeError("cleanup failure")

    class FakeSimulator:
        def __init__(self, *, device, precision):
            del device, precision

        def _prepare_state(self, circuit):
            del circuit
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    estimator = estimator_module._VectorEstimator(device="cpu")

    with pytest.raises(LookupError, match="primary reduction failure"):
        estimator(
            pauli_label("X0"),
            GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        )

    assert close_calls == 1
    estimator.close()


def test_public_estimator_reprepares_after_bad_native_payload(monkeypatch) -> None:
    events: list[tuple[str, int]] = []
    owners: list[_PreparedState] = []

    class Native:
        def __init__(self, handle: int) -> None:
            self.handle = handle
            self.calls = 0
            self.closed = False

        def general_pauli_expectations(self, terms):
            assert not self.closed
            assert terms == [[("Z", 0)], [("Y", 0)]]
            self.calls += 1
            events.append(("reduce", self.handle))
            if self.handle == 2:
                scores = [0.125, 0.5]
            else:
                scores = [0.5, -0.25] if self.calls == 1 else [0.5]
            return scores, 0.0, 8, 1, 0

        def close(self):
            if self.closed:
                return
            self.closed = True
            events.append(("close", self.handle))
            if self.handle == 1:
                raise RuntimeError("cleanup should not replace the invalid payload error")

    class FakeSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cpu", "f64")

        def _prepare_state(self, circuit):
            del circuit
            handle = len(owners) + 1
            events.append(("prepare", handle))
            prepared = _PreparedState(Native(handle))
            owners.append(prepared)
            return prepared

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = Operator({pauli_label("Z0"): 2 + 3j, pauli_label("Y0"): -1 + 2j})

    with create_vector_estimator(device="cpu", precision="f64") as estimator:
        first = estimator(operator, state)
        assert first.value == 1.25 + 1j and first.error == 0
        with pytest.raises(OperatorConversionError, match="outside the valid range"):
            estimator(pauli_label("X1"), state)
        with pytest.raises(InvalidCircuitError, match="invalid payload") as raised:
            estimator(operator, state)
        assert raised.value.error_code == "invalid_input"
        next_estimate = estimator(operator, state)
        assert next_estimate.value == -0.25 + 1.375j and next_estimate.error == 0

    assert events == [
        ("prepare", 1),
        ("reduce", 1),
        ("reduce", 1),
        ("close", 1),
        ("prepare", 2),
        ("reduce", 2),
        ("close", 2),
    ]


def test_quri_estimator_state_replacement_releases_previous_owner_before_prepare_failure(
    monkeypatch,
) -> None:
    close_calls = 0
    prepare_calls = 0

    class Prepared:
        def _single_term_z_expectation(self, z_qubits):
            del z_qubits
            return 1.0, 0.0, 4, 1, 0

        def close(self):
            nonlocal close_calls
            close_calls += 1

    class FakeSimulator:
        def __init__(self, *, device, precision):
            del device, precision

        def _prepare_state(self, circuit):
            nonlocal prepare_calls
            del circuit
            prepare_calls += 1
            if prepare_calls == 2:
                raise RuntimeError("prepare failure")
            return Prepared()

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    estimator = estimator_module._VectorEstimator(device="cpu")
    first = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    second = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    estimator(pauli_label("Z0"), first)
    with pytest.raises(RuntimeError, match="prepare failure"):
        estimator(pauli_label("Z0"), second)

    assert prepare_calls == 2
    assert close_calls == 1
    estimator.close()
    assert close_calls == 1


@pytest.mark.parametrize(
    ("labels", "expected", "changed_expected"),
    [(("Z0",), 1.0, -1.0), (("Z0", "Z1"), 2.0, 0.0), (("Z0", "X1"), 1.0, -1.0)],
)
def test_prepared_estimator_converts_once_per_state(
    monkeypatch, labels, expected, changed_expected
):
    converted_circuits = []
    convert = estimator_module.convert_circuit

    def record_conversion(circuit):
        converted_circuits.append(circuit)
        return convert(circuit)

    monkeypatch.setattr(estimator_module, "convert_circuit", record_conversion)
    circuit = QuantumCircuit(2)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator({pauli_label(label): 1.0 for label in labels})
    estimator = estimator_module._VectorEstimator(device="cpu")

    with estimator:
        assert estimator(operator, state).value == pytest.approx(expected)
        assert len(converted_circuits) == 1
        assert estimator(operator, state).value == pytest.approx(expected)
        assert len(converted_circuits) == 1

        # Equal circuits on different state objects must not share retained state.
        replacement = GeneralCircuitQuantumState(2, circuit)
        assert estimator(operator, replacement).value == pytest.approx(expected)
        assert len(converted_circuits) == 2

        circuit.add_X_gate(0)
        changed = GeneralCircuitQuantumState(2, circuit)
        assert estimator(operator, changed).value == pytest.approx(changed_expected)
        assert len(converted_circuits) == 3
        assert estimator(operator, changed).value == pytest.approx(changed_expected)
        assert len(converted_circuits) == 3
