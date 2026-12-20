from dataclasses import dataclass

import numpy as np
import pytest
import qulomb_quri.estimator as estimator_module
from qulomb import (
    DeviceUnavailableError,
    ExecutionError,
    Precision,
    Simulator,
    StateVector,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb_quri import (
    BackendContractError,
    CircuitConversionError,
    OperatorConversionError,
    UnsupportedStateError,
    create_vector_estimator,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.estimator import create_parametric_estimator
from quri_parts.core.operator import PAULI_IDENTITY, Operator, pauli_label
from quri_parts.core.state import (
    GeneralCircuitQuantumState,
    ParametricQuantumStateVector,
    QuantumStateVector,
)


def _require_cuda_runtime() -> None:
    """Skip CUDA integration checks unless a real feature-enabled device is usable."""
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        pytest.skip("requires the feature-enabled CUDA extension")
    try:
        Simulator(device="cuda", precision="f32")
    except (DeviceUnavailableError, UnsupportedDeviceError) as exc:
        pytest.skip(f"requires an available CUDA device: {exc}")


def test_estimator_single_pauli_label() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    estimate = create_vector_estimator(device="cpu")(pauli_label("Z0"), state)

    assert abs(estimate.value + 1.0) <= 1e-5
    assert estimate.error == 0.0


def test_estimator_operator_sum() -> None:
    circuit = QuantumCircuit(1)
    state = GeneralCircuitQuantumState(1, circuit)
    operator = Operator()
    operator.add_term(pauli_label("Z0"), 0.5)
    operator.add_term(PAULI_IDENTITY, 0.25)

    estimate = create_vector_estimator(device="cpu")(operator, state)

    assert np.isclose(estimate.value, 0.75 + 0.0j)


def test_public_estimator_uses_one_native_general_pauli_batch_without_state_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, tuple[tuple[tuple[str, int], ...], ...]]] = []

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            self.device = device
            self.precision = precision

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            calls.append((self.device, self.precision, terms))
            return (0.25, 1.0), 0.001, 8, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError("public estimator must not materialize a statevector")
        ),
    )
    operator = Operator()
    operator.add_term(pauli_label("X0"), 2.0)
    operator.add_term(PAULI_IDENTITY, -0.5)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    estimate = create_vector_estimator(device="cpu")(operator, state)

    assert estimate.value == 0.0 + 0.0j
    assert calls == [("cpu", "f32", ((("X", 0),), ()))]


@pytest.mark.parametrize("precision", [Precision.F32, "f32", Precision.F64, "f64"])
def test_public_estimator_forwards_selected_precision_to_prepared_reduction(
    monkeypatch: pytest.MonkeyPatch,
    precision: Precision | str,
) -> None:
    calls: list[tuple[str, Precision | str]] = []

    class FakeSimulator:
        def __init__(self, *, device: str, precision: Precision | str) -> None:
            calls.append((device, precision))

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            assert terms == ((("X", 0),),)
            return (0.25,), 0.0, 4, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    estimate = create_vector_estimator(device="cpu", precision=precision)(pauli_label("X0"), state)

    assert estimate.value == 0.25 + 0.0j
    assert calls == [("cpu", precision)]


def test_public_estimator_factory_keeps_precision_validation_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor_calls = 0

    class FailSimulator:
        def __init__(self, **kwargs: object) -> None:
            nonlocal constructor_calls
            del kwargs
            constructor_calls += 1
            raise AssertionError("factory creation must not construct a Simulator")

    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)

    create_vector_estimator(device="cpu", precision="not-a-precision")

    assert constructor_calls == 0


@pytest.mark.parametrize(
    ("device", "precision"),
    [("cpu", "not-a-precision"), ("metal", "f64"), ("cuda", "f64")],
)
def test_public_estimator_rejects_unsupported_precision_without_fallback(
    device: str,
    precision: str,
) -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    with pytest.raises(UnsupportedCapabilityError) as raised:
        create_vector_estimator(device=device, precision=precision)(pauli_label("X0"), state)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


@pytest.mark.parametrize("device", ["metal", "cuda"])
def test_public_estimator_preserves_malformed_circuit_precedence_over_precision(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    def reject_source_circuit(circuit: object) -> object:
        del circuit
        raise CircuitConversionError("invalid QURI circuit payload")

    monkeypatch.setattr(estimator_module, "convert_circuit", reject_source_circuit)
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        create_vector_estimator(device=device, precision="f64")(pauli_label("X0"), state)


@pytest.mark.parametrize("device", ["metal", "cuda"])
def test_public_qsv_estimator_preserves_malformed_circuit_precedence_over_precision(
    monkeypatch: pytest.MonkeyPatch,
    device: str,
) -> None:
    def reject_source_circuit(circuit: object) -> object:
        del circuit
        raise CircuitConversionError("invalid QURI circuit payload")

    monkeypatch.setattr(estimator_module, "convert_circuit", reject_source_circuit)
    state = QuantumStateVector(
        1,
        vector=np.array([1, 0], dtype=np.complex128),
        circuit=QuantumCircuit(1),
    )

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        create_vector_estimator(device=device, precision="f64")(pauli_label("X0"), state)


def test_public_estimator_strips_explicit_identity_factors_before_native_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[tuple[tuple[str, int], ...], ...]] = []

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            del device, precision

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            calls.append(terms)
            return (0.25, -0.5), 0.001, 8, 1, 0

        def close(self) -> None:
            pass

    @dataclass(frozen=True)
    class FakePauli:
        name: str

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    operator = {
        ((0, FakePauli("I")), (1, FakePauli("Z"))): 2.0,
        ((0, FakePauli("I")), (1, FakePauli("X"))): 3.0,
    }
    state = GeneralCircuitQuantumState(2, QuantumCircuit(2))

    estimate = create_vector_estimator(device="cpu")(operator, state)

    assert estimate.value == -1.0 + 0.0j
    assert calls == [((("Z", 1),), (("X", 1),))]


def test_estimator_supports_explicit_identity_factors_for_cpu() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    circuit = QuantumCircuit(2)
    circuit.add_H_gate(1)
    circuit.add_S_gate(1)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = {
        ((0, FakePauli("I")), (1, FakePauli("X"))): 0.25,
        ((0, FakePauli("I")), (1, FakePauli("Y"))): 0.5,
        ((0, FakePauli("I")), (1, FakePauli("Z"))): -0.75,
        ((0, FakePauli("I")), (1, FakePauli("I"))): 0.125,
    }

    estimate = create_vector_estimator(device="cpu")(operator, state)

    assert np.isclose(estimate.value, 0.625 + 0.0j)


@pytest.mark.requires_metal
def test_estimator_supports_explicit_identity_factors_for_metal() -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    circuit = QuantumCircuit(2)
    circuit.add_H_gate(1)
    circuit.add_S_gate(1)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = {
        ((0, FakePauli("I")), (1, FakePauli("X"))): 0.25,
        ((0, FakePauli("I")), (1, FakePauli("Y"))): 0.5,
        ((0, FakePauli("I")), (1, FakePauli("Z"))): -0.75,
        ((0, FakePauli("I")), (1, FakePauli("I"))): 0.125,
    }

    cpu = create_vector_estimator(device="cpu")(operator, state)
    metal = create_vector_estimator(device="metal")(operator, state)

    assert np.isclose(cpu.value, 0.625 + 0.0j)
    assert abs(metal.value - cpu.value) <= 1e-5


def test_public_estimator_identity_only_evaluates_native_norm() -> None:
    operator = Operator({PAULI_IDENTITY: 1.25})
    with create_vector_estimator(device="cpu") as estimator:
        estimate = estimator(operator, GeneralCircuitQuantumState(1, QuantumCircuit(1)))
    assert estimate.value == 1.25 + 0.0j


def test_public_estimator_identity_only_validates_source_circuit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reject_source_circuit(circuit: object) -> object:
        del circuit
        raise CircuitConversionError("invalid QURI circuit payload")

    monkeypatch.setattr(estimator_module, "convert_circuit", reject_source_circuit)
    operator = Operator()
    operator.add_term(PAULI_IDENTITY, 1.25)

    with pytest.raises(CircuitConversionError, match="invalid QURI circuit payload"):
        create_vector_estimator(device="cpu")(
            operator,
            GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        )


def test_public_estimator_rejects_non_finite_backend_expectation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            del device, precision

        def _prepare_state(self, circuit: object) -> object:
            del circuit
            return self

        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            del terms
            return (float("nan"),), 0.0, 4, 1, 0

        def close(self) -> None:
            pass

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)

    with pytest.raises(BackendContractError, match="non-finite"):
        create_vector_estimator(device="cpu")(
            pauli_label("X0"),
            GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        )


def test_estimator_h2_like_operator() -> None:
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)
    state = GeneralCircuitQuantumState(2, circuit)
    operator = Operator()
    operator.add_term(PAULI_IDENTITY, -1.052373245772859)
    operator.add_term(pauli_label("Z0"), 0.39793742484318045)
    operator.add_term(pauli_label("Z1"), -0.39793742484318045)
    operator.add_term(pauli_label("Z0 Z1"), -0.01128010425623538)

    estimate = create_vector_estimator(device="cpu")(operator, state)

    assert abs(estimate.value - (-1.0636533500290943 + 0.0j)) <= 1e-5
    assert estimate.error == 0.0


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("X0", 1.0 + 0.0j),
        ("Y0", 1.0 + 0.0j),
    ],
)
def test_estimator_supports_x_and_y_pauli_terms(label: str, expected: complex) -> None:
    circuit = QuantumCircuit(1)
    if label == "X0":
        circuit.add_H_gate(0)
    else:
        circuit.add_H_gate(0)
        circuit.add_RZ_gate(0, np.pi / 2)
    state = GeneralCircuitQuantumState(1, circuit)

    estimate = create_vector_estimator(device="cpu")(pauli_label(label), state)

    assert abs(estimate.value - expected) <= 1e-5


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_estimator_accepts_quantum_state_vector_with_attached_circuit(precision: str) -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1,
        vector=np.array([1, 0], dtype=np.complex128),
        circuit=circuit,
    )

    estimate = create_vector_estimator(device="cpu", precision=precision)(
        pauli_label("Z0"), vector_state
    )

    assert abs(estimate.value + 1.0) <= 1e-5


@pytest.mark.requires_metal
def test_estimator_quantum_state_vector_supports_metal_f32() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    vector_state = QuantumStateVector(
        1,
        vector=np.array([1, 0], dtype=np.complex128),
        circuit=circuit,
    )

    estimate = create_vector_estimator(device="metal", precision="f32")(
        pauli_label("Z0"), vector_state
    )

    assert abs(estimate.value + 1.0) <= 1e-5


def test_estimator_rejects_duck_typed_state() -> None:
    duck_typed_state = type("DuckTypedState", (), {"circuit": QuantumCircuit(1)})()

    with pytest.raises(UnsupportedStateError):
        create_vector_estimator(device="cpu")(pauli_label("Z0"), duck_typed_state)


def test_cuda_quri_estimator_uses_prepared_reduction_without_host_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, object]] = []

    class Prepared:
        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            calls.append(("reduce", terms))
            return (0.25, 1.0), 0.0, 8, 1, 0

        def close(self) -> None:
            calls.append(("close", None))

    class FailSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            calls.append(("construct", (device, precision)))

        def _prepare_state(self, circuit: object) -> Prepared:
            del circuit
            calls.append(("prepare", None))
            return Prepared()

        def run(self, circuit: object) -> object:
            del circuit
            raise AssertionError("CUDA estimator must not materialize a statevector")

        def _probabilities(self, circuit: object) -> object:
            del circuit
            raise AssertionError("CUDA estimator must not use probability-vector fallback")

    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError("CUDA estimator must not materialize a statevector")
        ),
    )
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = Operator()
    operator.add_term(pauli_label("X0"), 2.0)
    operator.add_term(PAULI_IDENTITY, -0.5)

    estimate = create_vector_estimator(device="cuda")(operator, state)

    assert estimate.value == 0.0 + 0.0j
    assert calls == [
        ("construct", ("cuda", "f32")),
        ("prepare", None),
        ("reduce", ((("X", 0),), ())),
        ("close", None),
    ]


def test_cuda_quri_estimator_preserves_operator_validation_before_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailSimulator:
        def __init__(self, **kwargs: object) -> None:
            del kwargs
            raise AssertionError("operator validation must run before backend construction")

    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    estimator = create_vector_estimator(device="cuda")
    vector_state = QuantumStateVector(
        1,
        vector=np.array([1, 0], dtype=np.complex128),
        circuit=QuantumCircuit(1),
    )

    with pytest.raises(OperatorConversionError):
        estimator(object(), vector_state)
    with pytest.raises(OperatorConversionError):
        estimator(object(), GeneralCircuitQuantumState(1, QuantumCircuit(1)))


@pytest.mark.parametrize("device", ["cuda", "unregistered"])
def test_estimator_surfaces_unsupported_device_without_fallback(device: str) -> None:
    if device == "cuda":
        from qulomb._native import cuda_feature_enabled

        if cuda_feature_enabled():
            pytest.skip("requires the feature-off CUDA extension")

    with pytest.raises(UnsupportedDeviceError) as raised:
        create_vector_estimator(device=device)(
            pauli_label("X0"),
            GeneralCircuitQuantumState(1, QuantumCircuit(1)),
        )

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_cuda_quri_identity_estimator_validates_selected_backend(monkeypatch) -> None:
    class FailSimulator:
        def __init__(self, *, device, precision):
            assert (device, precision) == ("cuda", "f32")
            raise UnsupportedDeviceError("CUDA feature disabled")

    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    with pytest.raises(UnsupportedDeviceError, match="CUDA feature disabled"):
        create_vector_estimator(device="cuda")(
            PAULI_IDENTITY, GeneralCircuitQuantumState(1, QuantumCircuit(1))
        )


def test_cuda_quri_zero_operator_short_circuits_without_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailSimulator:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("CUDA zero estimator must not construct a Simulator")

    monkeypatch.setattr(estimator_module, "Simulator", FailSimulator)
    estimate = create_vector_estimator(device="cuda")(
        Operator(),
        GeneralCircuitQuantumState(1, QuantumCircuit(1)),
    )

    assert estimate.value == 0.0 + 0.0j


@pytest.mark.parametrize(
    ("failure_stage", "expected_type", "error_code", "category"),
    [
        ("construct", UnsupportedDeviceError, "unsupported_capability", "unsupported"),
        ("construct", DeviceUnavailableError, "device_unavailable", "device"),
        ("prepare", ExecutionError, "resource_allocation_failed", "resource"),
        ("reduce", ExecutionError, "backend_execution_failed", "runtime"),
    ],
)
@pytest.mark.parametrize("qsv_input", [False, True], ids=["cqs", "qsv"])
def test_cuda_estimator_preserves_backend_error_taxonomy_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
    expected_type: type[BaseException],
    error_code: str,
    category: str,
    qsv_input: bool,
) -> None:
    close_calls = 0

    class Prepared:
        def _general_pauli_expectations(
            self,
            terms: tuple[tuple[tuple[str, int], ...], ...],
        ) -> tuple[tuple[float, ...], float, int, int, int]:
            del terms
            if failure_stage == "reduce":
                raise expected_type(
                    "backend execution failed",
                    error_code=error_code,
                    category=category,
                )
            return (0.25,), 0.0, 4, 1, 0

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1

    class FakeSimulator:
        def __init__(self, *, device: str, precision: str) -> None:
            assert (device, precision) == ("cuda", "f32")
            if failure_stage == "construct":
                raise expected_type(
                    "backend selection failed",
                    error_code=error_code,
                    category=category,
                )

        def _prepare_state(self, circuit: object, initial_state: object = None) -> Prepared:
            del circuit
            assert (initial_state is not None) is qsv_input
            if failure_stage == "prepare":
                raise expected_type(
                    "resource allocation failed",
                    error_code=error_code,
                    category=category,
                )
            return Prepared()

        def _probabilities(self, circuit: object) -> object:
            del circuit
            raise AssertionError("CUDA estimator must not use probability-vector fallback")

    monkeypatch.setattr(estimator_module, "Simulator", FakeSimulator)
    state = (
        QuantumStateVector(
            1,
            vector=np.array([0.8, 0.6], dtype=np.complex128),
            circuit=QuantumCircuit(1),
        )
        if qsv_input
        else GeneralCircuitQuantumState(1, QuantumCircuit(1))
    )
    with pytest.raises(expected_type) as raised:
        create_vector_estimator(device="cuda")(
            pauli_label("X0"),
            state,
        )

    assert raised.value.error_code == error_code
    assert raised.value.category == category
    assert close_calls == (1 if failure_stage == "reduce" else 0)


def test_cuda_estimator_matches_cpu_for_x_y_z_and_nontrivial_phase() -> None:
    _require_cuda_runtime()
    phase = 0.37
    cases = []

    x_circuit = QuantumCircuit(1)
    x_circuit.add_H_gate(0)
    cases.append((pauli_label("X0"), GeneralCircuitQuantumState(1, x_circuit), 1.0))

    y_circuit = QuantumCircuit(1)
    y_circuit.add_H_gate(0)
    y_circuit.add_RZ_gate(0, phase)
    cases.append((pauli_label("Y0"), GeneralCircuitQuantumState(1, y_circuit), np.sin(phase)))

    z_circuit = QuantumCircuit(1)
    z_circuit.add_X_gate(0)
    cases.append((pauli_label("Z0"), GeneralCircuitQuantumState(1, z_circuit), -1.0))

    with create_vector_estimator(device="cuda") as cuda:
        for operator, state, expected in cases:
            cpu = create_vector_estimator(device="cpu")(operator, state)
            estimate = cuda(operator, state)
            assert estimate.error == 0.0
            assert abs(estimate.value - expected) <= 3e-5
            assert abs(estimate.value - cpu.value) <= 3e-5


def test_cuda_estimator_matches_cpu_for_complex_multi_term_operator() -> None:
    _require_cuda_runtime()
    phase = 0.37
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_RZ_gate(0, phase)
    state = GeneralCircuitQuantumState(1, circuit)
    operator = Operator()
    x_coefficient = 0.75 + 0.2j
    y_coefficient = -0.4 + 0.35j
    z_coefficient = 0.2 - 0.15j
    identity_coefficient = -0.125 + 0.05j
    operator.add_term(pauli_label("X0"), x_coefficient)
    operator.add_term(pauli_label("Y0"), y_coefficient)
    operator.add_term(pauli_label("Z0"), z_coefficient)
    operator.add_term(PAULI_IDENTITY, identity_coefficient)

    cpu = create_vector_estimator(device="cpu")(operator, state)
    with create_vector_estimator(device="cuda") as cuda:
        estimate = cuda(operator, state)

    expected = x_coefficient * np.cos(phase) + y_coefficient * np.sin(phase) + identity_coefficient
    assert estimate.error == 0.0
    assert abs(estimate.value - expected) <= 3e-5
    assert abs(estimate.value - cpu.value) <= 3e-5


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        (Operator({PAULI_IDENTITY: 64}), 64 + 2**-12),
        (Operator({PAULI_IDENTITY: 64, pauli_label("Y0"): 1}), 64 + 2**-8 + 2**-12),
    ],
)
def test_cuda_raw_identity_inside_norm_tolerance(operator, expected) -> None:
    # Z-only and general Pauli reductions must both preserve the norm defect.
    _require_cuda_runtime()
    state = QuantumStateVector(1, vector=np.array([1, 1j * 2**-9], dtype=np.complex64))
    with create_vector_estimator(device="cuda", precision="f32") as cuda:
        assert cuda(operator, state).value == pytest.approx(expected, abs=1e-6, rel=0)


def test_cuda_qsv_estimator_matches_cpu_for_pauli_reductions_without_mutation() -> None:
    _require_cuda_runtime()
    phase = 0.37
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_RZ_gate(0, phase)
    source_vector = np.array([np.sqrt(0.65), np.exp(0.21j) * np.sqrt(0.35)], dtype=np.complex128)
    state = QuantumStateVector(1, vector=source_vector.copy(), circuit=circuit)
    attached_circuit = state.circuit
    circuit_gates = tuple(
        (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
        for gate in circuit.gates
    )
    attached_circuit_gates = tuple(
        (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
        for gate in attached_circuit.gates
    )
    operator = Operator()
    operator.add_term(pauli_label("X0"), 0.75 + 0.2j)
    operator.add_term(pauli_label("Y0"), -0.4 + 0.35j)
    operator.add_term(pauli_label("Z0"), 0.2 - 0.15j)
    operator.add_term(PAULI_IDENTITY, -0.125 + 0.05j)
    identity = Operator()
    identity.add_term(PAULI_IDENTITY, 0.3 - 0.2j)

    with create_vector_estimator(device="cuda", precision="f32") as cuda:
        for pauli_operator in (identity, pauli_label("Z0"), operator):
            expected = create_vector_estimator(device="cpu", precision="f32")(pauli_operator, state)
            actual = cuda(pauli_operator, state)
            assert actual.error == 0.0
            assert abs(actual.value - expected.value) <= 3e-5

    np.testing.assert_array_equal(state.vector, source_vector)
    assert state.circuit is attached_circuit
    assert (
        tuple(
            (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
            for gate in attached_circuit.gates
        )
        == attached_circuit_gates
    )
    assert (
        tuple(
            (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
            for gate in circuit.gates
        )
        == circuit_gates
    )


def test_cuda_estimator_reuses_switches_and_releases_prepared_state() -> None:
    _require_cuda_runtime()
    first_circuit = QuantumCircuit(1)
    first_circuit.add_H_gate(0)
    first = GeneralCircuitQuantumState(1, first_circuit)
    second_circuit = QuantumCircuit(1)
    second_circuit.add_X_gate(0)
    second = GeneralCircuitQuantumState(1, second_circuit)
    estimator = create_vector_estimator(device="cuda")

    assert estimator(pauli_label("X0"), first).value == pytest.approx(1.0, abs=3e-5)
    assert estimator(pauli_label("Z0"), first).value == pytest.approx(0.0, abs=3e-5)
    assert estimator(pauli_label("Z0"), second).value == pytest.approx(-1.0, abs=3e-5)

    estimator.close()
    estimator.close()
    with pytest.raises(BackendContractError, match="closed"):
        estimator(pauli_label("Z0"), first)


@pytest.mark.parametrize(
    ("device", "precision", "atol"),
    [
        ("cpu", "f32", 3e-6),
        ("cpu", "f64", 1e-12),
        pytest.param("metal", "f32", 3e-6, marks=pytest.mark.requires_metal),
        ("cuda", "f32", 3e-6),
    ],
)
def test_estimator_switches_between_same_distribution_states(device, precision, atol):
    # Phase alone changes the mixed Pauli result, not either Z result.
    if device == "cuda":
        _require_cuda_runtime()
    circuit = QuantumCircuit(3)
    circuit.add_CNOT_gate(2, 0)
    gates = circuit.gates
    vectors = np.zeros((2, 8), dtype=np.complex128)
    vectors[:, 1] = 3 / 5
    vectors[:, 5] = [4j / 5, -4j / 5]
    first, second = [
        QuantumStateVector(3, vector=vector.copy(), circuit=circuit) for vector in vectors
    ]
    single_z = pauli_label("Z0")
    multi_z = Operator({single_z: 3, pauli_label("Z0 Z2"): -2})
    mixed = Operator(
        {
            PAULI_IDENTITY: 2,
            pauli_label("X0 Y2"): 1 + 2j,
            pauli_label("Y0 X2"): -3 + 1j,
            single_z: 2 - 1j,
        }
    )
    with create_vector_estimator(device=device, precision=precision) as estimator:
        for state, mixed_numerator in (
            (first, 160 + 17j),
            (second, -32 - 31j),
            (first, 160 + 17j),
        ):
            for operator, numerator in ((single_z, 7), (multi_z, 71), (mixed, mixed_numerator)):
                result = estimator(operator, state)
                assert result.value == pytest.approx(numerator / 25, abs=atol, rel=0)
                assert result.error == 0

    np.testing.assert_array_equal(first.vector, vectors[0])
    np.testing.assert_array_equal(second.vector, vectors[1])
    assert first.circuit.gates == second.circuit.gates == circuit.gates == gates


@pytest.mark.requires_metal
def test_estimator_matches_across_backends() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    cpu = create_vector_estimator(device="cpu")(pauli_label("Z0"), state)
    metal = create_vector_estimator(device="metal")(pauli_label("Z0"), state)

    assert abs(cpu.value - metal.value) <= 1e-5


def test_estimator_supports_phase_gate_circuit() -> None:
    circuit = QuantumCircuit(1)
    circuit.add_H_gate(0)
    circuit.add_S_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)

    estimate = create_vector_estimator(device="cpu")(pauli_label("Y0"), state)

    assert abs(estimate.value - (1.0 + 0.0j)) <= 1e-5


@pytest.mark.parametrize(("device", "precision"), [("cpu", "f64"), ("cuda", "f32")])
def test_quri_parametric_estimator_binds_quantum_state_vector_without_mutation(
    device: str,
    precision: str,
) -> None:
    if device == "cuda":
        _require_cuda_runtime()

    from quri_parts.circuit import LinearMappedParametricQuantumCircuit

    circuit = LinearMappedParametricQuantumCircuit(1)
    alpha = circuit.add_parameter("alpha")
    beta = circuit.add_parameter("beta")
    circuit.add_ParametricRX_gate(0, alpha)
    circuit.add_ParametricRY_gate(0, beta)
    vector = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=np.complex128)
    state = ParametricQuantumStateVector(1, circuit, vector=vector)
    source_vector = state.vector.copy()
    source_circuit = state.parametric_circuit
    source_gates = tuple(
        (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
        for gate in source_circuit.gates
    )
    operator = pauli_label("Z0")
    estimator = create_vector_estimator(device=device, precision=precision)
    parametric_estimator = create_parametric_estimator(estimator)

    for params, known_value in (
        ((np.pi / 2, np.pi / 4), np.sqrt(2) / 2),
        ((np.pi / 4, np.pi / 2), 0.0),
    ):
        actual = parametric_estimator(operator, state, params)
        bound = state.bind_parameters(params)
        np.testing.assert_array_equal(bound.vector, source_vector)
        expected = estimator(operator, bound)
        oracle = np.sin(params[0]) * np.cos(params[1])
        assert oracle == pytest.approx(known_value)
        assert actual.value == pytest.approx(oracle)
        assert expected.value == pytest.approx(oracle)
        assert actual.value == pytest.approx(expected.value)
        np.testing.assert_array_equal(bound.vector, source_vector)

    np.testing.assert_array_equal(state.vector, source_vector)
    assert state.parametric_circuit is source_circuit
    assert (
        tuple(
            (gate.name, gate.target_indices, gate.control_indices, gate.pauli_ids)
            for gate in state.parametric_circuit.gates
        )
        == source_gates
    )


def test_estimator_rejects_out_of_range_pauli_index_before_statevector_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = ((1, FakePauli("Z")),)

    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError(
                "public estimator must validate indices before statevector materialization"
            )
        ),
    )

    with pytest.raises(OperatorConversionError) as excinfo:
        create_vector_estimator(device="cpu")(operator, state)

    message = str(excinfo.value)
    assert "1" in message
    assert "[0, 1)" in message


def test_estimator_rejects_non_portable_pauli_index_before_state_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class FakePauli:
        name: str

    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = ((10**5000, FakePauli("Z")),)

    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError(
                "public estimator must validate indices before statevector materialization"
            )
        ),
    )

    with pytest.raises(OperatorConversionError) as excinfo:
        create_vector_estimator(device="cpu")(operator, state)

    message = str(excinfo.value)
    assert "Pauli index" in message
    assert "non-negative" in message
    assert "bit length" in message
    assert "portable usize range" in message


def test_estimator_rejects_later_out_of_range_term_before_statevector_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
    operator = Operator()
    operator.add_term(pauli_label("X0"), 0.25)
    operator.add_term(pauli_label("Z1"), -0.5)

    monkeypatch.setattr(
        StateVector,
        "to_numpy",
        lambda self: (_ for _ in ()).throw(
            AssertionError(
                "public estimator must validate all terms before statevector materialization"
            )
        ),
    )

    with pytest.raises(OperatorConversionError) as excinfo:
        create_vector_estimator(device="cpu")(operator, state)

    message = str(excinfo.value)
    assert "1" in message
    assert "[0, 1)" in message
    assert "Z1" in message
