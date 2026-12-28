import json
import pickle
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from qulomb import (
    Circuit,
    Device,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Precision,
    Simulator,
    UnsupportedCapabilityError,
    UnsupportedDeviceError,
)
from qulomb.circuit import CircuitBuilder
from qulomb_quri import create_vector_sampler
from quri_parts.circuit import QuantumCircuit

from tests.support.qulomb_reference import Circuit as RefCircuit
from tests.support.qulomb_reference import Simulator as RefSimulator

_MEASUREMENT_FIXTURE = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "mid_circuit_measurement_cases.json").read_text()
)


def _build_measurement_fixture_circuit(
    case: dict[str, object],
    *,
    reference: bool,
) -> Circuit | RefCircuit:
    circuit: CircuitBuilder | RefCircuit
    if reference:
        circuit = RefCircuit(
            cast(int, case["n_qubits"]),
            n_clbits=cast(int, case["n_clbits"]),
        )
    else:
        circuit = CircuitBuilder(
            cast(int, case["n_qubits"]),
            n_clbits=cast(int, case["n_clbits"]),
        )
    for operation in cast(list[dict[str, object]], case["operations"]):
        if "measure" in operation:
            measurement = cast(dict[str, list[int]], operation["measure"])
            circuit = circuit.measure(measurement["targets"], measurement["cbits"])
        elif operation["gate"] == "x":
            circuit = circuit.x(cast(int, operation["target"]))
        elif operation["gate"] == "h":
            circuit = circuit.h(cast(int, operation["target"]))
        elif operation["gate"] == "cnot":
            circuit = circuit.cnot(
                cast(int, operation["control"]),
                cast(int, operation["target"]),
            )
        else:
            raise AssertionError(f"unknown fixture operation: {operation}")
    if reference:
        return circuit
    assert isinstance(circuit, CircuitBuilder)
    return circuit.build()


def _assert_measurement_fixture_invariants(
    counts: dict[int, int],
    *,
    shots: int,
    invariants: dict[str, object],
) -> None:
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


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_mid_circuit_fixture_matches_public_and_reference_oracles(precision: str) -> None:
    assert _MEASUREMENT_FIXTURE["version"] == 1
    for case in cast(list[dict[str, object]], _MEASUREMENT_FIXTURE["cases"]):
        invariants = cast(dict[str, object], case["invariants"])
        shots = 10_000 if "probabilities" in invariants else 32
        public_circuit = cast(
            Circuit,
            _build_measurement_fixture_circuit(case, reference=False),
        )
        reference_circuit = cast(
            RefCircuit,
            _build_measurement_fixture_circuit(case, reference=True),
        )
        public_counts = Simulator(device="cpu", precision=precision).run_shots(
            public_circuit,
            shots,
            seed=7,
        )
        reference_counts = RefSimulator(precision=precision).run_shots(
            reference_circuit,
            shots,
            seed=7,
        )
        _assert_measurement_fixture_invariants(
            public_counts,
            shots=shots,
            invariants=invariants,
        )
        _assert_measurement_fixture_invariants(
            reference_counts,
            shots=shots,
            invariants=invariants,
        )


def test_cpu_f64_repeats_measurement_after_selecting_subnormal_mass() -> None:
    # The first draw is zero, so the tiny positive |0> branch wins and stays |0>.
    circuit = (
        CircuitBuilder(1, n_clbits=1).ry(0, 2.0**-519).x(0).measure(0, 0).measure(0, 0).build()
    )
    assert Simulator(device="cpu", precision="f64").run_shots(circuit, 1, seed=0) == {0: 1}


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_repeated_shots_emit_full_width_counts(precision: str) -> None:
    circuit = (
        CircuitBuilder(2, n_clbits=130)
        .h(0)
        .measure(0, 0)
        .measure(0, 65)
        .x(0)
        .measure(0, 129)
        .measure(1, 0)
        .build()
    )
    simulator = Simulator("cpu", precision)
    seed = 7
    state = seed
    counts: dict[int, int] = {}
    for draw in range(4 * 31):
        state = (6364136223846793005 * state + 1) % (1 << 64)
        if draw % 4 == 0:
            key = 1 << (65 if state >= 1 << 63 else 129)
            counts[key] = counts.get(key, 0) + 1
    assert counts.keys() == {1 << 65, 1 << 129}
    assert simulator.run_shots(circuit, 31, seed=seed) == counts
    assert simulator.run_shots(circuit, 31, seed=seed) == counts
    assert simulator.run_shots(circuit, 0, seed=seed) == {}

    excessive = CircuitBuilder(62, n_clbits=130).measure(0, 129).build()
    assert simulator.run_shots(excessive, 0, seed=seed) == {}
    with pytest.raises(InvalidCircuitError, match=r"logical_element_bytes|scalar_bytes") as err:
        simulator.run_shots(excessive, 31, seed=seed)
    assert err.value.error_code == "invalid_input"


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_shot_boundary_preserves_unsigned_limbs_in_order(precision: str) -> None:
    destinations = (63, 64, 127, 128)
    builder = CircuitBuilder(1, n_clbits=129).x(0)
    for dest in destinations:
        builder.measure(0, dest)
    circuit = builder.build()
    simulator = Simulator("cpu", precision)
    seed = (1 << 64) - 1
    raw = simulator._native.run_shots(circuit._native, 3, seed)
    assert raw == [([1 << 63, (1 << 63) + 1, 1], 3)]
    assert simulator.run_shots(circuit, 3, seed=seed) == {
        sum(1 << dest for dest in destinations): 3
    }


def test_cpu_run_shots_seed_and_validation_taxonomy() -> None:
    circuit = CircuitBuilder(2, n_clbits=2).h(0).cnot(0, 1).measure((0, 1), (0, 1)).build()
    simulator = Simulator(device="cpu", precision="f64")
    assert simulator.run_shots(circuit, 32, seed=7) == simulator.run_shots(
        circuit,
        32,
        seed=7,
    )
    assert sum(simulator.run_shots(circuit, np.int64(8), seed=np.int64(3)).values()) == 8
    for invalid_shots in (True, 1.5, -1, sys.maxsize + 1):
        with pytest.raises(InvalidCircuitError) as raised:
            simulator.run_shots(circuit, cast(int, invalid_shots), seed=1)
        assert raised.value.error_code == "invalid_input"
    for invalid_seed in (True, 1.5, -1, 1 << 64):
        with pytest.raises(InvalidCircuitError) as raised:
            simulator.run_shots(circuit, 1, seed=cast(int, invalid_seed))
        assert raised.value.error_code == "invalid_input"


def test_cpu_run_shots_translates_integer_protocol_errors() -> None:
    class BrokenClass:
        @property
        def __class__(self) -> type:
            raise RuntimeError("integer protocol failed")

    circuit = CircuitBuilder(1).build()
    simulator = Simulator(device="cpu")
    broken = cast(int, BrokenClass())
    for shots, seed in ((broken, 0), (0, broken)):
        with pytest.raises(InvalidCircuitError) as raised:
            simulator.run_shots(circuit, shots, seed=seed)
        assert raised.value.error_code == "invalid_input"


def test_run_rejects_measurement_and_terminal_quri_sampler_is_unchanged() -> None:
    measured = CircuitBuilder(1, n_clbits=1).measure(0, 0).build()
    with pytest.raises(UnsupportedCapabilityError) as raised:
        Simulator(device="cpu").run(measured)
    assert raised.value.error_code == "unsupported_capability"

    terminal = QuantumCircuit(1)
    terminal.add_X_gate(0)
    assert create_vector_sampler(device="cpu", seed=7)(terminal, shots=16) == {1: 16}


def test_python_api_builds_bell_state() -> None:
    state = Simulator(device="cpu").run(CircuitBuilder(2).h(0).cnot(0, 1).build())
    np.testing.assert_allclose(
        state.to_numpy(),
        np.array([1 / np.sqrt(2), 0, 0, 1 / np.sqrt(2)], dtype=np.complex64),
        atol=1e-5,
        rtol=1e-5,
    )


def test_cpu_precision_defaults_to_f32_and_accepts_explicit_f64() -> None:
    f32_state = Simulator(device="cpu").run(CircuitBuilder(1).h(0).build())
    explicit_f32_state = Simulator(device="cpu", precision="f32").run(
        CircuitBuilder(1).h(0).build()
    )
    f64_state = Simulator(device="cpu", precision="f64").run(CircuitBuilder(1).h(0).build())

    assert f32_state.to_numpy().dtype == np.complex64
    assert explicit_f32_state.to_numpy().dtype == np.complex64
    assert f64_state.to_numpy().dtype == np.complex128
    assert f32_state.probabilities().dtype == np.float32
    assert f64_state.probabilities().dtype == np.float64
    assert abs(f64_state.norm() - 1.0) <= 1e-12
    np.testing.assert_allclose(
        f64_state.to_numpy(),
        np.array([1 / np.sqrt(2), 1 / np.sqrt(2)], dtype=np.complex128),
        atol=1e-12,
        rtol=1e-12,
    )


@pytest.mark.parametrize("device", [Device.CPU, "cpu"])
@pytest.mark.parametrize("precision", [Precision.F32, "f32", Precision.F64, "f64"])
def test_simulator_accepts_canonical_enums_and_exact_strings(
    device: Device | str,
    precision: Precision | str,
) -> None:
    simulator = Simulator(device=device, precision=precision)

    assert simulator._device is Device(device)
    assert simulator._precision is Precision(precision)


@pytest.mark.parametrize("device", ["CPU", "Metal", "auto", "cuda:0"])
def test_simulator_does_not_alias_or_fallback_device_names(device: str) -> None:
    with pytest.raises(UnsupportedDeviceError) as raised:
        Simulator(device=device)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


@pytest.mark.parametrize("precision", ["F32", "F64", "float32", "double"])
def test_simulator_does_not_alias_precision_names(precision: str) -> None:
    with pytest.raises(UnsupportedCapabilityError) as raised:
        Simulator(device=Device.CPU, precision=precision)

    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_unsupported_precision_combinations_raise_public_error() -> None:
    with pytest.raises(UnsupportedCapabilityError, match="unsupported precision: bogus") as raised:
        Simulator(device="cpu", precision="bogus")
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"

    normalized = UnsupportedCapabilityError("bad", error_code="bogus")
    assert normalized.error_code == "unsupported_capability"
    assert normalized.category == "unsupported"

    with pytest.raises(
        UnsupportedCapabilityError, match="unsupported precision for device"
    ) as raised:
        Simulator(device="metal", precision="f64")
    assert raised.value.error_code == "unsupported_capability"


@pytest.mark.parametrize(
    "error_type",
    [
        InvalidCircuitError,
        UnsupportedCapabilityError,
        UnsupportedDeviceError,
        DeviceUnavailableError,
        ExecutionError,
    ],
)
@pytest.mark.parametrize("args", [(), ("message",), ("first", "second")])
def test_public_errors_keep_builtin_constructor_and_pickle_contract(
    error_type: type[Exception],
    args: tuple[object, ...],
) -> None:
    error = error_type(*args)

    assert error.args == args
    assert str(error) == ("" if not args else str(args[0]) if len(args) == 1 else str(args))
    restored = pickle.loads(pickle.dumps(error))
    assert restored.args == args
    assert restored.error_code == error.error_code


def test_public_error_pickle_round_trip_preserves_canonical_metadata_only() -> None:
    error = ExecutionError(
        "resource limit exceeded",
        error_code="resource_limit_exceeded",
        category="resource",
        requested_bytes=64,
        limit_bytes=32,
    )
    error.backend_raw = object()  # type: ignore[attr-defined]

    restored = pickle.loads(pickle.dumps(error))

    assert restored.args == error.args
    assert restored.message == error.message
    assert restored.error_code == "resource_limit_exceeded"
    assert restored.category == "resource"
    assert restored.requested_bytes == 64
    assert restored.limit_bytes == 32
    assert restored.capability_code is None
    assert not hasattr(restored, "backend_raw")


def test_public_capability_error_pickle_preserves_optional_code() -> None:
    error = UnsupportedCapabilityError(
        "unsupported capability",
        capability_code="test_capability",
    )

    restored = pickle.loads(pickle.dumps(error))

    assert restored.capability_code == "test_capability"


def test_public_error_pickle_reduction_is_constructor_plus_allowlisted_state() -> None:
    error = UnsupportedCapabilityError("unsupported", capability_code="known")
    error.backend_raw = object()  # type: ignore[attr-defined]

    error_type, args, state = error.__reduce_ex__(pickle.DEFAULT_PROTOCOL)

    assert error_type is UnsupportedCapabilityError
    assert args == ("unsupported",)
    assert state == {
        "message": "unsupported",
        "error_code": "unsupported_capability",
        "category": "unsupported",
        "requested_bytes": None,
        "limit_bytes": None,
        "capability_code": "known",
    }


def test_public_error_pickle_does_not_serialize_backend_objects_in_allowlisted_fields() -> None:
    class BackendObject:
        def __reduce__(self) -> object:
            raise AssertionError("backend object must not be serialized")

    backend = BackendObject()
    error = ExecutionError("failed")
    error.requested_bytes = backend
    error.capability_code = backend
    error.backend_raw = backend  # type: ignore[attr-defined]

    restored = pickle.loads(pickle.dumps(error))

    assert restored.requested_bytes is None
    assert restored.capability_code is None
    assert not hasattr(restored, "backend_raw")


def test_native_bridge_attaches_core_error_metadata() -> None:
    simulator = Simulator(device="cpu")
    circuit = CircuitBuilder(1).build()

    with pytest.raises(ValueError) as raised:
        simulator._native.run(
            circuit._native,
            "f32_statevector",
            0,
            np.array([1], dtype=np.complex64),
            None,
        )

    assert raised.value.error_code == "invalid_input"
    assert raised.value.category == "invalid"
    assert raised.value.message == str(raised.value)


def test_native_builder_snapshots_do_not_consume_the_mutable_builder() -> None:
    from qulomb._native import NativeCircuitBuilder

    builder = NativeCircuitBuilder(1)
    before = builder.build()
    builder.x(0)
    after = builder.build()

    native = Simulator(device="cpu")._native
    before_state = native.run(before, "zero", 0, None, None).to_numpy()
    after_state = native.run(after, "zero", 0, None, None).to_numpy()

    np.testing.assert_array_equal(before_state, np.array([1, 0], dtype=np.complex64))
    np.testing.assert_array_equal(after_state, np.array([0, 1], dtype=np.complex64))


def test_private_native_parametric_snapshots_do_not_follow_builder_edits() -> None:
    from qulomb._native import NativeParametricCircuitBuilder

    builder = NativeParametricCircuitBuilder(1, 0)
    before = builder.snapshot()
    builder.append_concrete(CircuitBuilder(1).x(0).build()._native, 0)
    after = builder.snapshot()
    native = Simulator(device="cpu")._native
    np.testing.assert_array_equal(native.run_parametric(before, []).to_numpy(), [1, 0])
    np.testing.assert_array_equal(native.run_parametric(after, []).to_numpy(), [0, 1])
    np.testing.assert_array_equal(native.run_parametric(before, []).to_numpy(), [1, 0])


def test_private_native_parametric_plan_matches_cpu_and_keeps_vectors_isolated() -> None:
    from qulomb._native import NativeParametricCircuitBuilder

    builder = NativeParametricCircuitBuilder(2, 3)
    builder.append_concrete(CircuitBuilder(2).h(0).build()._native, 0)
    builder.rx(0, 0)
    builder.ry(1, 1)
    builder.pauli_rotation([0, 1], ["Z", "X"], 0)
    builder.rz(0, 2)
    plan = builder.snapshot()
    second_snapshot = builder.snapshot()
    first_values = [0.19, -0.38, 0.71]
    second_values = [-0.51, 0.27, -0.13]

    def concrete(values: list[float]) -> Circuit:
        return (
            CircuitBuilder(2)
            .h(0)
            .rx(0, values[0])
            .ry(1, values[1])
            .pauli_rotation([0, 1], ["Z", "X"], values[0])
            .rz(0, values[2])
            .build()
        )

    for precision, tolerance in (("f32", 1e-5), ("f64", 1e-12)):
        native = Simulator(device="cpu", precision=precision)._native
        first = native.run_parametric(plan, first_values).to_numpy()
        replayed = native.run_parametric(second_snapshot, first_values).to_numpy()
        second = native.run_parametric(plan, second_values).to_numpy()
        first_again = native.run_parametric(plan, first_values).to_numpy()

        np.testing.assert_allclose(
            first,
            Simulator(device="cpu", precision=precision).run(concrete(first_values)).to_numpy(),
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(
            second,
            Simulator(device="cpu", precision=precision).run(concrete(second_values)).to_numpy(),
            atol=tolerance,
            rtol=tolerance,
        )
        np.testing.assert_allclose(first_again, first, atol=tolerance, rtol=tolerance)
        np.testing.assert_allclose(replayed, first, atol=tolerance, rtol=tolerance)

        first_prepared = native.prepare_parametric(plan, first_values)
        second_prepared = native.prepare_parametric(plan, second_values)
        assert first_prepared.single_term_z_expectation([1])[0] == pytest.approx(
            native.prepare_parametric(plan, first_values).single_term_z_expectation([1])[0],
            abs=tolerance,
        )
        assert first_prepared.single_term_z_expectation([1])[0] != pytest.approx(
            second_prepared.single_term_z_expectation([1])[0], abs=tolerance
        )

    with pytest.raises(ValueError) as missing:
        Simulator(device="cpu")._native.run_parametric(plan, [])
    assert missing.value.error_code == "invalid_input"
    with pytest.raises(ValueError) as nonfinite:
        Simulator(device="cpu")._native.run_parametric(plan, [0.1, float("nan"), 0.3])
    assert nonfinite.value.error_code == "invalid_input"

    empty_plan = NativeParametricCircuitBuilder(1, 0).snapshot()
    np.testing.assert_array_equal(
        Simulator(device="cpu")._native.run_parametric(empty_plan, []).to_numpy(),
        np.array([1, 0], dtype=np.complex64),
    )


def test_run_translates_native_value_errors_to_public_errors() -> None:
    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            error = ValueError("unsupported capability: backend rejected initial_state")
            error.error_code = "unsupported_capability"  # type: ignore[attr-defined]
            raise error

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(
        UnsupportedCapabilityError, match="backend rejected initial_state"
    ) as raised:
        sim.run(CircuitBuilder(1).build())
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_run_sanitizes_unknown_native_runtime_errors() -> None:
    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            raise RuntimeError("allocator secret: do not expose")

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(ExecutionError) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.error_code == "backend_execution_failed"
    assert raised.value.category == "runtime"
    assert raised.value.message == "backend execution failed"
    assert "allocator secret" not in str(raised.value)


def test_run_sanitizes_unknown_native_value_errors() -> None:
    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            raise ValueError("backend payload secret")

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(ExecutionError) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.error_code == "backend_execution_failed"
    assert raised.value.message == "backend execution failed"
    assert "payload secret" not in str(raised.value)


@pytest.mark.parametrize(
    ("error_code", "error_type", "category", "expected_message"),
    [
        ("invalid_input", InvalidCircuitError, "invalid", "invalid input"),
        (
            "unsupported_capability",
            UnsupportedCapabilityError,
            "unsupported",
            "unsupported capability",
        ),
        ("resource_limit_exceeded", ExecutionError, "resource", "resource limit exceeded"),
        (
            "resource_allocation_failed",
            ExecutionError,
            "resource",
            "resource allocation failed",
        ),
        ("device_unavailable", DeviceUnavailableError, "device", "device unavailable: metal"),
        ("backend_execution_failed", ExecutionError, "runtime", "backend execution failed"),
    ],
)
def test_native_error_code_mapping_is_stable(
    error_code: str,
    error_type: type[Exception],
    category: str,
    expected_message: str,
) -> None:
    class NativeError(RuntimeError):
        error_code: str

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            error = NativeError(
                "invalid input"
                if error_code == "invalid_input"
                else "device unavailable: metal"
                if error_code == "device_unavailable"
                else "untrusted backend detail"
            )
            error.error_code = error_code
            raise error

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(error_type) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.error_code == error_code
    assert raised.value.category == category
    assert raised.value.message == expected_message


@pytest.mark.parametrize(
    ("error_code", "message", "error_type", "category", "public_message"),
    [
        (
            "device_unavailable",
            "device unavailable: cuda",
            DeviceUnavailableError,
            "device",
            "device unavailable: cuda",
        ),
        (
            "backend_execution_failed",
            "cuda synchronization stage failed",
            ExecutionError,
            "runtime",
            "backend execution failed",
        ),
    ],
)
def test_cuda_lifecycle_errors_use_existing_public_taxonomy(
    error_code: str,
    message: str,
    error_type: type[Exception],
    category: str,
    public_message: str,
) -> None:
    class NativeError(RuntimeError):
        pass

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            error = NativeError(message)
            error.error_code = error_code  # type: ignore[attr-defined]
            raise error

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(error_type) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.error_code == error_code
    assert raised.value.category == category
    assert raised.value.message == public_message


@pytest.mark.parametrize(
    ("requested_bytes", "limit_bytes", "expected_requested", "expected_limit"),
    [
        (64, 32, 64, 32),
        (1 << 35, (1 << 35) - 1, 1 << 35, (1 << 35) - 1),
        (True, 32, None, 32),
        (64, -1, 64, None),
        (1 << 64, 32, None, 32),
    ],
)
def test_native_resource_error_metadata_uses_nullable_u64_contract(
    requested_bytes: object,
    limit_bytes: object,
    expected_requested: int | None,
    expected_limit: int | None,
) -> None:
    class NativeResourceError(RuntimeError):
        error_code = "resource_limit_exceeded"

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            error = NativeResourceError("untrusted backend detail")
            error.requested_bytes = requested_bytes  # type: ignore[attr-defined]
            error.limit_bytes = limit_bytes  # type: ignore[attr-defined]
            raise error

        run_shots = run

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    circuit = CircuitBuilder(1).build()
    for call in (lambda: sim.run_shots(circuit, 1), lambda: sim.run(circuit)):
        with pytest.raises(ExecutionError) as raised:
            call()

        assert raised.value.requested_bytes == expected_requested
        assert raised.value.limit_bytes == expected_limit
        assert raised.value.error_code == "resource_limit_exceeded"
        assert raised.value.category == "resource"
        assert isinstance(raised.value.__cause__, NativeResourceError)


def test_native_resource_error_metadata_ignores_foreign_attributes() -> None:
    class NativeResourceError(RuntimeError):
        error_code = "resource_limit_exceeded"

        @property
        def requested_bytes(self) -> int:
            raise RuntimeError("foreign attribute unavailable")

        @property
        def limit_bytes(self) -> int:
            raise RuntimeError("foreign attribute unavailable")

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            raise NativeResourceError("untrusted backend detail")

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(ExecutionError) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.requested_bytes is None
    assert raised.value.limit_bytes is None


def test_run_preserves_native_capability_code_on_public_error() -> None:
    class NativeCapabilityError(ValueError):
        capability_code: str
        error_code = "unsupported_capability"

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            error = NativeCapabilityError(
                "unsupported capability: native sampler counts are unavailable"
            )
            error.capability_code = "native_test_capability"
            raise error

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(UnsupportedCapabilityError) as raised:
        sim.run(CircuitBuilder(1).build())

    assert raised.value.capability_code == "native_test_capability"


def test_python_api_builds_ghz_state() -> None:
    state = Simulator(device="cpu").run(CircuitBuilder(3).h(0).cnot(0, 1).cnot(1, 2).build())
    np.testing.assert_allclose(
        state.to_numpy(),
        np.array(
            [1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2)],
            dtype=np.complex64,
        ),
        atol=1e-5,
        rtol=1e-5,
    )


def test_circuit_builder_batches_gate_construction() -> None:
    builder = CircuitBuilder(3).h(0).cnot(0, 1).cnot(1, 2)
    circuit = builder.build()
    state = Simulator(device="cpu").run(circuit)

    np.testing.assert_allclose(
        state.to_numpy(),
        np.array(
            [1 / np.sqrt(2), 0, 0, 0, 0, 0, 0, 1 / np.sqrt(2)],
            dtype=np.complex64,
        ),
        atol=1e-5,
        rtol=1e-5,
    )


def test_circuit_builder_builds_reusable_isolated_snapshots() -> None:
    builder = CircuitBuilder(2).h(0).s(0).cnot(0, 1)
    first = builder.build()
    second = builder.build()
    # X on q1 changes the destination bases, but cannot edit first or second.
    builder.x(1)
    third = builder.build()

    amplitude = 1 / np.sqrt(2)
    plus = np.array([1, 0, 0, 1j]) * amplitude
    minus = np.array([1, 0, 0, -1j]) * amplitude
    shifted = np.array([0, 1j, 1, 0]) * amplitude
    for precision, dtype, tol in (("f32", np.complex64, 1e-6), ("f64", np.complex128, 1e-14)):
        simulator = Simulator(device="cpu", precision=precision)

        # The old circuit remains independent even when its plan is already warm.
        for circuit, basis, expected in (
            (first, 0, plus),
            (second, 0, plus),
            (third, 0, shifted),
            (first, 1, minus),
        ):
            actual = simulator.run(circuit, initial_state=basis).to_numpy()
            assert actual.dtype == dtype
            np.testing.assert_allclose(actual, expected, rtol=0.0, atol=tol)
        with pytest.raises(InvalidCircuitError) as invalid:
            simulator.run(first, initial_state=4)
        assert (invalid.value.error_code, invalid.value.category) == ("invalid_input", "invalid")
        np.testing.assert_allclose(simulator.run(first).to_numpy(), plus, rtol=0.0, atol=tol)


def test_circuit_is_immutable_and_has_no_execution_artifact_surface() -> None:
    circuit = CircuitBuilder(1).x(0).build()

    with pytest.raises(AttributeError, match="Circuit is immutable"):
        circuit.extra = object()  # type: ignore[attr-defined]
    with pytest.raises(AttributeError, match="Circuit is immutable"):
        del circuit._native  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        hash(circuit)

    for name in ("Executable", "fingerprint", "serialize", "deserialize"):
        assert not hasattr(circuit, name)


def test_simulator_rejects_builder_native_and_foreign_circuits() -> None:
    from qulomb._native import NativeCircuitBuilder

    simulator = Simulator(device="cpu")
    builder = CircuitBuilder(1)
    native_builder = NativeCircuitBuilder(1)
    fabricated = object.__new__(Circuit)

    for value in (builder, native_builder, object(), fabricated):
        with pytest.raises(InvalidCircuitError, match="circuit must be a Circuit"):
            simulator.run(value)  # type: ignore[arg-type]


def test_circuit_rejects_direct_construction() -> None:
    with pytest.raises(TypeError, match=r"created by CircuitBuilder\.build\(\)"):
        Circuit(object(), 1, 0)


def test_repeated_circuit_execution_has_identical_semantics() -> None:
    circuit = CircuitBuilder(2).h(0).cnot(0, 1).build()
    simulator = Simulator(device="cpu", precision="f64")

    first = simulator.run(circuit).to_numpy()
    second = simulator.run(circuit).to_numpy()
    assert first.tobytes() == second.tobytes()
    assert simulator.run_shots(circuit, 64, seed=17) == simulator.run_shots(circuit, 64, seed=17)


def test_public_circuit_exposes_explicit_gate_methods() -> None:
    expected_methods = {
        "x",
        "y",
        "z",
        "h",
        "s",
        "sdag",
        "t",
        "tdag",
        "rx",
        "ry",
        "rz",
        "sqrtx",
        "sqrty",
        "u1",
        "u2",
        "u3",
        "cnot",
        "cz",
        "swap",
        "toffoli",
        "unitary_matrix",
        "build",
    }

    assert "__getattr__" not in CircuitBuilder.__dict__
    assert expected_methods <= CircuitBuilder.__dict__.keys()
    assert not (expected_methods & Circuit.__dict__.keys())


def test_gate_metadata_covers_public_gate_methods() -> None:
    from qulomb._gate_metadata import GATE_SPECS
    from qulomb_quri._generated_gate_compatibility import (
        QURI_GATE_SPECS,
        CompatibilityClass,
    )

    metadata_methods = {spec.builder_method for spec in GATE_SPECS.values()}
    builder_methods = {
        name
        for name, value in CircuitBuilder.__dict__.items()
        if not name.startswith("_") and callable(value)
    }
    generated_direct_methods = {
        spec.builder_method
        for spec in QURI_GATE_SPECS.values()
        if spec.classification is CompatibilityClass.DIRECT_CONCRETE
        and spec.builder_method is not None
    }
    extension_methods = {"build", "global_phase", "measure"}

    assert metadata_methods <= builder_methods
    assert (
        builder_methods - metadata_methods - generated_direct_methods - extension_methods == set()
    )


def test_internal_typed_gate_dispatch_builds_representative_circuit() -> None:
    from qulomb._gate_metadata import GateKind, GatePayload, dispatch_gate

    builder = CircuitBuilder(3)
    dispatch_gate(builder, GatePayload(GateKind.H, targets=(0,)))
    dispatch_gate(builder, GatePayload(GateKind.RZ, targets=(0,), parameters=(0.37,)))
    dispatch_gate(builder, GatePayload(GateKind.CNOT, targets=(1,), controls=(0,)))
    dispatch_gate(builder, GatePayload(GateKind.SWAP, targets=(1, 2)))
    actual = Simulator(device="cpu").run(builder.build()).to_numpy()
    expected = Simulator(device="cpu").run(
        CircuitBuilder(3).h(0).rz(0, 0.37).cnot(0, 1).swap(1, 2).build()
    )

    np.testing.assert_allclose(actual, expected.to_numpy(), atol=1e-5, rtol=1e-5)


def test_backend_gate_set_requires_intentional_unsupported_reasons() -> None:
    from qulomb._gate_metadata import BackendGateSet, GateKind

    with pytest.raises(ValueError, match="must classify every gate kind"):
        BackendGateSet(name="partial", supported=frozenset({GateKind.X}), unsupported={})

    gate_set = BackendGateSet(
        name="example",
        supported=frozenset({GateKind.X}),
        unsupported={
            kind: "not implemented by example backend"
            for kind in GateKind
            if kind is not GateKind.X
        },
    )

    assert gate_set.supports(GateKind.X)
    assert not gate_set.supports(GateKind.H)
    assert gate_set.unsupported_reason(GateKind.H) == "not implemented by example backend"


def test_backend_gate_set_freezes_mutable_supported_input() -> None:
    from qulomb._gate_metadata import BackendGateSet, GateKind

    supported = {GateKind.X}
    gate_set = BackendGateSet(
        name="example",
        supported=supported,
        unsupported={
            kind: "not implemented by example backend"
            for kind in GateKind
            if kind is not GateKind.X
        },
    )

    supported.add(GateKind.H)

    assert isinstance(gate_set.supported, frozenset)
    assert gate_set.supported == frozenset({GateKind.X})


@pytest.mark.parametrize("reason", [None, 7, "", " \t\n"])
def test_backend_gate_set_rejects_invalid_unsupported_reasons(reason) -> None:
    from qulomb._gate_metadata import BackendGateSet, GateKind

    unsupported = {
        kind: "not implemented by example backend" for kind in GateKind if kind is not GateKind.X
    }
    unsupported[GateKind.H] = reason

    with pytest.raises(ValueError, match="requires non-empty string reasons"):
        BackendGateSet(name="invalid", supported={GateKind.X}, unsupported=unsupported)


@pytest.mark.parametrize("unknown_location", ["supported", "unsupported"])
def test_backend_gate_set_rejects_unknown_gate_values(unknown_location: str) -> None:
    from qulomb._gate_metadata import BackendGateSet, GateKind

    supported = set(GateKind)
    unsupported = {}
    if unknown_location == "supported":
        supported.add("unknown")
    else:
        unsupported["unknown"] = "unsupported"

    with pytest.raises(ValueError, match="unknown gate kinds"):
        BackendGateSet(name="invalid", supported=supported, unsupported=unsupported)


def test_private_probabilities_respects_f64_precision() -> None:
    probabilities, transfer_seconds = Simulator(device="cpu", precision="f64")._probabilities(
        CircuitBuilder(1).h(0).build()
    )

    assert probabilities.dtype == np.float64
    assert transfer_seconds == 0.0
    np.testing.assert_allclose(
        probabilities,
        np.array([0.5, 0.5], dtype=np.float64),
        atol=1e-12,
        rtol=1e-12,
    )


def test_f32_private_probabilities_uses_initial_state_without_statevector_materialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_run(self: Simulator, circuit: Circuit, initial_state: object = None) -> object:
        del self, circuit, initial_state
        raise AssertionError("probability execution must not materialize a statevector")

    monkeypatch.setattr(Simulator, "run", fail_run)
    initial_state = np.array([0.0, 1.0], dtype=np.complex64)
    probabilities, transfer_seconds = Simulator(device="cpu")._probabilities(
        CircuitBuilder(1).x(0).build(),
        initial_state,
    )

    assert probabilities.dtype == np.float32
    assert transfer_seconds == 0.0
    np.testing.assert_array_equal(probabilities, np.array([1.0, 0.0], dtype=np.float32))


def test_cpu_multi_term_z_expectations_return_ordered_small_vector() -> None:
    circuit = CircuitBuilder(3).h(0).cnot(0, 1).x(2).build()
    expectations, transfer_seconds, transfer_bytes = Simulator(
        device="cpu"
    )._multi_term_z_expectations(circuit, ((0, 1), (0, 2), (2,), (0, 1)))

    assert expectations == pytest.approx((1.0, 0.0, -1.0, 1.0), abs=1e-5)
    assert transfer_seconds == 0.0
    assert transfer_bytes == 4 * np.dtype(np.float32).itemsize


def test_cpu_multi_term_z_expectations_support_f64_and_reject_invalid_terms() -> None:
    simulator = Simulator(device="cpu", precision="f64")
    expectations, _, transfer_bytes = simulator._multi_term_z_expectations(
        CircuitBuilder(2).h(0).build(),
        ((0,), (1,)),
    )

    assert expectations == pytest.approx((0.0, 1.0), abs=1e-12)
    assert transfer_bytes == 2 * np.dtype(np.float64).itemsize
    with pytest.raises(UnsupportedCapabilityError):
        simulator._multi_term_z_expectations(CircuitBuilder(2).build(), ())
    with pytest.raises(UnsupportedCapabilityError):
        simulator._multi_term_z_expectations(CircuitBuilder(2).build(), ((),))


def test_cpu_general_pauli_expectations_return_ordered_small_vector() -> None:
    circuit = CircuitBuilder(2).h(0).s(0).h(1).build()
    with Simulator(device="cpu")._prepare_state(circuit) as prepared:
        expectations, transfer_seconds, transfer_bytes, _, _ = prepared._general_pauli_expectations(
            ((("Y", 0),), (("X", 1),), (("Y", 0), ("X", 1)), (("Y", 0),)),
        )

    assert expectations == pytest.approx((1.0, 1.0, 1.0, 1.0), abs=1e-5)
    assert transfer_seconds == 0.0
    assert transfer_bytes == 0


def test_cpu_general_pauli_expectations_support_f64_and_reject_invalid_terms() -> None:
    simulator = Simulator(device="cpu", precision="f64")
    with simulator._prepare_state(CircuitBuilder(2).h(0).build()) as prepared:
        expectations, _, transfer_bytes, _, _ = prepared._general_pauli_expectations(
            ((("X", 0),), (("Z", 1),)),
        )
        assert expectations == pytest.approx((1.0, 1.0), abs=1e-12)
        assert transfer_bytes == 0
        assert prepared._general_pauli_expectations(((),))[0] == pytest.approx((1.0,))
        for terms in ((), ((("A", 0),),), ((("X", 0), ("Z", 0)),)):
            with pytest.raises(UnsupportedCapabilityError):
                prepared._general_pauli_expectations(terms)


@pytest.mark.parametrize(("precision", "tolerance"), [("f32", 1e-5), ("f64", 1e-12)])
def test_cpu_general_pauli_expectations_match_host_statevector_oracle(
    precision: str,
    tolerance: float,
) -> None:
    circuit = CircuitBuilder(3).h(0).s(0).rx(1, 0.37).cnot(0, 2).ry(2, -0.41).build()
    terms = (
        (("X", 0), ("Y", 1), ("Z", 2)),
        (("Y", 0), ("Y", 2)),
        (("Z", 1), ("X", 2)),
    )
    simulator = Simulator(device="cpu", precision=precision)
    with simulator._prepare_state(circuit) as prepared:
        expectations, _, _, _, _ = prepared._general_pauli_expectations(terms)
    state = simulator.run(circuit).to_numpy()

    oracle = []
    for term in terms:
        transformed = state.copy()
        for pauli, qubit in term:
            updated = transformed.copy()
            for index in range(len(transformed)):
                if pauli == "Z":
                    updated[index] = transformed[index] * (-1 if (index >> qubit) & 1 else 1)
                elif pauli == "X":
                    updated[index ^ (1 << qubit)] = transformed[index]
                else:
                    phase = -1j if (index >> qubit) & 1 else 1j
                    updated[index ^ (1 << qubit)] = phase * transformed[index]
            transformed = updated
        oracle.append(float(np.vdot(state, transformed).real))

    assert expectations == pytest.approx(oracle, abs=tolerance)


def test_private_reduction_strategy_bridge_preserves_metrics() -> None:
    class NativeStrategyStub:
        def _single_term_z_expectation_with_strategy(
            self,
            circuit: object,
            z_qubits: list[int],
            strategy: str,
        ) -> tuple[float, float, int, int, int]:
            assert z_qubits == [0, 1]
            assert strategy == "block"
            return -1.0, 0.25, 4, 2, 64

        def _multi_term_z_expectations_with_strategy(
            self,
            circuit: object,
            z_qubit_terms: list[list[int]],
            strategy: str,
        ) -> tuple[list[float], float, int, int, int]:
            assert z_qubit_terms == [[0], [1]]
            assert strategy == "fused_block"
            return [0.0, 1.0], 0.5, 8, 4, 32

    simulator = object.__new__(Simulator)
    simulator._native = NativeStrategyStub()

    assert simulator._single_term_z_expectation_with_strategy(
        CircuitBuilder(2).build(),
        (0, 1),
        "block",
    ) == (-1.0, 0.25, 4, 2, 64)
    assert simulator._multi_term_z_expectations_with_strategy(
        CircuitBuilder(2).build(),
        ((0,), (1,)),
        "fused_block",
    ) == ((0.0, 1.0), 0.5, 8, 4, 32)


def test_private_sampler_bridges_preserve_native_payloads() -> None:
    class NativeSamplerStub:
        def sample_counts(
            self,
            circuit: object,
            shots: int,
            seed: int,
        ) -> tuple[np.ndarray, float, int]:
            del circuit
            assert shots == 5
            assert seed == 123
            return np.array([2, 3], dtype=np.uint32), 0.25, 8

        def sample_compact_counts(
            self,
            circuit: object,
            shots: int,
            seed: int,
            initial_state_kind: str,
            basis_index: int,
            state32: np.ndarray | None,
            state64: np.ndarray | None,
        ) -> tuple[np.ndarray, float, int]:
            del circuit
            assert shots == 5
            assert seed == 123
            assert (initial_state_kind, basis_index, state32, state64) == ("zero", 0, None, None)
            return np.array([2, 3], dtype=np.uint32), 0.5, 8

        def _sample_compact_counts_details(
            self,
            circuit: object,
            shots: int,
            seed: int,
        ) -> tuple[np.ndarray, float, int, int, float, float]:
            del circuit
            assert shots == 5
            assert seed == 123
            return np.array([2, 3], dtype=np.uint32), 0.5, 8, 2, 0.125, 0.25

        def ideal_counts(
            self,
            circuit: object,
            shots: int,
            initial_state_kind: str,
            basis_index: int,
            state32: np.ndarray | None,
            state64: np.ndarray | None,
        ) -> tuple[np.ndarray, float, int]:
            del circuit
            assert shots == 10
            assert (initial_state_kind, basis_index, state32, state64) == ("zero", 0, None, None)
            return np.array([4.0, 6.0], dtype=np.float32), 0.5, 8

    simulator = object.__new__(Simulator)
    simulator._native = NativeSamplerStub()
    simulator._precision = Precision.F32

    sample_counts, sample_seconds, sample_bytes = simulator._sample_counts(
        CircuitBuilder(1).build(),
        shots=5,
        seed=123,
    )
    compact_counts, compact_seconds, compact_bytes = simulator._sample_compact_counts(
        CircuitBuilder(1).build(),
        shots=5,
        seed=123,
    )
    (
        compact_detail_counts,
        compact_detail_seconds,
        compact_detail_bytes,
        compact_entries,
        compact_encode_seconds,
        compact_decode_seconds,
    ) = simulator._sample_compact_counts_details(CircuitBuilder(1).build(), shots=5, seed=123)
    ideal_counts, ideal_seconds, ideal_bytes = simulator._ideal_counts(
        CircuitBuilder(1).build(), shots=10
    )

    np.testing.assert_array_equal(sample_counts, np.array([2, 3], dtype=np.uint32))
    assert sample_seconds == 0.25
    assert sample_bytes == 8
    np.testing.assert_array_equal(compact_counts, np.array([2, 3], dtype=np.uint32))
    assert compact_seconds == 0.5
    assert compact_bytes == 8
    np.testing.assert_array_equal(compact_detail_counts, np.array([2, 3], dtype=np.uint32))
    assert compact_detail_seconds == 0.5
    assert compact_detail_bytes == 8
    assert compact_entries == 2
    assert compact_encode_seconds == 0.125
    assert compact_decode_seconds == 0.25
    np.testing.assert_allclose(ideal_counts, np.array([4.0, 6.0], dtype=np.float32))
    assert ideal_seconds == 0.5
    assert ideal_bytes == 8


def test_invalid_device_is_rejected() -> None:
    device = "bogus"
    with pytest.raises(UnsupportedDeviceError, match=f"unsupported device: {device}") as raised:
        Simulator(device=device)
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


@pytest.mark.parametrize("device", ["cuda", "vulkan"])
def test_disabled_device_precedes_invalid_precision(device, monkeypatch) -> None:
    monkeypatch.setattr(f"qulomb.simulator.{device}_feature_enabled", lambda: False)
    with pytest.raises(UnsupportedDeviceError, match=f"unsupported device: {device}"):
        Simulator(device=device, precision="unknown")


def test_cuda_is_rejected_as_unsupported_device_when_native_feature_is_off() -> None:
    from qulomb._native import cuda_feature_enabled

    if cuda_feature_enabled():
        pytest.skip("requires the feature-off native extension")
    with pytest.raises(UnsupportedDeviceError, match="unsupported device: cuda") as raised:
        Simulator(device="cuda", precision="f32")
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"


def test_cuda_without_driver_reports_unavailability_without_panicking(capfd, monkeypatch) -> None:
    import ctypes

    from qulomb._native import cuda_feature_enabled

    if sys.platform != "linux" or not cuda_feature_enabled():
        pytest.skip("requires a CUDA-enabled Linux extension")
    for library in ("libcuda.so.1", "libcuda.so"):
        try:
            ctypes.CDLL(library)
        except OSError:
            continue
        pytest.skip("requires a host without the CUDA driver library")

    monkeypatch.delenv("QULOMB_FORCE_CUDA_UNAVAILABLE", raising=False)
    circuit = CircuitBuilder(1).h(0).build()
    for precision in ("f32", "f64"):
        simulator = Simulator(device="cuda", precision=precision)
        with pytest.raises(DeviceUnavailableError) as raised:
            simulator.run(circuit)
        assert raised.value.error_code == "device_unavailable"
        assert "panicked at" not in capfd.readouterr().err


def test_feature_enabled_cuda_shots_keep_precision_and_availability_boundaries(monkeypatch) -> None:
    from qulomb._native import cuda_feature_enabled

    if not cuda_feature_enabled():
        pytest.skip("requires the CUDA-enabled native extension")

    circuit = CircuitBuilder(1, n_clbits=1).x(0).measure(0, 0).build()
    for precision in ("f32", "f64"):
        cuda = Simulator(device="cuda", precision=precision)
        assert cuda.run_shots(circuit, shots=1) == {1: 1}

    monkeypatch.setenv("QULOMB_FORCE_CUDA_UNAVAILABLE", "1")
    with pytest.raises(DeviceUnavailableError) as unavailable:
        Simulator(device="cuda", precision="f32")
    assert unavailable.value.error_code == "device_unavailable"
    assert unavailable.value.category == "device"
    assert unavailable.value.message == "device unavailable: cuda"


@pytest.mark.parametrize(
    "message",
    [
        "unsupported capability: cuda is supported only on linux",
        "unsupported capability: requested native operation is not supported on cuda",
    ],
)
def test_cuda_unsupported_mapping_is_a_public_capability_error(message: str) -> None:
    class NativeError(ValueError):
        error_code = "unsupported_capability"

    class RaisingNativeSimulator:
        def run(self, *_args: object) -> object:
            raise NativeError(message)

    sim = Simulator.__new__(Simulator)
    sim._precision = "f32"
    sim._native = RaisingNativeSimulator()

    with pytest.raises(UnsupportedCapabilityError) as raised:
        sim.run(CircuitBuilder(1).build())
    assert raised.value.error_code == "unsupported_capability"
    assert raised.value.category == "unsupported"
    assert raised.value.message == message


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (lambda: CircuitBuilder(0).build(), "n_qubits must be a positive integer"),
        (lambda: CircuitBuilder(True).build(), "n_qubits must be a positive integer"),
        (lambda: CircuitBuilder(1).x(1).build(), "qubit index out of range: 1"),
        (lambda: CircuitBuilder(2).x(True).build(), "qubit index must be an integer"),
        (lambda: CircuitBuilder(2).rz(0, True).build(), "rz angle must be a real number"),
        (lambda: CircuitBuilder(2).cz(0, 0).build(), "control and target must differ"),
        (lambda: CircuitBuilder(2).swap(1, 1).build(), "swap targets must differ"),
        (lambda: CircuitBuilder(1).rx(0, True).build(), "rx angle must be a real number"),
        (lambda: CircuitBuilder(1).ry(0, True).build(), "ry angle must be a real number"),
    ],
)
def test_invalid_circuit_inputs_raise_public_error(builder, message: str) -> None:
    with pytest.raises(InvalidCircuitError, match=message):
        builder()


def test_python_api_matches_reference_for_random_like_sequence() -> None:
    q_circuit = CircuitBuilder(2).h(0).rz(0, 0.37).cnot(0, 1).x(1).build()
    r_circuit = RefCircuit(2).h(0).rz(0, 0.37).cnot(0, 1).x(1)

    actual = Simulator(device="cpu").run(q_circuit).to_numpy()
    expected = RefSimulator().run(r_circuit)

    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "builder",
    [
        lambda c: c.rx(0, 0.37),
        lambda c: c.ry(0, 0.37),
        lambda c: c.rz(0, 0.37),
        lambda c: c.u2(0, 0.2, 0.3),
        lambda c: c.u3(0, 0.4, 0.5, 0.6),
    ],
)
def test_cpu_f64_parametric_gates_match_reference_f64_parameter_boundary(builder) -> None:
    actual = (
        Simulator(device="cpu", precision="f64").run(builder(CircuitBuilder(1)).build()).to_numpy()
    )
    expected = RefSimulator(precision="f64").run(builder(RefCircuit(1)))

    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (lambda c: c.y(0), np.array([0, 1j], dtype=np.complex64)),
        (lambda c: c.x(0).z(0), np.array([0, -1], dtype=np.complex64)),
        (lambda c: c.x(0).s(0), np.array([0, 1j], dtype=np.complex64)),
        (
            lambda c: c.x(0).t(0),
            np.array([0, (1 + 1j) / np.sqrt(2)], dtype=np.complex64),
        ),
        (lambda c: c.rx(0, np.pi), np.array([0, -1j], dtype=np.complex64)),
        (lambda c: c.ry(0, np.pi), np.array([0, 1], dtype=np.complex64)),
    ],
)
def test_python_api_supports_added_single_qubit_gates(builder, expected) -> None:
    state = Simulator(device="cpu").run(builder(CircuitBuilder(1)).build()).to_numpy()

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_python_api_supports_cz_and_swap() -> None:
    state = (
        Simulator(device="cpu").run(CircuitBuilder(2).x(0).cz(0, 1).swap(0, 1).build()).to_numpy()
    )

    np.testing.assert_allclose(state, np.array([0, 0, 1, 0], dtype=np.complex64))


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (
            lambda c: c.sqrtx(0),
            np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=np.complex64),
        ),
        (
            lambda c: c.sqrty(0),
            np.array([0.5 + 0.5j, 0.5 + 0.5j], dtype=np.complex64),
        ),
        (
            lambda c: c.x(0).u1(0, 0.7),
            np.array([0, np.exp(0.7j)], dtype=np.complex64),
        ),
        (
            lambda c: c.x(0).u2(0, 0.2, 0.3),
            np.array(
                [-np.exp(0.3j) / np.sqrt(2), np.exp(0.5j) / np.sqrt(2)],
                dtype=np.complex64,
            ),
        ),
        (
            lambda c: c.x(0).u3(0, 0.4, 0.5, 0.6),
            np.array(
                [
                    -np.exp(0.6j) * np.sin(0.2),
                    np.exp(1.1j) * np.cos(0.2),
                ],
                dtype=np.complex64,
            ),
        ),
    ],
)
def test_python_api_supports_v2_single_qubit_gates(builder, expected) -> None:
    state = Simulator(device="cpu").run(builder(CircuitBuilder(1)).build()).to_numpy()

    np.testing.assert_allclose(state, expected, atol=1e-5, rtol=1e-5)


def test_python_api_supports_toffoli() -> None:
    state = (
        Simulator(device="cpu").run(CircuitBuilder(3).x(0).x(1).toffoli(0, 1, 2).build()).to_numpy()
    )

    np.testing.assert_allclose(
        state,
        np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=np.complex64),
    )


def test_python_api_supports_order_preserving_unitary_matrix() -> None:
    matrix = np.array(
        [
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
        ],
        dtype=np.complex64,
    )
    state = (
        Simulator(device="cpu")
        .run(CircuitBuilder(2).x(0).unitary_matrix((1, 0), matrix).build())
        .to_numpy()
    )

    np.testing.assert_allclose(state, np.array([0, 0, 0, 1], dtype=np.complex64))


@pytest.mark.parametrize(("precision", "atol"), [("f32", 1e-6), ("f64", 1e-12)])
@pytest.mark.parametrize(("targets", "real_index"), [((2, 0), 6), ((3, 0, 2), 10)])
def test_complex_unitary_phase_and_position(
    precision: str, atol: float, targets: tuple[int, ...], real_index: int
) -> None:
    dtype = np.complex64 if precision == "f32" else np.complex128
    dim = 1 << len(targets)
    matrix = np.zeros((dim, dim), dtype=dtype)
    for col in range(dim):
        matrix[(col + 1) % dim, col] = 1j**col

    circuit = (
        CircuitBuilder(len(targets) + 1).x(1).h(targets[0]).unitary_matrix(targets, matrix).build()
    )
    state = Simulator(device="cpu", precision=precision).run(circuit).to_numpy()

    # With q1 set, columns 0 and 1 move to rows 1 and 2 with phases 1 and i.
    expected = np.zeros(2 * dim, dtype=np.complex128)
    expected[real_index], expected[3] = 1, 1j
    expected /= np.sqrt(2)
    assert state.dtype == dtype
    np.testing.assert_allclose(state, expected, atol=atol, rtol=0)


def test_python_api_preserves_complex128_unitary_for_f64_execution() -> None:
    angle = np.pi / 7
    matrix = np.array([[1, 0], [0, np.cos(angle) + 1j * np.sin(angle)]], dtype=np.complex128)

    state = (
        Simulator(device="cpu", precision="f64")
        .run(CircuitBuilder(1).x(0).unitary_matrix((0,), matrix).build())
        .to_numpy()
    )

    assert state.dtype == np.complex128
    np.testing.assert_allclose(
        state,
        np.array([0, np.cos(angle) + 1j * np.sin(angle)], dtype=np.complex128),
        atol=1e-14,
        rtol=1e-14,
    )


def test_internal_unfused_run_matches_default_fused_path_for_single_qubit_runs() -> None:
    circuit = (
        CircuitBuilder(3).h(0).rz(0, 0.37).x(2).ry(1, -0.41).cnot(0, 2).h(2).rz(2, 0.19).build()
    )

    fused = Simulator(device="cpu").run(circuit).to_numpy()
    unfused = Simulator(device="cpu")._run_unfused(circuit).to_numpy()
    reference = RefSimulator().run(
        RefCircuit(3).h(0).rz(0, 0.37).x(2).ry(1, -0.41).cnot(0, 2).h(2).rz(2, 0.19)
    )

    np.testing.assert_allclose(fused, unfused, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(fused, reference, atol=1e-5, rtol=1e-5)


def test_internal_unfused_run_keeps_unitary_and_multi_qubit_barriers_equivalent() -> None:
    one_qubit = np.array([[0, 1], [1, 0]], dtype=np.complex64)
    two_qubit = np.array(
        [
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
        ],
        dtype=np.complex64,
    )
    circuit = (
        CircuitBuilder(3)
        .h(0)
        .unitary_matrix((1,), one_qubit)
        .unitary_matrix((0, 1), two_qubit)
        .toffoli(0, 1, 2)
        .rz(2, -0.23)
        .build()
    )

    fused = Simulator(device="cpu").run(circuit).to_numpy()
    unfused = Simulator(device="cpu")._run_unfused(circuit).to_numpy()

    np.testing.assert_allclose(fused, unfused, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("builder", "message"),
    [
        (lambda: CircuitBuilder(3).toffoli(0, 0, 2).build(), "toffoli qubits must be distinct"),
        (
            lambda: CircuitBuilder(2).unitary_matrix((0, 0), np.eye(4, dtype=np.complex64)).build(),
            "unitary_matrix targets must differ",
        ),
        (
            lambda: CircuitBuilder(1).unitary_matrix((0,), np.eye(4, dtype=np.complex64)).build(),
            "unitary_matrix shape must be",
        ),
        (
            lambda: CircuitBuilder(1).unitary_matrix((0,), np.array([[1, 0], [0, np.nan]])).build(),
            "unitary_matrix values must be finite",
        ),
        (
            lambda: CircuitBuilder(1).unitary_matrix((0,), np.array([[1, 1], [0, 1]])).build(),
            "unitary_matrix must be unitary",
        ),
    ],
)
def test_python_api_rejects_invalid_v2_payloads(builder, message: str) -> None:
    with pytest.raises(InvalidCircuitError, match=message):
        builder()


def test_python_api_accepts_three_qubit_identity_unitary_at_construction() -> None:
    circuit = CircuitBuilder(3).unitary_matrix((0, 1, 2), np.eye(8, dtype=np.complex64)).build()
    assert isinstance(circuit, Circuit)


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_vulkan_requires_enabled_feature_and_exact_adapter(monkeypatch, precision) -> None:
    from qulomb._native import vulkan_feature_enabled

    if not vulkan_feature_enabled():
        with pytest.raises(UnsupportedDeviceError, match="unsupported device: vulkan"):
            Simulator(device="vulkan", precision=precision)
        return

    monkeypatch.delenv("QULOMB_VULKAN_ADAPTER", raising=False)
    simulator = Simulator(device="vulkan", precision=precision)
    circuit = CircuitBuilder(1).h(0).build()
    with pytest.raises(InvalidCircuitError):
        simulator.run(circuit, initial_state=2)
    with pytest.raises(DeviceUnavailableError):
        simulator.run(circuit)
    monkeypatch.setenv("QULOMB_VULKAN_ADAPTER", "nonexistent Vulkan adapter for test")
    with pytest.raises(DeviceUnavailableError):
        simulator.run(circuit)
