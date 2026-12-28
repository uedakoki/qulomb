import gc

import pytest
import qulomb
import qulomb._prepared_state as prepared_state_module
from qulomb import (
    CircuitBuilder,
    DeviceUnavailableError,
    ExecutionError,
    InvalidCircuitError,
    Simulator,
    UnsupportedCapabilityError,
)


class _PreparedNativeDouble:
    def __init__(self, *, error: BaseException | None = None) -> None:
        self.calls = 0
        self._error = error

    def single_term_z_expectation(
        self, z_qubits: list[int]
    ) -> tuple[list[float], float, int, int, int]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return [float(len(z_qubits))], 0.0, 4, 2, 16

    def multi_term_z_expectations(
        self, z_qubit_terms: list[list[int]]
    ) -> tuple[list[float], float, int, int, int]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return [float(len(term)) for term in z_qubit_terms], 0.0, 4 * len(z_qubit_terms), 2, 16

    def marginal_probabilities(self, subset: list[int]) -> tuple[list[float], float, int, int, int]:
        self.calls += 1
        if self._error is not None:
            raise self._error
        return [1.0], 0.0, 4, 1, 0


class _LifecycleNativeDouble:
    def __init__(self, *, close_error: BaseException | None = None) -> None:
        self.close_calls = 0
        self._close_error = close_error

    def close(self) -> None:
        self.close_calls += 1
        if self._close_error is not None:
            raise self._close_error


def test_private_prepared_state_reuses_snapshot_and_small_payloads() -> None:
    builder = CircuitBuilder(2).x(0)
    circuit = builder.build()
    prepared = Simulator(device="cpu")._prepare_state(circuit)
    builder.h(1)

    try:
        first = prepared._multi_term_z_expectations(((0,), (1,), (0,), (0, 1)))
        second = prepared._general_pauli_expectations(((("X", 0),), (("Z", 0),)))
        assert first[1:] == (0.0, 0, 1, 4 * 20)
        assert second[1:] == (0.0, 0, 1, 2 * 20)
        assert first[0] == pytest.approx((-1.0, 1.0, -1.0, -1.0))
        assert second[0] == pytest.approx((0.0, -1.0))
        accounting = prepared._accounting()
        assert accounting["estimated_readback_bytes"] == 6 * 4
        assert accounting["actual_readback_bytes"] == 6 * 4
    finally:
        prepared.close()


def test_private_prepared_state_marginal_probabilities_preserve_subset_order() -> None:
    circuit = CircuitBuilder(2).x(0).h(1).build()
    prepared = Simulator(device="cpu")._prepare_state(circuit)

    try:
        values = prepared._marginal_probabilities((1, 0))
        assert values[1:] == (0.0, 0, 1, 2 * 4)
        assert values[0] == pytest.approx((0.0, 0.0, 0.5, 0.5))

        empty = prepared._marginal_probabilities(())
        assert empty[0] == pytest.approx((1.0,))
        assert empty[1:] == (0.0, 0, 0, 0)

        accounting = prepared._accounting()
        assert accounting["estimated_readback_bytes"] == 5 * 4
        assert accounting["actual_readback_bytes"] == 5 * 4
    finally:
        prepared.close()


def test_private_prepared_state_marginal_probabilities_validate_subset() -> None:
    prepared = Simulator(device="cpu")._prepare_state(CircuitBuilder(2).build())
    before = prepared._accounting()
    try:
        with pytest.raises(InvalidCircuitError, match="non-negative"):
            prepared._marginal_probabilities((-1,))
        with pytest.raises(InvalidCircuitError, match="unique"):
            prepared._marginal_probabilities((0, 0))
        with pytest.raises(InvalidCircuitError, match="out of range"):
            prepared._marginal_probabilities((2,))
        assert prepared._accounting() == before
    finally:
        prepared.close()


def test_private_prepared_marginal_keeps_unstructured_index_validation() -> None:
    class InvalidIndex:
        def __index__(self) -> int:
            raise ValueError("cannot normalize this index")

    prepared = Simulator(device="cpu")._prepare_state(CircuitBuilder(2).build())
    before = prepared._accounting()
    try:
        with pytest.raises(InvalidCircuitError, match="must contain integer") as err:
            prepared._marginal_probabilities((InvalidIndex(),))  # type: ignore[arg-type]
        assert (err.value.error_code, err.value.category) == ("invalid_input", "invalid")
        with pytest.raises(TypeError):
            prepared._marginal_probabilities((0.5,))  # type: ignore[arg-type]
        with pytest.raises(InvalidCircuitError, match="out of range") as overflow:
            prepared._marginal_probabilities((1 << 80,))
        assert isinstance(overflow.value.__cause__, OverflowError)
        assert prepared._accounting() == before
    finally:
        prepared.close()


@pytest.mark.parametrize(
    ("code", "error_type", "expected_code", "category"),
    [
        (
            "unsupported_capability",
            UnsupportedCapabilityError,
            "unsupported_capability",
            "unsupported",
        ),
        ("resource_limit_exceeded", ExecutionError, "resource_limit_exceeded", "resource"),
        ("backend_execution_failed", ExecutionError, "backend_execution_failed", "runtime"),
        ("new_native_code", ExecutionError, "backend_execution_failed", "runtime"),
    ],
)
def test_private_prepared_marginal_translates_native_discriminators(
    code, error_type, expected_code, category
) -> None:
    error = ValueError("internal detail")
    error.error_code = code  # type: ignore[attr-defined]
    if code == "resource_limit_exceeded":
        error.requested_bytes = 64  # type: ignore[attr-defined]
        error.limit_bytes = 32  # type: ignore[attr-defined]
    native = _PreparedNativeDouble(error=error)
    prepared = prepared_state_module._PreparedState(native)  # type: ignore[arg-type]
    with pytest.raises(error_type) as err:
        prepared._marginal_probabilities((0,))
    assert (err.value.error_code, err.value.category) == (expected_code, category)
    assert "internal detail" not in str(err.value)
    assert err.value.__cause__ is error
    if code == "resource_limit_exceeded":
        assert (err.value.requested_bytes, err.value.limit_bytes) == (64, 32)
    assert native.calls == 1


def test_private_prepared_state_lifecycle_errors_are_invalid_input() -> None:
    prepared = Simulator(device="cpu")._prepare_state(CircuitBuilder(1).build())
    prepared.close()
    prepared.close()
    prepared.dispose()

    with pytest.raises(InvalidCircuitError, match="already disposed") as operation_error:
        prepared._single_term_z_expectation((0,))
    assert operation_error.value.error_code == "invalid_input"

    with pytest.raises(InvalidCircuitError, match="already disposed") as accounting_error:
        prepared._accounting()
    assert accounting_error.value.error_code == "invalid_input"


def test_private_prepared_state_context_manager_closes_normally() -> None:
    native = _LifecycleNativeDouble()
    prepared = prepared_state_module._PreparedState(native)  # type: ignore[arg-type]

    with prepared:
        pass

    assert native.close_calls == 1


def test_private_prepared_state_cleanup_does_not_mask_primary_exception() -> None:
    close_error = RuntimeError("cleanup failed")
    close_error.error_code = "backend_execution_failed"  # type: ignore[attr-defined]
    native = _LifecycleNativeDouble(close_error=close_error)
    prepared = prepared_state_module._PreparedState(native)  # type: ignore[arg-type]
    primary = LookupError("primary failure")

    with (
        pytest.raises(LookupError, match="primary failure") as raised,
        prepared,
    ):
        raise primary

    assert raised.value is primary
    assert native.close_calls == 1


def test_private_prepared_state_finalizer_is_best_effort() -> None:
    close_error = RuntimeError("cleanup failed")
    close_error.error_code = "backend_execution_failed"  # type: ignore[attr-defined]
    native = _LifecycleNativeDouble(close_error=close_error)
    prepared = prepared_state_module._PreparedState(native)  # type: ignore[arg-type]

    del prepared
    gc.collect()

    assert native.close_calls == 1


def test_prepared_bridge_errors_preserve_payload_validation_and_public_boundary() -> None:
    prepared = Simulator(device="cpu")._prepare_state(CircuitBuilder(1).build())
    before = prepared._accounting()
    try:
        with pytest.raises(InvalidCircuitError, match="qubit index out of range"):
            prepared._multi_term_z_expectations(((2,),))
        with pytest.raises(UnsupportedCapabilityError, match="only X, Y, and Z"):
            prepared._general_pauli_expectations(((("I", 0),),))
        assert prepared._accounting() == before
        assert not hasattr(qulomb, "NativePreparedState")
        assert not hasattr(qulomb, "PreparedState")
    finally:
        prepared.close()


def test_prepared_metal_reduction_uses_one_direct_native_dispatch() -> None:
    native = _PreparedNativeDouble()
    prepared = prepared_state_module._PreparedState(native, metal_n_qubits=2)  # type: ignore[arg-type]

    assert prepared._single_term_z_expectation((0,))[0] == 1.0
    assert native.calls == 1
    assert prepared._multi_term_z_expectations(((0,), (1,)))[0] == (1.0, 1.0)
    assert native.calls == 2


@pytest.mark.parametrize("terms", [(), ((True,), (1,)), ((0, 0), (1,)), ((2,), (1,)), ((0,),)])
def test_prepared_metal_reduction_rejects_invalid_terms_before_dispatch(terms) -> None:
    native = _PreparedNativeDouble()
    prepared = prepared_state_module._PreparedState(native, metal_n_qubits=2)  # type: ignore[arg-type]
    with pytest.raises(InvalidCircuitError) as raised:
        prepared._multi_term_z_expectations(terms)
    assert raised.value.error_code == "invalid_input"
    assert native.calls == 0


def test_prepared_metal_dispatch_failure_is_not_retried() -> None:
    error = RuntimeError("device unavailable: metal")
    error.error_code = "device_unavailable"  # type: ignore[attr-defined]
    native = _PreparedNativeDouble(error=error)
    prepared = prepared_state_module._PreparedState(native, metal_n_qubits=2)  # type: ignore[arg-type]

    with pytest.raises(DeviceUnavailableError) as exc_info:
        prepared._multi_term_z_expectations(((0,), (1,)))

    assert exc_info.value.error_code == "device_unavailable"
    assert native.calls == 1
