import pickle

from qulomb_quri import (
    BackendContractError,
    CircuitConversionError,
    OperatorConversionError,
    SamplerInputError,
    UnsupportedGateError,
    UnsupportedOperatorError,
    UnsupportedStateError,
)


def test_adapter_error_types_are_exported() -> None:
    assert issubclass(BackendContractError, RuntimeError)
    assert issubclass(UnsupportedGateError, CircuitConversionError)
    assert issubclass(UnsupportedOperatorError, OperatorConversionError)
    assert issubclass(SamplerInputError, ValueError)
    assert issubclass(UnsupportedStateError, TypeError)


def test_adapter_errors_expose_stable_metadata() -> None:
    assert CircuitConversionError("bad").error_code == "invalid_input"
    assert CircuitConversionError("bad").category == "invalid"
    assert UnsupportedGateError("unsupported").error_code == "unsupported_capability"
    assert UnsupportedOperatorError("unsupported").category == "unsupported"
    assert SamplerInputError("bad").message == "bad"
    assert BackendContractError("backend").error_code == "backend_execution_failed"
    normalized = CircuitConversionError("bad", error_code="bogus")
    assert normalized.error_code == "invalid_input"
    assert normalized.category == "invalid"


def test_adapter_errors_keep_builtin_constructor_and_pickle_contract() -> None:
    error_types = [
        BackendContractError,
        CircuitConversionError,
        UnsupportedGateError,
        OperatorConversionError,
        SamplerInputError,
        UnsupportedOperatorError,
        UnsupportedStateError,
    ]
    for error_type in error_types:
        for args in [(), ("message",), ("first", "second")]:
            error = error_type(*args)
            assert error.args == args
            restored = pickle.loads(pickle.dumps(error))
            assert restored.args == args
            assert restored.error_code == error.error_code


def test_adapter_error_pickle_round_trip_uses_the_same_canonical_boundary() -> None:
    error = BackendContractError(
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


def test_adapter_capability_error_pickle_preserves_optional_code() -> None:
    error = UnsupportedGateError("unsupported", capability_code="gate_code")

    restored = pickle.loads(pickle.dumps(error))

    assert restored.capability_code == "gate_code"


def test_adapter_error_pickle_reduction_is_constructor_plus_allowlisted_state() -> None:
    error = UnsupportedGateError("unsupported", capability_code="known")
    error.backend_raw = object()  # type: ignore[attr-defined]

    error_type, args, state = error.__reduce_ex__(pickle.DEFAULT_PROTOCOL)

    assert error_type is UnsupportedGateError
    assert args == ("unsupported",)
    assert state == {
        "message": "unsupported",
        "error_code": "unsupported_capability",
        "category": "unsupported",
        "requested_bytes": None,
        "limit_bytes": None,
        "capability_code": "known",
    }
