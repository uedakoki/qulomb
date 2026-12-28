"""Finite CPU observations with a separately supplied native extension."""

# ruff: noqa: E402, S101  # Isolate the supplied extension and require active assertions.
import sys
from collections.abc import Callable, Iterable
from enum import Enum
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
    raise SystemExit("run with -I -B and assertions enabled")
root = Path(__file__).resolve().parents[2]
runtime = Path(sys.argv[1]).resolve()
sys.path[:0] = [str(runtime), str(root / "python")]

import numpy as np
import qulomb._native as native
import qulomb_quri as api
from qulomb_quri import _estimator_execution as execution
from qulomb_quri.estimator import estimate_with_internal_acceleration
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import PAULI_IDENTITY, Operator, PauliLabel, pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState, QuantumStateVector

assert Path(api.__file__).resolve().parent == root / "python/qulomb_quri"
assert Path(native.__file__).parent == runtime / "qulomb"
print("CPU extension", sha256(Path(native.__file__).read_bytes()).hexdigest())
print("Python", sys.version)
for package in ("quri-parts-core", "quri-parts-circuit", "quri-parts-rust"):
    print(package, version(package))


def rejects[T: Exception](kind: type[T], call: Callable[[], object], fragment: str) -> T:
    """Return the original exception so callers can verify its identity."""
    try:
        call()
    except kind as exc:
        assert fragment in str(exc), repr(exc)
        return exc
    raise AssertionError(f"expected {kind} containing {fragment}")


z0, z1, yz = map(pauli_label, ("Z0", "Z1", "Y0 Z1"))
zero = GeneralCircuitQuantumState(2)
a, b, conjugate = (
    QuantumStateVector(2, vector=v)
    for v in ([0.6, 0.8j, 0, 0], [0.6, 0, 0.8j, 0], [0.6, -0.8j, 0, 0])
)
diagonal = Operator({z0: 1, z1: 2j})
mixed = Operator({yz: 1, PAULI_IDENTITY: 3, z0: 2j})


def exact(precision: str) -> tuple[float, ...]:
    """Follow both basis orders on the retained handle and check public scores."""
    config = dict(device="cpu", precision=precision)
    tol = 2e-6 if precision == "f32" else 2e-14

    def check(result: api.ExactEstimate, expected: complex) -> complex:
        assert isinstance(result, api.ExactEstimate) and result.error == 0
        np.testing.assert_allclose(result.value, expected, rtol=0, atol=tol)
        return result.value

    with api.create_vector_estimator(**config) as base:
        # Non-unit real and imaginary components make the f32 cast observable.
        value = check(base(z0, a), -0.28)
        owner = base._cached_prepared
        assert owner is not None and base._cached_state is a
        first = owner._marginal_probabilities((0, 1))[0]
        reverse = owner._marginal_probabilities((1, 0))[0]
        np.testing.assert_allclose(first, [0.36, 0.64, 0, 0], rtol=0, atol=tol)
        assert reverse == (first[0], first[2], first[1], first[3])
        assert value == first[0] - first[1]
        before = owner._accounting()
        rejects(ValueError, lambda: owner._marginal_probabilities((0, 0, -1)), "unique")
        assert owner._accounting() == before
        check(base(diagonal, a), -0.28 + 2j)
        check(base(mixed, a), 3.96 - 0.56j)
        assert base._cached_prepared is owner
        # A width refusal precedes replacement.
        rejects(
            api.OperatorConversionError,
            lambda: base(pauli_label("Z2"), b),
            "outside the valid range",
        )
        assert base._cached_state is a and base._cached_prepared is owner
        rows = [base(mixed, state) for state in (a, b, conjugate, zero)]
        expected = [3.96 - 0.56j, 3 + 2j, 2.04 - 0.56j, 3 + 2j]
        values = [check(r, v) for r, v in zip(rows, expected, strict=True)]
        assert base._cached_state is zero and base._cached_prepared is not owner
        check(base(Operator(), a), 0)
        assert base._cached_prepared is None and base._cached_state is None
    rejects(api.BackendContractError, lambda: base(z0, a), "closed")

    single = api.create_vector_overlap_estimator(**config)
    weighted = api.create_vector_overlap_weighted_sum_estimator(**config)
    # |<conj(a)|a>|² = (9/25 - 16/25)². A bilinear dot would return one.
    check(single(a, conjugate), 49 / 625)
    check(single(a, b), 81 / 625)
    check(single(a, zero), 9 / 25)
    pair = check(weighted([a, a], [conjugate, b], [1, 2j]), (49 + 162j) / 625)
    check(weighted([], [], []), 0)
    rejects(ValueError, lambda: weighted([object()], [], []), "same length")
    rejects(
        ValueError,
        lambda: weighted([a, object()], [QuantumStateVector(1), b], [0, 1]),
        "qubit counts must match",
    )
    rejects(api.UnsupportedStateError, lambda: single(object(), a), "supported")

    print(precision, "retained bins", first, reverse, "mixed", values, "overlap", pair)
    return first


def concurrent() -> None:
    """Observe both public factories, including failures during iteration."""
    left, right = QuantumCircuit(2), QuantumCircuit(2)
    left.add_X_gate(0)
    right.add_X_gate(1)
    sampler = api.create_concurrent_vector_sampler(device="cpu", seed=7)
    assert sampler([(left, 4), (right, 3), (left, 2)]) == [{1: 4}, {2: 3}, {1: 2}]
    states = api.create_concurrent_vector_state_sampler(device="cpu", seed=7)
    one, two = (GeneralCircuitQuantumState(2, c) for c in (left, right))
    assert states([(two, 2), (one, 3), (two, 4)]) == [{2: 2}, {1: 3}, {2: 4}]
    failure = RuntimeError("iterator failed")

    def interrupted() -> Iterable[tuple[GeneralCircuitQuantumState, int]]:
        yield one, 1
        raise failure

    assert rejects(RuntimeError, lambda: states(interrupted()), "iterator") is failure
    rejects(ValueError, lambda: states([(one, 1), (two,), (one, -1)]), "unpack")

    def jobs() -> Iterable[tuple[QuantumCircuit, int]]:
        yield left, 4
        yield right, -1
        raise AssertionError("pulled after an invalid request")

    rejects(ValueError, lambda: sampler(jobs()), "shots")


def response() -> None:
    """Inject only the prepared owner's replies, including cleanup failure."""
    with api.create_vector_estimator(device="cpu") as base:
        base(mixed, a)
        owner = base._cached_prepared
        assert owner is not None
        primary = RuntimeError("first failure")
        with (
            patch.object(type(owner), "_general_pauli_expectations", side_effect=primary),
            patch.object(type(owner), "close", side_effect=RuntimeError("cleanup")) as close,
        ):
            assert rejects(RuntimeError, lambda: base(mixed, a), "first") is primary
            close.assert_called_once_with()
        assert base._cached_prepared is None and base._cached_state is None
        owner.close()
        for scores, fragment in (((1, 2), "count"), ((1, float("nan"), 3), "non-finite")):
            base(z0, a)
            with patch.object(
                type(owner), "_general_pauli_expectations", return_value=(scores, 0, 0, 0, 0)
            ):
                rejects(api.BackendContractError, lambda: base(mixed, a), fragment)
            assert base._cached_prepared is None and base._cached_state is None


def grouped() -> None:
    """Compare internal readbacks with the public result on the same input."""
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_Sdag_gate(0)
    circuit.add_H_gate(1)
    circuit.add_Z_gate(1)  # X1 = -1, so omitting it flips both X1 and Y0 X1.
    state = GeneralCircuitQuantumState(2, circuit)
    y, x, yx = map(pauli_label, ("Y0", "X1", "Y0 X1"))
    identity = Enum("Identity", "I")
    repeated = (*y, (1, identity.I))
    op = {y: 2j, PAULI_IDENTITY: 3, x: 5, yx: -3j, repeated: 7, z1: 11}
    rotation = QuantumCircuit(2)
    rotation.add_Sdag_gate(0)
    rotation.add_H_gate(0)
    rotation.add_H_gate(1)

    def group(basis: QuantumCircuit, keys: dict[PauliLabel, set[int]]) -> SimpleNamespace:
        def factory(requested: PauliLabel) -> Callable[[int], int]:
            positive = keys[requested]
            return lambda i: 1 if i in positive else -1

        return SimpleNamespace(
            pauli_set=tuple(keys), measurement_circuit=basis, pauli_reconstructor_factory=factory
        )

    # The first group sees q1 uniformly. The second returns index 3.
    first = group(QuantumCircuit(2), {z1: {0, 1}})
    second = group(rotation, {x: {1}, yx: {3}, y: {2}})
    with api.create_vector_estimator(device="cpu", precision="f64") as base:
        expected = base(op, state)
    np.testing.assert_allclose(expected.value, -9 - 5j, atol=1e-13, rtol=0)

    def run(mode: str) -> execution.InternalAccelerationEstimate:
        return estimate_with_internal_acceleration(
            op, state, device="cpu", precision="f64", capability=mode
        )

    for prefix in ("same_state_pauli", "hamiltonian"):
        with patch.object(
            execution, "bitwise_commuting_pauli_measurement", return_value=[first, second]
        ) as request:
            for mode in ("per_term", "grouped"):
                result = run(f"{prefix}_{mode}_readback")
                np.testing.assert_allclose(
                    result.term_expectations, [-1, 1, -1, 1, -1, 0], atol=1e-13, rtol=0
                )
                np.testing.assert_allclose(result.value, expected.value, atol=1e-13, rtol=0)
            request.assert_called_once_with(Operator({y: 1, x: 1, yx: 1, z1: 1}))
            request.return_value = [second]
            rejects(
                api.UnsupportedOperatorError,
                lambda prefix=prefix: run(f"{prefix}_grouped_readback"),
                "cover",
            )


concurrent()
response()
grouped()
assert exact("f32") != exact("f64")
