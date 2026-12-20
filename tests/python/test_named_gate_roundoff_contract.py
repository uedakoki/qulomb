"""Independent bounded oracle for the raw public statevector result."""

import os
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np
import pytest
from qulomb import CircuitBuilder, InvalidCircuitError, Simulator

C = tuple[Decimal, Decimal]
Gate = tuple[str, int, tuple[float, ...]]
ZERO = Decimal(0)
ONE = Decimal(1)


def _mul(a: C, b: C) -> C:
    return a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def _add(a: C, b: C) -> C:
    return a[0] + b[0], a[1] + b[1]


def _phase(angle: Decimal) -> C:
    # All angles used here have |angle|<=1. The first omitted Taylor term
    # after the 50 iterations is below 1/102!, even before using that bound.
    assert abs(angle) <= 1
    sq = -(angle * angle)
    cosine, sine = ONE, angle
    cs, si = cosine, sine
    for j in range(1, 51):
        cs *= sq / ((2 * j - 1) * (2 * j))
        si *= sq / ((2 * j) * (2 * j + 1))
        cosine += cs
        sine += si
    return cosine, sine


@lru_cache(maxsize=32)
def _matrix(precision: int, name: str, angles: tuple[float, ...]) -> tuple[C, C, C, C]:
    # Cache is keyed by the oracle precision, so the cross-check below
    # really recomputes coefficients rather than recycling rounded values.
    with localcontext() as ctx:
        ctx.prec = precision
        theta, *rest = map(Decimal.from_float, angles)
        c, s = _phase(theta / 2)
        z = (ZERO, ZERO)
        one = (ONE, ZERO)
        if name == "rx":
            return (c, ZERO), (ZERO, -s), (ZERO, -s), (c, ZERO)
        if name == "ry":
            return (c, ZERO), (-s, ZERO), (s, ZERO), (c, ZERO)
        if name == "rz":
            return (c, -s), z, z, (c, s)
        if name == "u1":
            return one, z, z, _phase(theta)
        assert name == "u3"
        p, q = map(_phase, rest)
        # Derive entries from U3 = (phase on output) RY (phase on input).
        return (c, ZERO), _mul((-s, ZERO), q), _mul(p, (s, ZERO)), _mul(p, _mul((c, ZERO), q))


def _oracle(gates: list[Gate], initial: np.ndarray, precision: int) -> np.ndarray:
    with localcontext() as ctx:
        ctx.prec = precision
        state = [
            (Decimal.from_float(float(z.real)), Decimal.from_float(float(z.imag))) for z in initial
        ]
        for name, target, angles in gates:
            if name == "global_phase":
                phase = _phase(Decimal.from_float(angles[0]))
                state = [_mul(phase, value) for value in state]
                continue
            if name == "cnot":
                state = [
                    state[i ^ (((i >> target) & 1) << int(angles[0]))] for i in range(len(state))
                ]
                continue
            m = _matrix(precision, name, angles)
            mask = 1 << target
            before = state
            state = []
            for i in range(len(before)):
                row = 2 * int(bool(i & mask))
                state.append(
                    _add(_mul(m[row], before[i & ~mask]), _mul(m[row + 1], before[i | mask]))
                )
        return np.array([complex(float(r), float(i)) for r, i in state])


def _circuit(repetition: int) -> list[Gate]:
    block = [
        ("rx", 1, (0.125,)),
        ("ry", 0, (-0.375,)),
        ("u3", 3, (0.25, 0.5, -0.75)),
        ("ry", 2, (0.3125,)),
        ("rx", 0, (0.1875,)),
    ]
    return [
        *block * repetition,
        ("rz", 2, (0.5625,)),
        ("u1", 0, (-0.875,)),
        ("cnot", 0, (3.0,)),
        ("u3", 2, (0.1875, -0.3125, 0.25)),
        ("ry", 0, (0.4375,)),
    ]


@pytest.mark.parametrize(
    ("device", "precision"),
    [
        ("cpu", "f32"),
        ("cpu", "f64"),
        ("cuda", "f32"),
        pytest.param("metal", "f32", marks=pytest.mark.requires_metal),
    ],
    ids=["cpu-f32", "cpu-f64", "cuda-f32", "metal-f32"],
)
def test_named_gate_sequence_preserves_raw_complex_result(device: str, precision: str) -> None:
    if device == "cuda":
        from qulomb._native import cuda_feature_enabled

        if not cuda_feature_enabled():
            if os.environ.get("QULOMB_CUDA_HOST_EVIDENCE") == "1":
                pytest.fail("required CUDA extension is unavailable")
            pytest.skip("requires the CUDA extension")
    simulator = Simulator(device=device, precision=precision)
    dtype = np.complex64 if precision == "f32" else np.complex128
    initial = np.zeros(16, dtype=dtype)
    initial[1], initial[10] = 0.5 + 0.5j, -0.5 + 0.5j
    before = initial.copy()

    for repetition in (2, 33):
        gates = _circuit(repetition)
        expected = _oracle(gates, initial, 80)
        np.testing.assert_array_equal(expected, _oracle(gates, initial, 100))
        builder = CircuitBuilder(4, 0)
        for name, target, parameters in gates:
            if name == "cnot":
                builder.cnot(target, int(parameters[0]))
            else:
                getattr(builder, name)(target, *parameters)
        circuit = builder.build()
        # Fixed-example tolerances, not the general cumulative error theorem.
        tolerance = 1.2e-5 if precision == "f32" else 5e-13
        for run in (simulator.run, simulator._run_unfused):
            observed = run(circuit, initial).to_numpy()
            assert observed.dtype == dtype
            assert np.all(np.isfinite(observed))
            np.testing.assert_allclose(observed, expected, atol=tolerance, rtol=0.0)
        np.testing.assert_array_equal(initial, before)

    # A norm-only oracle would miss this unitary change.
    wrong = _circuit(33)
    wrong[0] = ("rx", 1, (-0.125,))
    assert np.max(np.abs(_oracle(wrong, initial, 80) - expected)) > 0.01


@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_cpu_warm_plan_preserves_current_state_and_noncommuting_order(precision: str) -> None:
    gates: list[Gate] = [
        ("rx", 0, (0.75,)),
        ("ry", 0, (0.625,)),
        ("cnot", 0, (1.0,)),
        ("global_phase", 0, (0.25,)),
        ("u1", 1, (-0.375,)),
    ]

    def build(program: list[Gate]):
        builder = CircuitBuilder(2, 0)
        for name, target, args in program:
            if name == "global_phase":
                builder.global_phase(args[0])
            elif name == "cnot":
                builder.cnot(target, int(args[0]))
            else:
                getattr(builder, name)(target, *args)
        return builder.build()

    run = Simulator(device="cpu", precision=precision).run
    dtype = np.complex64 if precision == "f32" else np.complex128
    first = np.array([0, 1, 0, 0], dtype=dtype)
    second = np.array([0, 0, 1j, 0], dtype=dtype)
    tolerance = 2e-6 if precision == "f32" else 3e-15
    circuit = build(gates)
    first_expected = _oracle(gates, first, 80)
    retained = run(circuit, first)
    np.testing.assert_allclose(retained.to_numpy(), first_expected, atol=tolerance, rtol=0)
    with pytest.raises(InvalidCircuitError):
        run(circuit, np.zeros_like(first))
    np.testing.assert_allclose(
        run(circuit, second).to_numpy(), _oracle(gates, second, 80), atol=tolerance, rtol=0
    )
    np.testing.assert_allclose(
        run(circuit, first).to_numpy(), first_expected, atol=tolerance, rtol=0
    )
    np.testing.assert_allclose(retained.to_numpy(), first_expected, atol=tolerance, rtol=0)

    # Same accepted gates and factors, but reversing the noncommuting pair
    # must change the complete public complex vector, not just an internal trace.
    reversed_pair = [gates[1], gates[0], *gates[2:]]
    wrong = run(build(reversed_pair), first).to_numpy()
    np.testing.assert_allclose(wrong, _oracle(reversed_pair, first, 80), atol=tolerance, rtol=0)
    assert np.max(np.abs(wrong - first_expected)) > 0.1
