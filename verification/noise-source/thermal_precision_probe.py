"""Separate thermal Choi construction, factorization, storage and execution."""

import hashlib
import inspect
import json
from fractions import Fraction as Q
from importlib.metadata import version
from itertools import pairwise
from typing import SupportsFloat
from unittest.mock import patch

import numpy as np
import numpy.typing as npt
from qulomb import Simulator
from qulomb_quri import _density_noise as adapter
from qulomb_quri import (
    convert_circuit,
    create_density_matrix_estimator,
    create_density_matrix_ideal_state_sampler,
)
from qulomb_quri.errors import CircuitConversionError
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import GateIntervalNoise, KrausNoise, NoiseModel
from quri_parts.circuit.noise import noise_instruction as upstream
from quri_parts.core.operator import PAULI_IDENTITY, pauli_label
from quri_parts.core.state import QuantumStateVector

type Matrix = tuple[tuple[Q, ...], ...]
type Vector = tuple[Q, ...]

PARAMETER_SETS = {
    "thermal": (1.7, 2.9, 0.4, 0.23),
    "zero_time": (1.7, 2.9, 0.0, 0.23),
    "max_coherence": (1.25, 2.5, 0.625, 0.0),
    "nonzero_excited": (0.75, 0.6, 0.225, 0.7),
}
PAULI = tuple(((axis, 0),) for axis in ("X", "Y", "Z"))


def _require(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def _check_sources() -> dict[str, str]:
    functions = (
        upstream.ThermalRelaxationNoise,
        adapter._kraus_payload,
        adapter._kraus_operators,
        adapter._materialize_noise_plan,
        adapter._plan_noise_model,
        Simulator._run_density_matrix,
    )
    fingerprints = (
        "8de78e014285c32ee5a781c76c07e1dd63eda48ba662d44491f521e9f41556f7",
        "94b27c894a09bb3f0f07fd432cb46202a7b54313c2fb4ccfb30a928570685d00",
        "91beb70d470a8e8dcc2fbf6c823d20d7fa1dc04cc333c7373e22f9597eada4d0",
        "a1394d4a6146edfe802e27f76b9f3dd00107c75b163fc68e18f8e2ae2897a814",
        "3fd54d23dfe42f581b30d70fece301ccf8f5660fa00c1a60bd2725d8ddabd0d1",
        "b90d9fdacf0d8db08acb8bb3df7b30e4032b9947b0323b7763988003f08462e0",
    )
    locked = dict(zip(functions, fingerprints, strict=True))
    actual = {f.__name__: hashlib.sha256(inspect.getsource(f).encode()).hexdigest() for f in locked}
    _require(
        actual == {f.__name__: expected for f, expected in locked.items()},
        "re-audit actual generator/adapter",
    )
    return actual


def _rational(value: SupportsFloat) -> Q:
    return Q.from_float(float(value))


def _choi_to_transfer(choi: Matrix) -> Matrix:
    # (row,column) vector convention for rho; tensor order in Choi is
    # input, then output. This does not use the live application algorithm.
    return tuple(
        tuple(choi[2 * i + a][2 * j + b] for i in range(2) for j in range(2))
        for a in range(2)
        for b in range(2)
    )


def _reconstruct_choi(operators: npt.NDArray, precision: str) -> Matrix:
    a = np.asarray(operators)
    _require(bool(np.all(a.imag == 0)), "real thermal factors expected")
    re = np.asarray(a.real, dtype=np.float32 if precision == "f32" else np.float64)
    vectors = [tuple(_rational(x) for x in op.T.reshape(-1)) for op in re]
    return tuple(tuple(sum(v[i] * v[j] for v in vectors) for j in range(4)) for i in range(4))


def _gram(choi: Matrix) -> Matrix:
    return tuple(
        tuple(choi[2 * i][2 * j] + choi[2 * i + 1][2 * j + 1] for j in range(2)) for i in range(2)
    )


def _expneg(x: Q) -> tuple[Q, Q]:
    """Dyadic point with a rational bound via alternating tails on [0,1]."""
    _require(0 <= x <= 1, "alternating exp enclosure domain")
    total = term = Q(1)
    for k in range(1, 35):
        term *= -x / k
        total += term
    low, high = total - abs(term) * x / 35, total
    unit = 2**100
    point = Q((low * unit).__floor__(), unit)
    return point, high - point


def _exact_choi(t1: float, t2: float, time: float, e: float) -> tuple[Matrix, Q, Q, Q, Q]:
    t1, t2, time, e = map(_rational, (t1, t2, time, e))
    survival, d_survival = _expneg(time / t1)
    c, d_c = _expneg(time / t2)
    p = 1 - survival
    a, b = e * p, (1 - e) * p
    return (
        ((1 - a, 0, 0, c), (0, a, 0, 0), (0, 0, b, 0), (c, 0, 0, 1 - b)),
        max(d_survival, d_c),
        p,
        c,
        e,
    )


def _mv(matrix: Matrix, vector: Vector) -> Vector:
    return tuple(sum(a * b for a, b in zip(row, vector, strict=True)) for row in matrix)


def _exact_run(choi: Matrix, repetitions: int) -> Vector:
    # psi = (0.5+0.5i, 0.5-0.5i), chosen independently: trace=1, Y=-1.
    r = (Q(1, 2), Q(0), Q(0), Q(1, 2))
    i = (Q(0), Q(1, 2), Q(-1, 2), Q(0))
    t = _choi_to_transfer(choi)
    for _ in range(repetitions):
        r, i = _mv(t, r), _mv(t, i)
    return (r[0] + r[3], r[1] + r[2], i[2] - i[1], r[0] - r[3])


def _column_norm(t: Matrix) -> Q:
    return max(sum(abs(x) for x in column) for column in zip(*t, strict=True))


def _diff_rows(a: Matrix, b: Matrix) -> Matrix:
    return tuple(tuple(x - y for x, y in zip(p, q, strict=True)) for p, q in zip(a, b, strict=True))


def _repeat_bound(a: Matrix, b: Matrix, n: int) -> Q:
    """Compute exact recurrence across the full vector of amplitudes of rho."""
    at, bt = _choi_to_transfer(a), _choi_to_transfer(b)
    disturbance = _column_norm(_diff_rows(at, bt))
    ar, br = _column_norm(at), _column_norm(bt)
    budget, ref = Q(0), Q(1)
    for _ in range(n):
        budget = ar * budget + disturbance * ref
        ref *= br
    return budget


def _long_trace_interval(choi: Matrix, repetitions: int) -> tuple[Q, Q]:
    """A bounded-width dyadic reference; does not call any simulator."""
    t = _choi_to_transfer(choi)
    r = _column_norm(t)
    vector = (Q(1, 2), Q(0), Q(0), Q(1, 2))
    grid = 2**128
    error = Q(0)
    for _ in range(repetitions):
        vector = tuple(Q((x * grid).__floor__(), grid) for x in _mv(t, vector))
        # A directed bracket using the L1 recurrence with fixed coefficients:
        # 4 separately rounded cells, plus a single upward enclosure for budget.
        error = Q((r * error * grid + 4).__ceil__(), grid)
    magnitude = vector[0] + vector[3]
    return magnitude - error, magnitude + error


def _diagnostics(
    name: str, args: tuple[float, float, float, float], steps: tuple[int, ...]
) -> None:
    saved = []
    eigh = upstream.la.eigh

    def record_choi(array: npt.NDArray[np.float64]) -> tuple[npt.NDArray, npt.NDArray]:
        saved.append(np.array(array, copy=True))
        return eigh(array)

    with patch.object(upstream.la, "eigh", record_choi):
        noise = upstream.ThermalRelaxationNoise(*args)
    (observed_choi,) = saved
    material = tuple(tuple(_rational(e) for e in row) for row in observed_choi)
    intended, exp_radius, p, c, e = _exact_choi(*args)
    _require(exp_radius < Q(1, 2**98), "exp enclosure")
    _require(_gram(intended) == ((1, 0), (0, 1)), "ideal generator must be TP")
    core_choi = _reconstruct_choi(np.asarray(noise.kraus_operators), "f64")
    if name == "thermal":
        # A finite, exact-payload-only prediction, not another native 4096 run.
        # eps is the sum of the existing binary64 rtol/atol at true reference 1.
        tol = 2 * _rational(1e-12)
        for n in (3200, 4096):
            lo, hi = _long_trace_interval(core_choi, n)
            expected = 1 - tol <= lo and hi <= 1 + tol
            excluded = hi < 1 - tol or lo > 1 + tol
            result = (
                "below readback budget"
                if expected
                else "exceeds readback budget"
                if excluded
                else "inconclusive"
            )
            print(
                json.dumps(
                    {
                        "case": name,
                        "n": n,
                        "oracle_only": True,
                        "trace_defect_interval": [float(lo - 1), float(hi - 1)],
                        "exact_trace_defect_interval": [str(lo - 1), str(hi - 1)],
                        "trace_interval_radius": float((hi - lo) / 2),
                        "relative_to_existing_readback_budget": result,
                    }
                )
            )

    for precision in ("f64", "f32"):
        choi = _reconstruct_choi(np.asarray(noise.kraus_operators), precision)
        print(
            json.dumps(
                {
                    "case": name,
                    "precision": precision,
                    "choi-partial-trace-error": [
                        [float(_gram(material)[i][j] - (i == j)) for j in range(2)]
                        for i in range(2)
                    ],
                    "payload-partial-trace-error": [
                        [float(_gram(choi)[i][j] - (i == j)) for j in range(2)] for i in range(2)
                    ],
                }
            )
        )
        for n in steps:
            quri = QuantumCircuit(1)
            for _ in range(n):
                quri.add_Identity_gate(0)
            model = NoiseModel([GateIntervalNoise([noise], 1)])
            plan = adapter._plan_noise_model(model, quri, qubit_count=1, precision=precision)
            actions, budget = adapter._materialize_noise_plan(plan)
            _require(
                tuple((boundary, targets) for boundary, targets, _ in actions) == ((0, (0,)),) * n,
                "exactly n ordered applications at the elided Identity boundary",
            )
            _require(
                all(np.array_equal(m, noise.kraus_operators) for _, _, m in actions),
                "materialization must preserve upstream coefficient and operator order",
            )
            _require(
                _reconstruct_choi(actions[0][2], precision) == choi, "actual native input payload"
            )
            v = np.array(
                [0.5 + 0.5j, 0.5 - 0.5j],
                dtype=np.complex64 if precision == "f32" else np.complex128,
            )
            diagonal, paulis, trace = Simulator._run_density_matrix(
                convert_circuit(quri),
                device="cpu",
                precision=precision,
                initial_state=v,
                channel_applications=actions,
                probabilities=True,
                pauli_terms=PAULI,
                adapter_owned_bytes=budget,
            )
            if diagonal is None:
                raise AssertionError("native density probability readback missing")
            if n == steps[1]:
                state = QuantumStateVector(1, vector=v.astype(np.complex128), circuit=quri)
                estimate = create_density_matrix_estimator(model, device="cpu", precision=precision)
                for operator, raw in ((PAULI_IDENTITY, trace), (pauli_label("Y0"), paulis[1])):
                    result = estimate(operator, state)
                    _require(
                        result.value == complex(raw) and result.error == 0,
                        "public estimator preserves raw trace/Pauli",
                    )
                sample = create_density_matrix_ideal_state_sampler(
                    model, device="cpu", precision=precision
                )
                result = sample(state, 8)
                want = diagonal * (8.0 / diagonal.sum())
                _require(
                    all(abs(result.get(i, 0.0) - float(want[i])) < 1e-13 for i in range(2)),
                    "public ideal weights follow the accepted normalized readback",
                )
            stages = [_exact_run(current, n) for current in (intended, material, core_choi, choi)]
            stages.append(tuple(_rational(x) for x in (trace, *paulis)))
            expected = (1, 0, -(c**n), (1 - 2 * e) * (1 - (1 - p) ** n))
            _require(stages[0] == expected, "independent ideal Pauli/trace oracle")
            deltas = [
                tuple(b - a for a, b in zip(prev, next_, strict=True))
                for prev, next_ in pairwise(stages)
            ]
            _require(
                tuple(sum(s[i] for s in deltas) for i in range(4))
                == tuple(stages[-1][i] - stages[0][i] for i in range(4)),
                "stage decomposition",
            )
            _require(
                abs(sum(_rational(x) for x in diagonal) - _rational(trace))
                < (Q(1, 10**6) if precision == "f32" else Q(1, 10**13)),
                "raw trace agrees with diagonal",
            )
            # A deliberately loose regression check for these *small fixtures*,
            # not the sampler tolerance or a verified rounding bound.
            unit_roundoff = Q(1, 2**24) if precision == "f32" else Q(1, 2**53)
            _require(
                all(abs(x) <= 64 * n * unit_roundoff for x in deltas[-1]),
                "native raw trace/Pauli disagrees with the exact finite payload",
            )
            ideal_br = _column_norm(_choi_to_transfer(intended))
            # Any column differs from the exact transcendental Choi by at most
            # 4 times the certified per-element radius. Propagate against the
            # dyadic center, with exact arithmetic.
            entry_budget = 4 * exp_radius
            ideal_budget, ideal_ref = Q(0), Q(1)
            for _ in range(n):
                ideal_budget = (ideal_br + entry_budget) * ideal_budget + entry_budget * ideal_ref
                ideal_ref *= ideal_br
            bounds = [
                _repeat_bound(material, intended, n),
                _repeat_bound(core_choi, material, n),
                _repeat_bound(choi, core_choi, n),
            ]
            _require(
                all(
                    all(abs(x) <= bound for x in row)
                    for row, bound in zip(deltas[:3], bounds, strict=True)
                ),
                "certified stage bounds",
            )
            print(
                json.dumps(
                    {
                        "case": name,
                        "precision": precision,
                        "n": n,
                        "coordinate_order": "trace,X,Y,Z",
                        "dyadic_vs_transcendental_observable_bound": float(ideal_budget),
                        "stage_observable_bounds": [float(d) for d in bounds],
                        "increments": ["choi", "factorization", "narrowing", "execution"],
                        "delta": list(map(lambda row: [float(x) for x in row], deltas)),
                    }
                )
            )


def _controls() -> None:
    """An exact identity and a wrong non-unital orientation, independent of f32 noise."""
    circuit = QuantumCircuit(1)
    circuit.add_Identity_gate(0)
    # Transpose every Kraus matrix: this remains well-shaped and CP but
    # swaps output/input in the Choi layout. The thermal channel is non-unital.
    thermal = upstream.ThermalRelaxationNoise(*PARAMETER_SETS["thermal"])
    wrong = KrausNoise(np.transpose(thermal.kraus_operators, (0, 2, 1)).tolist())
    model = NoiseModel([GateIntervalNoise([wrong], 1)])
    try:
        adapter._plan_noise_model(model, circuit, qubit_count=1, precision="f64")
    except CircuitConversionError as exc:
        _require("trace-preserving" in str(exc), "expected Gram admission error")
    else:
        raise AssertionError("transposed thermal operator passed Gram admission")
    for precision in ("f64", "f32"):
        wire = np.array([[[1, 0], [0, 1]]], dtype=np.complex128)
        v = np.array(
            [0.5 + 0.5j, 0.5 - 0.5j], dtype=np.complex64 if precision == "f32" else np.complex128
        )
        diagonal, paulis, trace = Simulator._run_density_matrix(
            convert_circuit(circuit),
            device="cpu",
            precision=precision,
            initial_state=v,
            channel_applications=((0, (0,), wire),) * 48,
            probabilities=True,
            pauli_terms=PAULI,
        )
        _require(
            (trace, *paulis) == (1, 0, -1, 0) and np.array_equal(diagonal, [0.5, 0.5]),
            f"explicit dyadic identity: {precision}",
        )
    print(json.dumps({"controls": "dyadic identity exact in f32/f64; transposed payload rejected"}))


if __name__ == "__main__":
    versions = {
        package: version(package)
        for package in ("quri-parts-circuit", "quri-parts-core", "quri-parts-rust", "numpy")
    }
    _require(
        all(versions[p] == "0.30.0" for p in versions if p != "numpy"),
        "requires the pinned QURI version",
    )
    print(json.dumps({"versions": versions, "source_fingerprints": _check_sources()}))
    _controls()
    for case, param in PARAMETER_SETS.items():
        _diagnostics(case, param, (1, 8, 48, 160) if case == "thermal" else (1, 16, 48))
