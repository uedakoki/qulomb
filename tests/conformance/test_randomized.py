"""Bounded seeded differential cases for the public simulator boundary."""

from __future__ import annotations

import os
from time import perf_counter

import numpy as np
import pytest
from qulomb import Device, Precision, Simulator

from tests.conformance.conftest import SUPPORTED_BACKENDS
from tests.support.bounded_cases import (
    SEEDS,
    STRESS_SEEDS,
    build_qulomb,
    build_reference,
    describe_case,
    make_case,
    make_stress_case,
    require_coverage,
)
from tests.support.qulomb_reference import Simulator as ReferenceSimulator


def _tolerance(precision: str) -> float:
    return 1e-12 if precision == "f64" else 1e-5


def _case_error(case, *, backend: str, precision: str) -> str:
    return f"backend={backend} precision={precision} {describe_case(case)}"


def test_seeded_case_space_has_fixed_bounds_and_required_coverage() -> None:
    cases = tuple(make_case(seed) for seed in SEEDS)

    assert tuple(case.seed for case in cases) == SEEDS
    assert all(1 <= case.n_qubits <= 5 for case in cases)
    assert all(0 <= len(case.gates) <= 24 for case in cases)
    assert all(
        case.initial_kind in {"zero", "basis", "vector", "vector_noncontiguous"} for case in cases
    )
    require_coverage(cases)


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("seed", SEEDS, ids=lambda seed: f"seed{seed:02d}")
def test_cpu_seeded_circuit_matches_independent_numpy_reference(seed: int, precision: str) -> None:
    case = make_case(seed, precision=precision)
    simulator = Simulator(device=Device.CPU, precision=Precision(precision))
    reference = ReferenceSimulator(precision)
    actual = simulator.run(
        build_qulomb(case),
        initial_state=case.initial_state(precision),
    ).to_numpy()
    expected = reference.run(
        build_reference(case),
        initial_state=case.initial_state(precision),
    )

    np.testing.assert_allclose(
        actual,
        expected,
        atol=_tolerance(precision),
        rtol=_tolerance(precision),
        err_msg=_case_error(case, backend="cpu", precision=precision),
    )


def test_seeded_case_matches_qulacs_when_available() -> None:
    qulacs = pytest.importorskip("qulacs")
    from tests.support.qulacs import build_qulacs_circuit

    case = make_case(38, precision="f64")
    qulacs_circuit = build_qulacs_circuit(
        case.n_qubits,
        [
            {"gate": gate.kind, "target": gate.target, "angle_radians": gate.angle}
            for gate in case.gates
        ],
    )
    initial_array = case.initial_state("f64")
    qulacs_state = qulacs.QuantumState(case.n_qubits)
    qulacs_state.load(initial_array)
    qulacs_circuit.update_quantum_state(qulacs_state)
    actual = qulacs_state.get_vector()

    cpu = (
        Simulator(device=Device.CPU, precision=Precision.F64)
        .run(
            build_qulomb(case),
            initial_state=case.initial_state("f64"),
        )
        .to_numpy()
    )
    expected = ReferenceSimulator("f64").run(
        build_reference(case),
        initial_state=case.initial_state("f64"),
    )
    message = _case_error(case, backend="qulacs", precision="f64")

    np.testing.assert_allclose(
        actual, cpu, atol=_tolerance("f64"), rtol=_tolerance("f64"), err_msg=message
    )
    np.testing.assert_allclose(
        actual, expected, atol=_tolerance("f64"), rtol=_tolerance("f64"), err_msg=message
    )


GPU_SEEDS = tuple(range(16))
GPU_BACKENDS = tuple(
    capability for capability in SUPPORTED_BACKENDS if capability.device is not Device.CPU
)


@pytest.mark.parametrize(
    "supported_backend",
    GPU_BACKENDS,
    indirect=True,
    ids=lambda capability: capability.name,
)
@pytest.mark.parametrize("seed", GPU_SEEDS, ids=lambda seed: f"seed{seed:02d}")
def test_gpu_supported_seeded_subset_matches_cpu_and_reference(
    seed: int,
    supported_backend,
    backend_simulator,
) -> None:
    precision = supported_backend.precision.value
    atol = _tolerance(precision)
    case = make_case(seed, gpu=True, precision=precision)
    circuit = build_qulomb(case)
    initial_state = case.initial_state(precision)
    actual = backend_simulator.run(circuit, initial_state=initial_state).to_numpy()
    cpu = (
        Simulator(device=Device.CPU, precision=precision)
        .run(
            circuit,
            initial_state=case.initial_state(precision),
        )
        .to_numpy()
    )
    expected = ReferenceSimulator(precision).run(
        build_reference(case),
        initial_state=case.initial_state(precision),
    )
    message = _case_error(case, backend=supported_backend.name, precision=precision)

    np.testing.assert_allclose(actual, cpu, atol=atol, rtol=atol, err_msg=message)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=atol, err_msg=message)


@pytest.mark.skipif(os.environ.get("QULOMB_STRESS") != "1", reason="QULOMB_STRESS=1 required")
def test_opt_in_stress_cases_keep_the_1000_seed_8q_64_gate_bound() -> None:
    started = perf_counter()
    simulator = Simulator(device=Device.CPU, precision=Precision.F32)
    reference = ReferenceSimulator("f32")
    for seed in STRESS_SEEDS:
        case = make_stress_case(seed)
        actual = simulator.run(
            build_qulomb(case), initial_state=case.initial_state("f32")
        ).to_numpy()
        expected = reference.run(build_reference(case), initial_state=case.initial_state("f32"))
        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-5,
            rtol=1e-5,
            err_msg=_case_error(case, backend="cpu", precision="f32"),
        )
    assert perf_counter() - started <= 600, "QULOMB_STRESS budget exceeded (600 seconds)"
