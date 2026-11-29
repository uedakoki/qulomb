"""Estimate a QURI observable with stochastic noise trajectories."""

import argparse
import json
from collections.abc import Iterable
from math import isfinite, log, sqrt
from time import perf_counter
from typing import Any, cast

from qulomb_quri import create_density_matrix_estimator, create_stochastic_vector_sampler
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise
from quri_parts.circuit.noise.noise_model import NoiseModel
from quri_parts.core.estimator.sampling import create_sampling_estimator
from quri_parts.core.measurement import bitwise_commuting_pauli_measurement
from quri_parts.core.operator import pauli_label
from quri_parts.core.sampling.shots_allocator import create_equipartition_shots_allocator
from quri_parts.core.state import GeneralCircuitQuantumState


def main(
    device: str = "cpu",
    precision: str = "f32",
    *,
    shots: int = 128,
    seed: int = 7,
    measured_runs: int = 3,
) -> dict[str, Any]:
    """Compare trajectory sampling and exact density under the same noise.

    Z needs no measurement rotation, so the sampling helper leaves the X/noise
    conditions unchanged. Warmup includes construction and one full call of
    each route. Repeats include sampler/estimator creation and result readback.
    """
    if shots < 2 or measured_runs < 1:
        raise ValueError("shots must be at least two and measured_runs positive")
    setup_start = perf_counter()
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    noise_model = NoiseModel([BitFlipNoise(0.25)])
    observable = pauli_label("Z0")
    setup_seconds = perf_counter() - setup_start

    def sample(run_seed: int) -> tuple[float, float]:
        sampler = create_stochastic_vector_sampler(
            noise_model, device=device, precision=precision, seed=run_seed
        )

        def concurrent_sampler(
            circuit_shots: Iterable[tuple[Any, int]],
        ) -> list[dict[int, int]]:
            return [dict(sampler(circuit, count)) for circuit, count in circuit_shots]

        estimate = create_sampling_estimator(
            shots,
            concurrent_sampler,
            bitwise_commuting_pauli_measurement,
            create_equipartition_shots_allocator(),
        )(observable, cast(Any, state))
        # The QURI estimate is lazy: materialize both fields inside the timer.
        return float(estimate.value.real), float(estimate.error)

    def density() -> float:
        estimate = create_density_matrix_estimator(noise_model, device=device, precision=precision)(
            observable, cast(Any, state)
        )
        return float(estimate.value.real)

    start = perf_counter()
    warmup_value, warmup_error = sample(seed)
    sampling_warmup_seconds = perf_counter() - start
    start = perf_counter()
    warmup_density = density()
    density_warmup_seconds = perf_counter() - start

    tolerance = 1e-5 if precision == "f32" else 1e-12
    # Hoeffding for independent +/-1 shots: P(|mean - E| > b) <= 1e-9.
    # Unlike an empirical error-based threshold, this also covers zero variance.
    statistical_bound = sqrt(2 * log(2 / 1e-9) / shots)

    def check(value: float, error: float, exact: float) -> None:
        if not isfinite(exact) or abs(exact + 0.5) > tolerance:
            raise RuntimeError(f"unexpected density expectation: {exact}")
        if not isfinite(value) or abs(value + 0.5) > statistical_bound + tolerance:
            raise RuntimeError(f"unexpected noisy estimate: {value}")
        if not isfinite(error) or error < 0.0:
            raise RuntimeError(f"unexpected sampling error: {error}")

    check(warmup_value, warmup_error, warmup_density)
    runs = []
    for index in range(measured_runs):
        run_seed = seed + index
        start = perf_counter()
        value, error = sample(run_seed)
        sampling_seconds = perf_counter() - start
        start = perf_counter()
        exact = density()
        density_seconds = perf_counter() - start
        check(value, error, exact)
        runs.append(
            {
                "seed": run_seed,
                "sampling_value": value,
                "sampling_error": error,
                "density_value": exact,
                "sampling_seconds": sampling_seconds,
                "density_seconds": density_seconds,
            }
        )

    print(
        "QURI stochastic sampling estimate <Z0>: "
        f"value={runs[0]['sampling_value']:+.6f}, error={runs[0]['sampling_error']:.6f}"
    )
    return {
        "device": device,
        "precision": precision,
        "qubits": 1,
        "shots": shots,
        "expected_value": -0.5,
        "expected_standard_error": sqrt(0.75 / shots),
        "statistical_bound": statistical_bound,
        "density_tolerance": tolerance,
        "setup_seconds": setup_seconds,
        "sampling_warmup_seconds": sampling_warmup_seconds,
        "density_warmup_seconds": density_warmup_seconds,
        "runs": runs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal"), default="cpu")
    parser.add_argument("--precision", choices=("f32", "f64"), default="f32")
    parser.add_argument("--shots", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--measured-runs", type=int, default=3)
    args = parser.parse_args()
    print(
        json.dumps(
            main(
                args.device,
                args.precision,
                shots=args.shots,
                seed=args.seed,
                measured_runs=args.measured_runs,
            ),
            indent=2,
        )
    )
