"""Evaluate QURI Parts states with density-matrix noise on Qulomb."""

from math import isclose
from typing import Any, cast

from qulomb_quri import (
    create_density_matrix_estimator,
    create_density_matrix_ideal_sampler,
    create_density_matrix_sampler,
)
from quri_parts.circuit import QuantumCircuit
from quri_parts.circuit.noise import BitFlipNoise
from quri_parts.circuit.noise.noise_model import NoiseModel
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState


def main() -> None:
    """Show exact expectations, stochastic counts, and ideal weights."""
    circuit = QuantumCircuit(1)
    circuit.add_X_gate(0)
    state = GeneralCircuitQuantumState(1, circuit)
    noise_model = NoiseModel([BitFlipNoise(0.25)])

    estimate = create_density_matrix_estimator(noise_model, device="cpu", precision="f64")(
        pauli_label("Z0"), cast(Any, state)
    )
    if not isclose(estimate.value.real, -0.5, abs_tol=1e-10):
        raise RuntimeError(f"unexpected noisy expectation: {estimate.value}")

    quri_circuit = cast(Any, circuit)
    shots = 128
    sampled_counts = create_density_matrix_sampler(noise_model, device="cpu", seed=7)(
        quri_circuit, shots
    )
    ideal_weights = create_density_matrix_ideal_sampler(noise_model, device="cpu")(
        quri_circuit, shots
    )
    if sum(sampled_counts.values()) != shots:
        raise RuntimeError("sampled counts do not sum to shots")
    if not (
        isclose(ideal_weights.get(0, 0.0), 32.0, abs_tol=1e-5)
        and isclose(ideal_weights.get(1, 0.0), 96.0, abs_tol=1e-5)
    ):
        raise RuntimeError(f"unexpected ideal weights: {ideal_weights}")

    print(f"<Z0> = {estimate.value.real:+.6f} (error {estimate.error})")
    print(f"seeded counts: {sampled_counts}")
    print(f"ideal weights for {shots} shots: {ideal_weights}")


if __name__ == "__main__":
    main()
