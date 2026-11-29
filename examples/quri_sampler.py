"""Sample a QURI Parts Bell-state circuit with Qulomb."""

from typing import Any, cast

from qulomb_quri import create_vector_ideal_sampler, create_vector_sampler
from quri_parts.circuit import QuantumCircuit


def main() -> None:
    """Run ideal and seeded shot-based sampling with host-side result handling."""
    circuit = QuantumCircuit(2)
    circuit.add_H_gate(0)
    circuit.add_CNOT_gate(0, 1)

    shots = 1000
    # Set this to "cuda" on a feature-enabled CUDA host to use CUDA f32
    # execution followed by the same private probability-vector bridge.
    device = "cpu"
    quri_circuit = cast(Any, circuit)
    sampled_counts = create_vector_sampler(device=device, seed=7)(quri_circuit, shots)
    ideal_counts = create_vector_ideal_sampler(device=device)(quri_circuit, shots)

    print("QURI Bell sampler: H(0), CNOT(0, 1)")
    print(f"shots: {shots}")
    print("seeded counts:")
    for basis, count in sorted(sampled_counts.items()):
        print(f"  |{basis:02b}>: {count}")

    print("ideal counts:")
    for basis, count in sorted(ideal_counts.items()):
        print(f"  |{basis:02b}>: {count:.1f}")


if __name__ == "__main__":
    main()
