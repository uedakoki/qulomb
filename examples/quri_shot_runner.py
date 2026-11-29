"""Run a deterministic QURI Parts measurement through the native shot route."""

import argparse
from typing import Any, cast

from qulomb_quri import create_shot_runner
from quri_parts.circuit import QuantumCircuit


def main() -> None:
    """Measure a prepared QURI state and print its classical counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "metal", "cuda"), default="cpu")
    device = parser.parse_args().device

    circuit = QuantumCircuit(1, 1)
    circuit.add_X_gate(0)
    circuit.measure(0, 0)

    shots = 8
    result = create_shot_runner(device=device, precision="f32")(
        cast(Any, circuit), shots=shots, seed=7
    )

    print("QURI shot runner: X(0), measure q0 -> c0")
    print(f"device: {device}")
    print(f"shots: {shots}")
    print(f"classical_counts: {result.classical_counts}")
    print(f"total counts: {sum(result.classical_counts.values())}")


if __name__ == "__main__":
    main()
