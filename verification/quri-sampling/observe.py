"""Exercise the checkout's public CPU adapters and five isolated source mutations."""

import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import qulomb_quri.sampler as sampler
from qulomb_quri import (
    UnsupportedGateError,
    create_concurrent_vector_sampler,
    create_shot_runner,
    create_vector_ideal_sampler,
    create_vector_sampler,
)
from quri_parts.circuit import QuantumCircuit

ROOT = Path(__file__).resolve().parents[2]


def require(condition: bool, name: str) -> None:
    """Identify failed negative controls even under optimized Python."""
    if not condition:
        raise ValueError(name)


def observe() -> None:
    """Check asymmetric pairs, a high bit and a later overwrite in one shot."""
    measured = QuantumCircuit(3, 130)
    measured.add_X_gate(2)
    measured.measure([2, 1], [129, 3])
    measured.measure(2, 5)
    measured.measure(0, 5)
    plus = QuantumCircuit(1)
    plus.add_H_gate(0)
    zero = QuantumCircuit(1)

    def failing_batch() -> Iterator[tuple[QuantumCircuit, int]]:
        yield plus, 7
        yield measured, 1
        raise ValueError("read beyond first failure")

    for precision in ("f32", "f64"):
        runner = create_shot_runner(device="cpu", precision=precision)
        with patch.object(sampler, "Simulator", wraps=sampler.Simulator) as create:
            counts = runner(measured, 3, seed=12).classical_counts
            require(create.call_args.kwargs == {"device": "cpu", "precision": precision}, "route")
        require(counts == {1 << 129: 3}, "readout")
        ideal = create_vector_ideal_sampler(device="cpu", precision=precision)(plus, 3)
        require(ideal == {0: 1.5, 1: 1.5}, "weight")
        standard = create_vector_sampler(device="cpu", seed=42, precision=precision)
        many = create_concurrent_vector_sampler(device="cpu", seed=42, precision=precision)
        expected = [standard(zero, 3), standard(plus, 11)]
        require(all(type(c) is int for row in expected for c in row.values()), "count")
        require(many([(zero, 3), (plus, 11)]) == expected, "order")
        try:
            many(failing_batch())
        except UnsupportedGateError:
            standard(plus, 7)
            require(many([(plus, 61)]) == [standard(plus, 61)], "cursor")
        else:
            raise ValueError("standard accepted Measurement")


def negatives() -> None:
    """Require specific failed observations and reject unrelated import or syntax errors."""
    cases = [
        (
            "convert",
            "builder.measure(targets, cbits)",
            "builder.measure(targets, cbits[::-1])",
            "readout",
        ),
        (
            "convert",
            "for circuit_gate_index, gate in enumerate(gates):\n        name = _gate_name(gate)",
            "for circuit_gate_index, gate in sorted(enumerate(gates), "
            "key=lambda pair: -pair[0] if pair[1].name == 'Measurement' else -len(gates)):\n"
            "        name = _gate_name(gate)",
            "readout",
        ),
        (
            "_sampling_backend",
            "else float(probability * shots)",
            "else int(probability * shots)",
            "weight",
        ),
        (
            "sampler",
            "for circuit, shots in circuit_shots]",
            "for circuit, shots in reversed(list(circuit_shots))]",
            "order",
        ),
        (
            "sampler",
            "Simulator(device=device, precision=precision).run_shots(",
            'Simulator(device=device, precision="f32").run_shots(',
            "route",
        ),
    ]
    with TemporaryDirectory() as directory:
        package = Path(directory) / "qulomb_quri"
        shutil.copytree(
            ROOT / "python/qulomb_quri", package, ignore=shutil.ignore_patterns("__pycache__")
        )
        for name, old, new, reason in cases:
            path = package / f"{name}.py"
            source = path.read_text()
            require(source.count(old) == 1, f"mutation site: {old}")
            path.write_text(source.replace(old, new))
            result = subprocess.run(
                [sys.executable, "-B", __file__, directory],
                text=True,
                capture_output=True,
                env={
                    **os.environ,
                    "PYTHONPATH": os.pathsep.join([directory, str(ROOT / "python")]),
                },
            )
            path.write_text(source)
            require(
                result.returncode != 0 and result.stderr.rstrip().endswith(f"ValueError: {reason}"),
                f"undetected mutation {old}: {result.stderr}",
            )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for part in ("core", "circuit", "rust"):
            require(version(f"quri-parts-{part}") == "0.30.0", f"QURI version: {part}")
        require(
            Path(sampler.__file__).resolve() == ROOT / "python/qulomb_quri/sampler.py", "checkout"
        )
        observe()
        negatives()
        print("QURI CPU sampling: both precisions and all five negative controls passed")
    else:
        require(
            Path(sampler.__file__).resolve().parent == Path(sys.argv[1]) / "qulomb_quri",
            "mutation path",
        )
        observe()
