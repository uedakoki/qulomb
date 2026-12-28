"""Exercise a local Linux wheel on CUDA and Vulkan with offline dependencies."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, cast


def check(wheel: Path, device: str) -> None:
    """Check the installed runtime bytes and both precision paths in an isolated interpreter."""
    import numpy as np
    import qulomb
    import qulomb_quri
    from quri_parts.circuit import QuantumCircuit
    from quri_parts.core.operator import pauli_label
    from quri_parts.core.state import GeneralCircuitQuantumState

    abi = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if sys.implementation.name != "cpython" or f"-{abi}-{abi}-" not in wheel.name:
        raise ValueError("interpreter does not match the wheel ABI")
    root = Path(qulomb.__file__).resolve().parents[1]
    if not root.is_relative_to(sys.prefix) or any(
        Path(module.__file__).resolve().parent != root / module.__name__
        for module in (qulomb, qulomb_quri)
    ):
        raise ValueError("Qulomb must come from the isolated wheel installation")
    with zipfile.ZipFile(wheel) as archive:
        for name in archive.namelist():
            if (
                name.startswith(("qulomb/", "qulomb_quri/"))
                and not name.endswith("/")
                and (root / name).read_bytes() != archive.read(name)
            ):
                raise ValueError("installed runtime differs from the wheel")

    circuit = qulomb.CircuitBuilder(2).h(0).cnot(0, 1).build()
    quri_circuit = QuantumCircuit(2)
    quri_circuit.add_H_gate(0)
    quri_circuit.add_CNOT_gate(0, 1)
    state = GeneralCircuitQuantumState(2, quri_circuit)
    for precision, dtype, tolerance in (("f32", np.complex64, 1e-5), ("f64", np.complex128, 1e-12)):
        values = qulomb.Simulator(device=device, precision=precision).run(circuit).to_numpy()
        if values.dtype != dtype or values.shape != (4,):
            raise ValueError("unexpected statevector precision or shape")
        amplitude = 2**-0.5
        np.testing.assert_allclose(
            values, [amplitude, 0, 0, amplitude], rtol=tolerance, atol=tolerance
        )
        estimator = qulomb_quri.create_vector_estimator(device=device, precision=precision)
        estimate = estimator(pauli_label("X0 X1"), cast(Any, state))
        np.testing.assert_allclose(estimate.value, 1.0, rtol=tolerance, atol=tolerance)


def run(wheel: Path) -> dict:
    """Install one candidate in a fresh offline environment and execute both GPU backends."""
    from scripts.ci import release

    target = next(
        (t for t in release.LINUX if wheel.name == release.filename(t, release.VERSION)), None
    )
    if target is None or wheel.is_symlink():
        raise ValueError("expected a Linux candidate wheel")
    release.require(sys.platform == "linux", "Linux GPU runner required")
    release.require(os.environ.get("QULOMB_VULKAN_ADAPTER"), "select a physical Vulkan adapter")
    wheel = wheel.resolve(strict=True)
    digest = release.sha256(wheel.read_bytes())
    abi = target.removeprefix("linux-cp")
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"}
    }
    uv = ["uv", "--offline", "--no-config", "--no-python-downloads"]
    with tempfile.TemporaryDirectory(prefix="qulomb-linux-gpu-") as tmp:
        venv = Path(tmp) / "venv"
        python = venv / "bin/python"
        subprocess.run(
            [*uv, "venv", "--python", f"{abi[0]}.{abi[1:]}", str(venv)],
            cwd=tmp,
            env=env,
            check=True,
            stdout=2,
        )
        subprocess.run(
            [
                *uv,
                "pip",
                "install",
                "--python",
                str(python),
                "--only-binary",
                ":all:",
                "--reinstall-package",
                "qulomb",
                f"{wheel}[quri]",
                "quri-parts-core==0.28.0",
                "quri-parts-circuit==0.28.0",
                "quri-parts-rust==0.28.0",
            ],
            cwd=tmp,
            env=env,
            check=True,
            stdout=2,
        )
        for device in release.GPU_DEVICES:
            subprocess.run(
                [str(python), "-I", str(Path(__file__).resolve()), str(wheel), "--device", device],
                cwd=tmp,
                env=env,
                check=True,
                stdout=2,
            )
    release.require(release.sha256(wheel.read_bytes()) == digest, "GPU wheel changed during tests")
    return release.gpu_evidence(digest)


def main() -> None:
    """Print evidence only after both devices pass every check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--device", choices=("cuda", "vulkan"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device:
        check(args.wheel, args.device)
    else:
        print(json.dumps(run(args.wheel), sort_keys=True))


if __name__ == "__main__":
    main()
