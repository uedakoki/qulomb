"""Audit the 64-bit native shot wrapper and its declared PyO3 versions."""

from __future__ import annotations

import hashlib
import struct
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ABI_VERSION = "0.30.1"
# Bind live declarations/exports and helpers on the shot path, not a
# recognizable method that can be replaced by a later Python assignment or cfg.
BINDING = (
    "crates/qulomb-python/src/lib.rs",
    "crates/qulomb-python/src/simulator.rs",
    "crates/qulomb-python/src/simulator/core.rs",
    "crates/qulomb-python/src/error.rs",
    "crates/qulomb-core/src/error.rs",
    "python/qulomb/__init__.py",
    "python/qulomb/simulator.py",
    "python/qulomb/_simulator_input.py",
    "python/qulomb/_error_translation.py",
    "python/qulomb/errors.py",
    "python/qulomb_quri/__init__.py",
    "python/qulomb_quri/sampler.py",
    "python/qulomb_quri/convert.py",
    "python/qulomb_quri/_types.py",
)


def _locked_abi() -> str:
    packages = tomllib.loads((ROOT / "Cargo.lock").read_text())["package"]
    lines = []
    for crate in ("pyo3", "pyo3-ffi", "pyo3-macros-backend"):
        (package,) = [p for p in packages if p["name"] == crate]
        if package["version"] != ABI_VERSION or not package["source"].startswith("registry+"):
            raise ValueError(f"review the new ABI for {crate}")
        distribution = f"{crate}-{ABI_VERSION}"
        checksum = package["checksum"]
        lines.append(f"{checksum}  {distribution}\n")
    return "".join(lines)


def _binding_receipt(root: Path) -> str:
    return "".join(
        f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in BINDING
    )


def _check_binding(root: Path, expected: str) -> None:
    if _binding_receipt(root) != expected:
        raise ValueError("changed native/public shot binding")


def _main() -> None:
    if struct.calcsize("P") != 8 or sys.maxsize != 2**63 - 1:
        raise ValueError("64-bit CPython required for the shot ABI mapping")
    actual = _locked_abi()
    if sys.argv[1:] == ["--fingerprints"]:
        print(actual + _binding_receipt(ROOT), end="")
        return
    expected = Path(__file__).with_name("cpu-shot-abi.sha256").read_text()
    if sys.argv[1:] or not expected.startswith(actual):
        raise ValueError("changed native shot ABI or versions")
    _check_binding(ROOT, expected.removeprefix(actual))
    print("Reviewed live public shot bindings and locked PyO3 versions on a 64-bit host")


if __name__ == "__main__":
    _main()
