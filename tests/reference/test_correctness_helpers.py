from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from tests.support.qulacs import apply_qulacs_gate
from tests.support.sampling import sample_distribution_tolerance


def test_ordinary_correctness_modules_import_without_benchmarks() -> None:
    root = Path(__file__).parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import importlib.abc
import runpy
import sys

class RejectBenchmarks(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "benches" or fullname.startswith("benches."):
            raise ImportError("ordinary correctness tests must not import benches")

sys.meta_path.insert(0, RejectBenchmarks())
for path in (
    "tests/quri/test_sampler.py",
    "tests/quri/test_sampler_scaling.py",
    "tests/conformance/test_randomized.py",
):
    namespace = runpy.run_path(path)
    if "test_seeded_case_matches_qulacs_when_available" in namespace:
        try:
            import qulacs
        except ImportError:
            continue
        namespace["test_seeded_case_matches_qulacs_when_available"]()
""",
        ],
        cwd=root,
        env={**os.environ, "PYTHONPATH": str(root / "python") + os.pathsep + str(root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("value", [0, -1, True, 1.0, "1", None])
@pytest.mark.parametrize("argument", ["shots", "categories"])
def test_sampling_bound_preserves_positive_integer_validation(value, argument) -> None:
    with pytest.raises(ValueError, match=f"^{argument} must be a positive integer$"):
        sample_distribution_tolerance(**{"shots": 128, "categories": 8, argument: value})


@pytest.mark.parametrize("kind", ["rx", "ry", "rz"])
def test_qulacs_oracle_compensates_each_rotation_sign(kind) -> None:
    circuit = Mock()
    apply_qulacs_gate(circuit, {"gate": kind, "target": 2, "angle_radians": 0.37})
    getattr(circuit, f"add_{kind.upper()}_gate").assert_called_once_with(2, -0.37)


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        ({"gate": "cnot", "target": 1}, "requires control"),
        ({"gate": "rz", "target": 0}, "requires angle_radians"),
        ({"gate": "h", "target": 0, "control": 1}, "does not accept control"),
        ({"gate": "x", "target": 0, "angle_radians": 0.5}, "does not accept angle_radians"),
        ({"gate": "y", "target": 0}, "unsupported benchmark gate kind: y"),
    ],
)
def test_qulacs_oracle_preserves_gate_validation(gate, message) -> None:
    with pytest.raises(ValueError, match=message):
        apply_qulacs_gate(Mock(), gate)
