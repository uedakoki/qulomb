"""Require the actual upstream VM and optionally a device matrix."""

import argparse
import os
import subprocess
import sys
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[2]
LINUX = tuple((d, p) for d in ("cpu", "cuda", "vulkan") for p in ("f32", "f64"))
APPLE = (("cpu", "f32"), ("cpu", "f64"), ("metal", "f32"))
COMMON = (
    "test_sampling_and_job_order",
    "test_bell_collapse_and_overwrite",
    "test_complex_kraus_trace_and_observables",
    "test_noisy_sampling_and_estimation",
    "test_density_rejections",
    "test_overlap_marginal_and_batch",
    "test_vm",
    "test_prepared_marginal_order_and_reuse",
    "test_marginal_preserves_small_weights",
)


def matrix_names(matrix: tuple[tuple[str, str], ...]) -> set[str]:
    """Expand only cases shared by all devices, with pytest's parameter order."""
    return {f"{test}[{device}-{precision}]" for test in COMMON for device, precision in matrix}


def check_results(cases: list[ElementTree.Element], expected: set[str]) -> None:
    """Require a single successful observation per requested case."""
    required = Counter(expected)
    passed = Counter()
    for case in cases:
        name = case.attrib["name"]
        for status in ("skipped", "failure", "error"):
            if case.find(status) is not None:
                raise ValueError(f"{status} {name}")
        passed[name] += 1
    if passed != required:
        raise ValueError(f"missing {required - passed}, unexpected {passed - required}")


def main() -> None:
    """Reject dependency drift, missing cases, skipped observations and test failures."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--linux-matrix", dest="matrix", action="store_const", const=LINUX)
    group.add_argument("--apple-matrix", dest="matrix", action="store_const", const=APPLE)
    args = parser.parse_args()
    for package in ("quri-vm", "quri-parts-core", "quri-parts-circuit", "quri-parts-rust"):
        if version(package) != "0.30.0":
            raise ValueError(f"{package} version mismatch: {version(package)}")
    tests = ["tests/quri/test_vm.py"]
    expected = {
        "test_logical_circuit_vm[f32]",
        "test_logical_circuit_vm[f64]",
        "test_vm_arch_logical_circuit_uses_backend_noise[f32]",
        "test_vm_arch_logical_circuit_uses_backend_noise[f64]",
        "test_vm_exit_preserves_original_error",
    }
    env = os.environ.copy()
    if args.matrix:
        devices = dict.fromkeys(device for device, _ in args.matrix)
        env.setdefault("QULOMB_TEST_PRECISION_DEVICES", ",".join(devices))
        names = matrix_names(args.matrix)
        selectors = sorted(names) if args.matrix == APPLE else COMMON
        tests.extend(f"tests/quri/test_simulation_precision.py::{name}" for name in selectors)
        expected.update(names)
    with tempfile.TemporaryDirectory() as out:
        report = Path(out) / "vm.xml"
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", *tests, f"--junitxml={report}"],
            cwd=ROOT,
            env=env,
            check=True,
        )
        check_results(ElementTree.parse(report).findall(".//testcase"), expected)


if __name__ == "__main__":
    main()
