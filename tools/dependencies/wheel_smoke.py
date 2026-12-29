"""Build one wheel and verify it from fresh, source-independent environments."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import zipfile
from collections.abc import Sequence
from email.parser import Parser
from pathlib import Path

_RUNTIME_PREFIXES = ("qulomb/", "qulomb_quri/")
_FORBIDDEN_NAMES = ("benches/", "qulacs/", "qulomb_reference/", "qulomb/profiler/", "quri_parts/")

_PROBE_PREFIX = r"""
import pathlib
import sys

project_root = pathlib.Path(sys.argv[1]).resolve()
prefix = pathlib.Path(sys.prefix).resolve()
device = sys.argv[2]

def installed_path(name):
    module = __import__(name)
    raw_path = getattr(module, "__file__", None)
    if raw_path is None:
        locations = list(getattr(module, "__path__", ()))
        if not locations:
            raise AssertionError(f"{name} has no import location")
        path = pathlib.Path(locations[0]).resolve()
    else:
        path = pathlib.Path(raw_path).resolve()
    if project_root == path or project_root in path.parents:
        raise AssertionError(f"{name} was imported from the checkout")
    if prefix != path and prefix not in path.parents:
        raise AssertionError(f"{name} was not imported from the fresh venv")
    return path
"""

_BASE_PROBE = (
    _PROBE_PREFIX
    + r"""
import importlib.metadata
import importlib.util
import json
import platform

runtime_path = installed_path("qulomb")
native_spec = importlib.util.find_spec("qulomb._native")
if native_spec is None or native_spec.origin is None:
    raise AssertionError("the native Qulomb extension is not installed")
native_path = pathlib.Path(native_spec.origin).resolve()
if project_root == native_path or project_root in native_path.parents:
    raise AssertionError("the native extension came from the checkout")
if prefix != native_path and prefix not in native_path.parents:
    raise AssertionError("the native extension is outside the fresh venv")

if not runtime_path.with_name("py.typed").is_file():
    raise AssertionError("qulomb/py.typed is missing from the installed wheel")
if any(
    project_root == pathlib.Path(item).resolve()
    or project_root in pathlib.Path(item).resolve().parents
    for item in sys.path
    if item
):
    raise AssertionError("the checkout leaked into sys.path")

for name in ("quri_parts", "qulacs", "qulomb_reference", "qulomb.profiler", "benches"):
    if importlib.util.find_spec(name) is not None:
        raise AssertionError(f"base wheel unexpectedly exposes {name}")

from qulomb import CircuitBuilder, Simulator
import numpy as np

if device == "metal":
    from qulomb._metal_diagnostics import probe_metal
    diagnostic = probe_metal()
    if not diagnostic.available or diagnostic.status != "available":
        raise AssertionError(f"Metal must execute, synchronize and read back: {diagnostic}")

state = Simulator(device=device).run(CircuitBuilder(1).h(0).build())
values = state.to_numpy()
np.testing.assert_allclose(
    values,
    np.array([2**-0.5, 2**-0.5], dtype=values.dtype),
    rtol=1e-5,
    atol=1e-5,
)
if values.shape != (2,) or not np.issubdtype(values.dtype, np.complexfloating):
    raise AssertionError(f"unexpected native statevector payload: {values.shape} {values.dtype}")

print(json.dumps({
    "qulomb": importlib.metadata.version("qulomb"),
    "device": device,
    "amplitudes": [[float(x.real), float(x.imag)] for x in values],
    "numpy": importlib.metadata.version("numpy"),
    "python": platform.python_version(),
}, sort_keys=True))
"""
)

_DRIVERLESS_PROBE = r"""
import ctypes
from qulomb import DeviceUnavailableError, UnsupportedCapabilityError, _native

if not (_native.cuda_feature_enabled() and _native.vulkan_feature_enabled()):
    raise AssertionError("Linux release wheels require both GPU backends")
for name in ("libcuda.so.1", "libvulkan.so.1", "libnvrtc.so.13"):
    try:
        ctypes.CDLL(name)
    except OSError:
        continue
    raise AssertionError("driverless consumer loaded a GPU library")
for backend in ("cuda", "vulkan"):
    for precision, error in (("f32", DeviceUnavailableError), ("f64", DeviceUnavailableError),
                             ("f16", UnsupportedCapabilityError)):
        try:
            Simulator(device=backend, precision=precision).run(CircuitBuilder(1).h(0).build())
        except error:
            continue
        raise AssertionError("unavailable GPU request unexpectedly ran")
"""

_QURI_PROBE = (
    _PROBE_PREFIX
    + r"""
import importlib.metadata
import json
import platform

for name in ("qulomb", "qulomb_quri", "quri_parts"):
    installed_path(name)
if any(
    project_root == pathlib.Path(item).resolve()
    or project_root in pathlib.Path(item).resolve().parents
    for item in sys.path
    if item
):
    raise AssertionError("the checkout leaked into sys.path")

import numpy as np
from quri_parts.circuit import QuantumCircuit
from quri_parts.core.operator import pauli_label
from quri_parts.core.state import GeneralCircuitQuantumState
from qulomb import Circuit
from qulomb_quri import (
    convert_circuit,
    create_vector_estimator,
    create_vector_ideal_sampler,
    create_vector_sampler,
)

circuit = QuantumCircuit(1)
circuit.add_H_gate(0)
converted = convert_circuit(circuit)
if not isinstance(converted, Circuit):
    raise AssertionError(f"conversion returned {type(converted)!r}, not qulomb.Circuit")

first_sampler = create_vector_sampler(device=device, seed=123)
second_sampler = create_vector_sampler(device=device, seed=123)
first_counts = first_sampler(circuit, 256)
second_counts = second_sampler(circuit, 256)
if first_counts != second_counts or sum(first_counts.values()) != 256:
    raise AssertionError(f"seeded sampler is not reproducible: {first_counts} != {second_counts}")
if not all(
    isinstance(index, int) and isinstance(count, int)
    for index, count in first_counts.items()
):
    raise AssertionError(f"unexpected sampler result types: {first_counts}")

ideal_counts = create_vector_ideal_sampler(device=device)(circuit, 100)
if not all(
    isinstance(index, int) and isinstance(count, float)
    for index, count in ideal_counts.items()
):
    raise AssertionError(f"unexpected ideal sampler result types: {ideal_counts}")
if not all(np.isclose(ideal_counts.get(index, 0), 50.0) for index in (0, 1)):
    raise AssertionError(f"unexpected H ideal counts: {ideal_counts}")
if not np.isclose(sum(ideal_counts.values()), 100.0):
    raise AssertionError(f"ideal sampler mass is not 100: {ideal_counts}")

state = GeneralCircuitQuantumState(1, QuantumCircuit(1))
estimate = create_vector_estimator(device=device)(pauli_label("Z0"), state)
if not isinstance(estimate.value, complex) or not np.isclose(estimate.value, 1.0 + 0.0j):
    raise AssertionError(f"unexpected QURI estimator result: {estimate!r}")
if not isinstance(estimate.error, float):
    raise AssertionError(f"unexpected QURI estimator error type: {type(estimate.error)!r}")

print(json.dumps({
    "qulomb": importlib.metadata.version("qulomb"),
    "device": device,
    "counts": first_counts,
    "ideal_counts": ideal_counts,
    "estimate": [estimate.value.real, estimate.value.imag],
    "qulacs": importlib.metadata.version("qulacs"),
    "quri_parts_core": importlib.metadata.version("quri-parts-core"),
    "quri_parts_circuit": importlib.metadata.version("quri-parts-circuit"),
    "quri_parts_rust": importlib.metadata.version("quri-parts-rust"),
    "python": platform.python_version(),
}, sort_keys=True))
"""
)

_CONSUMER = """
from typing import Final

import numpy as np

from qulomb import Circuit, CircuitBuilder, Simulator, StateVector

circuit: Final[Circuit] = CircuitBuilder(1).h(0).build()
state: StateVector = Simulator(device="cpu").run(circuit)
values: np.ndarray = state.to_numpy()
np.testing.assert_allclose(
    values,
    np.array([2**-0.5, 2**-0.5], dtype=values.dtype),
    rtol=1e-5,
    atol=1e-5,
)
"""


def _run(
    command: Sequence[str],
    *,
    cwd: Path,
    capture_output: bool = False,
    public_step: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run an isolated command, restricting public diagnostics to its step and status."""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            env=env,
            check=True,
            text=True,
            capture_output=capture_output or public_step is not None,
        )
    except subprocess.CalledProcessError as exc:
        if public_step is None:
            raise
        raise SystemExit(f"{public_step} failed (exit status {exc.returncode})") from None
    except (OSError, UnicodeError):
        if public_step is None:
            raise
        raise SystemExit(f"{public_step} could not be run or read") from None


def _executable(value: str | None, name: str) -> str:
    executable = value or shutil.which(name)
    if not executable:
        raise RuntimeError(f"required executable was not found: {name}")
    return executable


def python_executable(
    value: str | None, *, default: str | None = None, uv: str | None = None
) -> str:
    """Resolve an executable path, provisioning missing Python versions with uv."""
    candidate = value or default or sys.executable
    version = re.fullmatch(r"(?:python)?(\d+\.\d+(?:\.\d+)?)", candidate)
    command = f"python{version[1]}" if version else candidate
    executable = shutil.which(command)
    if executable:
        return str(Path(executable).absolute())
    if version is None:
        raise RuntimeError(f"required Python executable was not found: {candidate}")
    uv_command = _executable(uv, "uv")
    find = (uv_command, "python", "find", "--no-project", "--system", version[1])
    try:
        result = _run(find, cwd=Path.cwd(), capture_output=True)
    except subprocess.CalledProcessError:
        _run((uv_command, "python", "install", "--no-bin", version[1]), cwd=Path.cwd())
        result = _run(find, cwd=Path.cwd(), capture_output=True)
    executable = shutil.which(result.stdout.strip())
    if not executable:
        raise RuntimeError(f"uv did not resolve an executable Python: {result.stdout!r}")
    return str(Path(executable).absolute())


def _python_version(python: str, *, public_step: str | None = None) -> str:
    result = _run(
        (python, "-c", "import platform; print(platform.python_version())"),
        cwd=Path.cwd(),
        capture_output=True,
        public_step=public_step,
    )
    return result.stdout.strip()


def _venv_python(directory: Path, *, public_step: str | None = None) -> Path:
    candidate = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not candidate.is_file():
        if public_step is not None:
            raise SystemExit(f"{public_step} did not create a Python interpreter (exit status 0)")
        raise RuntimeError(f"uv did not create a Python interpreter at {candidate}")
    return candidate


def _venv_site_packages(python: Path, *, cwd: Path, public_step: str | None = None) -> Path:
    result = _run(
        (str(python), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"),
        cwd=cwd,
        capture_output=True,
        public_step=public_step,
    )
    path = Path(result.stdout.strip())
    if not path.is_dir():
        if public_step is not None:
            raise SystemExit(f"{public_step} returned a missing directory (exit status 0)")
        raise RuntimeError(f"venv site-packages directory does not exist: {path}")
    return path


def _create_venv(
    uv: str, python: str, directory: Path, *, cwd: Path, public_step: str | None = None
) -> Path:
    _run(
        (uv, "venv", "--quiet", "--python", python, str(directory)),
        cwd=cwd,
        public_step=public_step,
    )
    return _venv_python(directory, public_step=public_step)


def _assert_wheel_contents(wheel: Path) -> str:
    """Reject every wheel member outside runtime packages and one dist-info."""
    with zipfile.ZipFile(wheel) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
        dist_infos = sorted(
            {name.split("/", maxsplit=1)[0] for name in names if ".dist-info/" in name}
        )
        if len(dist_infos) != 1 or not dist_infos[0].endswith(".dist-info"):
            raise AssertionError(
                f"wheel must contain exactly one dist-info directory: {dist_infos}"
            )
        dist_info = dist_infos[0]
        for name in names:
            if name.startswith(_RUNTIME_PREFIXES) or name.startswith(f"{dist_info}/"):
                continue
            raise AssertionError(f"wheel contains non-runtime content: {name}")
        if "qulomb/py.typed" not in names:
            raise AssertionError("wheel is missing qulomb/py.typed")
        metadata_name = f"{dist_info}/METADATA"
        if metadata_name not in names:
            raise AssertionError("wheel is missing dist-info/METADATA")
        metadata = archive.read(metadata_name).decode("utf-8")
        if "Name: qulomb\n" not in metadata:
            raise AssertionError("wheel metadata has an unexpected distribution name")
        fields = Parser().parsestr(metadata)
        for filename in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.txt"):
            if filename not in fields.get_all("License-File", []):
                raise AssertionError(f"wheel metadata is missing License-File: {filename}")
            license_path = f"{dist_info}/licenses/{filename}"
            if license_path not in names or not archive.read(license_path).strip():
                raise AssertionError(f"wheel is missing a non-empty license file: {filename}")
        if any(forbidden in name for name in names for forbidden in _FORBIDDEN_NAMES):
            raise AssertionError("wheel contains an excluded optional or tooling package")
    return dist_info


def build_wheel(
    project_root: Path,
    python: str,
    *,
    maturin: str,
    output_directory: Path,
) -> Path:
    """Build and inspect exactly one wheel for python."""
    output_directory.mkdir(parents=True, exist_ok=True)
    _run(
        (
            maturin,
            "build",
            "--locked",
            "--interpreter",
            python,
            "--out",
            str(output_directory),
        ),
        cwd=project_root,
    )
    wheels = sorted(output_directory.glob("*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"expected one wheel, found {len(wheels)} in {output_directory}")
    _assert_wheel_contents(wheels[0])
    return wheels[0]


def _probe(
    python: Path,
    source: str,
    *,
    project_root: Path,
    cwd: Path,
    device: str = "cpu",
    deny_nix: bool = False,
    public_step: str | None = None,
) -> dict[str, object]:
    probe = cwd / "probe.py"
    command = [str(python), "-I", str(probe), str(project_root), device]
    if deny_nix:
        if sys.platform != "darwin":
            raise RuntimeError("--deny-nix requires macOS sandbox-exec")
        profile = (
            '(version 1)(allow default)(deny file-read* (subpath "/nix") '
            '(subpath "/opt/homebrew") (subpath "/usr/local") '
            f"(subpath {json.dumps(str(project_root))}))"
        )
        command = ["/usr/bin/sandbox-exec", "-p", profile, *command]
        source = (
            """
import os
import sys
for blocked in ("/nix/store", sys.argv[1]):
    try:
        os.listdir(blocked)
    except PermissionError:
        pass
    else:
        raise AssertionError(f"Read denial was not enforced: {blocked}")
"""
            + source
        )
    probe.write_text(textwrap.dedent(source), encoding="utf-8")
    try:
        result = _run(
            command,
            cwd=cwd,
            capture_output=True,
            public_step=public_step,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"probe failed ({exc.returncode}): stdout={exc.stdout!r} stderr={exc.stderr!r}"
        ) from exc
    try:
        if public_step and "panicked at" in (result.stderr or ""):
            raise RuntimeError("native panic in consumer")
        lines = [line for line in result.stdout.splitlines() if line.strip()]
        if not lines:
            raise RuntimeError(f"probe produced no JSON output: {result.stderr}")
        try:
            value = json.loads(lines[-1])
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"probe did not produce JSON: {result.stdout}") from exc
        if not isinstance(value, dict):
            raise RuntimeError(f"probe returned an invalid result: {value!r}")
    except RuntimeError:
        if public_step is None:
            raise
        raise SystemExit(f"{public_step} returned invalid output (exit status 0)") from None
    return value


def _pip_check(uv: str, python: Path, *, cwd: Path, public_step: str | None = None) -> None:
    _run((uv, "pip", "check", "--quiet", "--python", str(python)), cwd=cwd, public_step=public_step)


def _assert_quri_versions(
    requirements: Sequence[str],
    installed: dict[str, object],
    *,
    public: bool = False,
) -> None:
    expected: dict[str, set[str]] = {
        "quri-parts-core": set(),
        "quri-parts-circuit": set(),
        "quri-parts-rust": set(),
    }
    for requirement in requirements:
        match = re.match(r"^(quri-parts-(?:core|circuit|rust))==([^\s;]+)", requirement)
        if match is not None:
            expected[match.group(1)].add(match.group(2))
    for distribution, key in (
        ("quri-parts-core", "quri_parts_core"),
        ("quri-parts-circuit", "quri_parts_circuit"),
        ("quri-parts-rust", "quri_parts_rust"),
    ):
        if not expected[distribution]:
            continue
        version = installed.get(key)
        if not isinstance(version, str) or version not in expected[distribution]:
            if public:
                raise SystemExit(
                    f"{distribution} probe reported an unexpected version (exit status 0)"
                )
            raise AssertionError(
                f"installed {distribution} version {version!r} is not locked: "
                f"{sorted(expected[distribution])}"
            )


def _locked_quri_requirements(
    project_root: Path,
    *,
    uv: str | None = None,
    python: str | None = None,
) -> list[str]:
    """Export the target environment's locked QURI dependency constraints."""
    command = [
        _executable(uv, "uv"),
        "export",
        "--locked",
        "--format",
        "requirements.txt",
        "--no-dev",
        "--no-emit-project",
        "--no-emit-local",
        "--no-header",
        "--no-annotate",
        "--no-hashes",
        "--extra",
        "quri",
        "--python",
        python_executable(python, default=sys.executable, uv=uv),
    ]
    result = _run(command, cwd=project_root, capture_output=True)
    requirements = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not requirements:
        raise RuntimeError("uv export produced no locked QURI requirements")
    return requirements


def quri_requirements(
    mode: str,
    *,
    project_root: Path,
    explicit: Sequence[str] = (),
    uv: str | None = None,
    python: str | None = None,
) -> list[str]:
    """Resolve the requested QURI matrix mode without editing the lockfile."""
    if explicit:
        return list(explicit)
    numpy_requirement = "numpy<2.6"
    if mode == "lower":
        return [
            "quri-parts-core==0.28.0",
            "quri-parts-circuit==0.28.0",
            "quri-parts-rust==0.28.0",
            numpy_requirement,
        ]
    if mode == "current":
        return _locked_quri_requirements(project_root, uv=uv, python=python)
    if mode == "latest":
        return [numpy_requirement]
    raise ValueError(f"unsupported QURI install mode: {mode}")


def run_smoke(
    project_root: Path,
    wheel: Path,
    python: str,
    *,
    uv: str,
    ty: str,
    quri_requirements_: Sequence[str] = (),
    label: str = "wheel-smoke",
    require_metal: bool = False,
    only_binary: bool = False,
    base_only: bool = False,
    deny_nix: bool = False,
    source_free: bool = False,
    public: bool = False,
) -> dict[str, object]:
    """Run base and QURI consumers against two newly-created virtualenvs."""
    if source_free:
        if sys.platform != "linux" or Path("/nix").exists() or project_root.exists():
            raise RuntimeError("--source-free requires Linux without /nix or the checkout")
        if any(name in os.environ for name in ("LD_LIBRARY_PATH", "LD_PRELOAD")):
            raise RuntimeError("--source-free requires an empty loader environment")
        if require_metal:
            raise RuntimeError("--source-free is a CPU-only Linux consumer")
    _assert_wheel_contents(wheel)
    python_command = python_executable(python, uv=uv)
    version = _python_version(
        python_command, public_step="Python version check" if public else None
    )
    with tempfile.TemporaryDirectory(prefix="qulomb-wheel-smoke-") as temporary:
        root = Path(temporary)
        base_python = _create_venv(
            uv,
            python_command,
            root / "base",
            cwd=root,
            public_step="base virtualenv creation" if public else None,
        )
        install = (uv, "pip", "install", "--quiet", "--python")
        binary_args = ["--only-binary", ":all:"] if only_binary else []
        _run(
            (*install, str(base_python), *binary_args, str(wheel)),
            cwd=root,
            public_step="base wheel install" if public else None,
        )
        _pip_check(uv, base_python, cwd=root, public_step="base package check" if public else None)
        devices = ("cpu", "metal") if require_metal else ("cpu",)
        base_results = [
            _probe(
                base_python,
                _BASE_PROBE + (_DRIVERLESS_PROBE if source_free else ""),
                project_root=project_root,
                cwd=root,
                device=device,
                deny_nix=deny_nix,
                public_step=f"base {device} probe" if public else None,
            )
            for device in devices
        ]
        base = base_results[0]
        result = {
            "label": label,
            "wheel": wheel.name,
            "base": base_results,
            "deny_nix": deny_nix,
            "only_binary": only_binary,
            "source_free": source_free,
        }
        if not public:
            print(json.dumps(result, sort_keys=True), flush=True)

        consumer = root / "consumer.py"
        consumer.write_text(textwrap.dedent(_CONSUMER), encoding="utf-8")
        major, minor, *_ = version.split(".")
        _run(
            (
                ty,
                "check",
                "--python-version",
                f"{major}.{minor}",
                "--extra-search-path",
                str(
                    _venv_site_packages(
                        base_python,
                        cwd=root,
                        public_step="base site-packages lookup" if public else None,
                    )
                ),
                str(consumer),
            ),
            cwd=root,
            public_step="wheel type check" if public else None,
        )

        if base_only:
            return result

        quri_python = _create_venv(
            uv,
            python_command,
            root / "quri",
            cwd=root,
            public_step="QURI virtualenv creation" if public else None,
        )
        _run(
            (*install, str(quri_python), *binary_args, *quri_requirements_, f"{wheel}[quri]"),
            cwd=root,
            public_step="QURI wheel install" if public else None,
        )
        _pip_check(uv, quri_python, cwd=root, public_step="QURI package check" if public else None)
        quri_results = [
            _probe(
                quri_python,
                _QURI_PROBE,
                project_root=project_root,
                cwd=root,
                device=device,
                deny_nix=deny_nix,
                public_step=f"QURI {device} probe" if public else None,
            )
            for device in devices
        ]
        quri = quri_results[0]
        _assert_quri_versions(quri_requirements_, quri, public=public)

    result.update(
        {
            "quri": quri_results,
            "label": label,
            "python": quri.get("python", base.get("python", version)),
            "qulomb": base["qulomb"],
            "quri_parts_core": quri["quri_parts_core"],
            "quri_parts_circuit": quri["quri_parts_circuit"],
            "quri_parts_rust": quri["quri_parts_rust"],
        }
    )
    if not public:
        print(json.dumps(result, sort_keys=True))
    return result


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--python", help="target Python interpreter (defaults to this interpreter)")
    parser.add_argument("--wheel", type=Path, help="already-built wheel; otherwise build one")
    parser.add_argument("--maturin", help="maturin executable")
    parser.add_argument("--uv", help="uv executable")
    parser.add_argument("--ty", help="ty executable")
    parser.add_argument("--quri-mode", choices=("lower", "current", "latest"), default="current")
    parser.add_argument("--quri-requirement", action="append", default=[])
    parser.add_argument("--label", default="wheel-smoke")
    parser.add_argument(
        "--source-free",
        action="store_true",
        help="require a Linux consumer with no /nix or checkout mount",
    )
    parser.add_argument(
        "--require-metal", action="store_true", help="require CPU and actual Metal execution"
    )
    parser.add_argument(
        "--only-binary", action="store_true", help="forbid dependency source builds"
    )
    parser.add_argument(
        "--base-only", action="store_true", help="verify base separately from QURI dependencies"
    )
    parser.add_argument(
        "--deny-nix",
        action="store_true",
        help="deny Nix, Homebrew and checkout reads in macOS runtime probes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI options and run one isolated wheel smoke."""
    args = _parser().parse_args(argv)
    if args.source_free and not args.wheel:
        raise RuntimeError("--source-free requires an already-built --wheel")
    project_root = args.project_root.resolve()
    uv = _executable(args.uv, "uv")
    python = python_executable(args.python, uv=uv)
    ty = _executable(args.ty, "ty")
    with tempfile.TemporaryDirectory(prefix="qulomb-wheel-build-") as temporary:
        wheel = (
            args.wheel.resolve()
            if args.wheel
            else build_wheel(
                project_root,
                python,
                maturin=_executable(args.maturin, "maturin"),
                output_directory=Path(temporary),
            )
        )
        run_smoke(
            project_root,
            wheel,
            python,
            uv=uv,
            ty=ty,
            quri_requirements_=()
            if args.base_only
            else quri_requirements(
                args.quri_mode,
                project_root=project_root,
                explicit=args.quri_requirement,
                uv=uv,
                python=python,
            ),
            label=args.label,
            require_metal=args.require_metal,
            only_binary=args.only_binary,
            base_only=args.base_only,
            deny_nix=args.deny_nix,
            source_free=args.source_free,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
