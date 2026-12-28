"""Bind one authenticated wheel to the exact installed extension, never to a Cargo doctor."""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import zipfile
from importlib import metadata
from importlib.machinery import PathFinder
from pathlib import Path, PurePosixPath


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _record_sha(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _wheel(wheel: Path, wheel_sha: str, native_sha: str) -> dict[str, str]:
    data = wheel.read_bytes()
    if _sha(data) != wheel_sha:
        raise ValueError("wheel does not match its external build receipt")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate archive members")
        (record,) = (n for n in names if n.endswith(".dist-info/RECORD"))
        rows = list(csv.reader(io.StringIO(archive.read(record).decode())))
        by_name = {name: (digest, size) for name, digest, size in rows}
        if len(by_name) != len(rows):
            raise ValueError("duplicate RECORD rows")
        packages = {}
        for name in names:
            if name.endswith("/") or not name.startswith(("qulomb/", "qulomb_quri/")):
                continue
            if any(part in (".", "..", "") for part in name.split("/")) or "\\" in name:
                raise ValueError(f"noncanonical package member: {name}")
            payload = archive.read(name)
            if by_name.get(name) != (_record_sha(payload), str(len(payload))):
                raise ValueError(f"wheel RECORD does not describe the actual bytes: {name}")
            packages[name] = _sha(payload)
    (native,) = (
        name
        for name in packages
        if name.startswith("qulomb/_native.") and PurePosixPath(name).suffix in (".so", ".pyd")
    )
    if packages[native] != native_sha:
        raise ValueError("native payload does not match its external build receipt")
    return packages


def _installed_probe(
    packages: dict[str, str], target: str, features: list[str]
) -> dict[str, object]:
    dist = metadata.distribution("qulomb")
    root = Path(dist.locate_file("")).resolve(strict=True)
    if sys.prefix == sys.base_prefix or not root.is_relative_to(Path(sys.prefix).resolve()):
        raise ValueError("expected a wheel installed into the isolated consumer environment")
    (native_path,) = (
        root / name
        for name in packages
        if name.startswith("qulomb/_native.") and PurePosixPath(name).suffix in (".so", ".pyd")
    )

    # Resolve without executing package code; compare every imported package file with the receipt.
    spec = PathFinder.find_spec("qulomb")
    if (
        spec is None
        or spec.origin is None
        or Path(spec.origin).resolve() != root / "qulomb/__init__.py"
        or tuple(spec.submodule_search_locations or ()) != (str(root / "qulomb"),)
    ):
        raise ValueError("qulomb does not resolve to the authenticated wheel installation")
    native_spec = PathFinder.find_spec("qulomb._native", [str(root / "qulomb")])
    if (
        native_spec is None
        or native_spec.origin is None
        or Path(native_spec.origin).resolve() != native_path
    ):
        raise ValueError("the loader would select a different native extension")
    installed_names = set()
    for package in ("qulomb", "qulomb_quri"):
        for path in (root / package).rglob("*"):
            if path.is_symlink():
                raise ValueError(f"unexpected symlink in the installed package: {path}")
            if path.is_file():
                installed_names.add(path.relative_to(root).as_posix())
    if installed_names != packages.keys():
        raise ValueError("installed package has missing or shadowing files")
    for name, expected in packages.items():
        candidate = root / name
        if candidate.resolve() != candidate or _sha(candidate.read_bytes()) != expected:
            raise ValueError(f"installed payload differs from the wheel: {name}")

    # Account for alternate loader/import origins again after execution.
    from qulomb import CircuitBuilder, Simulator, _native
    from qulomb.errors import (
        DeviceUnavailableError,
        InvalidCircuitError,
        UnsupportedCapabilityError,
        UnsupportedDeviceError,
    )

    if Path(_native.__file__).resolve() != native_path:
        raise ValueError("the loaded extension is not the authenticated wheel member")
    if (
        _native.native_target_os() != target
        or _native.vulkan_feature_enabled() is not ("vulkan" in features)
        or _native.cuda_feature_enabled() is not ("cuda" in features)
        or _native.metal_feature_enabled() is not ("metal" in features)
    ):
        raise ValueError("the installed extension contradicts its build target/features")

    # Force only this process' known test overrides; do not run any GPU.
    os.environ["QULOMB_FORCE_METAL_UNAVAILABLE"] = "1"
    os.environ["QULOMB_FORCE_CUDA_UNAVAILABLE"] = "1"

    cases = [
        ("auto", "f32", UnsupportedDeviceError),
        ("unrecognized", "f32", UnsupportedDeviceError),
        ("cpu", "unrecognized", UnsupportedCapabilityError),
        ("metal", "f64", UnsupportedCapabilityError),
        ("metal", "f32", DeviceUnavailableError),
    ]
    if "vulkan" not in features:
        cases.extend(("vulkan", p, UnsupportedDeviceError) for p in ("f32", "f64", "unrecognized"))
    else:
        cases.append(("vulkan", "unrecognized", UnsupportedCapabilityError))
        for precision in ("f32", "f64"):
            if target == "linux":
                Simulator(device="vulkan", precision=precision)
            else:
                cases.append(("vulkan", precision, UnsupportedCapabilityError))
    if "cuda" not in features:
        cases.extend(
            (("cuda", "f32", UnsupportedDeviceError), ("cuda", "f64", UnsupportedDeviceError))
        )
    else:
        unavailable = DeviceUnavailableError if target == "linux" else UnsupportedCapabilityError
        cases.extend((("cuda", "f32", unavailable), ("cuda", "f64", unavailable)))

    observed = {}
    for device, precision, expected in cases:
        try:
            Simulator(device=device, precision=precision)
        except (RuntimeError, ValueError) as exc:
            code, category = (
                ("device_unavailable", "device")
                if expected is DeviceUnavailableError
                else ("unsupported_capability", "unsupported")
            )
            if type(exc) is not expected or exc.error_code != code or exc.category != category:
                raise ValueError(f"wrong public error for {device}/{precision}: {exc!r}") from exc
            observed[f"{device}/{precision}"] = [expected.__name__, code, category]
        else:
            raise ValueError(f"unexpected admission of {device}/{precision}")

    circuit = CircuitBuilder(1).x(0).build()
    for precision, dtype in (("f32", "complex64"), ("f64", "complex128")):
        simulator = Simulator(device="cpu", precision=precision)
        state = simulator.run(circuit).to_numpy()
        prepared = simulator.run(circuit, initial_state=1).to_numpy()
        if (
            state.dtype.name != dtype
            or state.tolist() != [0j, 1 + 0j]
            or prepared.dtype.name != dtype
            or prepared.tolist() != [1 + 0j, 0j]
        ):
            raise ValueError(
                f"installed CPU {precision} positive does not preserve the initial basis"
            )
        try:
            simulator.run(circuit, initial_state=2)
        except InvalidCircuitError as exc:
            if exc.error_code != "invalid_input" or exc.category != "invalid":
                raise
        else:
            raise ValueError(f"installed CPU {precision} accepted an out-of-range basis")
    return {
        "native": str(native_path),
        "target": _native.native_target_os(),
        "features": features,
        "cpu": ["f32", "f64"],
        "constructor_errors": observed,
        "forced_availability": "this isolated process only; no GPU executed",
    }


def _main() -> None:
    if sys.argv[1:] == ["--installed-probe"]:
        packages, target, features = json.load(sys.stdin)
        print(json.dumps(_installed_probe(packages, target, features), sort_keys=True))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--wheel-sha", required=True)
    parser.add_argument("--native-sha", required=True)
    parser.add_argument(
        "--python", type=Path, help="already prepared isolated consumer interpreter"
    )
    parser.add_argument("--target", help="target from the same build receipt, not the host OS")
    parser.add_argument(
        "--features",
        choices=(
            "default",
            "metal",
            "cuda",
            "cuda,metal",
            "vulkan",
            "cuda,vulkan",
            "metal,vulkan",
            "cuda,metal,vulkan",
        ),
    )
    args = parser.parse_args()
    if len({bool(args.python), bool(args.target), bool(args.features)}) != 1:
        parser.error("specify --python, --target and --features together")
    packages = _wheel(args.wheel, args.wheel_sha, args.native_sha)
    result = {
        "archive": args.wheel.name,
        "wheel_sha256": args.wheel_sha,
        "native_sha256": args.native_sha,
    }
    if args.python:
        features = [] if args.features == "default" else args.features.split(",")
        child = subprocess.run(
            [args.python, "-IB", Path(__file__).resolve(), "--installed-probe"],
            input=json.dumps([packages, args.target, features]),
            capture_output=True,
            text=True,
            check=False,
        )
        if child.returncode:
            raise ValueError(f"installed wheel probe failed:\n{child.stderr}")
        result["installed"] = json.loads(child.stdout)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    _main()
