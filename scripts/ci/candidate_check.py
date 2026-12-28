"""Validate final wheel bytes using the existing isolated distribution checks."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from scripts.ci import release
from tools.dependencies import wheel_smoke


def main(argv: list[str] | None = None) -> None:
    """Require every consumer check before writing hash-bound success evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("built", type=Path, nargs="?", default=Path("built"))
    parser.add_argument("validated", type=Path, nargs="?", default=Path("validated"))
    args = parser.parse_args(argv if argv is not None else [])
    built, destination = args.built.resolve(), args.validated.resolve()
    target = os.environ["TARGET"]
    release.require(target in release.TARGETS, "target not allowlisted")
    root = Path.cwd()
    identity = release.inputs()
    wheel = built / release.filename(target, identity["version"])
    record = release.wheel_record(wheel, target, root)
    mac = target.startswith("macos")
    source = root if mac else Path("/absent-source")
    toolchain = json.loads((built / "toolchain.json").read_text())
    if mac:
        release.qualify_mac()
    release.validate_toolchain(toolchain, mac=mac)
    result = wheel_smoke.run_smoke(
        source,
        wheel,
        sys.executable,
        uv="uv",
        ty="ty",
        quri_requirements_=(
            "quri-parts-core==0.28.0",
            "quri-parts-circuit==0.28.0",
            "quri-parts-rust==0.28.0",
        ),
        require_metal=mac,
        only_binary=True,
        deny_nix=mac,
        source_free=not mac,
        public=True,
    )
    release.require(result["qulomb"] == identity["version"], "installed wheel version differs")
    with tempfile.TemporaryDirectory(prefix="qulomb-candidate-") as temporary:
        consumer = Path(temporary)
        python = wheel_smoke._create_venv(
            "uv",
            sys.executable,
            consumer / "venv",
            cwd=consumer,
            public_step="example virtualenv creation",
        )
        wheel_smoke._run(
            (
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                str(python),
                "--only-binary",
                ":all:",
                f"{wheel}[quri]",
                "quri-parts-core==0.28.0",
                "quri-parts-circuit==0.28.0",
                "quri-parts-rust==0.28.0",
            ),
            cwd=consumer,
            public_step="example wheel install",
        )
        wheel_smoke._pip_check("uv", python, cwd=consumer, public_step="example package check")
        for device in ("cpu", "metal") if mac else ("cpu",):
            code = (root / "examples/quri_estimator_helpers.py").read_text()
            code = code.split('if __name__ == "__main__":')[0]
            probe = code + (
                "\nimport json, sys\ndevice = sys.argv[2]\n"
                "precision = 'f32' if device == 'metal' else 'f64'\n"
                "print(json.dumps(run_vqe(device=device, precision=precision, "
                "iterations=2, measured_runs=1)))\n"
            )
            wheel_smoke._probe(
                python,
                probe,
                project_root=source,
                cwd=consumer,
                device=device,
                deny_nix=mac,
                public_step=f"VQE {device} probe",
            )
        code = (root / "examples/quri_density_matrix.py").read_text()
        code = code.split('if __name__ == "__main__":')[0]
        wheel_smoke._probe(
            python,
            code + '\nmain()\nimport json\nprint(json.dumps({"noise": "passed"}))\n',
            project_root=source,
            cwd=consumer,
            deny_nix=mac,
            public_step="noise probe",
        )
        result_packages = wheel_smoke._run(
            ("uv", "pip", "list", "--format", "json", "--python", str(python)),
            cwd=consumer,
            public_step="installed package inventory",
        )
        try:
            packages = json.loads(result_packages.stdout)
            dependencies = [f"{package['name']}=={package['version']}" for package in packages]
        except (ValueError, TypeError, KeyError):
            raise SystemExit(
                "installed package inventory returned invalid output (exit status 0)"
            ) from None
        release.validate_dependency_versions(dependencies)
    checks = ["base", "quri", "types", "vqe", "noise"]
    if mac:
        checks.append("metal")
    else:
        baseline = os.environ["CONSUMER_GLIBC"]
        release.require(baseline in release.LINUX_GLIBC, "unsupported glibc baseline")
        checks.extend(["driverless", baseline])
    release.require(
        release.wheel_record(wheel, target, root) == record, "wheel changed during validation"
    )
    evidence = {
        "identity": identity,
        "target": target,
        "wheel": record,
        "checks": checks,
        "toolchain": toolchain,
        "python": sys.version,
        "resolved_dependencies": dependencies,
    }
    if mac:
        metal = {"wheel_sha256": record["sha256"]}
        for check in ("base", "quri"):
            probe = next(item for item in result[check] if item["device"] == "metal")
            release.require(probe["qulomb"] == identity["version"], "Metal wheel version differs")
            metal[check] = {"device": probe["device"], "qulomb": probe["qulomb"]}
        evidence["metal"] = metal
    destination.mkdir(exist_ok=True)
    shutil.copyfile(wheel, destination / wheel.name)
    (destination / f"{target}.json").write_text(
        json.dumps(evidence, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
