"""Locked Python dependency audit and license inventory."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from scripts.ci import release

from .rust_check import (
    EXIT_EXECUTION_ERROR,
    EXIT_OK,
    EXIT_VULNERABILITY,
    CheckResult,
)

ROOT = Path(__file__).resolve().parents[2]
Status = Literal["ok", "vulnerability", "execerror"]
_REQUIREMENT_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9_.-]*)\s*(?:==|===)\s*([^\s;]+)")
_UNKNOWN_METADATA_VALUES = frozenset(("UNKNOWN", "NONE"))
_METADATA_SCRIPT = """
import importlib.metadata
import json
import sys

fields = ("License-Expression", "License", "Classifier")
result = {}
for name in sys.argv[1:]:
    try:
        metadata = importlib.metadata.metadata(name)
    except importlib.metadata.PackageNotFoundError:
        result[name] = None
    else:
        result[name] = {
            field: metadata.get_all(field, [])
            for field in fields
        }
print(json.dumps(result, sort_keys=True))
"""


@dataclass(frozen=True)
class LicenseEntry:
    """One locked third-party Python package with its inventory status."""

    name: str
    version: str
    license: str = "unknown"


PROFILES: tuple[str, ...] = ("base", "quri", "reference", "test")


def _process(command: Sequence[str], *, cwd: Path) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return subprocess.CompletedProcess(command, 127, "", f"{type(exc).__name__}: {exc}")


def _run(command: Sequence[str], *, cwd: Path = ROOT) -> tuple[int, str]:
    """Run a command and return combined output without hiding failures."""
    result = _process(command, cwd=cwd)
    return result.returncode, (result.stdout + result.stderr).strip()


def _license_from_metadata(metadata: Mapping[str, object]) -> str:
    """Select the first usable license value exposed by installed metadata."""
    long_license: str | None = None
    for field in ("License-Expression", "License"):
        values = metadata.get(field, ())
        if isinstance(values, str):
            values = (values,)
        if isinstance(values, Sequence):
            for value in values:
                if not isinstance(value, str):
                    continue
                candidate = value.strip()
                if candidate and candidate.upper() not in _UNKNOWN_METADATA_VALUES:
                    if field == "License-Expression" or "\n" not in candidate:
                        return candidate
                    long_license = long_license or candidate

    classifiers = metadata.get("Classifier", ())
    if isinstance(classifiers, str):
        classifiers = (classifiers,)
    if isinstance(classifiers, Sequence):
        license_classifiers = [
            value.strip()
            for value in classifiers
            if isinstance(value, str) and value.strip().startswith("License ::")
        ]
        if license_classifiers:
            return " | ".join(license_classifiers)
    return long_license or "unknown"


def parse_requirements(
    output: str,
    metadata: Mapping[str, Mapping[str, object]] | None = None,
) -> list[LicenseEntry]:
    """Parse uv's pinned requirements and attach installed license metadata."""
    entries: list[LicenseEntry] = []
    for line in output.splitlines():
        match = _REQUIREMENT_RE.match(line)
        if match is not None:
            name, version = match.groups()
            if metadata is not None and name not in metadata:
                # A platform-marked lock entry may not be installed in this venv.
                continue
            license_value = _license_from_metadata((metadata or {}).get(name, {}))
            entries.append(LicenseEntry(name, version, license_value))
    return sorted(entries, key=lambda entry: (entry.name.lower(), entry.version))


def _requirements_text(output: str) -> str:
    """Strip uv diagnostics before handing pinned requirements to pip-audit."""
    lines = [
        line.strip() for line in output.splitlines() if _REQUIREMENT_RE.match(line) is not None
    ]
    return "\n".join(lines) + ("\n" if lines else "")


def _export_command(profile: str) -> tuple[str, ...]:
    """Build a lock-only export command for one dependency surface."""
    command = [
        "uv",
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
    ]
    if profile == "quri":
        command.extend(("--extra", "quri"))
    elif profile == "reference":
        command.extend(("--extra", "reference"))
    elif profile == "test":
        command.extend(("--group", "test"))
    elif profile != "base":
        raise ValueError(f"unknown Python dependency profile: {profile}")
    return tuple(command)


def _has_vulnerability(output: str) -> bool:
    """Recognize pip-audit findings while preserving execution failures."""
    lowered = output.lower()
    markers = (
        r"\bcve-\d{4}-\d+\b",
        r"\bghsa-[a-z0-9-]+\b",
        r"\bpysec-\d{4}-\d+\b",
        r"\bknown vulnerabilit(?:y|ies)\b",
    )
    return any(re.search(marker, lowered) for marker in markers)


def _pip_result(name: str, command: Sequence[str], status: int, output: str) -> CheckResult:
    """Classify a pip-audit invocation by finding type, not only exit status."""
    if status == 0:
        return CheckResult(name, "ok", tuple(command))
    result_status: Status = "vulnerability" if _has_vulnerability(output) else "execerror"
    return CheckResult(name, result_status, tuple(command), output)


def _release_audit_result(
    name: str, command: tuple[str, ...], audit: subprocess.CompletedProcess[str]
) -> CheckResult:
    output = (audit.stdout + audit.stderr).strip()
    error = CheckResult(name, "execerror", command, output)
    if audit.returncode not in (0, 1):
        return error
    try:
        report = json.loads(audit.stdout)
    except json.JSONDecodeError:
        return error
    if (
        not isinstance(report, dict)
        or set(report) != {"dependencies", "fixes"}
        or report["fixes"] != []
    ):
        return error
    packages = report.get("dependencies")
    if not isinstance(packages, list) or not packages:
        return error
    findings = []
    for package in packages:
        if (
            not isinstance(package, dict)
            or set(package) != {"name", "version", "vulns"}
            or not isinstance(package.get("name"), str)
            or not package["name"]
            or not isinstance(package.get("version"), str)
            or not package["version"]
            or not isinstance(package.get("vulns"), list)
        ):
            return error
        for vuln in package["vulns"]:
            if (
                not isinstance(vuln, dict)
                or set(vuln) != {"id", "aliases", "fix_versions", "description"}
                or not isinstance(vuln["id"], str)
                or not isinstance(vuln["description"], str)
                or any(
                    not isinstance(values, list)
                    or not all(isinstance(value, str) for value in values)
                    for values in (vuln["aliases"], vuln["fix_versions"])
                )
            ):
                return error
            findings.append((package["name"], package["version"], vuln["id"]))
    if audit.returncode == 0:
        if findings or audit.stderr.strip() != "No known vulnerabilities found":
            return error
        return CheckResult(name, "ok", command)
    if not findings:
        return error
    if findings != [("pillow", release.PILLOW_VERSION, release.PILLOW_ADVISORY)]:
        return CheckResult(name, "vulnerability", command, output)
    if audit.stderr.strip() != "Found 1 known vulnerability in 1 package":
        return error
    if datetime.now(UTC) >= release.PILLOW_DEADLINE:
        return CheckResult(name, "vulnerability", command, output)
    deadline = release.PILLOW_DEADLINE.isoformat().replace("+00:00", "Z")
    warning = (
        f"::warning::Release {release.VERSION} exception for "
        f"Pillow {release.PILLOW_VERSION} {release.PILLOW_ADVISORY} expires at {deadline}"
    )
    return CheckResult(name, "ok", command, warning)


def _venv_python(directory: Path) -> Path:
    """Return the interpreter path created by ``uv venv``."""
    return directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _collect_installed_metadata(
    profile: str,
    entries: Sequence[LicenseEntry],
    requirements_path: Path,
    *,
    root: Path,
) -> tuple[dict[str, dict[str, object]], CheckResult | None]:
    """Install one exported profile in isolation and read its distribution metadata."""
    if not entries:
        return {}, None

    with tempfile.TemporaryDirectory(prefix=f"qulomb-{profile}-metadata-") as temporary:
        environment = Path(temporary) / "venv"
        venv_command = ("uv", "venv", "--no-project", str(environment))
        status, output = _run(venv_command, cwd=root)
        if status:
            return {}, CheckResult(
                f"python-{profile}-license-metadata",
                "execerror",
                venv_command,
                output,
            )

        python = _venv_python(environment)
        install_command = (
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--requirement",
            str(requirements_path),
            "--no-deps",
            "--strict",
        )
        status, output = _run(install_command, cwd=root)
        if status:
            return {}, CheckResult(
                f"python-{profile}-license-metadata",
                "execerror",
                install_command,
                output,
            )

        names = tuple(entry.name for entry in entries)
        metadata_command = (str(python), "-I", "-c", _METADATA_SCRIPT, *names)
        status, output = _run(metadata_command, cwd=root)
        if status:
            return {}, CheckResult(
                f"python-{profile}-license-metadata",
                "execerror",
                metadata_command,
                output,
            )
        try:
            payload = json.loads(output)
        except json.JSONDecodeError as exc:
            return {}, CheckResult(
                f"python-{profile}-license-metadata",
                "execerror",
                metadata_command,
                f"invalid metadata JSON: {exc}: {output}",
            )
        if not isinstance(payload, dict) or any(
            value is not None and not isinstance(value, dict) for value in payload.values()
        ):
            return {}, CheckResult(
                f"python-{profile}-license-metadata",
                "execerror",
                metadata_command,
                f"invalid metadata payload: {payload!r}",
            )
        return {
            name: value
            for name, value in payload.items()
            if isinstance(name, str) and isinstance(value, dict)
        }, None


def run_python_audit(
    root: Path = ROOT,
) -> tuple[list[CheckResult], dict[str, list[LicenseEntry]]]:
    """Audit base, optional, reference, and test lock surfaces."""
    results: list[CheckResult] = []
    inventories: dict[str, list[LicenseEntry]] = {}
    for profile in PROFILES:
        export_command = _export_command(profile)
        status, output = _run(export_command, cwd=root)
        inventories[profile] = parse_requirements(output) if status == 0 else []
        if status:
            results.append(
                CheckResult(
                    f"python-{profile}-export",
                    "execerror",
                    export_command,
                    output,
                )
            )
            continue

        with tempfile.NamedTemporaryFile(
            mode="w",
            prefix=f"qulomb-{profile}-",
            suffix=".txt",
            encoding="utf-8",
            delete=False,
        ) as requirements:
            requirements.write(_requirements_text(output))
            requirements_path = Path(requirements.name)
        try:
            exported_entries = parse_requirements(output)
            metadata, metadata_error = _collect_installed_metadata(
                profile,
                exported_entries,
                requirements_path,
                root=root,
            )
            inventories[profile] = parse_requirements(output, metadata)
            if metadata_error is not None:
                results.append(metadata_error)

            release_audit = (
                profile == "quri"
                and os.environ.get("QULOMB_RELEASE_AUDIT") == release.VERSION
                and any(
                    entry.name.lower() == "pillow" and entry.version == release.PILLOW_VERSION
                    for entry in exported_entries
                )
                and datetime.now(UTC) < release.PILLOW_DEADLINE
            )
            command = (
                "pip-audit",
                "--strict",
                "--format",
                "json" if release_audit else "columns",
                "-r",
                str(requirements_path),
            )
            if shutil.which("pip-audit") is None:
                result = CheckResult(
                    f"python-{profile}-pip-audit",
                    "execerror",
                    command,
                    "pip-audit was not found; enter the Nix development shell",
                )
            elif release_audit:
                result = _release_audit_result(
                    f"python-{profile}-pip-audit", command, _process(command, cwd=root)
                )
            else:
                audit_status, audit_output = _run(command, cwd=root)
                result = _pip_result(
                    f"python-{profile}-pip-audit",
                    command,
                    audit_status,
                    audit_output,
                )
        finally:
            with contextlib.suppress(OSError):
                requirements_path.unlink()
        results.append(result)
    return results, inventories


def render_license_inventory(inventories: dict[str, Sequence[LicenseEntry]]) -> None:
    """Print unknown values and the undecided compliance boundary."""
    print("python license inventory: compliance undecided; no allowlist applied")
    unknown = 0
    for profile in PROFILES:
        for entry in inventories.get(profile, ()):
            print(
                f"python license: profile={profile} package={entry.name} "
                f"version={entry.version} license={entry.license}"
            )
            unknown += entry.license == "unknown"
    print(f"python license unknown: {unknown}")


def render_results(results: Sequence[CheckResult]) -> None:
    """Print Python audit results with an explicit failure category."""
    for result in results:
        print(f"{result.name}: status={result.status}")
        if result.status != "ok":
            print(f"{result.name}: error_kind={result.status}")
            print(f"{result.name}: command={' '.join(result.command)}")
        if result.output:
            print(result.output)


def result_exit_code(results: Sequence[CheckResult]) -> int:
    """Map a set of results to the common audit exit contract."""
    if any(result.status == "execerror" for result in results):
        return EXIT_EXECUTION_ERROR
    if any(result.status == "vulnerability" for result in results):
        return EXIT_VULNERABILITY
    return EXIT_OK


def main() -> int:
    """Run the Python audit directly for local debugging."""
    results, inventories = run_python_audit(ROOT)
    render_license_inventory(inventories)
    render_results(results)
    return result_exit_code(results)


if __name__ == "__main__":
    raise SystemExit(main())
