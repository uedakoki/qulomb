"""Cargo dependency, license, and toolchain checks.

The module deliberately keeps the policy surface small: ``cargo-deny`` checks
only advisories and bans, while license data is reported as an inventory.  No
license allowlist or project-specific legal decision belongs in this check.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[2]
MSRV = "1.95.0"
EXIT_OK = 0
EXIT_EXECUTION_ERROR = 1
EXIT_VULNERABILITY = 2

Status = Literal["ok", "vulnerability", "execerror"]


@dataclass(frozen=True)
class CheckResult:
    """A human-rendered command result with a stable failure category."""

    name: str
    status: Status
    command: tuple[str, ...]
    output: str = ""

    @property
    def exit_code(self) -> int:
        """Return the process exit code used by the dependency CLI."""
        return {
            "ok": EXIT_OK,
            "execerror": EXIT_EXECUTION_ERROR,
            "vulnerability": EXIT_VULNERABILITY,
        }[self.status]


@dataclass(frozen=True)
class LicenseEntry:
    """One third-party Cargo package's declared license metadata."""

    name: str
    version: str
    license: str


def _run(command: Sequence[str], *, cwd: Path = ROOT) -> tuple[int, str, str]:
    """Run one command and keep structured stdout separate from diagnostics."""
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return 127, "", f"{type(exc).__name__}: {exc}"
    return result.returncode, result.stdout, result.stderr


def _vulnerability_output(output: str) -> bool:
    """Recognize cargo-deny advisory findings without masking tool failures."""
    lowered = output.lower()
    markers = (
        r"\brustsec-\d{4}-\d{4}\b",
        r"\bcve-\d{4}-\d+\b",
        r"\bghsa-[a-z0-9-]+\b",
        r"\b(?:known )?vulnerabilit(?:y|ies)\b",
        r"security advisory",
        r"advisories found",
    )
    return any(re.search(marker, lowered) for marker in markers)


def _classify_command(name: str, command: Sequence[str], status: int, output: str) -> CheckResult:
    """Map a command status to the audit's vulnerability/execerror contract."""
    if status == 0:
        return CheckResult(name, "ok", tuple(command), output)
    failure: Status = "vulnerability" if _vulnerability_output(output) else "execerror"
    return CheckResult(name, failure, tuple(command), output)


def third_party_license_inventory(metadata: dict[str, object]) -> list[LicenseEntry]:
    """Extract third-party packages without applying a license policy."""
    packages = metadata.get("packages")
    if not isinstance(packages, list):
        raise ValueError("cargo metadata did not contain a package list")

    entries: list[LicenseEntry] = []
    for package in packages:
        if not isinstance(package, dict):
            raise ValueError("cargo metadata contained a malformed package")
        name = package.get("name")
        version = package.get("version")
        source = package.get("source")
        if not isinstance(name, str) or not isinstance(version, str):
            raise ValueError("cargo metadata package is missing name/version")
        # Workspace/path packages are the local project, not third-party input.
        if source is None or (isinstance(source, str) and source.startswith("path+")):
            continue
        declared_license = package.get("license")
        license_file = package.get("license_file")
        if isinstance(declared_license, str) and declared_license.strip():
            license_value = declared_license.strip()
        elif isinstance(license_file, str) and license_file.strip():
            license_value = f"license-file:{license_file.strip()}"
        else:
            license_value = "unknown"
        entries.append(LicenseEntry(name, version, license_value))
    return sorted(entries, key=lambda entry: (entry.name, entry.version))


def _license_inventory(root: Path) -> tuple[list[LicenseEntry], CheckResult | None]:
    """Read the feature-unified Cargo graph and return inventory data."""
    command = ("cargo", "metadata", "--locked", "--all-features", "--format-version", "1")
    status, stdout, stderr = _run(command, cwd=root)
    if status:
        return [], CheckResult(
            "rust-license-inventory", "execerror", command, (stdout + stderr).strip()
        )
    try:
        metadata = json.loads(stdout)
        entries = third_party_license_inventory(metadata)
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        return [], CheckResult(
            "rust-license-inventory",
            "execerror",
            command,
            f"{type(exc).__name__}: {exc}\n{stderr}".strip(),
        )
    return entries, None


def run_rust_audit(root: Path = ROOT) -> tuple[CheckResult, list[LicenseEntry], CheckResult | None]:
    """Run cargo-deny advisories/bans and return the license inventory."""
    entries, inventory_error = _license_inventory(root)
    # ``all-features`` is owned by deny.toml's graph section; cargo-deny 0.19
    # does not expose a check-level --all-features switch.
    command = ("cargo", "deny", "check", "advisories", "bans")
    if shutil.which("cargo-deny") is None:
        deny_result = CheckResult(
            "rust-cargo-deny",
            "execerror",
            command,
            "cargo-deny was not found; enter the Nix development shell",
        )
    else:
        status, stdout, stderr = _run(command, cwd=root)
        output = (stdout + stderr).strip()
        deny_result = _classify_command("rust-cargo-deny", command, status, output)
    return deny_result, entries, inventory_error


def _render_inventory(entries: Sequence[LicenseEntry]) -> None:
    """Print the inventory, including unknown values, without compliance claims."""
    print("rust license inventory: compliance undecided; no allowlist applied")
    for entry in entries:
        print(f"rust license: {entry.name} {entry.version} license={entry.license}")
    unknown = sum(entry.license == "unknown" for entry in entries)
    print(f"rust license unknown: {unknown}")


def _render_result(result: CheckResult) -> None:
    """Print one command result in a stable, human-readable form."""
    print(f"{result.name}: status={result.status}")
    if result.status != "ok":
        print(f"{result.name}: error_kind={result.status}")
        print(f"{result.name}: command={' '.join(result.command)}")
        if result.output:
            print(result.output)


def _toolchain_check(root: Path, toolchain: str, target: str, *cargo_args: str) -> CheckResult:
    name = "latest-all-features-check" if toolchain == "stable" else target
    env = os.environ.copy()
    for variable in ("RUSTUP_TOOLCHAIN", "RUSTC", "RUSTDOC"):
        env.pop(variable, None)
    try:
        if toolchain == "stable":
            env["RUSTUP_HOME"] = str(root / "target/rustup-stable")
            command = (
                "rustup",
                "toolchain",
                "install",
                "stable",
                "--profile",
                "minimal",
                "--no-self-update",
            )
            update = subprocess.run(
                list(command), cwd=root, env=env, capture_output=True, text=True
            )
            if update.returncode:
                return CheckResult(name, "execerror", command, update.stderr.strip())
        command = ("rustup", "run", "--install", toolchain, "rustc", "--print", "sysroot")
        result = subprocess.run(list(command), cwd=root, env=env, capture_output=True, text=True)
        if result.returncode or not Path(result.stdout.strip()).is_absolute():
            return CheckResult(
                name, "execerror", command, result.stderr.strip() or "no Rust sysroot"
            )
        # rustup selects Cargo, but Cargo may still find the Nix compiler on PATH.
        binaries = Path(result.stdout.strip()) / "bin"
        command = ("rustup", "run", toolchain, "cargo", *cargo_args)
        process = subprocess.run(
            list(command),
            cwd=root,
            env=env
            | {
                "RUSTC": str(binaries / "rustc"),
                "RUSTDOC": str(binaries / "rustdoc"),
                "CARGO_TARGET_DIR": str(root / "target" / target),
            },
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        return CheckResult(name, "execerror", command, f"{type(exc).__name__}: {exc}")
    return _classify_command(
        name, command, process.returncode, (process.stdout + process.stderr).strip()
    )


def run_msrv_checks(root: Path = ROOT) -> list[CheckResult]:
    """Run both CPU checks with the minimum supported compiler."""
    return [
        _toolchain_check(
            root,
            MSRV,
            "msrv-test",
            "test",
            "--locked",
            "-p",
            "qulomb-core",
            "--no-default-features",
        ),
        _toolchain_check(
            root,
            MSRV,
            "msrv-check",
            "check",
            "--locked",
            "--workspace",
            "--all-targets",
            "--no-default-features",
        ),
    ]


def run_latest_check(root: Path = ROOT) -> CheckResult:
    """Compile all targets and features on rustup's stable channel."""
    return _toolchain_check(
        root,
        "stable",
        "latest-all-features",
        "check",
        "--locked",
        "--workspace",
        "--all-targets",
        "--all-features",
    )


def _main_audit(root: Path) -> int:
    result, entries, inventory_error = run_rust_audit(root)
    _render_inventory(entries)
    if inventory_error is not None:
        _render_result(inventory_error)
    _render_result(result)
    if inventory_error is not None:
        return inventory_error.exit_code
    return result.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected Rust dependency/toolchain check."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "check",
        nargs="?",
        choices=("audit", "msrv", "latest", "all"),
        default="audit",
    )
    args = parser.parse_args(argv)
    if args.check == "audit":
        return _main_audit(ROOT)

    results = run_msrv_checks(ROOT) if args.check in {"msrv", "all"} else []
    if args.check in {"latest", "all"}:
        results.append(run_latest_check(ROOT))
    for result in results:
        _render_result(result)
    if any(result.status == "execerror" for result in results):
        return EXIT_EXECUTION_ERROR
    if any(result.status == "vulnerability" for result in results):
        return EXIT_VULNERABILITY
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
