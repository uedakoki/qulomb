"""Lint GitHub Actions workflows and tracked shell scripts."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

from .rust_check import EXIT_EXECUTION_ERROR, EXIT_OK, CheckResult

ROOT = Path(__file__).resolve().parents[2]


def _run(command: Sequence[str], *, cwd: Path = ROOT) -> tuple[int, str]:
    """Run one lint command and retain its diagnostics."""
    try:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    return result.returncode, (result.stdout + result.stderr).strip()


def _tracked_shell_scripts(root: Path) -> tuple[list[Path], CheckResult | None]:
    """Return only shell scripts tracked by Git, failing closed on Git errors."""
    command = ("git", "ls-files", "--", "*.sh")
    status, output = _run(command, cwd=root)
    if status:
        return [], CheckResult("tracked-shell-scripts", "execerror", command, output)
    scripts = [Path(line) for line in output.splitlines() if line.strip()]
    return scripts, None


def run_lint(root: Path = ROOT) -> list[CheckResult]:
    """Run actionlint with ShellCheck integration and ShellCheck on tracked scripts."""
    results: list[CheckResult] = []
    actionlint = shutil.which("actionlint")
    shellcheck = shutil.which("shellcheck")
    action_command = (
        (actionlint or "actionlint"),
        "-shellcheck",
        (shellcheck or "shellcheck"),
    )
    if actionlint is None:
        results.append(
            CheckResult(
                "actionlint",
                "execerror",
                action_command,
                "actionlint was not found; enter the Nix development shell",
            )
        )
    elif shellcheck is None:
        results.append(
            CheckResult(
                "actionlint",
                "execerror",
                action_command,
                "shellcheck was not found; actionlint integration is required",
            )
        )
    else:
        status, output = _run(action_command, cwd=root)
        results.append(
            CheckResult("actionlint", "ok" if status == 0 else "execerror", action_command, output)
        )

    scripts, script_error = _tracked_shell_scripts(root)
    if script_error is not None:
        results.append(script_error)
    elif shellcheck is None:
        results.append(
            CheckResult(
                "shellcheck",
                "execerror",
                ("shellcheck",),
                "shellcheck was not found; enter the Nix development shell",
            )
        )
    elif not scripts:
        print("shellcheck: no tracked shell scripts")
    else:
        for script in scripts:
            command = (shellcheck, "--external-sources", "--shell=bash", str(script))
            status, output = _run(command, cwd=root)
            results.append(
                CheckResult(
                    f"shellcheck:{script}",
                    "ok" if status == 0 else "execerror",
                    command,
                    output,
                )
            )
    return results


def render_results(results: Sequence[CheckResult]) -> None:
    """Print lint results and classify nonzero outcomes as execution errors."""
    for result in results:
        print(f"{result.name}: status={result.status}")
        if result.status != "ok":
            print(f"{result.name}: error_kind={result.status}")
            print(f"{result.name}: command={' '.join(result.command)}")
            if result.output:
                print(result.output)


def main(argv: Sequence[str] | None = None) -> int:
    """Run workflow and shell linting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    results = run_lint(args.root)
    render_results(results)
    return (
        EXIT_EXECUTION_ERROR if any(result.status == "execerror" for result in results) else EXIT_OK
    )


if __name__ == "__main__":
    raise SystemExit(main())
