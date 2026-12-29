#!/usr/bin/env python3
"""Classify a Git range for the Markdown-only quality gate."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass

CONTRACT_MARKDOWN = {"CONTRIBUTING.md", "docs/compatibility.md", "docs/quri_gate_compatibility.md"}
METAL_PATHS = {
    ".github/workflows/quality.yml",
    "Cargo.lock",
    "Cargo.toml",
    "flake.lock",
    "flake.nix",
    "justfile",
    "pyproject.toml",
    "rust-toolchain.toml",
    "uv.lock",
}
METAL_PATH_PREFIXES = (
    ".github/workflows/",
    "crates/qulomb-core/",
    "crates/qulomb-python/",
    "python/qulomb/",
    "python/qulomb_quri/",
    "scripts/ci/",
    "tests/ci/",
    "tests/metal/",
    "tests/python/test_metal",
    "tests/quri/",
)
KNOWN_NON_METAL_PREFIXES = (
    "examples/",
    "tests/support/qulomb_reference/",
    "tests/reference/",
)
WORKFLOW_LINT_PATHS = {
    ".github/actionlint.yaml",
    ".github/dependabot.yml",
    "justfile",
}
WORKFLOW_LINT_PATH_PREFIXES = (".github/workflows/", "scripts/ci/")
RUST_TIER_PATHS = {
    "Cargo.lock",
    "Cargo.toml",
    "rust-toolchain.toml",
}
RUST_TIER_PATH_PREFIXES = ("crates/",)
QURI_MATRIX_PATHS = {
    "pyproject.toml",
    "tools/dependencies/matrix.py",
    "tools/dependencies/wheel_smoke.py",
    "uv.lock",
}
QURI_MATRIX_PATH_PREFIXES = ("python/qulomb_quri/", "tests/quri/")
DOCS_EXAMPLE_PATHS = {
    "README.md",
    "README.ja.md",
    "docs/user_guide.md",
    "docs/user_guide.ja.md",
} | {
    f"docs/site/{lang}/{article}.md"
    for lang in ("ja", "en")
    for article in ("index", "quickstart", "quri", "guide", "compatibility")
}
NULL_MODE = "000000"
REGULAR_MODE = "100644"
SYMLINK_MODE = "120000"
EMPTY_FORCE_REASON = "full gate forced without a reason"


class DiffParseError(ValueError):
    """Raised when Git diff output cannot be parsed safely."""


@dataclass(frozen=True)
class RawChange:
    """A mode-aware change parsed from Git raw diff output."""

    old_mode: str
    new_mode: str
    paths: tuple[str, ...]


def _git_diff(*args: str) -> bytes:
    result = subprocess.run(
        ["git", "diff", *args],
        check=True,
        capture_output=True,
    )
    return result.stdout


def _run_diff_check(base: str, head: str) -> int:
    result = subprocess.run(
        ["git", "diff", "--check", base, head],
        check=False,
        capture_output=True,
    )
    if result.returncode != 0:
        sys.stderr.buffer.write(result.stdout)
        sys.stderr.buffer.write(result.stderr)
    return result.returncode


def _resolve_revision(revision: str) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{object}}"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.stderr.write(result.stderr)
        return None
    object_id = result.stdout.strip()
    if len(object_id) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in object_id
    ):
        sys.stderr.write(f"git rev-parse returned an invalid object ID for {revision!r}\n")
        return None
    return object_id


def _nul_fields(data: bytes) -> list[bytes]:
    if not data:
        return []
    if not data.endswith(b"\0"):
        raise DiffParseError("NUL-delimited Git output lacks a final delimiter")
    return data[:-1].split(b"\0")


def _decode_path(value: bytes) -> str:
    return os.fsdecode(value)


def _parse_name_status(data: bytes) -> list[str]:
    fields = _nul_fields(data)
    paths: list[str] = []
    index = 0
    while index < len(fields):
        try:
            status = fields[index].decode("ascii")
        except UnicodeDecodeError as error:
            raise DiffParseError("name-status contains a non-ASCII status") from error
        index += 1
        if not status or status[0] not in "ACDMRTUXB":
            raise DiffParseError(f"unsupported name-status entry: {status!r}")

        path_count = 2 if status[0] in "CR" else 1
        if index + path_count > len(fields):
            raise DiffParseError("name-status entry is missing a path")
        paths.extend(_decode_path(path) for path in fields[index : index + path_count])
        index += path_count
    return paths


def _parse_raw(data: bytes) -> list[RawChange]:
    fields = _nul_fields(data)
    changes: list[RawChange] = []
    index = 0
    while index < len(fields):
        try:
            metadata = fields[index].decode("ascii")
        except UnicodeDecodeError as error:
            raise DiffParseError("raw diff contains non-ASCII metadata") from error
        index += 1

        parts = metadata.split()
        if len(parts) != 5 or not parts[0].startswith(":"):
            raise DiffParseError(f"unsupported raw diff metadata: {metadata!r}")
        old_mode = parts[0][1:]
        new_mode = parts[1]
        status = parts[4]
        if not status or status[0] not in "ACDMRTUXB":
            raise DiffParseError(f"unsupported raw diff status: {status!r}")

        path_count = 2 if status[0] in "CR" else 1
        if index + path_count > len(fields):
            raise DiffParseError("raw diff entry is missing a path")
        paths = tuple(_decode_path(path) for path in fields[index : index + path_count])
        index += path_count
        changes.append(RawChange(old_mode=old_mode, new_mode=new_mode, paths=paths))
    return changes


def _mode_reason(changes: list[RawChange]) -> str | None:
    for change in changes:
        path = change.paths[0]
        if SYMLINK_MODE in {change.old_mode, change.new_mode}:
            return f"symlink change requires full gate: {path}"
        existing_modes = {change.old_mode, change.new_mode} - {NULL_MODE}
        if existing_modes != {REGULAR_MODE}:
            return f"mode change requires full gate: {path}"
    return None


def _force_reason(force_full: str | None) -> str | None:
    if force_full is None:
        return None
    return force_full or EMPTY_FORCE_REASON


def _unresolved_result(base: str, head: str) -> dict[str, str | bool | list[str]]:
    reason = f"diff could not be resolved: base={base!r}, head={head!r}"
    return {
        "base": base,
        "docs_examples_required": True,
        "ecosystem_audit_python_required": True,
        "ecosystem_audit_rust_required": True,
        "head": head,
        "latest_rust_required": True,
        "metal_reason": reason,
        "metal_required": True,
        "markdown_only": False,
        "msrv_required": True,
        "paths": [],
        "quri_forward_required": True,
        "quri_matrix_required": True,
        "reason": reason,
        "workflow_lint_required": True,
    }


def _is_contract_markdown(path: str) -> bool:
    return path in CONTRACT_MARKDOWN


def _docs_examples_required(paths: list[str]) -> bool:
    """Return whether Markdown-only changes need the focused CPU examples."""
    return any(path in DOCS_EXAMPLE_PATHS for path in paths)


def _metal_reason(paths: list[str]) -> str | None:
    """Return a fail-closed Metal reason for a parsed path list."""
    for path in paths:
        if path in METAL_PATHS or path.startswith(METAL_PATH_PREFIXES):
            return f"Metal-facing path requires Metal gate: {path}"
        if _is_contract_markdown(path):
            return f"Metal-facing contract path requires Metal gate: {path}"
        if path.casefold().endswith(".md") or path.startswith(KNOWN_NON_METAL_PREFIXES):
            continue
        return f"unknown path requires Metal gate: {path}"
    return None


def _path_in(path: str, exact: set[str], prefixes: tuple[str, ...]) -> bool:
    return path in exact or path.startswith(prefixes)


def _tier_requirements(paths: list[str], *, forced: bool) -> dict[str, bool]:
    """Return the conditional CI tiers for a resolved change list."""
    if forced:
        return {
            "ecosystem_audit_python_required": True,
            "ecosystem_audit_rust_required": True,
            "latest_rust_required": True,
            "msrv_required": True,
            "quri_forward_required": True,
            "quri_matrix_required": True,
            "workflow_lint_required": True,
        }

    audit_python = any(path in {"pyproject.toml", "uv.lock"} for path in paths)
    audit_rust = any(
        path in {"Cargo.toml", "Cargo.lock"}
        or (path.startswith("crates/") and path.rsplit("/", maxsplit=1)[-1] == "Cargo.toml")
        for path in paths
    )
    return {
        "ecosystem_audit_python_required": audit_python,
        "ecosystem_audit_rust_required": audit_rust,
        "latest_rust_required": False,
        "msrv_required": any(
            _path_in(path, RUST_TIER_PATHS, RUST_TIER_PATH_PREFIXES) for path in paths
        ),
        "quri_forward_required": False,
        "quri_matrix_required": any(
            _path_in(path, QURI_MATRIX_PATHS, QURI_MATRIX_PATH_PREFIXES) for path in paths
        ),
        "workflow_lint_required": any(
            _path_in(path, WORKFLOW_LINT_PATHS, WORKFLOW_LINT_PATH_PREFIXES)
            or path.casefold().endswith(".sh")
            for path in paths
        ),
    }


def _classify(
    base: str, head: str, force_full: str | None
) -> dict[str, str | bool | list[str] | None]:
    forced_reason = _force_reason(force_full)
    try:
        paths = _parse_name_status(_git_diff("--name-status", "-z", "--find-renames", base, head))
        raw_changes = _parse_raw(_git_diff("--raw", "-z", "--find-renames", base, head))
        raw_paths = [path for change in raw_changes for path in change.paths]
        if raw_paths != paths:
            raise DiffParseError("name-status and raw diff paths disagree")
    except (DiffParseError, subprocess.CalledProcessError) as error:
        return {
            "base": base,
            "docs_examples_required": True,
            "ecosystem_audit_python_required": True,
            "ecosystem_audit_rust_required": True,
            "head": head,
            "latest_rust_required": True,
            "metal_reason": forced_reason or f"diff could not be parsed: {error}",
            "metal_required": True,
            "markdown_only": False,
            "msrv_required": True,
            "paths": [],
            "quri_forward_required": True,
            "quri_matrix_required": True,
            "reason": forced_reason or f"diff could not be parsed: {error}",
            "workflow_lint_required": True,
        }

    mode_reason = _mode_reason(raw_changes)
    reason = mode_reason
    if forced_reason is not None:
        reason = forced_reason
    elif reason is None and not paths:
        reason = "diff is empty"
    elif reason is None:
        contract_path = next((path for path in paths if _is_contract_markdown(path)), None)
        if contract_path is not None:
            reason = f"contract Markdown requires full gate: {contract_path}"
    if reason is None:
        non_markdown = next((path for path in paths if not path.casefold().endswith(".md")), None)
        if non_markdown is not None:
            reason = f"path is not Markdown: {non_markdown}"

    metal_reason = forced_reason or mode_reason or _metal_reason(paths)
    if metal_reason is None and not paths:
        metal_reason = "diff is empty"
    if metal_reason is None:
        metal_reason = "no Metal-facing paths changed"

    result = {
        "base": base,
        "docs_examples_required": _docs_examples_required(paths),
        "head": head,
        "latest_rust_required": False,
        "metal_reason": metal_reason,
        "metal_required": metal_reason != "no Metal-facing paths changed",
        "markdown_only": reason is None,
        "paths": paths,
        "reason": reason if reason is not None else "all changed paths are Markdown files",
    }
    result.update(_tier_requirements(paths, forced=forced_reason is not None))
    return result


def main() -> int:
    """Run the change-classifier CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--force-full")
    args = parser.parse_args()

    base = _resolve_revision(args.base)
    head = _resolve_revision(args.head)
    if base is None or head is None:
        print(json.dumps(_unresolved_result(args.base, args.head), ensure_ascii=True))
        return 0

    diff_check_status = _run_diff_check(base, head)
    if diff_check_status != 0:
        return diff_check_status

    print(json.dumps(_classify(base, head, args.force_full), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
