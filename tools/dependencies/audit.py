"""Run the locked Rust and Python dependency audits."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from . import python_check, rust_check

ROOT = Path(__file__).resolve().parents[2]


def main(argv: Sequence[str] | None = None) -> int:
    """Audit one ecosystem or both ecosystems (the default)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ecosystem", choices=("rust", "python", "all"), default="all")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    ecosystem = args.ecosystem
    results: list[rust_check.CheckResult] = []

    if ecosystem in {"rust", "all"}:
        result, entries, inventory_error = rust_check.run_rust_audit(args.root)
        rust_check._render_inventory(entries)
        if inventory_error is not None:
            rust_check._render_result(inventory_error)
            results.append(inventory_error)
        rust_check._render_result(result)
        results.append(result)

    if ecosystem in {"python", "all"}:
        python_results, inventories = python_check.run_python_audit(args.root)
        python_check.render_license_inventory(inventories)
        python_check.render_results(python_results)
        results.extend(python_results)

    if any(result.status == "execerror" for result in results):
        status = "execerror"
        exit_code = rust_check.EXIT_EXECUTION_ERROR
    elif any(result.status == "vulnerability" for result in results):
        status = "vulnerability"
        exit_code = rust_check.EXIT_VULNERABILITY
    else:
        status = "ok"
        exit_code = rust_check.EXIT_OK
    print(f"dependency audit: status={status}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
