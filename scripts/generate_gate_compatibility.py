#!/usr/bin/env python3
# ruff: noqa: E501
"""Generate the cross-language QURI gate compatibility catalog."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

SCHEMA_PATH = Path("schemas/quri_gate_compatibility.json")
PYTHON_OUTPUT = Path("python/qulomb_quri/_generated_gate_compatibility.py")
MARKDOWN_OUTPUT = Path("docs/quri_gate_compatibility.md")

ROW_FIELDS = {
    "quri_name",
    "classification",
    "builder_method",
    "target_arity",
    "control_arity",
    "parameter_shape",
}
TOP_FIELDS = {"schema_version", "quri_parts_version", "gates"}
CLASSIFICATIONS = {"DIRECT_CONCRETE", "BIND_TO_CONCRETE", "EXPLICITLY_UNSUPPORTED"}
EXPECTED_COUNTS = {
    "DIRECT_CONCRETE": 42,
    "BIND_TO_CONCRETE": 4,
    "EXPLICITLY_UNSUPPORTED": 1,
}
EXPECTED_QURI_GATE_NAMES = (
    "Identity",
    "X",
    "Y",
    "Z",
    "H",
    "S",
    "Sdag",
    "SqrtX",
    "SqrtXdag",
    "SqrtY",
    "SqrtYdag",
    "T",
    "Tdag",
    "RX",
    "RY",
    "RZ",
    "U1",
    "U2",
    "U3",
    "MCX",
    "MCY",
    "MCZ",
    "MCH",
    "MCRX",
    "MCRY",
    "MCRZ",
    "MCU1",
    "MCS",
    "MCSdag",
    "MCT",
    "MCTdag",
    "MCSqrtX",
    "MCSqrtXdag",
    "MCSqrtY",
    "MCSqrtYdag",
    "CNOT",
    "CZ",
    "SWAP",
    "TOFFOLI",
    "Pauli",
    "PauliRotation",
    "UnitaryMatrix",
    "ParametricRX",
    "ParametricRY",
    "ParametricRZ",
    "ParametricPauliRotation",
    "Measurement",
)


def load_catalog(path: Path) -> object:
    """Load a JSON catalog without consulting installed QURI packages."""
    try:
        with path.open(encoding="utf-8") as stream:
            return json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"unable to load catalog {path}: {exc}") from exc


def _validate_arity(value: object, *, field: str, row_name: str) -> None:
    if isinstance(value, bool):
        raise ValueError(f"{row_name}.{field} must be an integer or range")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{row_name}.{field} must be non-negative")
        return
    if not isinstance(value, dict) or set(value) != {"min", "max"}:
        raise ValueError(f"{row_name}.{field} must be an integer or {{min,max}} range")
    minimum = value["min"]
    maximum = value["max"]
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 0:
        raise ValueError(f"{row_name}.{field}.min must be a non-negative integer")
    if maximum is not None and (
        isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < minimum
    ):
        raise ValueError(f"{row_name}.{field}.max must be null or an integer >= min")


def validate_catalog(catalog: object) -> None:
    """Validate schema shape, exact partition, and dispatch metadata."""
    if not isinstance(catalog, dict):
        raise ValueError("catalog must be an object")
    if set(catalog) != TOP_FIELDS:
        unknown = sorted(set(catalog) - TOP_FIELDS)
        missing = sorted(TOP_FIELDS - set(catalog))
        raise ValueError(f"catalog fields mismatch: unknown={unknown}, missing={missing}")
    if catalog["schema_version"] != 2:
        raise ValueError("schema_version must be 2")
    if catalog["quri_parts_version"] != "0.25.1":
        raise ValueError("quri_parts_version must be 0.25.1")
    gates = catalog["gates"]
    if not isinstance(gates, list):
        raise ValueError("gates must be an array")
    if len(gates) != 47:
        raise ValueError(f"catalog must contain exactly 47 gates, got {len(gates)}")
    names: list[str] = []
    for index, row in enumerate(gates):
        if not isinstance(row, dict):
            raise ValueError(f"gate row {index} must be an object")
        if set(row) != ROW_FIELDS:
            unknown = sorted(set(row) - ROW_FIELDS)
            missing = sorted(ROW_FIELDS - set(row))
            raise ValueError(
                f"gate row {index} fields mismatch: unknown={unknown}, missing={missing}"
            )
        name = row["quri_name"]
        if not isinstance(name, str) or not name:
            raise ValueError(f"gate row {index}.quri_name must be a non-empty string")
        if name in names:
            raise ValueError(f"duplicate quri_name: {name}")
        names.append(name)
        classification = row["classification"]
        if classification not in CLASSIFICATIONS:
            raise ValueError(f"{name}: unknown classification {classification!r}")
        _validate_arity(row["target_arity"], field="target_arity", row_name=name)
        _validate_arity(row["control_arity"], field="control_arity", row_name=name)
        shape = row["parameter_shape"]
        if shape is not None and not isinstance(shape, (str, list)):
            raise ValueError(f"{name}.parameter_shape must be null, string, or array")
        if isinstance(shape, list) and any(not isinstance(item, str) or not item for item in shape):
            raise ValueError(f"{name}.parameter_shape array must contain non-empty strings")
        builder = row["builder_method"]
        if classification == "DIRECT_CONCRETE":
            if not isinstance(builder, str) or not builder:
                raise ValueError(f"{name}: direct rows require builder_method")
        elif builder is not None:
            raise ValueError(f"{name}: non-direct rows require null builder_method")
    if tuple(names) != EXPECTED_QURI_GATE_NAMES:
        raise ValueError(
            "catalog quri_name order/content must match the approved exact-47 contract"
        )
    counts = Counter(row["classification"] for row in gates)
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"classification counts mismatch: {dict(counts)}")
    direct = {row["quri_name"] for row in gates if row["classification"] == "DIRECT_CONCRETE"}
    bound = {row["quri_name"] for row in gates if row["classification"] == "BIND_TO_CONCRETE"}
    rejected = {
        row["quri_name"] for row in gates if row["classification"] == "EXPLICITLY_UNSUPPORTED"
    }
    if direct & bound or direct & rejected or bound & rejected:
        raise ValueError("catalog partitions must be disjoint")
    if direct | bound | rejected != set(names):
        raise ValueError("catalog partitions must cover every gate")
    if rejected != {"Measurement"}:
        raise ValueError("Measurement must be the sole explicitly unsupported gate")
    if bound != {"ParametricRX", "ParametricRY", "ParametricRZ", "ParametricPauliRotation"}:
        raise ValueError(
            "bind-to-concrete partition must contain the four approved parametric gates"
        )


def render_python(catalog: object) -> str:
    """Render the typed Python catalog and frozen classification sets."""
    validate_catalog(catalog)
    rows = catalog["gates"]  # type: ignore[index]
    lines = [
        "# Generated by scripts/generate_gate_compatibility.py; DO NOT EDIT.",
        "# Source: schemas/quri_gate_compatibility.json (QURI Parts 0.25.1).",
        "from __future__ import annotations",
        "",
        "from dataclasses import dataclass",
        "from enum import StrEnum",
        "",
        "class CompatibilityClass(StrEnum):",
        '    DIRECT_CONCRETE = "DIRECT_CONCRETE"',
        '    BIND_TO_CONCRETE = "BIND_TO_CONCRETE"',
        '    EXPLICITLY_UNSUPPORTED = "EXPLICITLY_UNSUPPORTED"',
        "",
        "@dataclass(frozen=True)",
        "class QuriGateSpec:",
        "    quri_name: str",
        "    classification: CompatibilityClass",
        "    builder_method: str | None",
        "    target_arity: int | tuple[int, int | None]",
        "    control_arity: int | tuple[int, int | None]",
        "    parameter_shape: str | tuple[str, ...] | None",
        "",
        "QURI_GATE_SPECS = {",
    ]
    for row in rows:
        target = (
            row["target_arity"]
            if isinstance(row["target_arity"], int)
            else (row["target_arity"]["min"], row["target_arity"]["max"])
        )
        control = (
            row["control_arity"]
            if isinstance(row["control_arity"], int)
            else (row["control_arity"]["min"], row["control_arity"]["max"])
        )
        shape = row["parameter_shape"]
        if isinstance(shape, list):
            shape = tuple(shape)
        lines.append(
            f"    {row['quri_name']!r}: QuriGateSpec({row['quri_name']!r}, CompatibilityClass.{row['classification']}, {row['builder_method']!r}, {target!r}, {control!r}, {shape!r}),"
        )
    lines.extend(
        [
            "}",
            "QURI_GATE_NAMES = frozenset(QURI_GATE_SPECS)",
            "DIRECT_CONCRETE_QURI_NAMES = frozenset(name for name, spec in QURI_GATE_SPECS.items() if spec.classification is CompatibilityClass.DIRECT_CONCRETE)",
            "BIND_TO_CONCRETE_QURI_NAMES = frozenset(name for name, spec in QURI_GATE_SPECS.items() if spec.classification is CompatibilityClass.BIND_TO_CONCRETE)",
            "EXPLICITLY_UNSUPPORTED_QURI_NAMES = frozenset(name for name, spec in QURI_GATE_SPECS.items() if spec.classification is CompatibilityClass.EXPLICITLY_UNSUPPORTED)",
            "",
        ]
    )
    rendered = "\n".join(lines)
    ruff = shutil.which("ruff")
    if ruff is None:
        raise RuntimeError("Ruff is required; run just generate-gate-compatibility")
    formatted = subprocess.run(
        [ruff, "format", "--stdin-filename", "_generated_gate_compatibility.py", "-"],
        input=rendered,
        capture_output=True,
        text=True,
        check=True,
    )
    return formatted.stdout


def render_markdown(catalog: object) -> str:
    """Render the reviewable compatibility table."""
    validate_catalog(catalog)
    rows = catalog["gates"]  # type: ignore[index]
    lines = [
        "<!-- Generated by scripts/generate_gate_compatibility.py; DO NOT EDIT. -->",
        "# QURI Parts gate compatibility",
        "",
        "This table is generated from `schemas/quri_gate_compatibility.json` for QURI Parts `0.25.1`.",
        "",
        "| QURI gate | Classification | Builder | Target arity | Control arity | Parameters |",
        "| --- | --- | --- | ---: | ---: | --- |",
    ]

    def format_arity(value: object) -> str:
        if isinstance(value, int):
            return str(value)
        return f"{value['min']}..{value['max'] if value['max'] is not None else '∞'}"

    for row in rows:
        shape = row["parameter_shape"]
        if isinstance(shape, list):
            shape = ", ".join(shape)
        lines.append(
            f"| `{row['quri_name']}` | `{row['classification']}` | `{row['builder_method'] or '—'}` | `{format_arity(row['target_arity'])}` | `{format_arity(row['control_arity'])}` | `{shape or '—'}` |"
        )
    lines.extend(
        [
            "",
            "The 42 direct, four bind-to-concrete, and one explicitly unsupported rows are disjoint and cover the exact 47-name QURI set. `GlobalPhase` is a Qulomb extension and is intentionally absent.",
            "",
        ]
    )
    return "\n".join(lines)


def _outputs(root: Path) -> dict[Path, str]:
    catalog = load_catalog(root / SCHEMA_PATH)
    validate_catalog(catalog)
    return {
        root / PYTHON_OUTPUT: render_python(catalog),
        root / MARKDOWN_OUTPUT: render_markdown(catalog),
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Generate outputs or check that checked-in outputs are exact."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    outputs = _outputs(args.root.resolve())
    drifted: list[Path] = []
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                drifted.append(path.relative_to(args.root.resolve()))
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    if drifted:
        for path in drifted:
            print(f"generated output drift: {path}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
