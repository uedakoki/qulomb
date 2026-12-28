from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "schemas/quri_gate_compatibility.json"
GENERATOR_PATH = ROOT / "scripts/generate_gate_compatibility.py"


def _generator_module():
    spec = importlib.util.spec_from_file_location("generate_gate_compatibility", GENERATOR_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_catalog_has_exact_partition_and_names() -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    generator.validate_catalog(catalog)
    rows = catalog["gates"]
    assert len(rows) == 48
    assert len({row["quri_name"] for row in rows}) == 48
    assert sum(row["classification"] == "DIRECT_CONCRETE" for row in rows) == 43
    assert sum(row["classification"] == "BIND_TO_CONCRETE" for row in rows) == 4
    assert sum(row["classification"] == "EXPLICITLY_UNSUPPORTED" for row in rows) == 1
    assert {
        row["quri_name"] for row in rows if row["classification"] == "EXPLICITLY_UNSUPPORTED"
    } == {"Measurement"}


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_renderers_are_deterministic_and_equivalent(lang: str) -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    generator.validate_catalog(catalog)
    python_rendered = generator.render_python(catalog)
    assert python_rendered == generator.render_python(json.loads(json.dumps(catalog)))
    compile(python_rendered, "<generated_gate_compatibility>", "exec")
    assert generator.render_markdown(catalog, lang) == generator.render_markdown(
        json.loads(json.dumps(catalog)), lang
    )
    names = {row["quri_name"] for row in catalog["gates"]}
    assert all(name in python_rendered for name in names)
    table = generator.render_markdown(catalog, lang)
    assert all(table.count(f"`{name}`") == 1 for name in names)
    assert "QURI Parts 0.30.0" in next(row for row in table.splitlines() if "`Permutation`" in row)
    assert table in (ROOT / "docs/site" / lang / "compatibility.md").read_text()


def test_validator_rejects_unknown_fields_and_partition_contradictions() -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    unknown = json.loads(json.dumps(catalog))
    unknown["unexpected"] = True
    with pytest.raises(ValueError, match="fields mismatch"):
        generator.validate_catalog(unknown)
    malformed = json.loads(json.dumps(catalog))
    malformed["gates"][0]["unexpected"] = True
    with pytest.raises(ValueError, match="fields mismatch"):
        generator.validate_catalog(malformed)
    contradiction = json.loads(json.dumps(catalog))
    contradiction["gates"][-1]["builder_method"] = "measure"
    with pytest.raises(ValueError, match="non-direct rows require null builder_method"):
        generator.validate_catalog(contradiction)


def test_generated_check_reports_named_drift_and_clean_restore() -> None:
    generated = ROOT / "python/qulomb_quri/_generated_gate_compatibility.py"
    original = generated.read_text(encoding="utf-8")
    try:
        generated.write_text(original + "\n# temporary drift\n", encoding="utf-8")
        failed = subprocess.run(
            [sys.executable, str(GENERATOR_PATH), "--check"],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        assert failed.returncode != 0
        assert "python/qulomb_quri/_generated_gate_compatibility.py" in failed.stdout
    finally:
        generated.write_text(original, encoding="utf-8")
    restored = subprocess.run(
        [sys.executable, str(GENERATOR_PATH), "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert restored.returncode == 0, restored.stdout + restored.stderr


def test_generated_consumers_import_catalog_classification() -> None:
    from qulomb_quri._generated_gate_compatibility import (
        BIND_TO_CONCRETE_QURI_NAMES,
        DIRECT_CONCRETE_QURI_NAMES,
        EXPLICITLY_UNSUPPORTED_QURI_NAMES,
        QURI_GATE_NAMES,
    )

    assert len(QURI_GATE_NAMES) == 48
    assert len(DIRECT_CONCRETE_QURI_NAMES) == 43
    assert BIND_TO_CONCRETE_QURI_NAMES == {  # noqa: SIM300
        "ParametricRX",
        "ParametricRY",
        "ParametricRZ",
        "ParametricPauliRotation",
    }
    assert EXPLICITLY_UNSUPPORTED_QURI_NAMES == {"Measurement"}  # noqa: SIM300


def test_validator_rejects_renamed_or_reordered_approved_names() -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    renamed = json.loads(json.dumps(catalog))
    renamed["gates"][0]["quri_name"] = "RenamedIdentity"
    with pytest.raises(ValueError, match=r"added=.*RenamedIdentity.*removed=.*Identity"):
        generator.validate_catalog(renamed)

    reordered = json.loads(json.dumps(catalog))
    reordered["gates"][0], reordered["gates"][1] = (
        reordered["gates"][1],
        reordered["gates"][0],
    )
    with pytest.raises(ValueError, match="approved order"):
        generator.validate_catalog(reordered)


def test_generator_requires_ruff_instead_of_reporting_unformatted_drift(monkeypatch) -> None:
    generator = _generator_module()
    monkeypatch.setattr(generator.shutil, "which", lambda _: None)
    catalog = generator.load_catalog(SCHEMA)
    with pytest.raises(RuntimeError, match="Ruff is required"):
        generator.render_python(catalog)


def test_catalog_duplicate_reports_the_repeated_name() -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    catalog["gates"].append(catalog["gates"][0])
    with pytest.raises(ValueError, match=r"duplicates=.*Identity"):
        generator.validate_catalog(catalog)


def test_check_upstream_reports_added_and_removed_names(monkeypatch, capsys) -> None:
    from quri_parts.circuit import gate_names

    generator = _generator_module()
    names = set(generator.EXPECTED_QURI_GATE_NAMES)
    monkeypatch.setattr(gate_names, "GATE_NAMES", names)
    assert generator.main(["--check", "--check-upstream"]) == 0
    names.remove("Permutation")
    names.add("NewGate")
    with pytest.raises(SystemExit, match="2"):
        generator.main(["--check", "--check-upstream"])
    error = capsys.readouterr().err
    assert "added=['NewGate']" in error
    assert "removed=['Permutation']" in error
    assert "c26ff6f9" in error
