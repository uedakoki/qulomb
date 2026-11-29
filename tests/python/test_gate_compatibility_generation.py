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
    assert len(rows) == 47
    assert len({row["quri_name"] for row in rows}) == 47
    assert sum(row["classification"] == "DIRECT_CONCRETE" for row in rows) == 42
    assert sum(row["classification"] == "BIND_TO_CONCRETE" for row in rows) == 4
    assert sum(row["classification"] == "EXPLICITLY_UNSUPPORTED" for row in rows) == 1
    assert {
        row["quri_name"] for row in rows if row["classification"] == "EXPLICITLY_UNSUPPORTED"
    } == {"Measurement"}


def test_renderers_are_deterministic_and_equivalent() -> None:
    generator = _generator_module()
    catalog = generator.load_catalog(SCHEMA)
    generator.validate_catalog(catalog)
    python_rendered = generator.render_python(catalog)
    assert python_rendered == generator.render_python(json.loads(json.dumps(catalog)))
    compile(python_rendered, "<generated_gate_compatibility>", "exec")
    assert generator.render_markdown(catalog) == generator.render_markdown(
        json.loads(json.dumps(catalog))
    )
    names = {row["quri_name"] for row in catalog["gates"]}
    assert all(name in python_rendered for name in names)
    assert all(name in generator.render_markdown(catalog) for name in names)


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

    assert len(QURI_GATE_NAMES) == 47
    assert len(DIRECT_CONCRETE_QURI_NAMES) == 42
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
    with pytest.raises(ValueError, match="approved exact-47"):
        generator.validate_catalog(renamed)

    reordered = json.loads(json.dumps(catalog))
    reordered["gates"][0], reordered["gates"][1] = (
        reordered["gates"][1],
        reordered["gates"][0],
    )
    with pytest.raises(ValueError, match="approved exact-47"):
        generator.validate_catalog(reordered)


def test_generator_requires_ruff_instead_of_reporting_unformatted_drift(monkeypatch) -> None:
    generator = _generator_module()
    monkeypatch.setattr(generator.shutil, "which", lambda _: None)
    catalog = generator.load_catalog(SCHEMA)
    with pytest.raises(RuntimeError, match="Ruff is required"):
        generator.render_python(catalog)
