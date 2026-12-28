"""Exercise source custody and compiled binding against the locked installation."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
with patch.object(
    sys, "path", [str(HERE.parent / "pair-index"), str(HERE.parent / "noise-source"), *sys.path]
):
    import extract_parametric_binding as binding


def test_reject_mixed_installations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reject a stale wheel or a matching version from another environment."""
    binding._quri_files()
    circuit = binding.distribution("quri-parts-circuit")
    rust = binding.distribution("quri-parts-rust")
    for wrong, diagnostic in [
        (SimpleNamespace(version="0.29.0"), "locked QURI Parts"),
        (SimpleNamespace(version=rust.version, locate_file=lambda _: tmp_path), "environment"),
    ]:
        monkeypatch.setattr(
            binding,
            "distribution",
            lambda name, wrong=wrong: circuit if name.endswith("circuit") else wrong,
        )
        with pytest.raises(ValueError, match=diagnostic):
            binding._quri_files()


def test_reject_changed_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Reject a shadowed module, a changed source digest and an unrelated Rust file."""
    module = binding.import_module("quri_parts.circuit.parameter_mapping")
    with monkeypatch.context() as location:
        location.setattr(module, "__file__", str(tmp_path / "parameter_mapping.py"))
        with pytest.raises(ValueError, match="different QURI module loaded"):
            binding._quri_files()
    original = Path.read_bytes
    target = Path(module.__file__).resolve()
    with monkeypatch.context() as files:
        files.setattr(Path, "read_bytes", lambda path: b"" if path == target else original(path))
        with pytest.raises(ValueError, match="changed upstream QURI source"):
            binding._quri_files()
    (tmp_path / "circuit_parametric.rs").write_text("fn bind_parameters_internal() {}")
    with pytest.raises(ValueError, match="changed reviewed upstream Rust source"):
        binding._native_route(tmp_path)


def test_reject_stale_point() -> None:
    """A second bind must pass the requested point to the mapper."""
    source = (binding.ROOT / "python/qulomb_quri/parametric.py").read_text()
    binding._compiled_route(source)
    stale = source.replace("self._map(point)", "self._map(self.previous)")
    with pytest.raises(ValueError, match="parameter dataflow"):
        binding._compiled_route(stale)
