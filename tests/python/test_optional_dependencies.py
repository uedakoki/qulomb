"""Behavioral metadata contract for optional dependency ownership."""

from __future__ import annotations

import re
import tomllib
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = ROOT / "pyproject.toml"
LOCKFILE = ROOT / "uv.lock"

_REQUIREMENT_NAME = re.compile(r"^\s*(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)")
_MARKER = re.compile(
    r"^\s*extra\s*==\s*(?P<quote>['\"])(?P<extra>[A-Za-z0-9_.-]+)(?P=quote)\s*$",
)


@dataclass(frozen=True)
class _Requirement:
    name: str
    specifier: str
    marker: str | None = None


def _normalize_marker(marker: str | None) -> str | None:
    if marker is None:
        return None
    match = _MARKER.fullmatch(marker)
    if match is None:
        raise AssertionError(f"unsupported requirement marker: {marker!r}")
    return f"extra=={match.group('extra')}"


def _parse_requirement(value: str) -> _Requirement:
    requirement, _, marker = value.partition(";")
    match = _REQUIREMENT_NAME.match(requirement)
    if match is None:
        raise AssertionError(f"invalid requirement: {value!r}")
    rest = requirement[match.end() :].strip()
    if rest.startswith("["):
        raise AssertionError(f"optional requirement extras are not supported here: {value!r}")
    if rest and not re.fullmatch(
        r"(?:[<>=!~]=?\s*[^,;\s]+(?:\s*,\s*[<>=!~]=?\s*[^,;\s]+)*)",
        rest,
    ):
        raise AssertionError(f"unsupported requirement syntax: {value!r}")
    return _Requirement(
        name=match.group("name").lower().replace("_", "-"),
        specifier=re.sub(r"\s+", "", rest),
        marker=_normalize_marker(marker or None),
    )


def _metadata_requirement(value: dict[str, Any]) -> _Requirement:
    name = value.get("name")
    if not isinstance(name, str):
        raise AssertionError(f"metadata requirement has no name: {value!r}")
    specifier = value.get("specifier", "")
    marker = value.get("marker")
    if not isinstance(specifier, str) or (marker is not None and not isinstance(marker, str)):
        raise AssertionError(f"metadata requirement has invalid fields: {value!r}")
    return _Requirement(
        name=name.lower().replace("_", "-"),
        specifier=re.sub(r"\s+", "", specifier),
        marker=_normalize_marker(marker),
    )


def _load_metadata() -> tuple[dict[str, Any], dict[str, Any]]:
    with PYPROJECT.open("rb") as stream:
        project = tomllib.load(stream)
    with LOCKFILE.open("rb") as stream:
        lock = tomllib.load(stream)
    return project, lock


def _package(lock: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [package for package in lock["package"] if package.get("name") == name]
    if len(matches) != 1:
        raise AssertionError(f"expected one locked package named {name!r}")
    return matches[0]


def _dependency_names(package: dict[str, Any]) -> set[str]:
    return {
        dependency["name"].lower().replace("_", "-")
        for dependency in package.get("dependencies", [])
    }


def _assert_dependency_contract(project: dict[str, Any], lock: dict[str, Any]) -> None:
    assert project["project"]["dependencies"] == ["numpy>=2.0"]
    expected_optional = {
        "quri": {
            _Requirement("numpy", "<2.6"),
            _Requirement("quri-parts-core", ">=0.28.0"),
            _Requirement("quri-parts-circuit", ">=0.28.0"),
            _Requirement("quri-parts-rust", ">=0.28.0"),
        },
        "reference": {_Requirement("qulacs", "")},
    }
    optional = project["project"]["optional-dependencies"]
    actual_optional = {
        extra: {_parse_requirement(requirement) for requirement in requirements}
        for extra, requirements in optional.items()
    }
    assert actual_optional == expected_optional

    local_edges = _package(lock, "qulomb").get("optional-dependencies", {})
    assert {
        extra: {dependency["name"].lower().replace("_", "-") for dependency in dependencies}
        for extra, dependencies in local_edges.items()
    } == {
        "quri": {"numpy", "quri-parts-core", "quri-parts-circuit", "quri-parts-rust"},
        "reference": {"qulacs"},
    }
    assert "qulacs" not in {
        dependency["name"].lower().replace("_", "-") for dependency in local_edges["quri"]
    }

    metadata = _package(lock, "qulomb")["metadata"]
    requires_dist = {
        _metadata_requirement(requirement) for requirement in metadata["requires-dist"]
    }
    expected_requires = {
        _Requirement("numpy", ">=2.0"),
        _Requirement("numpy", "<2.6", "extra==quri"),
        _Requirement("quri-parts-core", ">=0.28.0", "extra==quri"),
        _Requirement("quri-parts-circuit", ">=0.28.0", "extra==quri"),
        _Requirement("quri-parts-rust", ">=0.28.0", "extra==quri"),
        _Requirement("qulacs", "", "extra==reference"),
    }
    assert requires_dist == expected_requires
    assert set(metadata["provides-extras"]) == {"quri", "reference"}

    # Rust has a version floor because upstream 0.28 metadata leaves it unbounded.
    # Qulacs may remain in the transitive closure, but it is never a Qulomb edge.
    assert "qulacs" not in _dependency_names(_package(lock, "qulomb"))


def test_optional_dependency_contract_uses_requirement_and_marker_semantics() -> None:
    project, lock = _load_metadata()
    _assert_dependency_contract(project, lock)


def test_quri_direct_qulacs_edge_fails_closed_without_writing_repository() -> None:
    original_pyproject = PYPROJECT.read_bytes()
    project, lock = _load_metadata()
    injected = deepcopy(project)
    injected["project"]["optional-dependencies"]["quri"].append("qulacs>=0.0")

    with pytest.raises(AssertionError):
        _assert_dependency_contract(injected, lock)

    assert PYPROJECT.read_bytes() == original_pyproject


def test_quri_metadata_direct_qulacs_edge_fails_closed() -> None:
    project, lock = _load_metadata()
    injected = deepcopy(lock)
    metadata = _package(injected, "qulomb")["metadata"]
    metadata["requires-dist"].append(
        {"name": "qulacs", "specifier": ">=0.0", "marker": "extra == 'quri'"}
    )

    with pytest.raises(AssertionError):
        _assert_dependency_contract(project, injected)
