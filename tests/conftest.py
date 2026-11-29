from __future__ import annotations

import pytest
from qulomb._metal_diagnostics import probe_metal


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "requires_metal: requires the Metal runtime")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    del config
    if _metal_available():
        return

    skip_requires_metal = pytest.mark.skip(reason="requires Metal runtime")
    for item in items:
        if "requires_metal" in item.keywords:
            item.add_marker(skip_requires_metal)


def _metal_available() -> bool:
    return probe_metal().available
