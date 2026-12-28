from __future__ import annotations

import os
import sys

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "requires_metal: requires the Metal runtime")
    if sys.platform == "darwin" and (git_bin := os.environ.get("QULOMB_TEST_GIT_BIN")):
        patch = pytest.MonkeyPatch()
        config.add_cleanup(patch.undo)
        patch.setenv("PATH", git_bin, prepend=os.pathsep)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    metal_items = [item for item in items if "requires_metal" in item.keywords]
    if not metal_items:
        return

    from qulomb._metal_diagnostics import probe_metal

    if probe_metal().available:
        return

    skip_requires_metal = pytest.mark.skip(reason="requires Metal runtime")
    for item in metal_items:
        item.add_marker(skip_requires_metal)
