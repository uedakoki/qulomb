from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path
from types import ModuleType
from urllib.parse import urlsplit

import pytest

CHECKER = Path(__file__).parents[2] / "scripts" / "ci" / "check_docs.py"


@pytest.fixture
def checker() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_docs", CHECKER)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_markdown(root: Path, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_pypi_readme_links_are_absolute_and_repository_targets_exist(checker: ModuleType) -> None:
    root = Path(__file__).resolve().parents[2]
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    readme = Path(project["readme"])
    prefixes = (
        "https://github.com/uedakoki/qulomb/blob/main/",
        "https://github.com/uedakoki/qulomb/tree/main/",
        "https://raw.githubusercontent.com/uedakoki/qulomb/main/",
    )
    for line, url in checker._links((root / readme).read_text(encoding="utf-8")):
        assert urlsplit(url).scheme, f"{readme}:{line}: relative link: {url}"
        for prefix in prefixes:
            if url.startswith(prefix):
                assert checker._check_link(root, readme, line, url.removeprefix(prefix)) is None


def test_links_and_anchors_accept_inline_reference_and_html_forms(
    tmp_path: Path, checker: ModuleType
) -> None:
    write_markdown(
        tmp_path,
        "docs/target.md",
        '# Target\n## 2.1 API / Boundary\n<a id="manual-anchor"></a>\n',
    )
    write_markdown(
        tmp_path,
        "README.md",
        """\
[inline](docs/target.md#21-api--boundary)
[reference][manual]
[shortcut]

[manual]: docs/target.md#manual-anchor
[shortcut]: docs/target.md#target
[external](https://example.com/missing#anchor)
`[ignored](missing.md)`
```markdown
[also ignored](missing.md)
```
""",
    )

    assert checker.check(tmp_path, [Path("README.md"), Path("docs/target.md")]) == []


def test_broken_paths_and_anchors_are_reported(tmp_path: Path, checker: ModuleType) -> None:
    write_markdown(
        tmp_path,
        "README.md",
        "[missing](missing.md)\n"
        "[missing anchor](README.md#no-such-heading)\n"
        "[out](../outside.md)\n",
    )

    errors = checker.check(tmp_path, [Path("README.md")])

    assert errors == [
        "README.md:1: broken local link: missing.md",
        "README.md:2: broken local anchor: README.md#no-such-heading",
        "README.md:3: broken local link: ../outside.md",
    ]


def test_duplicate_heading_slugs_and_percent_encoded_fragments_are_supported(
    tmp_path: Path, checker: ModuleType
) -> None:
    write_markdown(
        tmp_path,
        "README.md",
        "## Same heading\n## Same heading\n## 日本語\n",
    )
    write_markdown(
        tmp_path,
        "links.md",
        "[first](README.md#same-heading)\n[second](README.md#same-heading-1)\n[unicode](README.md#%E6%97%A5%E6%9C%AC%E8%AA%9E)\n",
    )

    assert checker.check(tmp_path, [Path("README.md"), Path("links.md")]) == []
