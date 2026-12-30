from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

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


@pytest.fixture
def package_docs(tmp_path: Path, checker: ModuleType, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "qulomb"\nreadme = "README.md"\n')
    monkeypatch.setattr(
        checker,
        "_tracked_markdown_files",
        lambda root: [path.relative_to(root) for path in root.rglob("*.md")],
    )
    write_markdown(tmp_path, "README.md", "# Qulomb\n")
    write_markdown(tmp_path, "README.ja.md", "# 日本語\n[examples](examples/)\n")
    write_markdown(tmp_path, "examples/README.md", "# Examples\n")
    return tmp_path


def test_only_full_check_requires_tracked_package_readme(
    package_docs: Path,
    checker: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    files = [Path("README.ja.md")]
    monkeypatch.setattr(checker, "_tracked_markdown_files", lambda root: files)
    assert checker.check(package_docs, files) == []
    assert checker.main(["--root", str(package_docs)]) == 1
    assert "untracked PyPI readme: README.md" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("source", "content", "message"),
    [
        ("README.md", "[日本語](README.ja.md)", "relative link"),
        (
            "README.md",
            "![plot](https://raw.githubusercontent.com/uedakoki/qulomb/main/missing.svg)",
            "broken local link: missing.svg",
        ),
        (
            "README.md",
            "[guide](https://github.com/uedakoki/qulomb/blob/main/README.ja.md#missing)",
            "broken local anchor: README.ja.md#missing",
        ),
        ("README.md", "uv pip install 'qulomb[quri]' 'numpy<2.6'", "numpy<2.6"),
        ("README.ja.md", "pip install qulomb 'numpy<2.6'", "numpy<2.6"),
        (
            "docs/site/en/install.md",
            "python -m pip install 'qulomb[quri]' 'numpy<2.6'",
            "numpy<2.6",
        ),
        ("docs/site/ja/quickstart.md", "uv pip install 'qulomb[quri]' 'numpy<2.6'", "numpy<2.6"),
    ],
)
def test_cli_reports_invalid_package_docs(
    package_docs: Path,
    checker: ModuleType,
    capsys: pytest.CaptureFixture[str],
    source: str,
    content: str,
    message: str,
) -> None:
    write_markdown(package_docs, source, content)
    assert checker.main(["--root", str(package_docs)]) == 1
    error = capsys.readouterr().err
    assert f"{source}:1:" in error
    assert message in error


def test_cli_accepts_package_docs_and_unrelated_guides(
    package_docs: Path, checker: ModuleType
) -> None:
    write_markdown(
        package_docs,
        "README.md",
        "[examples](https://github.com/uedakoki/qulomb/tree/main/examples/#examples)\n"
        "[external](https://example.com/missing#anchor)\n"
        "uv pip install 'qulomb[quri]'\n"
        "python -m pip install qulomb\n",
    )
    write_markdown(package_docs, "docs/distribution.md", "pip install 'qulomb[quri]'\n")
    assert checker.main(["--root", str(package_docs)]) == 0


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
