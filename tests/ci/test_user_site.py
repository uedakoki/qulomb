import json
import shlex
import subprocess
import zlib
from pathlib import Path

import pytest

from scripts.ci import build_user_site as site


@pytest.mark.parametrize("requirements", [[], ["audited site.txt"]])
def test_site_preview_uses_selected_requirements(requirements: list[str]) -> None:
    result = subprocess.run(
        ["just", "--dry-run", "build-user-site", "preview site", *requirements],
        text=True,
        capture_output=True,
        check=True,
    )
    args = shlex.split(result.stderr)
    assert args[args.index("--with-requirements") + 1] == (
        requirements[0] if requirements else "docs/site/requirements.txt"
    )
    assert args[-1] == "preview site"


def test_install_commands_limit_numpy_only_with_quri() -> None:
    root = site.SOURCE.parents[1]
    for path in (*root.glob("README*.md"), *site.SOURCE.glob("*/*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "pip install" in line and "qulomb" in line:
                assert ("'numpy<2.6'" in line) == ("qulomb[quri]" in line), path


@pytest.mark.parametrize("doc", ["quickstart", "guide"])
def test_notebooks_limit_numpy_only_with_quri(doc: str) -> None:
    notebook = site._notebook(site._input(f"ja/{doc}.md"))
    dependencies = json.loads(notebook.split("# dependencies = ")[1].splitlines()[0])
    assert ("numpy<2.6" in dependencies) == (doc == "quickstart")


def test_api_docstrings_link_to_the_local_guide() -> None:
    def sampler() -> None:
        """[Shots](https://github.com/uedakoki/qulomb/blob/main/docs/user_guide.md#sampling-and-measurements)"""

    assert site._doc(sampler) == "{ref}`Shots <sampling-and-measurements>`"


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("example.py", b"ghp_" + b"x" * 36),
        ("searchindex.js", rb'{"name":"_sources\u002farticle"}'),
        ("index.html", b'<a href="file%3A//example">'),
        ("objects.inv", b"\n" * 4 + zlib.compress(b"/tmp/example")),
        ("_static/basic.css", b"unexpected"),
    ],
)
def test_site_rejects_unsafe_output(tmp_path: Path, name: str, data: bytes) -> None:
    target = tmp_path / "en" / name
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    with pytest.raises(ValueError, match=r"Unapproved site|review changed theme asset"):
        site._verify_payloads(tmp_path)
