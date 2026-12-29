"""Build a local-only Pages candidate from reviewed articles and the current checkout."""

import argparse
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import zlib
from enum import Enum
from hashlib import sha256
from html import escape, unescape
from html.parser import HTMLParser
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent
from urllib.parse import unquote, urlsplit

from . import site_policy

SOURCE = Path(__file__).resolve().parents[2] / "docs/site"
MODULES = ("qulomb", "qulomb_quri")
ARTICLES = (
    "index",
    "quickstart",
    "install",
    "quri",
    "gpu",
    "workflows",
    "guide",
    "api/index",
    "compatibility",
    "benchmarks",
)
FIGURES = (
    "bell.svg",
    "vqe.svg",
    "noise.svg",
    "hydrogen.svg",
    "hydrogen-relative.svg",
    "water.svg",
    "cuda-hydrogen.svg",
    "cuda-hydrogen-relative.svg",
    "cuda-water.svg",
)
SHARED = (
    "conf.py",
    "section_aliases.json",
    "_templates/language.html",
    "_templates/guide-nav.html",
    "_templates/home-toc.html",
    "_templates/sections/header.html",
    "_templates/noscript.html",
    "_templates/notices.html",
    "_static/site.css",
    "_static/site.js",
)
LOCALES = ("ja", "en")


def _signature(obj: object, *, method: bool = False) -> str:
    from sphinx.util.inspect import stringify_signature

    # Do not evaluate recursive QURI types. Only expand private aliases.
    sig = inspect.signature(obj)
    if method:
        sig = sig.replace(parameters=list(sig.parameters.values())[1:])
    text = stringify_signature(sig, show_return_annotation=not inspect.isclass(obj))
    text = text.replace("qulomb._protocols.Precision", "qulomb.Precision")
    return re.sub(r"\b_(Estimator)?State\b", "CircuitQuantumState | QuantumStateVector", text)


def _doc(obj: object) -> str:
    """Resolve reviewed source links within the same language tree."""
    text = site_policy.prepare_docstring(inspect.getdoc(obj) or "")
    docs = "https://github.com/uedakoki/qulomb/blob/main/docs/"
    text = text.replace(
        f"]({docs}quri_gate_compatibility.md)", "](../compatibility.md#quri-conversion)"
    )
    text = re.sub(
        rf"\[([^\]]+)\]\({re.escape(docs)}user_guide\.md#([a-z0-9-]+)\)",
        r"{ref}`\1 <\2>`",
        text,
    )
    text = text.replace(
        f"]({docs}api_reference.md)",
        "](index.md)",
    )
    if obj.__name__ == "evaluate_state_to_vector":
        # This entry alone embeds indented Google-style fields in its Markdown.
        text = re.sub(r"^(Args|Returns|Raises):$", r"**\1**\n", text, flags=re.M)
        text = re.sub(r"^    (\w+): ", r"- `\1`: ", text, flags=re.M)
        text = re.sub(r"^    (    )?", "", text, flags=re.M)
    return text


def _api(module: str, lang: str) -> str:
    """Feed only public objects to Sphinx's Python domain, without traversing private modules."""
    package = import_module(module)
    notice = (
        "[API 一覧に戻る](index.md)"
        if lang == "ja"
        else "See the [API index](index.md) for examples by task."
    )
    chunks = [f"# `{module}`", notice, f"```{{py:module}} {module}\n```"]
    for name in package.__all__:
        obj = getattr(package, name)
        chunks.append(f"## `{name}`")
        if inspect.isfunction(obj):
            chunks.append(f"```{{py:function}} {name}{_signature(obj)}\n{_doc(obj)}\n```")
            continue
        kind = "exception" if issubclass(obj, Exception) else "class"
        # Immutable results and enums are not intended to be constructed directly.
        sig = "" if name in {"Circuit", "StateVector"} or issubclass(obj, Enum) else _signature(obj)
        chunks.append(f"````{{py:{kind}}} {name}{sig}\n{_doc(obj)}")
        for key, value in vars(obj).items():
            if key.startswith("_"):
                continue
            if inspect.isfunction(value):
                args = _signature(value, method=True)
                chunks.append(f"```{{py:method}} {key}{args}\n{_doc(value)}\n```")
            elif isinstance(value, property):
                annotation = inspect.signature(value.fget).return_annotation
                chunks.append(
                    f"```{{py:property}} {key}\n:type: {annotation}\n\n{value.__doc__}\n```"
                )
            elif isinstance(value, Enum):
                chunks.append(f"```{{py:attribute}} {key}\n:value: {value.value!r}\n```")
        for key, annotation in inspect.get_annotations(obj).items():
            if not key.startswith("_"):
                chunks.append(f"```{{py:attribute}} {key}\n:type: {annotation}\n```")
        chunks.append("````")
    return "\n\n".join(chunks) + "\n"


def _input(relative: str) -> str:
    path = SOURCE / relative
    if path.resolve() != path:
        raise ValueError(f"Symlinked site input: {relative}")
    return path.read_text(encoding="utf-8")


def _notebook(article: str) -> str:
    """Turn independent Python examples into independent marimo cells."""
    if "qulomb_quri" in article:
        dependencies = ["marimo", "qulomb[quri]", "numpy<2.6"]
    else:
        dependencies = ["marimo", "qulomb"]
    if "import matplotlib" in article:
        dependencies.append("matplotlib")
    parts = [
        f"""# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = {json.dumps(dependencies)}
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    return (mo,)"""
    ]
    heading = ""
    for match in re.finditer(r"^(#{1,2} .+)$|^```python\n([\s\S]*?)^```$", article, re.M):
        if title := match[1]:
            heading = title
            continue
        code = match[2]
        if heading:
            parts.append(f"""@app.cell
def _(mo):
    mo.md(\"\"\"
    {heading}
    \"\"\")
    return""")
            heading = ""
        # A local function keeps repeated names such as circuit private to each cell.
        plot = re.search(r'fig[.]savefig\("([a-z]+[.]svg)"\)', code)
        display = "_text"
        if plot:
            display = f'mo.vstack([_text, mo.image("{plot[1]}")])'
        parts.append(f"""@app.cell
def _(mo):
    def _run():
{indent(code, "        ").rstrip()}

    with mo.capture_stdout() as _output:
        _run()
    _text = mo.plain_text(_output.getvalue())
    {display}
    return""")
    parts.append('if __name__ == "__main__":\n    app.run()\n')
    notebook = "\n\n\n".join(parts)
    compile(notebook, "<notebook>", "exec")
    _check_public(notebook)
    return notebook


def _render(root: Path, site: Path, lang: str) -> None:
    src = root / lang
    for filename in (*SHARED, *(f"{name}.md" for name in ARTICLES)):
        target = src / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        source = filename if filename in SHARED else f"{lang}/{filename}"
        content = _input(source)
        target.write_text(content, encoding="utf-8")
        if filename.endswith(".md") and "```python" in content:
            notebook = src / f"qulomb_example_{target.stem}.py"
            notebook.write_text(_notebook(content), encoding="utf-8")
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    for name in FIGURES:
        (figures / name).write_text(_input(f"figures/{name}"), encoding="utf-8")
    for module in MODULES:
        (src / "api" / f"{module}.md").write_text(_api(module, lang), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "sphinx",
            "-W",
            "-q",
            "-b",
            "html",
            "-d",
            str(root / f"doctrees-{lang}"),
            str(src),
            str(site / lang),
        ],
        cwd=root,
        env={**os.environ, "SOURCE_DATE_EPOCH": "1797290767"},
        check=True,
    )


def _legacy(site: Path, legacy: dict[str, dict[str, str]]) -> None:
    """Emit relative, static links for every former URL, even without JavaScript."""
    for old, routes in legacy.items():
        if not re.fullmatch(r"(api/)?[a-z_.]+[.]html", old) or "" not in routes:
            raise ValueError(f"Invalid legacy page: {old}")
        page = site / old
        page.parent.mkdir(parents=True, exist_ok=True)
        prefix = "../" if "/" in old else ""
        links = []
        for anchor, target in routes.items():
            links.append(
                f'<p id="{escape(anchor or "default")}">{escape(anchor)} '
                f'<a href="{prefix}ja/{escape(target)}" lang="ja">日本語</a> · '
                f'<a href="{prefix}en/{escape(target)}" lang="en">English</a></p>'
            )
        explicit = {"user_guide.ja.html": "ja", "user_guide.html": "en"}.get(old, "")
        page.write_text(
            f"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qulomb</title>
<style>body{{margin:auto;max-width:70ch;padding:1em;font:1rem/1.7 system-ui;
overflow-wrap:anywhere}}:target{{border-inline-start:4px solid teal;padding-inline:1em}}</style>
<h1>Qulomb</h1>
<p><span lang="ja">移動先を選択してください。</span> Choose a language.</p>
{"".join(links)}
<script>
let lang = "{explicit}", anchor = "";
try {{ lang ||= localStorage.getItem("qulomb.locale"); }} catch {{}}
if (!lang) lang = navigator.language.startsWith("ja") ? "ja" : "en";
try {{ anchor = decodeURIComponent(location.hash.slice(1)); }} catch {{}}
const entry = document.getElementById(anchor) || document.getElementById("default");
location.replace(entry.querySelector(lang === "ja" ? "a[lang=ja]" : "a[lang=en]").href);
</script></html>
""",
            encoding="utf-8",
        )


NOTICES = "THIRD_PARTY_NOTICES.txt"
NOTICES_SHA256 = "5aa3ac212880682d66420ac217b87f3569527230816ee9d1ce0ef878d060a203"
PINNED_ASSETS = {
    "basic.css": "656ff1bacd6f260fc7d71b97f9c2f1fcbf692dc84bf469cd952034efcb9eefed",
    "styles/pydata-sphinx-theme.css": (
        "218db1720af3aa73ee8b997003ae097f87cb997cec296426ef2885d01a1eaa02"
    ),
    "scripts/fontawesome.js": "3255175d1c4cfe78e9f5e8fab69afc6a7002e6e793c2c669c12bb9cacad33b9a",
    "vendor/fontawesome/webfonts/fa-brands-400.ttf": (
        "e28096fa75a96ac77020155ea3a6dd7312983e84115366d4cf49a0c312ec6d51"
    ),
    "vendor/fontawesome/webfonts/fa-brands-400.woff2": (
        "232c6f6a7678304f9efaa26f30b1610debc2ba9f4cd636b5e6751c8d73761b92"
    ),
    "vendor/fontawesome/webfonts/fa-regular-400.ttf": (
        "9174757efc83e072436e873c22be1663d3c103b0a16d7fb73569af4918d4d351"
    ),
    "vendor/fontawesome/webfonts/fa-regular-400.woff2": (
        "c27da6f833431da5aa295c44540bfac0fd8270ba6a3c4346427006d8a7b34b76"
    ),
    "vendor/fontawesome/webfonts/fa-solid-900.ttf": (
        "b4990d0d0c5f5d38d62e936eea120674e584c7eea8dcee38a975c0cf9a37539b"
    ),
    "vendor/fontawesome/webfonts/fa-solid-900.woff2": (
        "ae17c16afbea216707b2203ea1cf9bdb45b9bfe47d0f4ae3258ddbc6294dd02f"
    ),
}
ASSETS = (
    "doctools.js",
    "documentation_options.js",
    "language_data.js",
    "pygments.css",
    "scripts/bootstrap.js",
    "scripts/bootstrap.js.LICENSE.txt",
    "scripts/fontawesome.js.LICENSE.txt",
    "scripts/pydata-sphinx-theme.js",
    "searchtools.js",
    "site.css",
    "site.js",
    "sphinx_highlight.js",
    "styles/theme.css",
    *PINNED_ASSETS,
)
DOCS = {*ARTICLES, *(f"api/{module}" for module in MODULES)}


# Only the pinned theme's optional preferences and Sphinx's search highlight terms.
# Keep storage access out of the control flow of the renderer and search.
_STORAGE_JS = {
    "scripts/pydata-sphinx-theme.js": 7,
    "searchtools.js": 1,
    "sphinx_highlight.js": 3,
}
_STORAGE_CALL = re.compile(
    r"(?<![\w.])(localStorage|sessionStorage)\.(getItem|setItem|removeItem)\("
)
_STORAGE_HELPER = """const qulombOptionalStorage = (area, operation, ...args) => {
      try {
        return window[area][operation](...args);
      } catch (error) {
        if (error instanceof DOMException) return null;
        throw error;
      }
    };"""


def _guard_storage(text: str, expected: int) -> str:
    text, count = _STORAGE_CALL.subn(r'qulombOptionalStorage("\1", "\2", ', text)
    if count != expected:
        raise ValueError("Storage calls changed in the pinned documentation renderer")
    return text


def _guard_theme_script(text: str) -> str:
    # Cycle from what is on screen, even if saving a changed theme failed.
    read_mode = 'localStorage.getItem("mode")||e'
    if text.count(read_mode) != 1:
        raise ValueError("Theme switch changed in the pinned documentation renderer")
    return text.replace(read_mode, "document.documentElement.dataset.mode||e")


def _page_storage(html: str, versions: dict[str, str]) -> str:
    # Initialize before Sphinx and PyData execute, without changing any browser globals.
    tag = '<script data-cfasync="false">'
    start = html.index(tag) + len(tag)
    end = html.index("</script>", start)
    code = _guard_storage(html[start:end], 2)
    html = html[:start] + f"\n    {_STORAGE_HELPER}" + code + html[end:]
    for filename, checksum in versions.items():
        # Use the patched bytes for the cache key in both preload and script tags.
        pattern = rf'(_static/{re.escape(filename)})(?:\?(?:v|digest)=[a-f0-9]+)?(?=")'
        html = re.sub(pattern, rf"\g<1>?v={checksum}", html)
    return html


def _export(root: Path, site: Path, lang: str) -> None:
    selected = {f"{doc}.html" for doc in DOCS | {"search"}} | {
        "searchindex.js",
        "objects.inv",
        *(f"_static/{name}" for name in ASSETS),
        *(f"_images/{name}" for name in FIGURES),
    }
    if lang == "ja":
        selected.add("_static/translations.js")
    for article in ARTICLES:
        if "```python" in _input(f"{lang}/{article}.md"):
            (download,) = (root / lang).glob(f"_downloads/*/qulomb_example_{article}.py")
            selected.add(download.relative_to(root / lang).as_posix())
    # Prepare the patched static files before writing any HTML cache keys.
    scripts = {}
    for name, count in _STORAGE_JS.items():
        path = root / lang / "_static" / name
        if path.resolve() != path:
            raise ValueError(f"Unexpected symlink in site: {path}")
        text = path.read_text(encoding="utf-8")
        if name == "scripts/pydata-sphinx-theme.js":
            text = _guard_theme_script(text)
        scripts[name] = _guard_storage(text, count)
    versions = {name: sha256(text.encode()).hexdigest()[:12] for name, text in scripts.items()}
    for relative in sorted(selected):
        source = root / lang / relative
        target = site / lang / relative
        if source.resolve() != source:
            raise ValueError(f"Unexpected symlink in site: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix in {".css", ".js", ".txt", ".html", ".svg"}:
            if (text := scripts.get(relative.removeprefix("_static/"))) is None:
                text = source.read_text(encoding="utf-8")
            if source.suffix == ".html":
                text = _page_storage(text, versions)
            _check_public(text)
            target.write_text(text, encoding="utf-8")
        else:
            shutil.copyfile(source, target)

    _add_guide_search(site / lang)


def _add_guide_search(root: Path) -> None:
    """Keep stable section links and searchable prose on the search page only."""
    from bs4 import BeautifulSoup

    entries = []
    for doc in ARTICLES:
        page = BeautifulSoup((root / f"{doc}.html").read_text(encoding="utf-8"), "html.parser")
        for link in page.select("a.headerlink"):
            link.decompose()
        for image in page.select("article img[alt]"):
            image.replace_with(image["alt"])
        for section in page.select("article section[id]"):
            heading = section.find(["h1", "h2", "h3"], recursive=False)
            if not heading:
                continue
            paragraphs = section.find_all(["p", "ul", "ol", "table"], recursive=False)
            prose = " ".join(" ".join(node.get_text().split()) for node in paragraphs)
            href = escape(f"{doc}.html#{section['id']}")
            title = escape(heading.get_text(strip=True))
            entries.append(f'<li><a href="{href}">{title}</a><p>{escape(prose)}</p></li>')
    path = root / "search.html"
    html = path.read_text(encoding="utf-8")
    template = '<template id="guide-search"><ul>' + "".join(entries) + "</ul></template>"
    path.write_text(html.replace("</body>", template + "</body>"), encoding="utf-8")


def _inventory(data: bytes) -> tuple[bytes, bytes]:
    *header, compressed = data.split(b"\n", 4)
    decoder = zlib.decompressobj()
    body = decoder.decompress(compressed)
    if len(header) != 4 or not decoder.eof or decoder.unused_data:
        raise ValueError("Invalid or trailing site inventory data")
    return b"\n".join(header), body


def _verify_indexes(site: Path, api: set[str]) -> None:
    """Require precisely the public names in both the inventory and the search index."""
    _, body = _inventory((site / "objects.inv").read_bytes())
    inventory = body.decode()
    names = {
        line.split()[0] for line in inventory.splitlines() if line.split()[1].startswith("py:")
    }
    search = (site / "searchindex.js").read_text(encoding="utf-8")
    data = json.loads(search.removeprefix("Search.setIndex(").removesuffix(")"))
    indexed = {
        f"{prefix}.{item[-1]}" if prefix else item[-1]
        for prefix, items in data["objects"].items()
        for item in items
    }
    if names != api or indexed != api or set(data["docnames"]) != DOCS:
        raise ValueError(f"Invalid public index: {names ^ api}, {indexed ^ api}")
    served = {f"{doc}.html" for doc in DOCS | {"search"}}
    for row in inventory.splitlines():
        destination = row.split()[3].split("#")[0]
        if destination not in served:
            raise ValueError(f"Inventory refers to unserved document: {destination}")
    _check_public(inventory + search)


def _check_public(text: str) -> None:
    if re.search(
        r"\.git/|file://|/home/|/Users/|/tmp/|"
        r"_sources/|/qulomb/(blob|tree)/main/|qulomb(_quri)?\._",
        text,
        re.I,
    ):
        raise ValueError("Unapproved site reference")


class _PageLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.sections: set[str] = set()
        self.urls: list[str] = []
        self.footer_links: set[str] = set()
        self._in_footer = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Collect links and named targets on a page."""
        if tag == "footer":
            self._in_footer = True
        for name, value in attrs:
            if value and name == "id":
                self.ids.add(value)
                if tag in {"section", "dt"}:
                    self.sections.add(value)
            if value and name in {"href", "src"}:
                self.urls.append(value)
                if self._in_footer and tag == "a" and name == "href":
                    self.footer_links.add(value)

    def handle_endtag(self, tag: str) -> None:
        if tag == "footer":
            self._in_footer = False


def _verify_payloads(root: Path) -> None:
    files = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("Unexpected symlink in site output")
        if not path.is_file():
            continue
        name = path.relative_to(root).as_posix()
        data = path.read_bytes()
        asset = name.partition("/_static/")[2]
        if asset in PINNED_ASSETS:
            if sha256(data).hexdigest() != PINNED_ASSETS[asset]:
                raise ValueError(f"{name}: review changed theme asset")
            continue
        if path.name == "objects.inv":
            data = b"\n".join(_inventory(data))
        text = data.decode()
        decoded = re.sub(
            r"\\(?:u00|x)([0-9a-fA-F]{2})",
            lambda match: chr(int(match[1], 16)),
            text.replace(r"\/", "/"),
        )
        decoded = unescape(unquote(decoded))
        if text != decoded:
            text += "\n" + decoded
        _check_public(text)
        files[name] = text
    site_policy.check_payloads(files)


def _verify_site(root: Path) -> None:
    _verify_payloads(root)
    notices = root / NOTICES
    if not notices.is_file() or sha256(notices.read_bytes()).hexdigest() != NOTICES_SHA256:
        raise ValueError(f"Missing or changed {NOTICES}")
    pages = {}
    for path in sorted(root.rglob("*.html")):
        page = _PageLinks()
        html = path.read_text(encoding="utf-8")
        page.feed(html)
        page_path = path.relative_to(root)
        if page_path.parts[0] in LOCALES:
            expected = "../" * len(page_path.parent.parts) + NOTICES
            if expected not in page.footer_links:
                raise ValueError(f"{page_path}: missing footer link to {NOTICES}")
        pages[path] = page
    for doc in DOCS:
        targets = [pages[root / lang / f"{doc}.html"].sections for lang in LOCALES]
        if not targets[0] or targets[0] != targets[1]:
            raise ValueError(f"Section IDs differ between languages: {doc}")
    for path, page in pages.items():
        for link in page.urls:
            url = urlsplit(link)
            if link in {
                "https://quri-sdk.qunasys.com/docs/tutorials/quri-parts/",
                "https://burn.dev/books/cubecl/",
                "https://pypi.org/project/qulomb/",
                "https://github.com/uedakoki/qulomb",
                "https://github.com/uedakoki/qulomb/issues",
            }:
                continue
            if url.scheme or url.netloc:
                raise ValueError(f"Unapproved external site URL: {link}")
            relative = unquote(url.path)
            destination = (path.parent / relative).resolve() if relative else path
            if destination.is_dir():
                destination /= "index.html"
            if not destination.is_relative_to(root) or not destination.is_file():
                raise ValueError(f"{path.name}: missing or non-relative destination {link}")
            if (
                destination in pages
                and url.fragment
                and unquote(url.fragment) not in pages[destination].ids
            ):
                raise ValueError(f"{path.name}: missing anchor {link}")


def _build(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    for module in MODULES:
        source = SOURCE.parents[1] / "python" / module / "__init__.py"
        if Path(import_module(module).__file__).resolve() != source:
            raise ValueError(f"Build the site with {module} from this checkout")
    legacy = json.loads(_input("legacy.json"))
    # Keep the original API anchors and include newer exports and public members.
    api = {f"{module}.{name}" for module in MODULES for name in import_module(module).__all__}
    api.update(
        {
            "qulomb.Device.VULKAN",
            "qulomb.CircuitBuilder.n_qubits",
            "qulomb_quri.QulombSamplingBackend.sample",
        }
    )
    api |= set(MODULES) | {
        destination.split("#")[1]
        for path, routes in legacy.items()
        if path.startswith("api/")
        for destination in routes.values()
        if "#" in destination
    }
    with TemporaryDirectory(dir=output.parent) as directory:
        root = Path(directory).resolve()
        site = root / "candidate"
        for lang in LOCALES:
            _render(root, root / "build", lang)
            _export(root / "build", site, lang)
            _verify_indexes(site / lang, api)
        _legacy(site, legacy)
        (site / NOTICES).write_text(_input(NOTICES), encoding="utf-8")
        (site / ".nojekyll").touch()
        _verify_site(site)
        site.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    _build(parser.parse_args().output.absolute())
