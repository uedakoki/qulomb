"""Shared configuration for one staged language tree at a time."""

import json
from pathlib import Path

from docutils import nodes
from sphinx.application import Sphinx

project = "Qulomb"
version = release = "latest"
language = Path(__file__).parent.name
ja = language == "ja"
extensions = ["myst_parser"]
source_suffix = {".md": "markdown"}
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_js_files = ["site.js"]
html_theme = "pydata_sphinx_theme"
html_context = {"default_mode": "light"}
html_title = project
html_copy_source = False
html_show_sourcelink = False
# Empty text in a result section would cause Sphinx 8.2.3 to append a null snippet.
html_show_search_summary = False
html_use_index = False
html_domain_indices = False
html_show_sphinx = False
html_sidebars = {"**": ["guide-nav.html"]}
html_theme_options = {
    "navbar_persistent": [],
    "navbar_end": [],
    "secondary_sidebar_items": {"**": ["page-toc"], "index": ["home-toc.html"]},
    "article_header_start": ["breadcrumbs", "noscript.html"],
    "navbar_center": [],
    "search_bar_text": "ドキュメントを検索" if ja else "Search documentation",
    "footer_start": ["notices.html"],
    "footer_end": [],
    "primary_sidebar_end": [],
}


def setup(app: Sphinx) -> None:
    """Prefer the shared explicit label over a title-derived ID in TOCs and permalinks."""

    def configure_builder(app: Sphinx) -> None:
        # Do not let a Markdown directive pull content from outside the staged tree.
        app.env.settings.update(file_insertion_enabled=False, raw_enabled=False)
        # Sphinx otherwise advertises disabled indexes to intersphinx clients.
        standard = app.env.domains.standard_domain
        for key in ("genindex", "modindex", "py-modindex"):
            standard.labels.pop(key, None)
            standard.anonlabels.pop(key, None)

    def stable_ids(_app: object, tree: nodes.document) -> None:
        for section in tree.findall(nodes.section):
            section["ids"].sort(key=lambda key: not tree.nametypes.get(key))

    aliases = json.loads(Path(__file__).with_name("section_aliases.json").read_text())

    def preserve_links(_app: object, tree: nodes.document, docname: str) -> None:
        for alias, label in aliases.get(f"{language}/{docname}", {}).items():
            target = tree.ids.get(label)
            if not isinstance(target, nodes.section) or target["ids"][0] != label:
                raise ValueError(f"Missing section for published fragment: {docname}#{label}")
            current = tree.ids.get(alias)
            if current is target:
                continue
            if current is not None:
                if not isinstance(current, nodes.section) or current["ids"][0] == alias:
                    raise ValueError(f"Conflicting published fragment: {docname}#{alias}")
                current["ids"].remove(alias)
            target["ids"].append(alias)
            tree.ids[alias] = target

    app.connect("builder-inited", configure_builder)
    app.connect("doctree-read", stable_ids, priority=100)
    app.connect("doctree-resolved", preserve_links)
