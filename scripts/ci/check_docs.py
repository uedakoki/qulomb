#!/usr/bin/env python3
"""Validate tracked Markdown links, anchors, and installation examples."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tomllib
import unicodedata
from pathlib import Path
from urllib.parse import unquote, urlsplit

_REPOSITORY_PREFIXES = (
    "https://github.com/uedakoki/qulomb/blob/main/",
    "https://github.com/uedakoki/qulomb/tree/main/",
    "https://raw.githubusercontent.com/uedakoki/qulomb/main/",
)
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})")
_INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*(?:<([^>]+)>|([^\s)]+))(?:\s+[^)]*)?\s*\)")
_REFERENCE_DEFINITION_RE = re.compile(r"^\s{0,3}\[([^\]]+)\]:\s*(?:<([^>]+)>|(\S+))")
_REFERENCE_LINK_RE = re.compile(r"!?\[([^\]]+)\]\[([^\]]*)\]")
_SHORTCUT_REFERENCE_RE = re.compile(r"(?<![!\\])\[([^\]]+)\]")
_ATX_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")
_SETEXT_HEADING_RE = re.compile(r"^\s{0,3}(=+|-+)\s*$")
_HTML_ANCHOR_RE = re.compile(r"<(?:a|[^>]+)\s+(?:id|name)\s*=\s*([\"'])(.*?)\1", re.IGNORECASE)


def _tracked_markdown_files(root: Path) -> list[Path]:
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.md", "*.markdown"],
        check=True,
        capture_output=True,
    )
    return [Path(os.fsdecode(path)) for path in result.stdout.rstrip(b"\0").split(b"\0") if path]


def _without_code(line: str) -> str:
    """Mask inline code while preserving line offsets."""
    return re.sub(r"(`+)(.*?)\1", lambda match: " " * len(match.group(0)), line)


def _normalise_reference(label: str) -> str:
    return " ".join(label.split()).casefold()


def _github_slug(heading: str) -> str:
    heading = re.sub(r"<[^>]*>", "", heading)
    heading = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", heading)
    heading = unicodedata.normalize("NFKC", heading).casefold()
    kept = [
        character
        for character in heading
        if character.isalnum()
        or unicodedata.category(character).startswith("M")
        or character in " -_"
    ]
    return re.sub(r"\s", "-", "".join(kept)).strip("-")


def _anchors(text: str) -> set[str]:
    anchors: set[str] = set()
    slug_counts: dict[str, int] = {}
    lines = text.splitlines()
    in_fence = False
    fence_marker = ""
    for index, line in enumerate(lines):
        if fence := _FENCE_RE.match(line):
            marker = fence.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue
        heading: str | None = None
        if match := _ATX_HEADING_RE.match(line):
            heading = match.group(1)
        elif index and line.strip() and _SETEXT_HEADING_RE.match(line):
            previous = lines[index - 1].strip()
            if previous and not _FENCE_RE.match(previous):
                heading = previous
        if heading is not None:
            slug = _github_slug(heading)
            if slug:
                count = slug_counts.get(slug, 0)
                anchors.add(slug if count == 0 else f"{slug}-{count}")
                slug_counts[slug] = count + 1
        for match in _HTML_ANCHOR_RE.finditer(line):
            if match.group(2):
                anchors.add(match.group(2).casefold())
    return anchors


def _links(text: str) -> list[tuple[int, str]]:
    """Return (line number, destination) pairs from Markdown links."""
    definitions: dict[str, str] = {}
    links: list[tuple[int, str]] = []
    in_fence = False
    fence_marker = ""
    lines = text.splitlines()
    content_lines: list[tuple[int, str]] = []
    for line_number, original_line in enumerate(lines, start=1):
        fence = _FENCE_RE.match(original_line)
        if fence:
            marker = fence.group(1)[0]
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
            continue
        if in_fence:
            continue

        line = _without_code(original_line)
        if definition := _REFERENCE_DEFINITION_RE.match(line):
            destination = definition.group(2) or definition.group(3)
            definitions[_normalise_reference(definition.group(1))] = destination
            continue
        content_lines.append((line_number, line))

    for line_number, line in content_lines:
        inline_links = list(_INLINE_LINK_RE.finditer(line))
        reference_links = list(_REFERENCE_LINK_RE.finditer(line))
        for match in inline_links:
            links.append((line_number, match.group(1) or match.group(2)))
        for match in reference_links:
            label = match.group(2) or match.group(1)
            destination = definitions.get(_normalise_reference(label))
            if destination is not None:
                links.append((line_number, destination))
        for match in _SHORTCUT_REFERENCE_RE.finditer(line):
            label = _normalise_reference(match.group(1))
            if label not in definitions:
                continue
            if any(item.start() <= match.start() < item.end() for item in inline_links):
                continue
            if any(item.start() <= match.start() < item.end() for item in reference_links):
                continue
            if line[match.end() :].lstrip().startswith(("(", "[")):
                continue
            if match.start() and line[match.start() - 1] == "!":
                continue
            links.append((line_number, definitions[label]))
    return links


def _local_target(root: Path, source: Path, destination: str) -> tuple[Path, str] | None:
    destination = destination.strip()
    if not destination:
        return None
    parsed = urlsplit(destination)
    if parsed.scheme or parsed.netloc or destination.startswith("/"):
        return None
    # A local Markdown link may contain a query, but it does not affect the
    # filesystem target. Fragments are checked against the rendered target.
    path_text = unquote(parsed.path)
    fragment = unquote(parsed.fragment).casefold()
    candidate = (
        (root / source.parent / path_text).resolve() if path_text else (root / source).resolve()
    )
    return candidate, fragment


def _check_link(
    root: Path, source: Path, line_number: int, destination: str, *, pypi: bool = False
) -> str | None:
    if pypi:
        if not urlsplit(destination).scheme:
            return f"{source}:{line_number}: relative link in PyPI description: {destination}"
        for prefix in _REPOSITORY_PREFIXES:
            if destination.startswith(prefix):
                destination = destination.removeprefix(prefix)
                break
    target = _local_target(root, Path(".") if pypi else source, destination)
    if target is None:
        return None
    candidate, fragment = target
    try:
        candidate.relative_to(root)
    except ValueError:
        return f"{source}:{line_number}: broken local link: {destination}"
    if not candidate.exists():
        return f"{source}:{line_number}: broken local link: {destination}"
    if not fragment:
        return None
    anchor_target = candidate
    if candidate.is_dir():
        for name in ("README.md", "index.md"):
            possible = candidate / name
            if possible.is_file():
                anchor_target = possible
                break
    try:
        text = anchor_target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return f"{source}:{line_number}: cannot inspect local anchor: {destination}"
    anchors = _anchors(text)
    if fragment not in anchors and _github_slug(fragment) not in anchors:
        return f"{source}:{line_number}: broken local anchor: {destination}"
    return None


def _package_readme(root: Path) -> Path | None:
    config = root / "pyproject.toml"
    if not config.is_file():
        return None
    project = tomllib.loads(config.read_text(encoding="utf-8")).get("project", {})
    if project.get("name") != "qulomb" or not isinstance(project.get("readme"), str):
        return None
    return Path(project["readme"])


def _check_install_commands(source: Path, text: str) -> list[str]:
    if source not in (Path("README.md"), Path("README.ja.md")) and source.parent not in (
        Path("docs/site/en"),
        Path("docs/site/ja"),
    ):
        return []
    errors = []
    for number, line in enumerate(text.splitlines(), 1):
        if "pip install" not in line or "qulomb" not in line:
            continue
        quri = "qulomb[quri]" in line
        if ("'numpy<2.6'" in line) != quri:
            action = "add" if quri else "remove"
            errors.append(f"{source}:{number}: {action} 'numpy<2.6' in the install command")
    return errors


def check(root: Path, markdown_files: list[Path] | None = None) -> list[str]:
    """Return Markdown errors for a repository."""
    root = root.resolve()
    readme = _package_readme(root)
    files = _tracked_markdown_files(root) if markdown_files is None else markdown_files
    errors: list[str] = []
    if markdown_files is None and readme is not None and readme not in files:
        errors.append(f"pyproject.toml: untracked PyPI readme: {readme}")
    for source in files:
        source_path = root / source
        try:
            text = source_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            errors.append(f"{source}: cannot read Markdown: {error}")
            continue
        if readme is not None:
            errors.extend(_check_install_commands(source, text))
        for line_number, destination in _links(text):
            if error := _check_link(root, source, line_number, destination, pypi=source == readme):
                errors.append(error)
    return errors


def main(argv: list[str] | None = None) -> int:
    """Run the Markdown link checker CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    errors = check(args.root)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("Markdown local links and anchors are valid.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
