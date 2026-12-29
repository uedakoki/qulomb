"""Check site content built from the published sources."""

import re

_UNSAFE = re.compile(
    r"\0|\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|pypi-[A-Za-z0-9_-]{16,}|xox[baprs]-[\w-]{10,})"
    r"|https?://[^/\s:@]+:[^/\s@]+@|-----BEGIN (?:\w+ )?PRIVATE KEY-----"
    r"|/var/(?:folders|tmp)/|\b[a-z]:[\\/]+(?:Users|Temp|Windows)[\\/]+",
    re.IGNORECASE,
)


def prepare_docstring(text: str) -> str:
    """Published docstrings already link to the public guides."""
    return text


def check_payloads(files: dict[str, str]) -> None:
    """Reject credentials and machine-local paths without printing their contents."""
    for name, text in files.items():
        if _UNSAFE.search(name) or _UNSAFE.search(text):
            raise ValueError("Unapproved site payload")
