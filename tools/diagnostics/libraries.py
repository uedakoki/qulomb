"""Exact-file discovery for the CUDA driver boundary."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterable
from pathlib import Path


def resolve_host_library(
    name: str,
    *,
    nixos_driver_dir: Path = Path("/run/opengl-driver/lib"),
    ldconfig_commands: Iterable[Path] = (Path("/sbin/ldconfig"), Path("/usr/sbin/ldconfig")),
) -> Path | None:
    """Resolve one readable host driver library, preferring NixOS's driver path."""
    candidate = nixos_driver_dir / name
    if candidate.is_file() and os.access(candidate, os.R_OK):
        return candidate
    for command in ldconfig_commands:
        if not os.access(command, os.X_OK):
            continue
        result = subprocess.run([str(command), "-p"], capture_output=True, text=True, check=False)
        for line in result.stdout.splitlines():
            fields = line.split()
            if fields and fields[0] == name and "=>" in fields:
                path = Path(fields[-1])
                if path.is_file() and os.access(path, os.R_OK):
                    return path
    return None


def resolve_nix_userspace_library(stem: str, *, ld_library_path: str | None = None) -> Path | None:
    """Resolve one exact CUDA userspace library from a Nix store directory."""
    search_path = (
        ld_library_path if ld_library_path is not None else os.getenv("LD_LIBRARY_PATH", "")
    )
    for raw_directory in search_path.split(os.pathsep):
        if not raw_directory.startswith("/nix/store/"):
            continue
        directory = Path(raw_directory)
        for candidate in sorted(directory.glob(f"{stem}.*")):
            if candidate.is_file() and os.access(candidate, os.R_OK):
                return candidate
    return None
