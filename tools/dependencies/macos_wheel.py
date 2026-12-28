"""Run the Metal wheel build with a private LLVM and check its final load paths."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def check_linkage(wheel: Path) -> None:
    """Reject native code that depends on libraries outside the system SDK."""
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory() as tmp:
        binaries = [name for name in archive.namelist() if name.endswith((".so", ".dylib"))]
        if not binaries:
            raise ValueError("no native library in Metal wheel")
        binary = Path(tmp) / "native"
        for name in binaries:
            binary.write_bytes(archive.read(name))
            output = subprocess.check_output(["/usr/bin/otool", "-L", str(binary)], text=True)
            dependencies = output.splitlines()[1:]
            if not dependencies:
                raise ValueError(f"missing Mach-O dependencies for {name}")
            for line in dependencies:
                library = line.strip().partition(" (compatibility version")[0]
                # otool -L includes maturin's LC_ID_DYLIB for the extension itself.
                if library == "@rpath/" + name.replace("/", "."):
                    continue
                if not library.startswith(("/usr/lib/", "/System/Library/")):
                    raise ValueError(f"non-system dependency in {name}: {library}")


def main() -> None:
    """Build a Metal wheel with the checkout's LLVM cache and check its linkage."""
    source, *command = sys.argv[1:]
    output = Path(command[command.index("--out") + 1])
    if list(output.glob("*.whl")):
        raise ValueError("build output already contains wheels")
    build = Path(source) / (os.environ.get("QULOMB_LLVM_BUILD") or "target/metal-wheel-llvm")
    env = os.environ.copy()
    env["QULOMB_LLVM_BUILD"] = str(build)
    subprocess.run(["bash", "tools/dependencies/build_macos_llvm.sh"], env=env, check=True)
    # tracel-llvm-bundler resolves its macOS data directory via HOME, not llvm-sys.
    env.setdefault("CARGO_HOME", str(Path.home() / ".cargo"))
    env.setdefault("RUSTUP_HOME", str(Path.home() / ".rustup"))
    env["HOME"] = str(build / "wheel-home")
    subprocess.run([*command, "--", "-Clink-arg=-Wl,-S"], env=env, check=True)
    wheels = list(output.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("one newly built wheel required")
    check_linkage(wheels[0])


if __name__ == "__main__":
    main()
