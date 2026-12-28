"""Build locked release wheels with neutral source paths and explicit Rust remaps."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tools.dependencies.wheel_privacy import inspect_wheel


def read(*command: str, cwd: Path | None = None) -> str:
    """Read a checked command without shell interpolation."""
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def rust_flags(paths: dict[str, Path], sdk: Path | None = None) -> list[str]:
    """Use encoded arguments so spaces survive and inherited flags cannot win."""
    flags = []
    for destination, path in paths.items():
        for alias in dict.fromkeys((path.absolute(), path.resolve())):
            flags.append(f"--remap-path-prefix={alias}=/qulomb/{destination}")
    if sdk is not None:
        flags.extend(("-L", f"native={sdk}/usr/lib"))
    return flags


def stage_source(source: Path, destination: Path) -> dict[str, object]:
    """Copy only clean tracked regular files and prove staged bytes match HEAD."""
    if read("git", "status", "--porcelain", "--untracked-files=no", cwd=source):
        raise ValueError("build requires a frozen clean source commit")
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=source)
    hashes = {}
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        header, raw_name = entry.split(b"\t", 1)
        mode, blob, stage = header.decode().split()
        name = os.fsdecode(raw_name)
        original = source / name
        if mode not in ("100644", "100755") or stage != "0" or original.is_symlink():
            raise ValueError(f"non-regular tracked build input: {name}")
        if any(parent.is_symlink() for parent in original.parents if parent != source.parent):
            raise ValueError(f"symlinked build input: {name}")
        data = original.read_bytes()
        if read("git", "hash-object", "--no-filters", str(original), cwd=source) != blob:
            raise ValueError(f"tracked bytes differ from frozen Git blob: {name}")
        copied = destination / name
        copied.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, copied)
        copied.chmod(int(mode[-3:], 8))
        if copied.read_bytes() != data:
            raise ValueError(f"staged source bytes differ: {name}")
        hashes[name] = hashlib.sha256(data).hexdigest()
    return {
        "commit": read("git", "rev-parse", "HEAD", cwd=source),
        "tree": read("git", "rev-parse", "HEAD^{tree}", cwd=source),
        "files_sha256": hashes,
    }


def main() -> None:
    """Build once, preserve staging and a receipt, then reject unsafe wheel bytes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--linux", action="store_true")
    args = parser.parse_args()
    source = Path.cwd()
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob("*.whl")):
        raise ValueError("build output already contains wheels")
    env = os.environ.copy()
    for key in (
        "PYTHONPATH",
        "PYTHONHOME",
        "DEVELOPER_DIR",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
    ):
        env.pop(key, None)
    # Release links must not reuse artifacts rewritten by compiler caches.
    # Empty values also override wrappers configured in Cargo config files.
    env.update(
        RUSTC_WRAPPER="",
        RUSTC_WORKSPACE_WRAPPER="",
        CARGO_BUILD_RUSTC_WRAPPER="",
        CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER="",
    )
    sdk = None
    if args.linux:
        build_source = source
        stage = Path("/io")
        proof = {"source": str(source)}
    else:
        if read("uname", "-s") != "Darwin" or read("uname", "-m") != "arm64":
            raise ValueError("Metal wheels require Darwin/arm64")
        stage = Path(tempfile.mkdtemp(prefix="qulomb-wheel-", dir="/tmp"))
        build_source = stage / "source"
        proof = stage_source(source, build_source)
        sdk_env = {key: value for key, value in env.items() if key != "SDKROOT"}
        sdk = Path(
            subprocess.check_output(
                ["/usr/bin/xcrun", "--show-sdk-path"], env=sdk_env, text=True
            ).strip()
        )
        env.update(
            SDKROOT=str(sdk),
            CC="/usr/bin/clang",
            CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER="/usr/bin/clang",
            MACOSX_DEPLOYMENT_TARGET=".".join(
                read("/usr/bin/sw_vers", "-productVersion").split(".")[:2]
            ),
        )
    for name in ("target", "tmp"):
        (stage / name).mkdir(exist_ok=True)
    cache = Path(env.get("CARGO_HOME", str(Path.home() / ".cargo")))
    sysroot = Path(read("rustc", "--print", "sysroot"))
    paths = {"source": build_source, "checkout": source, "cargo": cache, "toolchain": sysroot}
    flags = rust_flags(paths, sdk)
    if not args.linux:
        # Apple ld owns N_OSO paths for prebuilt sysroot archive objects.
        flags.extend(
            (
                "-Clink-arg=-Xlinker",
                "-Clink-arg=-oso_prefix",
                "-Clink-arg=-Xlinker",
                f"-Clink-arg={sysroot.resolve()}/",
            )
        )
    env.update(
        CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags),
        CARGO_PROFILE_RELEASE_STRIP="symbols" if args.linux else "none",
        CARGO_TARGET_DIR=str(stage / "target"),
        TMPDIR=str(stage / "tmp"),
    )
    command = ["maturin", "build", "--locked", "--release"]
    command += (
        ["--no-default-features", "--features", "cuda,vulkan", "--compatibility", "manylinux_2_28"]
        if args.linux
        else ["--features", "metal"]
    )
    command += ["--interpreter", args.python, "--out", str(output)]
    if not args.linux:
        command[:0] = [args.python, "-m", "tools.dependencies.macos_wheel", str(source)]
    if read("maturin", "--version") != "maturin 1.16.0":
        raise ValueError("maturin 1.16.0 required")
    forbidden = [str(path) for path in (source, cache, sysroot, Path.home())]
    forbidden += [str(Path(path).resolve()) for path in forbidden]
    # Container paths /src and /io are already neutral; remaps remain required.
    if args.linux:
        forbidden = []
    receipt = {
        "source_proof": proof,
        "stage": str(stage),
        "build_source": str(build_source),
        "environment": {
            key: env[key]
            for key in (
                "CARGO_ENCODED_RUSTFLAGS",
                "CARGO_PROFILE_RELEASE_STRIP",
                "RUSTC_WRAPPER",
                "RUSTC_WORKSPACE_WRAPPER",
                "CARGO_BUILD_RUSTC_WRAPPER",
                "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
                "CARGO_TARGET_DIR",
                "TMPDIR",
            )
        },
        "remap_paths": {key: str(value) for key, value in paths.items()},
        "sdk": str(sdk) if sdk else None,
        "command": command,
        "forbidden": forbidden,
        "rust": read("rustc", "--version"),
        "sysroot": str(sysroot),
        "maturin": read("maturin", "--version"),
    }
    receipt_path = output / "build-receipt.json"
    receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    subprocess.run(command, cwd=build_source, env=env, check=True)
    wheels = list(output.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("one newly built wheel required")
    receipt["inspection"] = inspect_wheel(wheels[0], forbidden=forbidden, legal_root=build_source)
    receipt_path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(receipt["inspection"]))


if __name__ == "__main__":
    main()
