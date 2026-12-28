from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from urllib.parse import quote

import pytest

from tools.dependencies import wheel_build, wheel_privacy

ROOT = Path(__file__).parents[2]


def write_record(archive, info):
    rows = []
    for name in archive.namelist():
        data = archive.read(name)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        rows.append((name, f"sha256={digest}", str(len(data))))
    rows.append((f"{info}/RECORD", "", ""))
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    archive.writestr(f"{info}/RECORD", stream.getvalue())


@pytest.mark.parametrize("member", ["qulomb/_native.so", "qulomb/data.json", "qulomb/data.bin"])
@pytest.mark.parametrize("encoding", ["raw", "uri", "json", "unicode", "utf16"])
def test_scans_every_member_and_binary_encoding(tmp_path, member, encoding):
    private = "/Users/builder/private repo/cache"
    value = {
        "raw": private.encode(),
        "uri": ("file://" + quote(private, safe="")).encode(),
        "json": json.dumps(private).replace("/", "\\/").encode(),
        "unicode": "".join(f"\\u{ord(char):04x}" for char in private).encode(),
        "utf16": private.encode("utf-16-le"),
    }[encoding]
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(member, b"\0\xff" + value + b"\0")
        write_record(archive, "qulomb.dist-info")
    with pytest.raises(ValueError) as caught:
        wheel_privacy.inspect_wheel(wheel)
    assert str(caught.value) == f"private build path in {member}"


@pytest.mark.parametrize("encoded", [False, True])
def test_private_member_name_is_not_reported(tmp_path, encoded):
    private = "/Users/builder/private member.json"
    name = "qulomb/" + (quote(private, safe="") if encoded else private.lstrip("/"))
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(name, b"neutral")
        write_record(archive, "qulomb.dist-info")
    with pytest.raises(ValueError) as caught:
        wheel_privacy.inspect_wheel(wheel)
    assert str(caught.value) == "private build path in member name"


def test_explicit_paths_and_record_fail_closed(tmp_path):
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("qulomb/_native.so", b"/opt/private-toolchain/src/lib.rs")
        write_record(archive, "qulomb.dist-info")
    assert wheel_privacy.inspect_wheel(wheel)["record_verified"]
    with pytest.raises(ValueError, match="private build path"):
        wheel_privacy.inspect_wheel(wheel, forbidden=["/opt/private-toolchain"])
    with zipfile.ZipFile(tmp_path / "missing.whl", "w") as archive:
        archive.writestr("qulomb/_native.so", b"neutral")
    with pytest.raises(ValueError, match="RECORD"):
        wheel_privacy.inspect_wheel(tmp_path / "missing.whl")
    with zipfile.ZipFile(tmp_path / "bad.whl", "w") as archive:
        archive.writestr("qulomb/_native.so", b"neutral")
        archive.writestr(
            "qulomb.dist-info/RECORD",
            "qulomb/_native.so,sha256=wrong,7\nqulomb.dist-info/RECORD,,\n",
        )
    with pytest.raises(ValueError, match="hash/size"):
        wheel_privacy.inspect_wheel(tmp_path / "bad.whl")


def test_rejects_files_outside_the_packaged_modules_and_metadata(tmp_path):
    wheel = tmp_path / "fixture.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("qulomb/_native.so", b"neutral")
        archive.writestr("unexpected/artifact.txt", b"not packaged")
        write_record(archive, "qulomb.dist-info")
    with pytest.raises(ValueError, match="unexpected wheel member root"):
        wheel_privacy.inspect_wheel(wheel)


def test_sbom_disabled_without_changing_legal_metadata():
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["tool"]["maturin"]["sbom"] == {"rust": False}
    assert config["project"]["license-files"] == list(wheel_privacy.LEGAL)
    assert (
        "Distribution-wide license expression pending publication review."
        in config["project"]["license"]["text"]
    )


def test_remaps_preserve_spaces_and_canonical_alias(tmp_path):
    real = tmp_path / "source with spaces"
    real.mkdir()
    alias = tmp_path / "source alias"
    alias.symlink_to(real)
    sdk = tmp_path / "SDK with spaces"
    flags = wheel_build.rust_flags({"source": alias, "cargo": real}, sdk)
    encoded = "\x1f".join(flags)
    assert encoded.split("\x1f") == flags
    assert f"--remap-path-prefix={alias}=/qulomb/source" in flags
    assert f"--remap-path-prefix={real}=/qulomb/source" in flags
    assert flags[-2:] == ["-L", f"native={sdk}/usr/lib"]


def test_stage_is_byte_identical_without_git_or_symlinks(tmp_path):
    source = tmp_path / "checkout with spaces"
    source.mkdir()
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(
        ["git", "-C", str(source), "config", "user.email", "test@example.com"], check=True
    )
    subprocess.run(["git", "-C", str(source), "config", "user.name", "Test"], check=True)
    (source / "input.txt").write_bytes(b"frozen bytes\n")
    subprocess.run(["git", "-C", str(source), "add", "input.txt"], check=True)
    subprocess.run(["git", "-C", str(source), "commit", "-qm", "fixture"], check=True)
    stage = tmp_path / "neutral"
    receipt = wheel_build.stage_source(source, stage)
    assert (stage / "input.txt").read_bytes() == b"frozen bytes\n"
    assert receipt["files_sha256"] == {"input.txt": hashlib.sha256(b"frozen bytes\n").hexdigest()}
    assert not (stage / ".git").exists()
    assert not any(path.is_symlink() for path in stage.rglob("*"))
    (source / "input.txt").write_bytes(b"dirty")
    with pytest.raises(ValueError, match="clean source"):
        wheel_build.stage_source(source, tmp_path / "another stage")


@pytest.mark.skipif(sys.platform != "linux", reason="manylinux build host")
@pytest.mark.parametrize("checkout", [True, False])
def test_linux_builder_passes_source_time_to_the_clean_environment(tmp_path, monkeypatch, checkout):
    tools = tmp_path / "tools" / "dependencies"
    tools.mkdir(parents=True)
    for script in ("build_linux_wheel.sh", "build_linux_llvm.sh"):
        shutil.copy(ROOT / "tools" / "dependencies" / script, tools)
    monkeypatch.chdir(tmp_path)
    Path("Cargo.lock").touch()
    os.utime("Cargo.lock", (1700000000, 1700000000))
    if checkout:
        subprocess.run(["git", "init", "-q"], check=True)
        monkeypatch.setenv("GIT_COMMITTER_DATE", "@1700000800 +0000")
        git = ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com"]
        subprocess.run([*git, "commit", "--allow-empty", "-qm", "fixture"], check=True)
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$0.args"\n')
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.delenv("QULOMB_LLVM_BUILD", raising=False)
    subprocess.run(["bash", tools / "build_linux_wheel.sh", "3.13", "out"], check=True)
    args = (tmp_path / "docker.args").read_text().splitlines()
    start = args.index("-i", args.index("/usr/bin/env")) + 1
    expected = 1700000800 if checkout else 1700000000
    assert f"SOURCE_DATE_EPOCH={expected}" in args[start : args.index("/bin/bash")]


@pytest.mark.parametrize("linux", [False, True])
@pytest.mark.parametrize("private_native", [False, True])
def test_build_overrides_poisoned_flags_before_maturin(
    monkeypatch, tmp_path, linux, private_native
):
    output = tmp_path / "out"
    stage = tmp_path / "neutral"
    stage.mkdir()
    sysroot = tmp_path / "real sysroot, with spaces"
    sysroot.mkdir()
    sysroot_alias = tmp_path / "sysroot alias, with spaces"
    sysroot_alias.symlink_to(sysroot)
    monkeypatch.setenv("RUSTFLAGS", "--cfg poisoned_plain")
    monkeypatch.setenv("CARGO_ENCODED_RUSTFLAGS", "--cfg\x1fpoisoned_encoded")
    wrappers = (
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CARGO_BUILD_RUSTC_WRAPPER",
        "CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER",
    )
    for key in wrappers:
        monkeypatch.setenv(key, "/private/compiler-cache")
    argv = ["wheel_build", "--python", "python", "--output", str(output)]
    monkeypatch.setattr("sys.argv", [*argv, *(["--linux"] if linux else [])])
    monkeypatch.setattr(wheel_build.Path, "cwd", lambda: tmp_path)
    monkeypatch.setattr(wheel_build.tempfile, "mkdtemp", lambda **kwargs: str(stage))
    monkeypatch.setattr(wheel_build, "stage_source", lambda *args: {})
    monkeypatch.setattr(
        wheel_build,
        "read",
        lambda *args, **kwargs: {
            ("uname", "-s"): "Darwin",
            ("uname", "-m"): "arm64",
            ("/usr/bin/sw_vers", "-productVersion"): "27.0",
            ("rustc", "--print", "sysroot"): str(sysroot_alias),
            ("rustc", "--version"): "rustc 1.99.1",
            ("maturin", "--version"): "maturin 1.16.0",
        }[args],
    )
    monkeypatch.setattr(
        wheel_build.subprocess, "check_output", lambda *args, **kwargs: "/SDK with spaces\n"
    )
    seen = []
    original_mkdir = Path.mkdir

    def mkdir(path, *args, **kwargs):
        if path in (Path("/io/target"), Path("/io/tmp")):
            return None
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir)

    def run(command, *, env, cwd, check):
        seen.append((command, env, cwd))
        with zipfile.ZipFile(output / "fixture.whl", "w") as archive:
            archive.writestr("qulomb/py.typed", "")
            if private_native:
                archive.writestr("qulomb/_native.so", b"\0/Users/builder/checkout/src/lib.rs\0")
            write_record(archive, "qulomb.dist-info")

    monkeypatch.setattr(wheel_build.subprocess, "run", run)
    if private_native:
        with pytest.raises(ValueError, match="private build path"):
            wheel_build.main()
        assert len(seen) == 1
        assert "inspection" not in json.loads((output / "build-receipt.json").read_text())
        return
    monkeypatch.setattr(wheel_build, "inspect_wheel", lambda *args, **kwargs: {"passed": True})
    wheel_build.main()
    command, env, cwd = seen[0]
    assert cwd == (tmp_path if linux else stage / "source")
    receipt = json.loads((output / "build-receipt.json").read_text())
    for key in wrappers:
        assert env[key] == receipt["environment"][key] == ""
    assert "RUSTFLAGS" not in env
    assert "poisoned_plain" not in env["CARGO_ENCODED_RUSTFLAGS"]
    assert "poisoned_encoded" not in env["CARGO_ENCODED_RUSTFLAGS"]
    flags = env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
    assert f"--remap-path-prefix={sysroot_alias}=/qulomb/toolchain" in flags
    assert f"--remap-path-prefix={sysroot}=/qulomb/toolchain" in flags
    if linux:
        assert command[command.index("--features") + 1] == "cuda,vulkan"
        assert command[command.index("--compatibility") + 1] == "manylinux_2_28"
        assert not any(flag.startswith("-Clink-arg=") for flag in flags)
        assert "-L" not in flags
    else:
        assert flags[-6:] == [
            "-L",
            "native=/SDK with spaces/usr/lib",
            "-Clink-arg=-Xlinker",
            "-Clink-arg=-oso_prefix",
            "-Clink-arg=-Xlinker",
            f"-Clink-arg={sysroot}/",
        ]
    assert env["CARGO_PROFILE_RELEASE_STRIP"] == ("symbols" if linux else "none")
    assert env["CARGO_TARGET_DIR"] == str((Path("/io") if linux else stage) / "target")
    assert env["TMPDIR"] == str((Path("/io") if linux else stage) / "tmp")
    if not linux:
        assert env["CC"] == env["CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER"] == "/usr/bin/clang"
    assert "--locked" in command and "--release" in command
    assert ("metal" in command) is not linux
    assert json.loads((output / "build-receipt.json").read_text())["inspection"] == {"passed": True}


@pytest.mark.parametrize("encoding", ["raw", "uri", "json"])
def test_public_home_crate_url_does_not_hide_private_paths(encoding):
    url = "https://static.crates.io/crates/home/home-0.5.12.crate"
    encoded = {
        "raw": url,
        "uri": quote(url, safe=""),
        "json": url.replace("/", "\\/"),
    }[encoding].encode()
    wheel_privacy.check_bytes(encoded + b"\n", (), "notice")
    for private in (b"/home/builder/private", b"/Users/builder/private"):
        with pytest.raises(ValueError, match="private build path"):
            wheel_privacy.check_bytes(encoded + b"\n" + private, (), "notice")
        with pytest.raises(ValueError, match="private build path"):
            wheel_privacy.check_bytes(private + b"\n" + encoded, (), "notice")


@pytest.mark.parametrize(
    "url",
    [
        b"https://evil.example/crates/home/home-0.5.12.crate",
        b"https://static.crates.io.evil.example/crates/home/home-0.5.12.crate",
        b"https://static.crates.io/crates/home/home-0.5.12.crate/private",
        b"https://static.crates.io/crates/home/home-0.5.12.crate%2fprivate",
    ],
)
def test_similar_source_urls_remain_private_path_failures(url):
    with pytest.raises(ValueError, match="private build path"):
        wheel_privacy.check_bytes(url, (), "notice")


def test_current_notices_pass_privacy_scan():
    wheel_privacy.check_bytes((ROOT / "THIRD_PARTY_NOTICES.txt").read_bytes(), (), "notice")
